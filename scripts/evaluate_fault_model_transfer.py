"""Test whether the New Zealand nodal plane weights transfer to other fault models and regions.

The nodal plane model was fitted to GeoNet CMT solutions scored against the
New Zealand CFM. Using it elsewhere assumes ergodicity: that the relation
between the CFM misfits and the fault plane is the same with another fault
model (here the global GEM GAF-DB, `source_modelling.active_faults`) and in
other tectonic settings. This script compares

1. NZ labelled events (``tests/data/nodal_plane_labels.csv``) scored against
   the NZ CFM and against the GAF-DB, with the packaged NZ weights;
2. global earthquakes from SRCMOD finite-fault models, scored against the
   GAF-DB, with the NZ weights and with weights refitted to them by grouped
   cross-validation. The nodal planes come from the summed slip of each
   model, and the fault plane is the one closer to the rupture geometry
   (see `read_model` and `read_srcmod`);
3. the weights fitted to each data set (bootstrap intervals), and a pooled
   model with shared weights against one with separate weights per data
   set;
4. the packaged global model: weights pooled over every event scored against
   the GAF-DB, plus a slab angle term
   (`source_modelling.focal_mechanism.SlabAngleTerm`) fitted to the SRCMOD
   interface events only (see `source_modelling.focal_mechanism` for why).
   The table of match widths shows how the term's accuracy depends on
   `SLAB_MATCH_WIDTH`, which was chosen by hand. As in the classifier, the
   fault terms in the table are scaled by
   `source_modelling.focal_mechanism.fault_term_gate`; the weights are
   fitted to the ungated misfits, and the last row refits them to the gated
   misfits for comparison. An accuracy counts a log-odds of exactly 0 as
   half right.

Run with the ``ml`` dependency group and a directory of SRCMOD ``.fsp``
files::

    uv run --group ml scripts/evaluate_fault_model_transfer.py ~/srcmod/fsp

Add ``--export-global source_modelling/data/global/nodal_plane_model.json`` to
rebuild the packaged global model.

The packaged global weights were fitted to SRCMOD (Mai and Thingbaijam
2014; http://equake-rc.info/srcmod/), the FSP files of the distribution of
2 December 2024: 472 models (the catalogue lists 473).

References
----------
.. [0] Mai, P. M., & Thingbaijam, K. K. S. (2014). SRCMOD: An online
   database of finite-fault rupture models. Seismological Research Letters,
   85(6), 1348–1357. https://doi.org/10.1785/0220140077
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import scipy as sp

from source_modelling import active_faults, regions
from source_modelling import focal_mechanism as fm
from source_modelling.community_fault_model import NodalPlane, get_community_fault_model
from source_modelling.fsp import FSPFile, Segment
from source_modelling.slab2 import SlabModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cmt_classifiers as train

REPO = Path(__file__).resolve().parent.parent
NZ_BOX = (-48.0, -33.0, 165.0, 180.0)
"""SRCMOD events in this (lat, lat, lon, lon) box are New Zealand events."""

AGREEMENT_DEGREES = 30.0
"""Models of one earthquake agree on the fault plane if their normals are within this angle."""

GEOMETRY_DEGREES = 30.0
"""A model is one plane if its summed-slip fault plane is within this angle of its rupture geometry."""

MAX_CLVD = 0.2
"""A model is one plane if the summed-slip moment tensor has at most this CLVD fraction."""

SAME_EARTHQUAKE_KM = 50.0
SAME_EARTHQUAKE_MW = 0.4
SAME_EARTHQUAKE_DAYS = 1
"""Two models are of one earthquake if their hypocentres, magnitudes and dates are this close."""

BOOTSTRAP = 2000

SLAB_MATCH_WIDTH = 25.0
"""Width in degrees of the slab angle term's mechanism match, chosen by hand."""

SLAB_MATCH_WIDTHS = (15.0, 20.0, 25.0, 30.0, 35.0, 45.0, np.inf)
"""Match widths to compare; infinity is no mechanism match."""


def _plane(normal: np.ndarray, slip: np.ndarray) -> NodalPlane:
    """The nodal plane with a normal and slip vector in (north, east, down)."""
    if normal[2] > 0:  # An upward normal has z <= 0; flip both to keep the mechanism.
        normal, slip = -normal, -slip
    dip = float(np.degrees(np.arccos(np.clip(-normal[2], -1.0, 1.0))))
    strike = float(np.degrees(np.arctan2(-normal[0], normal[1])) % 360.0)
    along_strike = fm._slip_vector(strike, dip, 0.0)
    up_dip = fm._slip_vector(strike, dip, 90.0)
    rake = float(np.degrees(np.arctan2(slip @ up_dip, slip @ along_strike)))
    return NodalPlane(strike, dip, rake)


def _normal_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees between two plane normals, ignoring their sign."""
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), 0.0, 1.0))))


def _dates(text: str) -> list[pd.Timestamp]:
    """An FSP event date read as month/day and as day/month (headers use both)."""
    first, second, year = (int(part) for part in text.split("/"))
    dates = []
    for month, day in ((first, second), (second, first)):
        try:
            dates.append(pd.Timestamp(year=year, month=month, day=day))
        except ValueError:
            pass
    return dates


def read_model(path: Path) -> dict[str, Any]:
    """Summarise one SRCMOD model: its summed-slip nodal planes and rupture geometry.

    Each subfault contributes the moment tensor of its slip (times its area,
    with uniform rigidity) on its segment's strike and dip with its own rake
    (the header rake if the model has none). The best double couple of the
    sum gives both nodal planes. The fault plane is the one closer to the
    rupture geometry, the moment-weighted mean normal of the subfaults.
    """
    model = FSPFile.read_from_file(path)
    header = path.read_text(errors="replace")[:600]
    date = re.search(r"Event\s*:.*?(\d{1,2}/\d{1,2}/\d{4})", header)
    data = model.data
    segments = model.segments or [Segment()]
    strike = np.array(
        [s.strike if s.strike is not None else model.strike for s in segments]
    )
    dip = np.array([s.dip if s.dip is not None else model.dip for s in segments])
    area = np.array(
        [(s.dx or model.dx or 1.0) * (s.dz or model.dz or 1.0) for s in segments]
    )
    segment = np.clip(
        data["segment"].to_numpy(int) if "segment" in data else 0, 0, len(segments) - 1
    )
    segment = np.broadcast_to(segment, len(data))
    slip = data["slip"].to_numpy(float).clip(min=0.0)
    rake = (
        data["rake"].to_numpy(float)
        if "rake" in data
        else np.full(len(data), model.rake)
    )
    rake = np.where(np.isfinite(rake), rake, model.rake)
    moment = slip * area[segment]

    reference = fm._plane_normal(model.strike, model.dip)
    tensor = np.zeros((3, 3))
    geometry = np.zeros(3)
    for index in range(len(data)):
        normal = fm._plane_normal(strike[segment[index]], dip[segment[index]])
        slip_vector = fm._slip_vector(
            strike[segment[index]], dip[segment[index]], rake[index]
        )
        tensor += moment[index] * (
            np.outer(normal, slip_vector) + np.outer(slip_vector, normal)
        )
        geometry += moment[index] * np.sign(normal @ reference or 1.0) * normal
    geometry /= np.linalg.norm(geometry)
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    t_axis, p_axis = eigenvectors[:, 2], eigenvectors[:, 0]
    plane_a = _plane((t_axis + p_axis) / np.sqrt(2), (t_axis - p_axis) / np.sqrt(2))
    plane_b = _plane((t_axis - p_axis) / np.sqrt(2), (t_axis + p_axis) / np.sqrt(2))
    angles = [
        _normal_angle(geometry, fm._plane_normal(p.strike, p.dip))
        for p in (plane_a, plane_b)
    ]
    fault, auxiliary = (
        (plane_a, plane_b) if angles[0] <= angles[1] else (plane_b, plane_a)
    )
    return {
        "model": path.stem,
        "dates": _dates(date.group(1)) if date else [],
        "magnitude": model.magnitude,
        "lat": model.latitude,
        "lon": model.longitude,
        "depth": max(model.depth, 0.5),
        "fault": fault,
        "auxiliary": auxiliary,
        "geometry_angle": min(angles),
        "clvd": float(-eigenvalues[1] / max(abs(eigenvalues[0]), abs(eigenvalues[2]))),
        "header_kagan": fm.kagan_angle(
            NodalPlane(model.strike, model.dip, model.rake), fault
        ),
    }


def _same_earthquake(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two models are of the same earthquake, whatever their SRCMOD names."""
    days = min((abs((x - y).days) for x in a["dates"] for y in b["dates"]), default=0)
    if days > SAME_EARTHQUAKE_DAYS:
        return False
    distance_km = (
        pyproj.Geod(ellps="WGS84").inv(a["lon"], a["lat"], b["lon"], b["lat"])[2]
        / 1000.0
    )
    return (
        distance_km <= SAME_EARTHQUAKE_KM
        and abs(a["magnitude"] - b["magnitude"]) <= SAME_EARTHQUAKE_MW
    )


def read_srcmod(fsp_dir: Path) -> pd.DataFrame:
    """One labelled earthquake per SRCMOD earthquake whose models are one plane and agree.

    Models are grouped into earthquakes by date, hypocentre and magnitude,
    not by tag: the two-digit number in SRCMOD tags sometimes numbers other
    models of one earthquake and sometimes other earthquakes, and one
    earthquake can have several names (Tohoku and Honshu 2011). Models that
    are not one plane (`GEOMETRY_DEGREES`, `MAX_CLVD`) are dropped. An
    earthquake is dropped if none of its models is left or if those left
    disagree on the fault plane (`AGREEMENT_DEGREES`). The model closest to
    the others (the medoid by fault plane normal) represents the
    earthquake.
    """
    models = [read_model(path) for path in sorted(fsp_dir.glob("*.fsp"))]
    # Earthquakes are the connected components of "same earthquake".
    same = np.array([[_same_earthquake(a, b) for b in models] for a in models])
    _, labels = sp.sparse.csgraph.connected_components(same, directed=False)
    earthquakes: dict[int, list[dict[str, Any]]] = {}
    for label, model in zip(labels.tolist(), models, strict=True):
        earthquakes.setdefault(label, []).append(model)

    events, dropped = [], {"not one plane": [], "models disagree": []}
    dropped_models = 0
    for group in earthquakes.values():
        label = group[0]["model"][:13]
        one_plane = [
            m
            for m in group
            if m["geometry_angle"] <= GEOMETRY_DEGREES and abs(m["clvd"]) <= MAX_CLVD
        ]
        dropped_models += len(group) - len(one_plane)
        if not one_plane:
            dropped["not one plane"].append(label)
            continue
        group = one_plane
        normals = np.array(
            [fm._plane_normal(m["fault"].strike, m["fault"].dip) for m in group]
        )
        angles = np.degrees(np.arccos(np.clip(np.abs(normals @ normals.T), 0, 1)))
        if np.any(angles > AGREEMENT_DEGREES):
            dropped["models disagree"].append(label)
            continue
        medoid = group[int(np.argmin(angles.sum(axis=1)))]
        events.append(
            {
                "event": medoid["model"],
                "models": len(group),
                "magnitude": medoid["magnitude"],
                "lat": medoid["lat"],
                "lon": medoid["lon"],
                "depth": medoid["depth"],
                "fault": medoid["fault"],
                "auxiliary": medoid["auxiliary"],
                "header_kagan": medoid["header_kagan"],
            }
        )
    print(
        f"SRCMOD: {len(models)} models of {len(earthquakes)} earthquakes;"
        f" dropped {dropped_models} models that are not one plane,"
        f" {len(dropped['not one plane'])} earthquakes with none left"
        f" ({', '.join(sorted(dropped['not one plane']))}) and"
        f" {len(dropped['models disagree'])} whose models disagree"
        f" ({', '.join(sorted(dropped['models disagree']))})"
    )
    return pd.DataFrame(events)


def differences(segments: fm.FaultSegmentIndex, events: pd.DataFrame) -> np.ndarray:
    """Fault plane minus auxiliary plane misfits, one row per event."""
    return np.array(
        [
            segments.misfit_difference(
                event["lat"],
                event["lon"],
                event["depth"],
                event["fault"],
                event["auxiliary"],
            )
            for _, event in events.iterrows()
        ]
    )


def slab_angle_differences(
    classifier: fm.CMTClassifier, events: pd.DataFrame, match_width: float
) -> np.ndarray:
    """Slab angle feature of the fault plane against the auxiliary, one row per event."""
    return np.array(
        [
            [
                classifier._slab_angle_difference(
                    event["lat"],
                    event["lon"],
                    event["depth"],
                    event["fault"],
                    event["auxiliary"],
                    match_width,
                )
            ]
            for _, event in events.iterrows()
        ]
    )


def spatial_groups(events: pd.DataFrame) -> np.ndarray:
    """1 degree cells of the events, so that a sequence never straddles a split."""
    return np.char.add(
        np.round(events.lat.to_numpy()).astype(int).astype(str),
        np.char.add("_", np.round(events.lon.to_numpy()).astype(int).astype(str)),
    )


def per_event_loss(log_odds: np.ndarray) -> np.ndarray:
    """Log-loss of each event with the fault plane as the label."""
    return np.logaddexp(0.0, -log_odds)


def summarise(name: str, log_odds: np.ndarray) -> dict[str, Any]:
    """Accuracy, log-loss and mean confidence of log-odds for the fault plane."""
    probability = sp.special.expit(log_odds)
    confidence = np.maximum(probability, 1 - probability)
    row = {
        "data": name,
        "n": len(log_odds),
        "accuracy": float(np.mean(log_odds > 0)),
        "log_loss": float(np.mean(per_event_loss(log_odds))),
        "brier": float(np.mean((1 - probability) ** 2)),
        "confidence": float(np.mean(confidence)),
    }
    print(
        f"  {name:44s} n={row['n']:3d}  acc {row['accuracy']:.3f}  "
        f"log-loss {row['log_loss']:.3f}  Brier {row['brier']:.3f}  "
        f"mean confidence {row['confidence']:.3f}"
    )
    return row


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile bootstrap interval of a mean."""
    means = rng.choice(values, size=(BOOTSTRAP, len(values))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_weights(
    diffs: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Fitted weights and their 95% bootstrap intervals (events resampled)."""
    samples = np.array(
        [
            train._fit_weights(diffs[rng.integers(0, len(diffs), len(diffs))])
            for _ in range(BOOTSTRAP // 4)
        ]
    )
    return train._fit_weights(diffs), np.percentile(samples, [2.5, 97.5], axis=0)


def main() -> None:
    """Run the comparison and print the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("srcmod_fsp_dir", type=Path)
    parser.add_argument(
        "--labelled", type=Path, default=REPO / "tests/data/nodal_plane_labels.csv"
    )
    parser.add_argument("--output", type=Path, help="Write the results as JSON.")
    parser.add_argument(
        "--export-global",
        type=Path,
        help="Write the pooled GAF-DB nodal plane model to this JSON file.",
    )
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    with regions.get_region("nz").nodal_plane_model_path.open() as handle:
        model = json.load(handle)
    weights = np.asarray(model["weights"])
    scale, depth_rate = (
        model["temperature"]["scale"],
        model["temperature"]["depth_rate"],
    )

    cfm = fm.FaultSegmentIndex(get_community_fault_model())
    gem = fm.FaultSegmentIndex(active_faults.load_active_faults())

    labelled = pd.read_csv(args.labelled)
    nz = pd.DataFrame(
        {
            "event": labelled.PublicID.astype(str),
            "lat": labelled.Latitude,
            "lon": labelled.Longitude,
            "depth": labelled.CD,
            "fault": [
                NodalPlane(*row)
                for row in labelled[["strike1", "dip1", "rake1"]].to_numpy(float)
            ],
            "auxiliary": [
                NodalPlane(*row)
                for row in labelled[["strike2", "dip2", "rake2"]].to_numpy(float)
            ],
        }
    )
    srcmod = read_srcmod(args.srcmod_fsp_dir)
    in_nz = srcmod.lat.between(*NZ_BOX[:2]) & srcmod.lon.between(*NZ_BOX[2:])
    world = srcmod[~in_nz].reset_index(drop=True)
    print(
        f"SRCMOD: {len(srcmod)} labelled earthquakes"
        f" ({in_nz.sum()} in New Zealand, {len(world)} elsewhere);"
        f" header mechanism vs summed slip, Kagan angle: median"
        f" {srcmod.header_kagan.median():.1f}, max {srcmod.header_kagan.max():.1f} degrees"
    )

    data = {
        "NZ events, NZ CFM": (nz, differences(cfm, nz)),
        "NZ events, GAF-DB": (nz, differences(gem, nz)),
        "SRCMOD events (not NZ), GAF-DB": (world, differences(gem, world)),
    }

    def temperature(events: pd.DataFrame) -> np.ndarray:
        return fm.depth_temperature(events.depth.to_numpy(float), scale, depth_rate)

    results: dict[str, object] = {"transfer": [], "refit": [], "weights": {}}
    print("\n1. Packaged NZ weights and depth temperature:")
    nz_weight_log_odds = {}
    for name, (events, diffs) in data.items():
        nz_weight_log_odds[name] = temperature(events) * (diffs @ weights)
        results["transfer"].append(summarise(name, nz_weight_log_odds[name]))
    print("   (NZ events with the NZ CFM are in-sample for these weights.)")

    print("\n2. Weights refitted by grouped 5-fold CV on each data set (10 repeats):")
    for name, (events, diffs) in data.items():
        groups = spatial_groups(events)
        cv_log_odds = train._cross_validate(diffs, groups)
        row = summarise(f"{name}, CV", cv_log_odds.mean(axis=0))
        row["cv_accuracy_by_repeat_sd"] = float(
            np.std(np.mean(cv_log_odds > 0, axis=1))
        )
        # Paired comparison with the NZ weights (without temperature, to compare
        # like with like; the refit has none).
        transfer_loss = per_event_loss(diffs @ weights)
        refit_loss = per_event_loss(cv_log_odds).mean(axis=0)
        low, high = bootstrap_mean(transfer_loss - refit_loss, rng)
        row["nz_minus_refit_log_loss"] = float(np.mean(transfer_loss - refit_loss))
        row["nz_minus_refit_log_loss_ci"] = [float(low), float(high)]
        accuracy_gain = (cv_log_odds > 0).mean(axis=0) - (diffs @ weights > 0)
        row["refit_minus_nz_accuracy"] = float(np.mean(accuracy_gain))
        print(
            f"      NZ weights (no temperature) minus refit log-loss:"
            f" {row['nz_minus_refit_log_loss']:+.3f} [{low:+.3f}, {high:+.3f}];"
            f" refit accuracy gain {row['refit_minus_nz_accuracy']:+.3f}"
        )
        results["refit"].append(row)

    print("\n   Baseline: dip difference only (grouped CV), SRCMOD:")
    events, _ = data["SRCMOD events (not NZ), GAF-DB"]
    dip_only = np.array(
        [
            [fault.dip - auxiliary.dip]
            for fault, auxiliary in zip(
                events.fault.tolist(), events.auxiliary.tolist()
            )
        ]
    )
    groups = spatial_groups(events)
    results["dip_only_baseline"] = summarise(
        "SRCMOD, dip difference only, CV",
        train._cross_validate(dip_only, groups).mean(axis=0),
    )

    print("\n3. Fitted weights with 95% bootstrap intervals:")
    print("   " + " ".join(f"{n[:16]:>18s}" for n in fm.NODAL_PLANE_FEATURE_NAMES))
    print("   packaged NZ " + " ".join(f"{w:+18.3f}" for w in weights))
    for name, (_, diffs) in data.items():
        fitted, interval = bootstrap_weights(diffs, rng)
        results["weights"][name] = {
            "weights": fitted.tolist(),
            "low": interval[0].tolist(),
            "high": interval[1].tolist(),
        }
        print(f"   {name}")
        print(
            "      "
            + " ".join(
                f"{w:+6.3f} [{lo:+.2f},{hi:+.2f}]"
                for w, lo, hi in zip(fitted, *interval)
            )
        )

    print(
        "\n   Pooled (NZ CFM + SRCMOD GAF-DB): shared vs separate weights, grouped CV"
    )
    nz_events, nz_diffs = data["NZ events, NZ CFM"]
    world_events, world_diffs = data["SRCMOD events (not NZ), GAF-DB"]
    pooled = np.vstack([nz_diffs, world_diffs])
    is_world = np.r_[np.zeros(len(nz_diffs)), np.ones(len(world_diffs))][:, None]
    separate = np.hstack([pooled * (1 - is_world), pooled * is_world])
    groups = np.r_[
        spatial_groups(nz_events),
        np.char.add(
            "w",
            spatial_groups(world_events),
        ),
    ]
    shared_loss = per_event_loss(train._cross_validate(pooled, groups)).mean(axis=0)
    separate_loss = per_event_loss(train._cross_validate(separate, groups)).mean(axis=0)
    for subset, mask in (("NZ", is_world[:, 0] == 0), ("SRCMOD", is_world[:, 0] == 1)):
        difference = shared_loss[mask] - separate_loss[mask]
        low, high = bootstrap_mean(difference, rng)
        results[f"shared_minus_separate_log_loss_{subset}"] = [
            float(difference.mean()),
            float(low),
            float(high),
        ]
        print(
            f"      {subset}: shared minus separate log-loss"
            f" {difference.mean():+.3f} [{low:+.3f}, {high:+.3f}]"
        )

    print(
        "\n4. Global model: weights pooled over every event scored against the GAF-DB"
    )
    gem_events = pd.concat(
        [data["NZ events, GAF-DB"][0], data["SRCMOD events (not NZ), GAF-DB"][0]],
        ignore_index=True,
    )
    gem_diffs = np.vstack(
        [data["NZ events, GAF-DB"][1], data["SRCMOD events (not NZ), GAF-DB"][1]]
    )
    is_nz = np.r_[np.ones(len(nz)), np.zeros(len(world))].astype(bool)
    gem_groups = spatial_groups(gem_events)
    gem_cv = train._cross_validate(gem_diffs, gem_groups)
    depth = gem_events.depth.to_numpy(float)
    global_scale, global_rate = train._fit_temperature(
        gem_cv, np.broadcast_to(depth, gem_cv.shape)
    )
    global_temperature = fm.depth_temperature(depth, global_scale, global_rate)
    global_weights = train._fit_weights(gem_diffs)
    print(f"   Depth temperature {global_scale:.3f} * exp(-{global_rate:.5f} * depth)")
    print("   Grouped CV with the pooled weights and temperature:")
    results["global"] = {
        "weights": global_weights.tolist(),
        "temperature": {"scale": global_scale, "depth_rate": global_rate},
        "cv": [
            summarise(
                f"{subset}, pooled CV",
                (global_temperature * gem_cv)[:, mask].mean(axis=0),
            )
            for subset, mask in (
                ("All GAF-DB events", slice(None)),
                ("NZ events, GAF-DB", is_nz),
                ("SRCMOD events, GAF-DB", ~is_nz),
            )
        ],
    }
    print("   Weights: " + " ".join(f"{w:+.3f}" for w in global_weights))

    print(
        "\n   Slab angle term fitted to SRCMOD interface events, grouped CV"
        " accuracy/log-loss:"
    )
    # Neither the tectonic type nor the slab angle uses the weights.
    classifier = fm.CMTClassifier(
        gem, SlabModel.load(), np.zeros_like(weights), moho_model=fm.MohoModel.load()
    )
    is_interface = np.array(
        [
            classifier.tectonic_type(
                [event["lat"], event["lon"], event["depth"]],
                event["fault"],
                event["auxiliary"],
            )
            is fm.TectonicType.INTERFACE
            for _, event in gem_events.iterrows()
        ]
    )
    fit_to = is_interface & ~is_nz
    gate = np.array(
        [
            fm.fault_term_gate(
                classifier.tectonic_type_probabilities(
                    [event["lat"], event["lon"], event["depth"]],
                    event["fault"],
                    event["auxiliary"],
                )[fm.TectonicType.INTERFACE]
            )
            for _, event in gem_events.iterrows()
        ]
    )
    subsets = {
        "all": np.ones_like(is_nz),
        "SRCMOD interface": fit_to,
        "NZ interface": is_interface & is_nz,
        "not interface": ~is_interface,
        "all NZ": is_nz,
    }
    print(
        f"   {'width':>7s} {'weight':>8s} "
        + " ".join(f"{f'{s} ({m.sum()})':>22s}" for s, m in subsets.items())
    )
    slab_angle_results: list[dict[str, Any]] = []
    results["slab_angle"] = slab_angle_results

    def report_slab_angle(
        match_width: float | str | None, weight: float, log_odds: np.ndarray
    ) -> None:
        scores = {
            subset: (
                train._accuracy(log_odds[:, mask]),
                train._log_loss(log_odds[:, mask]),
            )
            for subset, mask in subsets.items()
        }
        slab_angle_results.append(
            {"match_width": str(match_width), "weight": weight, "cv": scores}
        )
        if match_width is None:
            label = "no term"
        elif isinstance(match_width, str):
            label = match_width
        else:
            label = f"{match_width:.0f}"
        print(
            f"   {label:>7s} {weight:+8.4f} "
            + " ".join(
                f"{f'{accuracy:.3f}/{loss:.3f}':>22s}"
                for accuracy, loss in scores.values()
            )
        )

    fault_log_odds = gate * global_temperature * gem_cv
    report_slab_angle(None, 0.0, fault_log_odds)
    slab_weights = {}
    slab_log_odds = {}
    for width in SLAB_MATCH_WIDTHS:
        feature = slab_angle_differences(classifier, gem_events, width)
        slab_weights[width] = float(train._fit_weights(feature[fit_to])[0])
        slab_log_odds[width] = train._cross_validate(feature, gem_groups, fit_to=fit_to)
        report_slab_angle(
            width, slab_weights[width], fault_log_odds + slab_log_odds[width]
        )
    refit = train._cross_validate(gate[:, None] * gem_diffs, gem_groups)
    refit_temperature = fm.depth_temperature(
        depth, *train._fit_temperature(refit, np.broadcast_to(depth, refit.shape))
    )
    report_slab_angle(
        "refit",
        slab_weights[SLAB_MATCH_WIDTH],
        refit_temperature * refit + slab_log_odds[SLAB_MATCH_WIDTH],
    )
    if args.export_global:
        args.export_global.parent.mkdir(parents=True, exist_ok=True)
        args.export_global.write_text(
            json.dumps(
                {
                    "feature_names": fm.NODAL_PLANE_FEATURE_NAMES,
                    "weights": global_weights.tolist(),
                    "temperature": {"scale": global_scale, "depth_rate": global_rate},
                    "slab_angle": fm.SlabAngleTerm(
                        slab_weights[SLAB_MATCH_WIDTH], SLAB_MATCH_WIDTH
                    )._asdict(),
                },
                indent=1,
            )
            + "\n"
        )
        print(f"   Exported the global model to {args.export_global}")

    if args.output:
        args.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
