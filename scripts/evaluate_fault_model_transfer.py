"""Test whether the New Zealand nodal plane weights transfer to other fault models and regions.

The nodal plane model was fitted to GeoNet CMT solutions scored against the
New Zealand CFM. Using it elsewhere assumes ergodicity: that the relation
between the CFM misfits and the fault plane is the same with another fault
model (here the global GEM GAF-DB, `source_modelling.active_faults`) and in
other tectonic settings. This script compares

1. NZ labelled events (``tests/data/nodal_plane_labels.csv``) scored against
   the NZ CFM and against the GAF-DB, with the packaged NZ weights;
2. global events from SRCMOD finite-fault models, whose fault plane is
   known, scored against the GAF-DB, with the NZ weights and with weights
   refitted to them by grouped cross-validation;
3. the weights fitted to each data set (bootstrap intervals), and a pooled
   model with shared weights against one with separate weights per data
   set.

Run with the ``ml`` dependency group and a directory of SRCMOD ``.fsp``
files::

    uv run --group ml scripts/evaluate_fault_model_transfer.py ~/srcmod/fsp
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy as sp

from source_modelling import active_faults
from source_modelling import focal_mechanism as fm
from source_modelling.community_fault_model import NodalPlane, get_community_fault_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cmt_classifiers as train

REPO = Path(__file__).resolve().parent.parent
NZ_BOX = (-48.0, -33.0, 165.0, 180.0)
"""SRCMOD events in this (lat, lat, lon, lon) box are New Zealand events."""

AGREEMENT_DEGREES = 30.0
"""Models of one event agree on the fault plane if their normals are within this angle."""

BOOTSTRAP = 2000


def auxiliary_plane(plane: NodalPlane) -> NodalPlane:
    """The other nodal plane of a double couple.

    Its normal is the slip vector of the plane and its slip is the plane's
    normal, both flipped if needed so that the normal points up.
    """
    normal = fm._plane_normal(plane.strike, plane.dip)
    slip = fm._slip_vector(plane.strike, plane.dip, plane.rake)
    if slip[2] > 0:  # (north, east, down): an upward normal has z <= 0.
        normal, slip = -normal, -slip
    dip = float(np.degrees(np.arccos(np.clip(-slip[2], -1.0, 1.0))))
    strike = float(np.degrees(np.arctan2(-slip[0], slip[1])) % 360.0)
    along_strike = fm._slip_vector(strike, dip, 0.0)
    up_dip = fm._slip_vector(strike, dip, 90.0)
    rake = float(np.degrees(np.arctan2(normal @ up_dip, normal @ along_strike)))
    return NodalPlane(strike, dip, rake)


def read_srcmod(fsp_dir: Path) -> pd.DataFrame:
    """One labelled event per SRCMOD event whose models agree on the fault plane."""
    number = r"(-?[0-9.]+(?:[eE][-+]?[0-9]+)?)"
    rows = []
    for path in sorted(fsp_dir.glob("*.fsp")):
        header = path.read_text(errors="replace")[:3000]
        tag = re.search(r"EventTAG:\s*(\S+)", header)
        location = re.search(
            rf"LAT\s*=\s*{number}\s+LON\s*=\s*{number}\s+DEP\s*=\s*{number}", header
        )
        mechanism = re.search(
            rf"STRK\s*=\s*{number}\s+DIP\s*=\s*{number}\s+RAKE\s*=\s*{number}", header
        )
        if not (tag and location and mechanism):
            continue
        lat, lon, depth = map(float, location.groups())
        strike, dip, rake = map(float, mechanism.groups())
        if not (0 < dip <= 90):
            continue
        rows.append(
            {
                "event": tag.group(1)[:13],
                "model": tag.group(1),
                "lat": lat,
                "lon": lon,
                "depth": depth,
                "strike": strike % 360.0,
                "dip": dip,
                "rake": rake,
            }
        )
    models = pd.DataFrame(rows)

    events = []
    for event, group in models.groupby("event"):
        first = group.iloc[0]
        normals = np.array(
            [fm._plane_normal(s, d) for s, d in group[["strike", "dip"]].to_numpy()]
        )
        angles = np.degrees(np.arccos(np.clip(np.abs(normals @ normals[0]), 0, 1)))
        if np.any(angles > AGREEMENT_DEGREES):
            continue
        fault = NodalPlane(first.strike, first.dip, first.rake)
        auxiliary = auxiliary_plane(fault)
        events.append(
            {
                "event": event,
                "models": len(group),
                "lat": first.lat,
                "lon": first.lon,
                "depth": max(first.depth, 0.5),
                "fault": fault,
                "auxiliary": auxiliary,
            }
        )
    return pd.DataFrame(events)


def differences(segments: fm.FaultSegmentIndex, events: pd.DataFrame) -> np.ndarray:
    """Fault plane minus auxiliary plane misfits, one row per event."""
    return np.array(
        [
            segments.plane_misfits(lat, lon, depth, fault)
            - segments.plane_misfits(lat, lon, depth, auxiliary)
            for lat, lon, depth, fault, auxiliary in zip(
                events.lat.to_numpy(float).tolist(),
                events.lon.to_numpy(float).tolist(),
                events.depth.to_numpy(float).tolist(),
                events.fault.tolist(),
                events.auxiliary.tolist(),
                strict=True,
            )
        ]
    )


def spatial_groups(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """1 degree cells, so that a sequence never straddles a split."""
    return np.char.add(
        np.round(lat).astype(int).astype(str),
        np.char.add("_", np.round(lon).astype(int).astype(str)),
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

    with (REPO / "source_modelling/data/nz/nodal_plane_model.json").open() as handle:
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
        f"SRCMOD: {len(srcmod)} events whose models agree"
        f" ({in_nz.sum()} in New Zealand, {len(world)} elsewhere)"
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
        groups = spatial_groups(events.lat.to_numpy(), events.lon.to_numpy())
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
    groups = spatial_groups(events.lat.to_numpy(), events.lon.to_numpy())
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
        spatial_groups(nz_events.lat.to_numpy(), nz_events.lon.to_numpy()),
        np.char.add(
            "w",
            spatial_groups(world_events.lat.to_numpy(), world_events.lon.to_numpy()),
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
    gem_groups = spatial_groups(gem_events.lat.to_numpy(), gem_events.lon.to_numpy())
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
    if args.export_global:
        args.export_global.parent.mkdir(parents=True, exist_ok=True)
        args.export_global.write_text(
            json.dumps(
                {
                    "feature_names": fm.NODAL_PLANE_FEATURE_NAMES,
                    "weights": global_weights.tolist(),
                    "temperature": {"scale": global_scale, "depth_rate": global_rate},
                },
                indent=1,
            )
        )
        print(f"   Exported the global model to {args.export_global}")

    if args.output:
        args.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
