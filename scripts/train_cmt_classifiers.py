"""Train the crustal expert of the nodal plane classifier.

Run with the ``ml`` dependency group::

    uv run --group ml scripts/train_cmt_classifiers.py

The model is an L2-regularised logistic regression without intercept on the
plane 1 - plane 2 CFM misfits
(`source_modelling.focal_mechanism.NODAL_PLANE_FEATURE_NAMES`), fitted on
both plane orderings so that swapping the planes flips the prediction.

The labels (``tests/data/nodal_plane_labels.csv``, plane 1 preferred) are
human-picked fault planes for GeoNet CMT solutions. They combine Felipe's
review of GeoNet CMTs, Robin Lee's picks and those of a suite of moderate
crustal events prepared for simulation validation; the ``source`` column
records which sets agree on each event. Where they disagree, the reviewed
GeoNet pick is used.

Accuracy is estimated by repeated grouped cross-validation, grouping events
by 1-degree cell so that an earthquake sequence never straddles the
train/test split. The mapped crustal faults say less about deeper events,
so the log-odds are then scaled by a depth temperature
(`source_modelling.focal_mechanism.depth_temperature`) fitted to the
out-of-fold log-odds. The weights and temperature are exported to
``source_modelling/data/nz/nodal_plane_model.json``.

The classifier mixes this crustal expert with an interface expert and a
coin toss for intraslab events, weighted by the event's tectonic type
scores (see `source_modelling.focal_mechanism`). The interface expert
(`source_modelling.focal_mechanism.InterfaceExpert`) is copied from the
packaged global model, so export that first
(``scripts/evaluate_fault_model_transfer.py``). The last table gives the
accuracy and log-loss of the crustal expert alone and of the mixture for
the events of each tectonic type (the type with the highest score). Most of
the events typed interface are labelled on the plane further from the slab,
and those typed intraslab get a coin toss, so the mixture is less accurate
on these labels than the crustal expert alone. An accuracy counts a
probability of exactly 0.5 as half right.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from source_modelling import focal_mechanism as fm
from source_modelling.community_fault_model import NodalPlane, get_community_fault_model
from source_modelling.slab2 import SlabModel

REPO = Path(__file__).resolve().parent.parent
REGULARISATION = 0.03
"""Inverse L2 regularisation strength (scikit-learn's ``C``) on standardised features."""


def _fit_weights(differences: np.ndarray) -> np.ndarray:
    """Fit the antisymmetric logistic regression and return weights on the raw differences."""
    # Scale by the spread of each feature so one regularisation strength suits all.
    scale = np.std(np.abs(differences), axis=0) + 1e-9
    x = np.vstack([differences, -differences]) / scale
    y = np.r_[np.ones(len(differences)), np.zeros(len(differences))]
    model = LogisticRegression(C=REGULARISATION, fit_intercept=False).fit(x, y)
    return model.coef_[0] / scale


def _cross_validate(
    differences: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    repeats: int = 10,
    fit_to: np.ndarray | None = None,
) -> np.ndarray:
    """Out-of-fold plane 1 log-odds from grouped cross-validation, one row per repeat.

    The weights are fitted to the training events in the mask ``fit_to`` (all
    by default). The folds depend on the groups alone, so the log-odds of
    terms fitted to different events can be added.
    """
    log_odds = np.zeros((repeats, len(differences)))
    for repeat in range(repeats):
        folds = GroupKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
        for train, test in folds.split(differences, groups=groups):
            if fit_to is not None:
                train = train[fit_to[train]]
            log_odds[repeat, test] = differences[test] @ _fit_weights(
                differences[train]
            )
    return log_odds


def _log_loss(log_odds: np.ndarray, temperature: np.ndarray | float = 1.0) -> float:
    """Mean log-loss of plane 1 log-odds (plane 1 is always the label)."""
    return float(np.mean(np.logaddexp(0.0, -temperature * log_odds)))


TECTONIC_TYPES = (
    fm.TectonicType.CRUSTAL,
    fm.TectonicType.INTERFACE,
    fm.TectonicType.SLAB,
)
"""Column order of the tectonic type scores in `_mixture_inputs`."""


def _mixture_inputs(
    classifier: fm.CMTClassifier,
    events: list[tuple[list[float], NodalPlane, NodalPlane]],
) -> tuple[np.ndarray, np.ndarray]:
    """Tectonic type scores (in `TECTONIC_TYPES` order) and slab angle differences.

    The slab angle difference is plane 1's `fm.slab_angle` minus plane 2's,
    0 without a slab (where the interface score is 0).
    """
    scores = []
    slab_angles = []
    for centroid, plane_1, plane_2 in events:
        probabilities = classifier.tectonic_type_probabilities(
            centroid, plane_1, plane_2
        )
        scores.append([probabilities[t] for t in TECTONIC_TYPES])
        slab = classifier.slab_model.query(*centroid)
        slab_angles.append(
            fm.slab_angle(slab, plane_1) - fm.slab_angle(slab, plane_2)
            if slab.present
            else 0.0
        )
    return np.array(scores), np.array(slab_angles)


def _mixture_probability(
    scores: np.ndarray, crustal_log_odds: np.ndarray, interface_log_odds: np.ndarray
) -> np.ndarray:
    """Plane 1 probability of the mixture of experts (the intraslab expert is 0.5)."""
    return (
        scores[:, 0] * sp.special.expit(crustal_log_odds)
        + scores[:, 1] * sp.special.expit(interface_log_odds)
        + scores[:, 2] * 0.5
    )


def _scores(probability: np.ndarray) -> str:
    """Accuracy/log-loss of plane 1 probabilities, a probability of 0.5 half right."""
    accuracy = np.mean((probability > 0.5) + 0.5 * (probability == 0.5))
    log_loss = np.mean(-np.log(probability))
    return f"{accuracy:.3f}/{log_loss:.3f}"


def _fit_temperature(log_odds: np.ndarray, depth: np.ndarray) -> tuple[float, float]:
    """Fit the depth temperature's scale and decay rate to out-of-fold log-odds."""
    result = sp.optimize.minimize(
        lambda p: _log_loss(log_odds, fm.depth_temperature(depth, *p)),
        [1.0, 0.0],
        bounds=[(0.0, None), (0.0, None)],
    )
    return float(result.x[0]), float(result.x[1])


def main() -> None:
    """Train and export the nodal plane classifier."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labelled", type=Path, default=REPO / "tests/data/nodal_plane_labels.csv"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO / "source_modelling/data/nz"
    )
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    segments = fm.FaultSegmentIndex(get_community_fault_model())
    labelled = pd.read_csv(args.labelled)
    # Plane 1 - plane 2 misfits for every event.
    columns = ["Latitude", "Longitude", "CD"]
    columns += ["strike1", "dip1", "rake1", "strike2", "dip2", "rake2"]
    events = [
        (centroid, NodalPlane(*plane_1), NodalPlane(*plane_2))
        for centroid, plane_1, plane_2 in labelled[columns]
        .to_numpy(float)
        .reshape(-1, 3, 3)
        .tolist()
    ]
    differences = np.array(
        [
            segments.misfit_difference(*centroid, plane_1, plane_2)
            for centroid, plane_1, plane_2 in events
        ]
    )
    groups = (
        labelled.Latitude.round().astype(int).astype(str)
        + "_"
        + labelled.Longitude.round().astype(int).astype(str)
    ).to_numpy()
    print(
        f"Labelled events: {len(differences)} in {len(np.unique(groups))} spatial groups"
    )

    log_odds = _cross_validate(differences, groups)
    scores = np.mean(log_odds >= 0, axis=1)
    weights = _fit_weights(differences)
    in_sample = np.mean(differences @ weights >= 0)
    print(
        f"Grouped 5-fold CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}; "
        f"in-sample {in_sample:.3f}"
    )
    print("Weights on plane 1 - plane 2 misfits:")
    for name, weight in zip(fm.NODAL_PLANE_FEATURE_NAMES, weights):
        print(f"  {name:40s} {weight:+.4f}")

    depth = labelled.CD.to_numpy(float)
    scale, depth_rate = _fit_temperature(
        log_odds, np.broadcast_to(depth, log_odds.shape)
    )
    temperature = fm.depth_temperature(depth, scale, depth_rate)
    print(
        f"Depth temperature: {scale:.3f} * exp(-{depth_rate:.5f} * depth); "
        f"CV log-loss {_log_loss(log_odds):.3f} -> {_log_loss(log_odds, temperature):.3f}"
    )
    print("Mean CV confidence by depth (before -> after temperature; accuracy):")
    for low, high in [(0, 20), (20, 40), (40, 100), (100, np.inf)]:
        in_bin = (depth > low) & (depth <= high)
        before = sp.special.expit(np.abs(log_odds[:, in_bin])).mean()
        after = sp.special.expit(
            np.abs(temperature[in_bin] * log_odds[:, in_bin])
        ).mean()
        print(
            f"  {low:3.0f}-{high:<4.0f} km (n={in_bin.sum():3d}): "
            f"{before:.3f} -> {after:.3f}; {np.mean(log_odds[:, in_bin] >= 0):.3f}"
        )

    interface_expert = fm.CMTClassifier.load("global").interface_expert
    assert interface_expert is not None
    classifier = fm.CMTClassifier(
        segments,
        SlabModel.load(),
        weights,
        scale,
        depth_rate,
        fm.MohoModel.load(),
        interface_expert,
    )
    scores, slab_angles = _mixture_inputs(classifier, events)
    tectonic_type = scores.argmax(axis=1)
    crustal = temperature * log_odds
    mixture = _mixture_probability(
        scores, crustal, interface_expert.slab_angle_weight * slab_angles
    )
    print("CV accuracy/log-loss of the crustal expert -> the mixture of experts:")
    for name, mask in (
        ("all", np.ones(len(events), dtype=bool)),
        *(
            (t.value, tectonic_type == column)
            for column, t in enumerate(TECTONIC_TYPES)
        ),
    ):
        print(
            f"  {name:10s} (n={mask.sum():3d}): "
            f"{_scores(sp.special.expit(crustal[:, mask]))}"
            f" -> {_scores(mixture[:, mask])}"
        )

    if not args.no_export:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with open(args.output_dir / "nodal_plane_model.json", "w") as handle:
            json.dump(
                {
                    "feature_names": fm.NODAL_PLANE_FEATURE_NAMES,
                    "weights": weights.tolist(),
                    "temperature": {"scale": scale, "depth_rate": depth_rate},
                    "interface_expert": interface_expert._asdict(),
                },
                handle,
                indent=1,
            )
        print(f"Exported model to {args.output_dir}")


if __name__ == "__main__":
    main()
