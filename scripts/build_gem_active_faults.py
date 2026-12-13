#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Build the packaged GEM Global Active Faults Database (GAF-DB) traces.

The GAF-DB (Styron and Pagani 2020;
https://github.com/GEMScienceTools/gem-global-active-faults) is licensed
CC BY-SA 4.0. The packaged file is an adaptation of its harmonised GeoJSON
and carries the same licence (see "GEM Global Active Faults Database" in
LICENCE).
It was built from GAF-DB commit ``56816508ad92fd6846dad1163b1c8c01376a2cd1``::

    git clone https://github.com/GEMScienceTools/gem-global-active-faults.git
    scripts/build_gem_active_faults.py \\
        gem-global-active-faults/geojson/gem_active_faults_harmonized.geojson \\
        source_modelling/data/global/gem_active_faults.npz

The GAF-DB merges regional compilations with different conventions, and
most faults lack a dip, a rake or a dip direction. The adaptation:

- Rake: the canonical rake of the slip type (`CANONICAL_RAKE`). A recorded
  rake is kept only if it is within `RAKE_TOLERANCE` of it, because some
  sources use other rake conventions (for example dextral faults with rake
  0). Slip types without a canonical rake keep a recorded rake, else it is
  unknown (NaN).
- Dip: the recorded dip if it is in 0..90, else the median recorded dip of
  the slip type (transform faults, which have none recorded, are vertical),
  else unknown (NaN).
- Dip direction: the recorded direction (compass point or azimuth). Each
  trace is reversed if needed so that the fault dips to its right
  (Aki-Richards), as `source_modelling.community_fault_model` does. Faults
  without one keep their trace orientation and only constrain the
  unoriented strike.
- Coordinates are WGS84 longitude and latitude in float32 (about 1 m);
  elevations are dropped.

The file holds the concatenated trace vertices (``lon``, ``lat``) with the
start of each trace in ``offsets`` (one more entry than traces), and per
trace: ``dip``, ``rake``, ``dip_direction`` (NaN if unknown),
``dip_imputed``, ``rake_imputed``, ``slip_type`` (index into
``slip_types``), ``catalog_id`` and ``name``.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

CANONICAL_RAKE = {
    "Normal": -90.0,
    "Spreading_Ridge": -90.0,
    "Reverse": 90.0,
    "Subduction_Thrust": 90.0,
    "Blind Thrust": 90.0,
    "Dextral": 180.0,
    "Dextral_Transform": 180.0,
    "Sinistral": 0.0,
    "Sinistral_Transform": 0.0,
    # Oblique types: two thirds of the way to the dominant (first) sense.
    "Dextral-Reverse": 150.0,
    "Reverse-Dextral": 120.0,
    "Dextral-Normal": -150.0,
    "Normal-Dextral": -120.0,
    "Sinistral-Reverse": 30.0,
    "Reverse-Sinistral": 60.0,
    "Sinistral-Normal": -30.0,
    "Normal-Sinistral": -60.0,
}
"""Aki-Richards rake of each GAF-DB slip type with a definite sense of slip."""

RAKE_TOLERANCE = 60.0
"""Largest difference (degrees) between a recorded and the canonical rake for the recorded one to be kept."""

VERTICAL_SLIP_TYPES = {"Dextral_Transform", "Sinistral_Transform"}
"""Slip types taken as vertical when no dip is recorded."""

COMPASS = {
    name: 22.5 * i
    for i, name in enumerate(
        [
            "N",
            "NNE",
            "NE",
            "ENE",
            "E",
            "ESE",
            "SE",
            "SSE",
            "S",
            "SSW",
            "SW",
            "WSW",
            "W",
            "WNW",
            "NW",
            "NNW",
        ]
    )
}


def _preferred(value: str | None) -> float:
    """The most likely value of a GAF-DB ``(most-likely,min,max)`` tuple, NaN if absent."""
    if not value:
        return np.nan
    match = re.match(r"\(?\s*(-?[0-9.]+)", str(value))
    return float(match.group(1)) if match else np.nan


def _dip_direction(value: str | None) -> float:
    """Azimuth of a GAF-DB dip direction (compass point or degrees), NaN if absent or vertical."""
    if not value:
        return np.nan
    first = re.split(r"[,\s]+", value.strip().upper())[0]
    if first in COMPASS:
        return COMPASS[first]
    try:
        return float(first) % 360.0
    except ValueError:
        return np.nan  # "VERTICAL", "V"


def _angular_difference(a: float, b: float) -> float:
    """Smallest absolute difference between two angles in degrees."""
    difference = (a - b) % 360.0
    return min(difference, 360.0 - difference)


def _initial_bearing(lon: np.ndarray, lat: np.ndarray) -> float:
    """Great-circle initial bearing from the first to the last vertex, in degrees."""
    lon1, lat1, lon2, lat2 = np.radians([lon[0], lat[0], lon[-1], lat[-1]])
    y = np.sin(lon2 - lon1) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return float(np.degrees(np.arctan2(y, x)) % 360.0)


def build(geojson: Path, output: Path) -> None:
    """Convert the harmonised GAF-DB GeoJSON."""
    features = json.loads(geojson.read_text(encoding="utf-8"))["features"]
    slip_types = [f["properties"].get("slip_type") or "Unknown" for f in features]
    recorded_dip = np.array(
        [_preferred(f["properties"].get("average_dip")) for f in features]
    )
    recorded_dip[(recorded_dip < 0) | (recorded_dip > 90)] = np.nan
    median_dip = dict.fromkeys(VERTICAL_SLIP_TYPES, 90.0)
    for slip_type in set(slip_types) - {"Unknown"}:
        dips = recorded_dip[np.array(slip_types) == slip_type]
        dips = dips[np.isfinite(dips)]
        if dips.size:
            median_dip[slip_type] = float(np.median(dips))

    lon, lat, offsets = [], [], [0]
    dip, rake, dip_direction, dip_imputed, rake_imputed = [], [], [], [], []
    for feature, slip_type, fault_dip in zip(features, slip_types, recorded_dip):
        properties = feature["properties"]
        points = np.asarray(feature["geometry"]["coordinates"], dtype=float)[:, :2]
        direction = _dip_direction(properties.get("dip_dir"))
        if np.isfinite(direction):
            strike = _initial_bearing(points[:, 0], points[:, 1])
            if _angular_difference(strike + 90.0, direction) > 90.0:
                points = points[::-1]

        dip_imputed.append(bool(np.isnan(fault_dip)))
        dip.append(
            median_dip.get(slip_type, np.nan) if np.isnan(fault_dip) else fault_dip
        )

        recorded_rake = _preferred(properties.get("average_rake"))
        canonical = CANONICAL_RAKE.get(slip_type, np.nan)
        keep = np.isfinite(recorded_rake) and (
            np.isnan(canonical)
            or _angular_difference(recorded_rake, canonical) <= RAKE_TOLERANCE
        )
        rake.append(recorded_rake if keep else canonical)
        rake_imputed.append(not keep)
        dip_direction.append(direction)

        lon.append(points[:, 0])
        lat.append(points[:, 1])
        offsets.append(offsets[-1] + len(points))

    slip_type_names = sorted(set(slip_types))
    np.savez_compressed(
        output,
        lon=np.concatenate(lon).astype(np.float32),
        lat=np.concatenate(lat).astype(np.float32),
        offsets=np.array(offsets, dtype=np.int32),
        dip=np.array(dip, dtype=np.float32),
        rake=np.array(rake, dtype=np.float32),
        dip_direction=np.array(dip_direction, dtype=np.float32),
        dip_imputed=np.array(dip_imputed),
        rake_imputed=np.array(rake_imputed),
        slip_types=np.array(slip_type_names),
        slip_type=np.array(
            [slip_type_names.index(s) for s in slip_types], dtype=np.int8
        ),
        catalog_id=np.array([str(f["properties"]["catalog_id"]) for f in features]),
        name=np.array([f["properties"].get("name") or "" for f in features]),
    )
    dip_array, rake_array = np.array(dip), np.array(rake)
    print(f"{len(features)} faults, {offsets[-1]} vertices")
    print(
        f"dip: {np.mean(~np.array(dip_imputed)):.0%} recorded,"
        f" {np.mean(np.isnan(dip_array)):.0%} unknown"
    )
    print(
        f"rake: {np.mean(~np.array(rake_imputed)):.0%} recorded,"
        f" {np.mean(np.isnan(rake_array)):.0%} unknown"
    )
    print(f"dip direction: {np.mean(np.isfinite(dip_direction)):.0%} recorded")
    print("median dip by slip type:", {k: median_dip[k] for k in sorted(median_dip)})


def main() -> None:
    """Build the packaged file from the harmonised GAF-DB GeoJSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("geojson", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.geojson, args.output)


if __name__ == "__main__":
    main()
