#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "xarray", "h5netcdf", "h5py"]
# ///
"""Build the packaged global Slab2 and CRUST1.0 Moho grids from CatSep.

CatSep (Haynie et al. 2026; https://github.com/DOI-USGS/neic-catalog-separation)
ships the Slab2 grids of every subduction zone (Hayes et al. 2018) and the
CRUST1.0 depth to Moho (Laske et al. 2013) as GMT netCDF grids. Both are
public domain. The packaged files were built from CatSep commit
``65168458b4c8efbbb4ecd66c2076cc3d144c8a2a``::

    git clone https://github.com/DOI-USGS/neic-catalog-separation.git
    scripts/build_slab2_moho.py neic-catalog-separation/neic_catalog_separation/data \\
        source_modelling/data/global

``slab2.npz`` holds, for each Slab2 zone code (``zones``), the grid
coordinates ``<zone>_lat`` and ``<zone>_lon`` and the slab surface
``<zone>_depth``, ``<zone>_dip`` and ``<zone>_strike`` as int16 multiples of
``depth_quantum_km`` (positive down) and ``angle_quantum_deg`` (strike in
-180..180), with ``FILL`` outside the slab. Quantisation to 50 m and 0.01
degrees halves the file against float32 and is far below the 15 km flex
zone of the tectonic type scores.

``crust1_moho.npz`` holds ``lat``, ``lon`` and the Moho ``depth`` in km
(positive down) at the 1 degree cell centres. The grid is padded with one
wrapped column on each side (longitude -180.5 to 180.5), so that bilinear
interpolation works across the antimeridian.

The supplementary tilted-slab tables (``<zone>_slab2_sup.csv``) are not
used.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

DEPTH_QUANTUM_KM = 0.05
ANGLE_QUANTUM_DEG = 0.01
FILL = np.iinfo(np.int16).min


def _read_grid(path: Path) -> xr.DataArray:
    """Read a GMT netCDF grid."""
    with xr.open_dataset(path, engine="h5netcdf") as dataset:
        return dataset["z"].load()


def _quantise(values: np.ndarray, quantum: float) -> np.ndarray:
    """Round to int16 multiples of ``quantum``, with `FILL` for NaN."""
    scaled = np.round(values / quantum)
    if np.nanmax(np.abs(scaled)) >= -FILL:
        raise ValueError(f"Values do not fit int16 in steps of {quantum}.")
    return np.where(np.isnan(scaled), FILL, scaled).astype(np.int16)


def build_slab2(slab2_dir: Path, output: Path) -> None:
    """Pack the Slab2 depth, dip and strike grids of every zone."""
    zones = sorted(
        path.name.split("_")[0] for path in slab2_dir.glob("*_slab2_dep_*.grd")
    )
    # Any, because savez_compressed also takes allow_pickle as a keyword.
    arrays: dict[str, Any] = {
        "zones": np.array(zones),
        "depth_quantum_km": np.array(DEPTH_QUANTUM_KM),
        "angle_quantum_deg": np.array(ANGLE_QUANTUM_DEG),
    }
    for zone in zones:
        grids = {
            name: _read_grid(next(slab2_dir.glob(f"{zone}_slab2_{name}_*.grd")))
            for name in ("dep", "dip", "str")
        }
        depth = grids["dep"]
        for name, grid in grids.items():
            if not (grid.x.equals(depth.x) and grid.y.equals(depth.y)):
                raise ValueError(f"The {zone} {name} grid is not on the depth grid.")
        arrays[f"{zone}_lat"] = depth.y.to_numpy()
        arrays[f"{zone}_lon"] = depth.x.to_numpy()
        # Slab2 depths are elevations (negative down).
        arrays[f"{zone}_depth"] = _quantise(-depth.to_numpy(), DEPTH_QUANTUM_KM)
        arrays[f"{zone}_dip"] = _quantise(grids["dip"].to_numpy(), ANGLE_QUANTUM_DEG)
        strike = (grids["str"].to_numpy() + 180.0) % 360.0 - 180.0
        arrays[f"{zone}_strike"] = _quantise(strike, ANGLE_QUANTUM_DEG)
    np.savez_compressed(output, **arrays)


def build_moho(moho_file: Path, output: Path) -> None:
    """Pack the CRUST1.0 Moho grid, wrapped one column across the antimeridian."""
    moho = _read_grid(moho_file)
    lon = moho.x.to_numpy()
    if not np.allclose(np.diff(lon), 1.0) or not np.isclose(lon[-1] - lon[0], 359.0):
        raise ValueError("Expected a global grid at 1 degree spacing.")
    # CRUST1.0 depths are elevations (negative down).
    depth = -moho.to_numpy().astype(np.float32)
    np.savez_compressed(
        output,
        lat=moho.y.to_numpy().astype(np.float32),
        lon=np.concatenate([[lon[0] - 1.0], lon, [lon[-1] + 1.0]]).astype(np.float32),
        depth=np.concatenate([depth[:, -1:], depth, depth[:, :1]], axis=1),
    )


def main() -> None:
    """Build both files from a CatSep data directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("catsep_data", type=Path, help="neic_catalog_separation/data")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    build_slab2(args.catsep_data / "Slab2", args.output_dir / "slab2.npz")
    build_moho(
        args.catsep_data / "crust1.0" / "depthtomoho.grd",
        args.output_dir / "crust1_moho.npz",
    )


if __name__ == "__main__":
    main()
