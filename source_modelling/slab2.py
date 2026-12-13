"""Slab2 subduction interface geometry for every subduction zone.

The package contains the Slab2 depth, dip and strike grids of all 27
subduction zones (Hayes et al. 2018), as shipped with CatSep (Haynie et al.
2026), and the seismogenic zone of each zone. `SlabModel.load` reads them
all, so the slab geometry needs no region. The grids are built with
``scripts/build_slab2_moho.py``.

Examples
--------
>>> from source_modelling import slab2
>>> slab = slab2.SlabModel.load().query(-39.0, 178.5, depth=20.0)
>>> slab.zone
'ker'
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from importlib import resources
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import scipy as sp

import source_modelling
from source_modelling.crs import wrap_longitude


class SeismogenicZone(NamedTuple):
    """Seismogenic zone of a Slab2 zone."""

    depth: float
    """Depth in km of the deep limit of the seismogenic zone."""

    rake: float
    """Typical rake of interface slip in degrees."""


DEFAULT_SEISMOGENIC_ZONE = SeismogenicZone(40.0, 90.0)
"""Seismogenic zone of Slab2 zones without one in `SEISMOGENIC_ZONES` (CatSep's default)."""

SEISMOGENIC_ZONES = {
    "alu": SeismogenicZone(45.0, 92.0),
    "cam": SeismogenicZone(42.0, 81.0),
    "izu": SeismogenicZone(37.0, 75.0),
    "ker": SeismogenicZone(47.0, 93.0),
    "kur": SeismogenicZone(54.0, 91.0),
    "man": SeismogenicZone(48.0, 72.0),
    "png": SeismogenicZone(41.0, 82.0),
    "phi": SeismogenicZone(49.0, 78.0),
    "puy": SeismogenicZone(30.0, 90.0),
    "ryu": SeismogenicZone(47.0, 88.0),
    "sam": SeismogenicZone(45.0, 95.0),
    "sco": SeismogenicZone(46.0, 75.0),
    "sol": SeismogenicZone(53.0, 80.0),
    "sum": SeismogenicZone(53.0, 91.0),
    "van": SeismogenicZone(49.0, 80.0),
}
"""Seismogenic zone (deep limit Sd and rake) of each Slab2 zone (Hayes et al. 2018, as tabulated in CatSep's ``seismogenic_depth.csv``). Puysegur is not in the table; its depth is 30 km and it takes CatSep's default rake."""

# Licence: see "Slab2" in LICENCE.
_DATA_FILE = resources.files(source_modelling) / "data" / "global" / "slab2.npz"

FILL = np.iinfo(np.int16).min
"""Value of quantised (integer) grids outside the slab."""


class SlabQuery(NamedTuple):
    """Slab surface properties at a location."""

    depth: float
    """Depth of the slab surface in km (positive down), NaN outside the footprint."""

    dip: float
    """Dip of the slab surface in degrees, NaN outside the footprint."""

    strike: float
    """Strike of the slab surface in degrees, NaN outside the footprint."""

    seismogenic_zone: SeismogenicZone = DEFAULT_SEISMOGENIC_ZONE
    """Seismogenic zone of the Slab2 zone."""

    zone: str | None = None
    """Slab2 zone code, None outside the footprints."""

    @property
    def present(self) -> bool:
        """Whether the location is inside a slab footprint."""
        return bool(np.isfinite(self.depth))


class SlabGrid(NamedTuple):
    """Slab2 grids of one zone.

    Depth, dip and strike are either floats, NaN outside the slab, or
    integer multiples of their quantum, `FILL` outside the slab.
    """

    lat: npt.NDArray
    """Increasing grid latitudes in degrees."""

    lon: npt.NDArray
    """Increasing grid longitudes in degrees, in any convention."""

    depth: npt.NDArray
    """Slab surface depth in km (positive down), shape ``(len(lat), len(lon))``."""

    dip: npt.NDArray
    """Slab surface dip in degrees."""

    strike: npt.NDArray
    """Slab surface strike in degrees."""

    depth_quantum: float = 1.0
    """Depth step in km of integer depths."""

    angle_quantum: float = 1.0
    """Angle step in degrees of integer dips and strikes."""


def _decode(values: npt.NDArray, quantum: float) -> npt.NDArray:
    """Float values of a grid, NaN outside the slab."""
    if np.issubdtype(values.dtype, np.integer):
        return np.where(values == FILL, np.nan, values * quantum)
    return np.asarray(values, dtype=float)


@dataclasses.dataclass(eq=False)
class _Zone:
    """Grids of one Slab2 zone, interpolated on first use."""

    code: str
    seismogenic_zone: SeismogenicZone
    grid: SlabGrid

    def grid_longitude(self, lat: float, lon: float) -> float | None:
        """Longitude of a location in the grid's convention.

        Parameters
        ----------
        lat : float
            Latitude in degrees.
        lon : float
            Longitude in degrees, in any convention.

        Returns
        -------
        float | None
            The longitude wrapped to the grid, None outside its bounds.
        """
        lon = wrap_longitude(lon, float(self.grid.lon[0]))
        inside = (
            self.grid.lat[0] <= lat <= self.grid.lat[-1] and lon <= self.grid.lon[-1]
        )
        return lon if inside else None

    @functools.cached_property
    def interpolator(self) -> sp.interpolate.RegularGridInterpolator:
        """Bilinear interpolator of depth, dip and the strike unit vector."""
        grid = self.grid
        strike = np.radians(_decode(grid.strike, grid.angle_quantum))
        values = np.stack(
            [
                _decode(grid.depth, grid.depth_quantum),
                _decode(grid.dip, grid.angle_quantum),
                np.sin(strike),
                np.cos(strike),
            ],
            axis=-1,
        )
        return sp.interpolate.RegularGridInterpolator(
            (np.asarray(grid.lat, dtype=float), np.asarray(grid.lon, dtype=float)),
            values,
            bounds_error=False,
            fill_value=np.nan,
        )


class SlabModel:
    """Slab2 subduction interface geometry.

    The grids of each Slab2 zone are interpolated bilinearly. Strike is
    interpolated as a unit vector to avoid wraparound. Where the footprints
    of several zones overlap, a query takes the zone whose surface is
    closest to the event depth, as CatSep does. A zone's grids are decoded
    and interpolated only when a query first falls inside its bounds.

    Parameters
    ----------
    grids : Mapping[str, SlabGrid]
        The grids of each zone, by zone code.
    seismogenic_zones : Mapping[str, SeismogenicZone], optional
        Seismogenic zone of each zone; others take
        `DEFAULT_SEISMOGENIC_ZONE`.
    """

    def __init__(
        self,
        grids: Mapping[str, SlabGrid],
        seismogenic_zones: Mapping[str, SeismogenicZone] = SEISMOGENIC_ZONES,
    ):
        """Create a slab model from the grids of each zone.

        Parameters
        ----------
        grids : Mapping[str, SlabGrid]
            The grids of each zone, by zone code.
        seismogenic_zones : Mapping[str, SeismogenicZone], optional
            Seismogenic zone of each zone; others take
            `DEFAULT_SEISMOGENIC_ZONE`.
        """
        self._zones = [
            _Zone(code, seismogenic_zones.get(code, DEFAULT_SEISMOGENIC_ZONE), grid)
            for code, grid in sorted(grids.items())
        ]

    @property
    def zones(self) -> list[str]:
        """list[str]: The Slab2 zone codes, sorted."""
        return [zone.code for zone in self._zones]

    @classmethod
    @functools.cache
    def load(cls) -> SlabModel:
        """Load the packaged Slab2 grids of every subduction zone.

        Returns
        -------
        SlabModel
            The loaded slab model (cached), with `SEISMOGENIC_ZONES`.
        """
        with _DATA_FILE.open("rb") as handle, np.load(handle) as data:
            depth_quantum = float(data["depth_quantum_km"])
            angle_quantum = float(data["angle_quantum_deg"])
            grids = {
                str(code): SlabGrid(
                    lat=data[f"{code}_lat"],
                    lon=data[f"{code}_lon"],
                    depth=data[f"{code}_depth"],
                    dip=data[f"{code}_dip"],
                    strike=data[f"{code}_strike"],
                    depth_quantum=depth_quantum,
                    angle_quantum=angle_quantum,
                )
                for code in data["zones"]
            }
        return cls(grids)

    def query(self, lat: float, lon: float, depth: float) -> SlabQuery:
        """Slab surface depth, dip and strike beneath a location.

        Parameters
        ----------
        lat : float
            Latitude in degrees.
        lon : float
            Longitude in degrees (either -180..180 or 0..360).
        depth : float
            Depth of the event in km. Where slab footprints overlap, the
            zone whose surface is closest to this depth is used.

        Returns
        -------
        SlabQuery
            Slab properties, NaN-valued outside the slab footprints.
        """
        best: SlabQuery | None = None
        for zone in self._zones:
            query_lon = zone.grid_longitude(lat, lon)
            if query_lon is None:
                continue
            slab_depth, dip, sin_strike, cos_strike = zone.interpolator(
                [lat, query_lon]
            )[0]
            if not np.isfinite(slab_depth):
                continue
            strike = np.degrees(np.arctan2(sin_strike, cos_strike)) % 360.0
            candidate = SlabQuery(
                float(slab_depth),
                float(dip),
                float(strike),
                zone.seismogenic_zone,
                zone.code,
            )
            if best is None or abs(candidate.depth - depth) < abs(best.depth - depth):
                best = candidate
        return best or SlabQuery(float("nan"), float("nan"), float("nan"))
