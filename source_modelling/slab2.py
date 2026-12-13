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

_DATA_FILE = resources.files(source_modelling) / "data" / "global" / "slab2.npz"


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


class _Zone(NamedTuple):
    """Interpolator and bounds of one Slab2 zone."""

    code: str
    seismogenic_zone: SeismogenicZone
    positive_lon: bool
    lat_bounds: tuple[float, float]
    lon_bounds: tuple[float, float]
    interpolator: sp.interpolate.RegularGridInterpolator


class SlabModel:
    """Slab2 subduction interface geometry.

    The grids of each Slab2 zone are interpolated bilinearly. Strike is
    interpolated as a unit vector to avoid wraparound. Where the footprints
    of several zones overlap, a query with a depth takes the zone whose
    surface is closest in depth, as CatSep does.

    Parameters
    ----------
    grids : Mapping[str, npt.NDArray]
        Mapping with keys ``<zone>_lat``, ``<zone>_lon``, ``<zone>_depth``,
        ``<zone>_dip`` and ``<zone>_strike`` for each zone. Depth is in km
        (positive down), dip and strike in degrees, NaN outside the slab.
        Longitudes are in 0..360 (if the first is not negative) or
        -180..180.
    seismogenic_zones : Mapping[str, SeismogenicZone], optional
        Seismogenic zone of each zone; others take
        `DEFAULT_SEISMOGENIC_ZONE`.
    """

    def __init__(
        self,
        grids: Mapping[str, npt.NDArray],
        seismogenic_zones: Mapping[str, SeismogenicZone] = SEISMOGENIC_ZONES,
    ):
        """Create a slab model from named grids.

        Parameters
        ----------
        grids : Mapping[str, npt.NDArray]
            Mapping with keys ``<zone>_lat``, ``<zone>_lon``,
            ``<zone>_depth``, ``<zone>_dip`` and ``<zone>_strike`` for each
            zone. Depth is in km (positive down), dip and strike in degrees,
            NaN outside the slab. Longitudes are in 0..360 (if the first is
            not negative) or -180..180.
        seismogenic_zones : Mapping[str, SeismogenicZone], optional
            Seismogenic zone of each zone; others take
            `DEFAULT_SEISMOGENIC_ZONE`.
        """
        self._zones: list[_Zone] = []
        for code in sorted({key.rsplit("_", 1)[0] for key in grids}):
            lats = np.asarray(grids[f"{code}_lat"], dtype=float)
            lons = np.asarray(grids[f"{code}_lon"], dtype=float)
            strike = np.radians(grids[f"{code}_strike"])
            values = np.stack(
                [
                    grids[f"{code}_depth"],
                    grids[f"{code}_dip"],
                    np.sin(strike),
                    np.cos(strike),
                ],
                axis=-1,
            )
            interpolator = sp.interpolate.RegularGridInterpolator(
                (lats, lons), values, bounds_error=False, fill_value=np.nan
            )
            self._zones.append(
                _Zone(
                    code,
                    seismogenic_zones.get(code, DEFAULT_SEISMOGENIC_ZONE),
                    bool(lons[0] >= 0.0),
                    (lats[0], lats[-1]),
                    (lons[0], lons[-1]),
                    interpolator,
                )
            )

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
            fill = np.iinfo(np.int16).min
            grids = {}
            for code in data["zones"]:
                grids[f"{code}_lat"] = data[f"{code}_lat"]
                grids[f"{code}_lon"] = data[f"{code}_lon"]
                for name, quantum in (
                    ("depth", depth_quantum),
                    ("dip", angle_quantum),
                    ("strike", angle_quantum),
                ):
                    quantised = data[f"{code}_{name}"]
                    grids[f"{code}_{name}"] = np.where(
                        quantised == fill, np.nan, quantised * quantum
                    )
        return cls(grids)

    def query(self, lat: float, lon: float, depth: float | None = None) -> SlabQuery:
        """Slab surface depth, dip and strike beneath a location.

        Parameters
        ----------
        lat : float
            Latitude in degrees.
        lon : float
            Longitude in degrees (either -180..180 or 0..360).
        depth : float | None, optional
            Depth of the event in km. Where slab footprints overlap, the
            zone whose surface is closest to this depth is used. Without
            it, the first zone in alphabetical order is used.

        Returns
        -------
        SlabQuery
            Slab properties, NaN-valued outside the slab footprints.
        """
        best: SlabQuery | None = None
        for zone in self._zones:
            query_lon = wrap_longitude(lon, zone.positive_lon)
            if not (
                zone.lat_bounds[0] <= lat <= zone.lat_bounds[1]
                and zone.lon_bounds[0] <= query_lon <= zone.lon_bounds[1]
            ):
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
            if depth is None:
                return candidate
            if best is None or abs(candidate.depth - depth) < abs(best.depth - depth):
                best = candidate
        return best or SlabQuery(float("nan"), float("nan"), float("nan"))
