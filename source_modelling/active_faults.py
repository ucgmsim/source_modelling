"""The GEM Global Active Faults Database (GAF-DB), a global fallback fault model.

The package contains an adaptation of the harmonised GAF-DB (Styron and
Pagani 2020), licensed CC BY-SA 4.0 (see LICENCE). It covers the active faults of
the world with uneven detail: most faults have a trace and a slip type, but
many lack a recorded dip, rake or dip direction. Missing dips and rakes are
filled in from the slip type, and the `ActiveFault.dip_imputed` and
`ActiveFault.rake_imputed` flags say where; dips and rakes that cannot be
filled in (spreading ridges, folds, unknown slip types) are NaN. See
``scripts/build_gem_active_faults.py`` for the rules.

Traces are in WGS84 longitude and latitude (`ACTIVE_FAULTS_CRS`), because
no single projected CRS suits the globe. A trace with a recorded dip
direction is oriented so that the fault dips to its right (Aki-Richards).

Where a region has its own community fault model (for example the New
Zealand CFM, see `source_modelling.regions`), prefer it: the GAF-DB is
coarser and older (its New Zealand faults are Litchfield et al. 2014).

Examples
--------
>>> from source_modelling import active_faults
>>> faults = active_faults.load_active_faults()
>>> len(faults)
13696
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

import numpy as np
import pyproj
import shapely

import source_modelling

ACTIVE_FAULTS_CRS = pyproj.CRS("OGC:CRS84")
"""WGS84 longitude and latitude, the CRS of the active fault traces."""

# Licence: see "GEM Global Active Faults Database" in LICENCE.
ACTIVE_FAULTS_FILE = (
    resources.files(source_modelling) / "data" / "global" / "gem_active_faults.npz"
)
"""The packaged GAF-DB adaptation."""


@dataclass(frozen=True)
class ActiveFault:
    """An active fault of the GEM Global Active Faults Database."""

    trace: shapely.LineString
    """The trace in (longitude, latitude), dipping to the right if `dip_direction` is known."""

    catalog_id: str
    """GAF-DB identifier, for example ``"NZ_123"``."""

    name: str
    """Fault name, empty if the database has none."""

    slip_type: str
    """GAF-DB kinematic type, for example ``"Reverse"`` or ``"Dextral-Normal"``."""

    dip: float
    """Dip in degrees, NaN if unknown."""

    rake: float
    """Rake in degrees (Aki-Richards), NaN if unknown."""

    dip_direction: float
    """Azimuth of the dip direction in degrees, NaN if not recorded."""

    dip_imputed: bool
    """Whether the dip is the typical dip of the slip type rather than recorded."""

    rake_imputed: bool
    """Whether the rake is the canonical rake of the slip type rather than recorded."""

    crs: pyproj.CRS = ACTIVE_FAULTS_CRS
    """The CRS of the trace (WGS84 longitude and latitude)."""


def load_active_faults(
    path: Path | Traversable = ACTIVE_FAULTS_FILE,
) -> list[ActiveFault]:
    """Load active faults from a file built by ``scripts/build_gem_active_faults.py``.

    Parameters
    ----------
    path : Path | Traversable, optional
        The file, the packaged GAF-DB adaptation by default.

    Returns
    -------
    list[ActiveFault]
        The faults, in database order.
    """
    with path.open("rb") as handle, np.load(handle) as data:
        arrays = {key: data[key] for key in data}
    lon_lat = np.column_stack([arrays["lon"], arrays["lat"]]).astype(np.float64)
    offsets = arrays["offsets"]
    slip_types = arrays["slip_types"][arrays["slip_type"]]
    return [
        ActiveFault(
            trace=shapely.LineString(lon_lat[offsets[i] : offsets[i + 1]]),
            catalog_id=str(arrays["catalog_id"][i]),
            name=str(arrays["name"][i]),
            slip_type=str(slip_types[i]),
            dip=float(arrays["dip"][i]),
            rake=float(arrays["rake"][i]),
            dip_direction=float(arrays["dip_direction"][i]),
            dip_imputed=bool(arrays["dip_imputed"][i]),
            rake_imputed=bool(arrays["rake_imputed"][i]),
        )
        for i in range(len(offsets) - 1)
    ]
