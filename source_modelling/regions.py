"""Region data for the community fault model and focal mechanism code.

A region is a set of data files for one place (usually a country): a
community fault model, a nodal plane model and, optionally, Slab2 grids and
a Moho grid. Each loader in `source_modelling.community_fault_model` and
`source_modelling.focal_mechanism` takes a region key and uses ``"nz"`` (New
Zealand) by default.

Region keys are short lowercase strings. They use the same names as the
region keys of the ``region_geo`` package (for example ``"nz"``), so that
one key can select the data of both packages. This package does not import
``region_geo`` and does not read its ``REGION_GEO_REGION`` environment
variable.

The package contains only the ``nz`` region. To use data for another
place, register a `Region` whose files are absolute paths with
`register_region`, then pass its key to the loaders:

>>> from pathlib import Path
>>> from source_modelling import focal_mechanism, regions
>>> regions.register_region(
...     regions.Region(
...         key="xx",
...         name="Somewhere",
...         fault_model_file=Path("/data/xx/fault_model.geojson"),
...         slab_file=Path("/data/xx/slab2.npz"),
...         seismogenic_zones={"abc": regions.SeismogenicZone(40.0, 90.0)},
...     )
... )
>>> classifier = focal_mechanism.CMTClassifier.load("xx")

The nodal plane model of the ``nz`` region was fitted to New Zealand data
(see `source_modelling.focal_mechanism`). A region without its own fit uses
these weights.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import NamedTuple

import pyproj

import source_modelling

DEFAULT_REGION = "nz"
"""str: The key of the default region (New Zealand)."""


class SeismogenicZone(NamedTuple):
    """Seismogenic zone of a Slab2 region."""

    depth: float
    """Depth in km of the deep limit of the seismogenic zone."""

    rake: float
    """Typical rake of interface slip in degrees."""


def _data_path(file: str | Path) -> Path | Traversable:
    """Resolve a region data file.

    Parameters
    ----------
    file : str | Path
        An absolute path, or a path relative to the ``data`` directory of
        this package.

    Returns
    -------
    Path | Traversable
        The file.
    """
    if Path(file).is_absolute():
        return Path(file)
    return resources.files(source_modelling).joinpath("data", *Path(file).parts)


# eq=False makes a region hash by identity, so the loaders can cache on the
# region object and a replaced region never returns the old data.
@dataclass(frozen=True, eq=False)
class Region:
    """The data files of a region.

    A relative file is looked up in the ``data`` directory of this package
    (for example ``"nz/slab2_nz.npz"``), and an absolute path is used as
    given, so a region registered with `register_region` can keep its files
    anywhere on disk.

    Parameters
    ----------
    key : str
        Short lowercase identifier, for example ``"nz"``. Use the
        ``region_geo`` key of the same place.
    name : str
        Full name of the region.
    fault_model_file : str | Path
        GeoJSON community fault model with the attribute names of the New
        Zealand CFM (see
        `source_modelling.community_fault_model.load_community_fault_model`).
        Its CRS comes from the ``crs`` member of the file.
    fault_model_crs : pyproj.CRS | str | int | None, optional
        Projected CRS to put the fault traces in, None to keep the CRS of
        the file. A file in a geographic CRS needs one.
    nodal_plane_model_file : str | Path, optional
        JSON nodal plane model (weights and depth temperature). The default
        is the model of the ``nz`` region, fitted to New Zealand data.
    slab_file : str | Path | None, optional
        NPZ Slab2 grids (see `source_modelling.focal_mechanism.SlabModel`),
        None for a region without subduction zones.
    moho_file : str | Path | None, optional
        NPZ Moho grid with arrays ``lat``, ``lon`` and ``depth`` (see
        `source_modelling.focal_mechanism.MohoModel`), None for no Moho.
    seismogenic_zones : Mapping[str, SeismogenicZone], optional
        Seismogenic zone of each Slab2 zone in ``slab_file``. Slab2 zones
        without one take
        `source_modelling.focal_mechanism.DEFAULT_SEISMOGENIC_ZONE`.
    """

    key: str
    """Short lowercase identifier, for example ``"nz"``."""

    name: str
    """Full name of the region."""

    fault_model_file: str | Path
    """GeoJSON community fault model."""

    fault_model_crs: pyproj.CRS | str | int | None = None
    """Projected CRS of the fault traces, None for the CRS of the file."""

    nodal_plane_model_file: str | Path = "nz/nodal_plane_model.json"
    """JSON nodal plane model; the default was fitted to New Zealand data."""

    slab_file: str | Path | None = None
    """NPZ Slab2 grids, None for no subduction zones."""

    moho_file: str | Path | None = None
    """NPZ Moho grid, None for no Moho."""

    seismogenic_zones: Mapping[str, SeismogenicZone] = field(default_factory=dict)
    """Seismogenic zone of each Slab2 zone in the slab file."""

    @property
    def fault_model_path(self) -> Path | Traversable:
        """Path | Traversable: The community fault model file."""
        return _data_path(self.fault_model_file)

    @property
    def nodal_plane_model_path(self) -> Path | Traversable:
        """Path | Traversable: The nodal plane model file."""
        return _data_path(self.nodal_plane_model_file)

    @property
    def slab_path(self) -> Path | Traversable | None:
        """Path | Traversable | None: The Slab2 grid file, None if the region has none."""
        return None if self.slab_file is None else _data_path(self.slab_file)

    @property
    def moho_path(self) -> Path | Traversable | None:
        """Path | Traversable | None: The Moho grid file, None if the region has none."""
        return None if self.moho_file is None else _data_path(self.moho_file)


REGIONS: dict[str, Region] = {
    "nz": Region(
        key="nz",
        name="New Zealand",
        fault_model_file="nz/NZ_CFM_v1_0.geojson",
        nodal_plane_model_file="nz/nodal_plane_model.json",
        slab_file="nz/slab2_nz.npz",
        moho_file="nz/crust1_moho_nz.npz",
        # Hayes et al. (2018). Puysegur has no published rake, so it takes
        # CatSep's default.
        seismogenic_zones={
            "ker": SeismogenicZone(47.0, 93.0),
            "puy": SeismogenicZone(30.0, 90.0),
        },
    ),
}
"""dict[str, Region]: The known regions by key, built-in and registered."""


def register_region(region: Region, replace: bool = False) -> None:
    """Register a region at run time, for example one with files outside the package.

    The registration lasts for the process.

    Parameters
    ----------
    region : Region
        The region. Use absolute paths for files outside the package.
    replace : bool, optional
        Replace a region with the same key, built-in or registered. The
        loaders then return the data of the new region.

    Raises
    ------
    ValueError
        If the key is empty or not lowercase, or if it is taken and
        ``replace`` is False.
    FileNotFoundError
        If a file of the region does not exist.
    """
    if not region.key or region.key != region.key.lower():
        raise ValueError(f"Region key {region.key!r} must be non-empty and lowercase.")
    if region.key in REGIONS and not replace:
        raise ValueError(
            f"Region {region.key!r} already exists. Pass replace=True to replace it."
        )
    for path in (
        region.fault_model_path,
        region.nodal_plane_model_path,
        region.slab_path,
        region.moho_path,
    ):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Region {region.key!r}: no file {path}.")
    REGIONS[region.key] = region


def get_region(region: str = DEFAULT_REGION) -> Region:
    """Get a region by key.

    Parameters
    ----------
    region : str, optional
        The region key (case is ignored), ``"nz"`` by default.

    Returns
    -------
    Region
        The region.

    Raises
    ------
    KeyError
        If no region has the key.
    """
    key = region.lower()
    if key not in REGIONS:
        raise KeyError(f"Unknown region {key!r}. Available: {sorted(REGIONS)}.")
    return REGIONS[key]


def list_regions() -> list[str]:
    """List the region keys.

    Returns
    -------
    list[str]
        The sorted region keys.
    """
    return sorted(REGIONS)
