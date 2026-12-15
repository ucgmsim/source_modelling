"""Region data for the community fault model and focal mechanism code.

A region is a set of data files for one place (usually a country): a
community fault model and a nodal plane model. Each loader in
`source_modelling.community_fault_model` and
`source_modelling.focal_mechanism` that reads them takes a region key and
uses ``"nz"`` (New Zealand) by default. The slab geometry
(`source_modelling.slab2`) and the Moho are global, so they have no
region.

Region keys are short lowercase strings. They use the same names as the
region keys of the ``region_geo`` package (for example ``"nz"``), so that
one key can select the data of both packages. This package does not import
``region_geo`` and does not read its ``REGION_GEO_REGION`` environment
variable.

The package contains two regions. ``nz`` has the New Zealand CFM.
``global`` has the GEM Global Active Faults Database
(`source_modelling.active_faults`), a fallback for places without a
region of their own: ``get_region(key, fallback="global")`` and
``CMTClassifier.load(key, fallback="global")`` use it for a key this
package has no data for. To use data for another place, register a `Region`
whose files are absolute paths with `register_region`, then pass its key
to the loaders:

>>> from pathlib import Path
>>> from source_modelling import focal_mechanism, regions
>>> regions.register_region(
...     regions.Region(
...         key="xx",
...         name="Somewhere",
...         fault_model_file=Path("/data/xx/fault_model.geojson"),
...     )
... )
>>> classifier = focal_mechanism.CMTClassifier.load("xx")

The nodal plane model of the ``nz`` region was fitted to New Zealand data
against the New Zealand CFM (see `source_modelling.focal_mechanism`). The
``global`` region has its own weights, fitted to New Zealand and worldwide
(SRCMOD) events against the GAF-DB, because the New Zealand weights are
overconfident with the coarser GAF-DB (see
``scripts/evaluate_fault_model_transfer.py``). It also has a slab angle term
(`source_modelling.focal_mechanism.SlabAngleTerm`), fitted to the SRCMOD
interface events, because the GAF-DB rarely records which way a subduction
trace dips. A region without its own fit uses the model of its fault model
format: the New Zealand one for a community fault model, the global one for
a GAF-DB file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING

import pyproj

import source_modelling
from source_modelling import active_faults

if TYPE_CHECKING:
    from source_modelling.community_fault_model import CommunityFault

DEFAULT_REGION = "nz"
"""str: The key of the default region (New Zealand)."""


class FaultModelFormat(StrEnum):
    """The file format of a region's fault model."""

    CFM = "cfm"
    """A GeoJSON community fault model with the attributes of the New Zealand CFM."""

    GEM = "gem"
    """A GEM GAF-DB file built by ``scripts/build_gem_active_faults.py``."""


DEFAULT_NODAL_PLANE_MODEL_FILES = {
    FaultModelFormat.CFM: "nz/nodal_plane_model.json",
    FaultModelFormat.GEM: "global/nodal_plane_model.json",
}
"""The nodal plane model of a region without its own, by fault model format."""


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
    (for example ``"nz/NZ_CFM_v1_0.geojson"``), and an absolute path is used as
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
        The fault model. For `FaultModelFormat.CFM`, a GeoJSON community
        fault model with the attribute names of the New Zealand CFM (see
        `source_modelling.community_fault_model.load_community_fault_model`),
        whose CRS comes from the ``crs`` member of the file. For
        `FaultModelFormat.GEM`, a GEM GAF-DB file (see
        `source_modelling.active_faults.load_active_faults`).
    fault_model_crs : pyproj.CRS | str | int | None, optional
        Projected CRS to put the fault traces in, None to keep the CRS of
        the file. A file in a geographic CRS needs one. Only for
        `FaultModelFormat.CFM`.
    nodal_plane_model_file : str | Path | None, optional
        JSON nodal plane model (weights, depth temperature and optionally
        a slab angle term). None for the packaged model of the fault model
        format (`DEFAULT_NODAL_PLANE_MODEL_FILES`): the New Zealand one for a
        community fault model, the global one for a GAF-DB file.
    fault_model_format : FaultModelFormat, optional
        The format of ``fault_model_file``, `FaultModelFormat.CFM` by
        default. A string such as ``"gem"`` is converted.

    Raises
    ------
    ValueError
        If ``fault_model_format`` is not a `FaultModelFormat`.
    """

    key: str
    """Short lowercase identifier, for example ``"nz"``."""

    name: str
    """Full name of the region."""

    fault_model_file: str | Path
    """The fault model file, in `fault_model_format`."""

    fault_model_crs: pyproj.CRS | str | int | None = None
    """Projected CRS of the fault traces, None for the CRS of the file."""

    nodal_plane_model_file: str | Path | None = None
    """JSON nodal plane model, None for the default of the fault model format."""

    fault_model_format: FaultModelFormat = FaultModelFormat.CFM
    """The format of the fault model file."""

    def __post_init__(self) -> None:
        """Convert the fault model format to the enum, so it cannot be invalid."""
        # The dataclass is frozen, so the field is set past __setattr__.
        object.__setattr__(
            self, "fault_model_format", FaultModelFormat(self.fault_model_format)
        )

    @property
    def fault_model_path(self) -> Path | Traversable:
        """Path | Traversable: The fault model file."""
        return _data_path(self.fault_model_file)

    @property
    def nodal_plane_model_path(self) -> Path | Traversable:
        """Path | Traversable: The nodal plane model file."""
        if self.nodal_plane_model_file is None:
            return _data_path(DEFAULT_NODAL_PLANE_MODEL_FILES[self.fault_model_format])
        return _data_path(self.nodal_plane_model_file)

    def load_faults(self) -> list[CommunityFault] | list[active_faults.ActiveFault]:
        """Load the fault model.

        Returns
        -------
        list[CommunityFault] | list[active_faults.ActiveFault]
            The faults: `CommunityFault` for `FaultModelFormat.CFM`,
            `source_modelling.active_faults.ActiveFault` for
            `FaultModelFormat.GEM`.
        """
        # Imported here because community_fault_model imports this module
        # for its default region.
        from source_modelling import community_fault_model

        match self.fault_model_format:
            case FaultModelFormat.CFM:
                return community_fault_model.load_community_fault_model(
                    self.fault_model_path, self.fault_model_crs
                )
            case FaultModelFormat.GEM:
                return active_faults.load_active_faults(self.fault_model_path)


REGIONS: dict[str, Region] = {
    # Licence: see "New Zealand Community Fault Model" in LICENCE.
    "nz": Region(
        key="nz",
        name="New Zealand",
        fault_model_file="nz/NZ_CFM_v1_0.geojson",
    ),
    # Licence: see "GEM Global Active Faults Database" in LICENCE.
    "global": Region(
        key="global",
        name="Global (GEM Global Active Faults Database)",
        fault_model_file="global/gem_active_faults.npz",
        fault_model_format=FaultModelFormat.GEM,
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
    for path in (region.fault_model_path, region.nodal_plane_model_path):
        if not path.is_file():
            raise FileNotFoundError(f"Region {region.key!r}: no file {path}.")
    REGIONS[region.key] = region


def get_region(region: str = DEFAULT_REGION, fallback: str | None = None) -> Region:
    """Get a region by key.

    Parameters
    ----------
    region : str, optional
        The region key (case is ignored), ``"nz"`` by default.
    fallback : str | None, optional
        The key of the region to return if no region has the key ``region``,
        for example ``"global"`` for a ``region_geo`` key this package has no
        data for. None (the default) to raise instead.

    Returns
    -------
    Region
        The region, or the fallback region.

    Raises
    ------
    KeyError
        If no region has the key and there is no fallback, or no region has
        the fallback key.

    Examples
    --------
    >>> get_region("xx", fallback="global").key
    'global'
    """
    key = region.lower()
    if key not in REGIONS:
        if fallback is not None:
            return get_region(fallback)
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
