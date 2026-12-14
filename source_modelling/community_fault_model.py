"""This module provides classes and functions for community fault models.

The New Zealand Community Fault Model (CFM) is a collection of fault data for New
Zealand. The CFM ships with this package as a GeoJSON file (NZTM, EPSG:2193)
converted from the GNS shapefile release, as the fault model of the ``nz``
region (see `source_modelling.regions`), and can be accessed using the
functions in this module. A fault model of another region uses the same
attribute names, in the projected CRS named by its file. The function `most_likely_nodal_plane` can be used to
find the most likely nodal plane for a given centroid and two nodal planes, by
querying nearby faults in the CFM.

Examples
--------
>>> from pathlib import Path
>>> model = get_community_fault_model()
>>> centroid = np.array([-45.1929, 166.83, 22.0])  # lat, lon, depth (km)
>>> nodal_plane_1 = NodalPlane(strike=20, dip=35, rake=79)
>>> nodal_plane_2 = NodalPlane(strike=213, dip=56, rake=98)
>>> most_likely_plane = most_likely_nodal_plane(model, centroid, nodal_plane_1, nodal_plane_2)
>>> print(most_likely_plane)
NodalPlane(strike=20, dip=35, rake=79)
"""

import json
import re
from dataclasses import dataclass
from enum import Enum, Flag, auto
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt
import pyproj
import shapely

from source_modelling import regions
from source_modelling.crs import (
    grid_bearing,
    grid_to_true_bearing,
    projected_to_wgs_depth,
    validate_crs,
)

if TYPE_CHECKING:
    import geopandas as gpd

CFM_CRS = pyproj.CRS.from_epsg(2193)
"""pyproj.CRS: The CRS of the New Zealand CFM traces (EPSG:2193, NZTM2000).

The New Zealand CFM stays in NZTM whatever the CRS of the sources it is
compared with. Traces are in (easting, northing) order. A fault model file
of another region names its own CRS.
"""

GEOJSON_DEFAULT_CRS = pyproj.CRS.from_user_input("OGC:CRS84")
"""pyproj.CRS: The CRS of a GeoJSON file without a ``crs`` member, WGS84
longitude and latitude (RFC 7946, section 4)."""


class NodalPlane(NamedTuple):
    """Represents a nodal plane with strike, dip, and rake values."""

    strike: float
    """The strike of the nodal plane."""

    dip: float
    """The dip of the nodal plane."""

    rake: float
    """The rake of the nodal plane."""


class CompassDirection(Enum):
    """Enum for compass directions with their corresponding degrees."""

    N = 0
    """North (0 degrees)."""

    NW = 315
    """Northwest (315 degrees)."""

    W = 270
    """West (270 degrees)."""

    SW = 225
    """Southwest (225 degrees)."""

    S = 180
    """South (180 degrees)."""

    SE = 135
    """Southeast (135 degrees)."""

    E = 90
    """East (90 degrees)."""

    NE = 45
    """Northeast (45 degrees)."""


class MovementSense(Flag):
    """Flag for movement sense types."""

    DEXTRAL = auto()
    """Dextral movement."""

    REVERSE = auto()
    """Reverse movement."""

    SINISTRAL = auto()
    """Sinistral movement."""

    NORMAL = auto()
    """Normal movement."""


class NameStatus(Enum):
    """Enum for name status."""

    PUBLISHED = auto()
    """Published status."""

    INFORMAL = auto()
    """Informal status."""


class Lineage(Enum):
    """Enum for lineage status."""

    UNMODIFIED = auto()
    """Unmodified status."""

    MODIFIED = auto()
    """Modified status."""

    NEW = auto()
    """New status."""


class DipMethod(Enum):
    """Enum for dip methods."""

    ELLIS2021 = auto()
    """Ellis 2021 method."""

    OTHER = auto()
    """Other method."""

    DOWN_DIP_INTERSECTION = auto()
    """Down dip intersection method."""


class FaultStatus(Enum):
    """Enum for fault status."""

    ACTIVE_SEISOGENIC = auto()
    """Active seismogenic fault."""

    ACTIVE_NON_SEISOGENIC = auto()
    """Active non-seismogenic fault."""

    INACTIVE = auto()
    """Inactive fault."""


class NeotectonicDomain(Enum):
    """Enum for the neotectonic domains of the New Zealand CFM with their IDs."""

    HIKURANGI_SUBDUCTION_FRONT = 10
    """Hikurangi Subduction Front (10)."""
    ALPINE_FAULT = 15
    """Alpine Fault (15)."""
    PUYSEGUR_SUBDUCTION_FRONT = 26
    """Puysegur Subduction Front (26)."""

    NORTH_ISLAND_DEXTRAL_FAULT_BELT = 5
    """North Island Dextral Fault Belt (5)."""
    MARLBOROUGH_FAULT_SYSTEM = 14
    """Marlborough Fault System (14)."""
    PUYSEGUR_RIDGE_BANK = 25
    """Puysegur Ridge Bank (25)."""

    NORTH_WAIKATO_SOUTH_AUCKLAND = 2
    """North Waikato South Auckland (2)."""
    WESTERN_NORTH_ISLAND = 3
    """Western North Island (3)."""
    HAVRE_TROUGH_TAUPO_RIFT = 4
    """Havre Trough Taupo Rift (4)."""
    HIKURANGI_OUTER_RISE = 9
    """Hikurangi Outer Rise (9)."""
    NORTH_MERNOO_FRAC_ZONE = 16
    """North Mernoo Fracture Zone (16)."""
    PUYSEGUR_CASWELL_HIGH_OUTER_RISE = 27
    """Puysegur Caswell High Outer Rise (27)."""

    HIKURANGI_ACC_MARGIN = 7
    """Hikurangi Accretionary Margin (7)."""
    HIKURANGI_ACC_MARGIN_EAST_ZONE = 8
    """Hikurangi Accretionary Margin East Zone (8)."""
    KAPITI_MANAWATU = 12
    """Kapiti Manawatu (12)."""
    NW_SOUTH_ISLAND = 13
    """Northwest South Island (13)."""
    NE_CANTERBURY = 17
    """Northeast Canterbury (17)."""
    CENTRAL_CANTERBURY = 18
    """Central Canterbury (18)."""
    SOUTHERN_ALPS = 19
    """Southern Alps (19)."""
    OTAGO = 20
    """Otago (20)."""
    SOUTHERN_SOUTH_ISLAND = 21
    """Southern South Island (21)."""
    W_FIORDLAND_MARGIN_CASWELL_HIGH = 24
    """West Fiordland Margin Caswell High (24)."""

    EAST_CAPE_BLOCK = 6
    """East Cape Block (6)."""
    FIORDLAND_BLOCK = 23
    """Fiordland Block (23)."""

    NW_ZEALANDIA_PLATFORM = 1
    """Northwest Zealandia Platform (1)."""
    HIKURANGI_PLATEAU = 11
    """Hikurangi Plateau (11)."""
    SE_ZEALANDIA_PLATFORM = 22
    """Southeast Zealandia Platform (22)."""
    TASMAN_SEA_BASIN = 28
    """Tasman Sea Basin (28)."""


class Range(NamedTuple):
    """Represents a range with minimum, preferred, and maximum values."""

    min: float
    """The minimum value of the range."""
    pref: float
    """The preferred value of the range."""
    max: float
    """The maximum value of the range."""


@dataclass
class CommunityFault:
    """Represents a community fault with various attributes."""

    trace: shapely.LineString
    """The trace of the fault, in (easting, northing) in `crs`."""
    fault_status: FaultStatus
    """The status of the fault."""
    name: str
    """The name of the fault."""
    domain: NeotectonicDomain | None
    """The neotectonic domain of the fault, None if the fault model has none."""
    dip_range: Range
    """The dip range of the fault."""
    dip_dir: CompassDirection | None
    """The dip direction of the fault."""
    sense: MovementSense
    """The primary movement sense of the fault."""
    secondary_sense: MovementSense | None
    """The secondary movement sense of the fault."""
    rake_range: Range
    """The rake range of the fault."""
    slip_rate: Range
    """The slip rate of the fault."""
    slip_rate_timeframe_pref: int
    """The preferred slip rate timeframe."""
    slip_rate_timeframe_unit: int | None
    """The unit of the slip rate timeframe."""
    down_dip_depth90: float
    """The D90 down-dip depth estimate of the fault (km)."""
    down_dip_depth_dfc: float
    """The Dfc down-dip depth estimate of the fault (km)."""
    down_dip_depth90_method: DipMethod
    """The method used to derive the D90 down-dip depth."""
    down_dip_dfc_method: DipMethod
    """The method used to derive the Dfc down-dip depth."""
    up_dip_depth: Range
    """The up dip depth range."""
    quality_code: int
    """The quality code of the fault."""
    reference: str
    """The reference for the fault data."""
    comments: str | None
    """Additional comments about the fault."""
    crs: pyproj.CRS = CFM_CRS
    """The projected CRS of the trace."""


def _file_crs(fault_model: dict) -> pyproj.CRS:
    """Read the CRS of a GeoJSON FeatureCollection.

    Parameters
    ----------
    fault_model : dict
        The parsed GeoJSON file.

    Returns
    -------
    pyproj.CRS
        The CRS named by the ``crs`` member, or `GEOJSON_DEFAULT_CRS` if the
        file has none.
    """
    crs_member = fault_model.get("crs")
    if crs_member is None:
        return GEOJSON_DEFAULT_CRS
    return pyproj.CRS.from_user_input(crs_member["properties"]["name"])


def _target_crs(file_crs: pyproj.CRS, crs: pyproj.CRS | str | int | None) -> pyproj.CRS:
    """Choose and check the CRS of the loaded traces.

    Parameters
    ----------
    file_crs : pyproj.CRS
        The CRS of the file.
    crs : pyproj.CRS | str | int | None
        The requested CRS, None for the CRS of the file.

    Returns
    -------
    pyproj.CRS
        The projected CRS of the traces.

    Raises
    ------
    ValueError
        If the CRS is not projected or its unit is not the metre.
    """
    if crs is None and not file_crs.is_projected:
        raise ValueError(
            f"The fault model file is in the geographic CRS {file_crs.name!r}"
            " (a file without a crs member is longitude and latitude, as"
            " RFC 7946 says). Pass a projected crs for the traces."
        )
    target = validate_crs(file_crs if crs is None else crs)
    units = {axis.unit_name for axis in target.axis_info}
    if units != {"metre"}:
        raise ValueError(
            f"The fault model CRS {target.name!r} must have metre units, got"
            f" {sorted(units)}."
        )
    return target


def load_community_fault_model(
    community_fault_model_ffp: Path | Traversable,
    crs: pyproj.CRS | str | int | None = None,
) -> list[CommunityFault]:
    """Load the community fault model from a GeoJSON file.

    Parameters
    ----------
    community_fault_model_ffp : Path | Traversable
        The file path to a GeoJSON FeatureCollection of fault traces, with
        the attribute columns of the New Zealand CFM shapefile release as
        feature properties. ``Domain_No`` is optional. The CRS comes from
        the ``crs`` member of the file (for example
        ``urn:ogc:def:crs:EPSG::2193``); a file without one is WGS84
        longitude and latitude (RFC 7946).
    crs : pyproj.CRS | str | int | None, optional
        The projected CRS to put the traces in, None to keep the CRS of the
        file. A file in a geographic CRS needs one.

    Returns
    -------
    list[CommunityFault]
        A list of CommunityFault objects with traces in (easting, northing)
        in the projected CRS.

    Raises
    ------
    ValueError
        If the CRS of the traces is not projected or its unit is not the
        metre, or if a file in a geographic CRS has coordinates that are not
        longitude and latitude.
    """
    with community_fault_model_ffp.open("r", encoding="utf-8") as fault_model_file:
        fault_model = json.load(fault_model_file)

    file_crs = _file_crs(fault_model)
    trace_crs = _target_crs(file_crs, crs)
    to_trace_crs = (
        None
        if file_crs == trace_crs
        else pyproj.Transformer.from_crs(file_crs, trace_crs, always_xy=True)
    )

    def feature_trace(feature: dict) -> shapely.LineString:
        # GeoJSON stores (x, y): (easting, northing) or (lon, lat).
        points = np.array(feature["geometry"]["coordinates"], dtype=float)
        if file_crs.is_geographic and (
            np.any(np.abs(points[:, 0]) > 360.0) or np.any(np.abs(points[:, 1]) > 90.0)
        ):
            raise ValueError(
                f"Fault {feature['properties']['Name']!r} has coordinates that are"
                f" not longitude and latitude, but the file is in {file_crs.name!r}."
                " Give a projected file a crs member, for example"
                " urn:ogc:def:crs:EPSG::2193."
            )
        if to_trace_crs is not None:
            points[:, 0], points[:, 1] = to_trace_crs.transform(
                points[:, 0], points[:, 1]
            )
        strike = line_segment_strike(points[0], points[-1], trace_crs)
        try:
            compass_direction = CompassDirection[feature["properties"]["Dip_dir"]]
            # Orient the trace so the fault dips to the right (dip
            # direction = strike + 90, the Aki-Richards convention).
            misfit = (strike + 90 - compass_direction.value + 180) % 360 - 180
            if abs(misfit) > 90:
                points = points[::-1]
        except KeyError:
            pass
        return shapely.LineString(points)

    fault_status_map = {
        "A-LS": FaultStatus.ACTIVE_SEISOGENIC,
        "A-US": FaultStatus.ACTIVE_NON_SEISOGENIC,
        "N-PS": FaultStatus.INACTIVE,
    }

    faults = []
    for feature in fault_model["features"]:
        properties = feature["properties"]
        faults.append(
            CommunityFault(
                trace=feature_trace(feature),
                fault_status=fault_status_map[properties["Fault_stat"]],
                name=properties["Name"],
                domain=NeotectonicDomain(properties["Domain_No"])
                if properties.get("Domain_No") is not None
                else None,
                dip_range=Range(
                    properties["Dip_min"],
                    properties["Dip_pref"],
                    properties["Dip_max"],
                ),
                dip_dir=CompassDirection[properties["Dip_dir"]]
                if properties["Dip_dir"].lower() != "subvertical and variable"
                else None,
                sense=fault_sense_parse(properties["Dom_sense"]),
                secondary_sense=fault_sense_parse(properties["Sub_sense"])
                if properties["Sub_sense"]
                else None,
                rake_range=Range(
                    properties["Rake_minus"],
                    properties["Rake_pref"],
                    properties["Rake_plus"],
                ),
                slip_rate=Range(
                    properties["SR_min"],
                    properties["SR_pref"],
                    properties["SR_max"],
                ),
                slip_rate_timeframe_pref=properties["SRT_pref"],
                slip_rate_timeframe_unit=parse_timeframe_unit(properties["SRT_gen"]),
                up_dip_depth=Range(
                    properties["UpdDth_min"],
                    properties["UpdDth_prf"],
                    properties["UpdDth_max"],
                ),
                down_dip_depth90=properties["Depth_D90"],
                down_dip_depth90_method=DipMethod(properties["Method_D90"]),
                down_dip_depth_dfc=properties["Depth_Dfc"],
                down_dip_dfc_method=DipMethod(properties["Method_Dfc"]),
                quality_code=properties["QualCode"],
                reference=properties["References"],
                comments=properties["Comments"],
                crs=trace_crs,
            )
        )

    return faults


def get_community_fault_model(
    region: str = regions.DEFAULT_REGION,
) -> list[CommunityFault]:
    """Get the community fault model of a region.

    Parameters
    ----------
    region : str, optional
        The region key (see `source_modelling.regions`), ``"nz"`` (the New
        Zealand CFM) by default.

    Returns
    -------
    list[CommunityFault]
        A list of CommunityFault objects.

    Raises
    ------
    ValueError
        If the fault model of the region is not a community fault model
        (for example the GAF-DB of the ``"global"`` region).
    """
    region_data = regions.get_region(region)
    if region_data.fault_model_format != regions.FaultModelFormat.CFM:
        raise ValueError(
            f"Region {region_data.key!r} has a {region_data.fault_model_format!r}"
            " fault model, not a community fault model. Load it with"
            " source_modelling.active_faults.load_active_faults."
        )
    return load_community_fault_model(
        region_data.fault_model_path, region_data.fault_model_crs
    )


def community_fault_model_as_geodataframe(
    region: str = regions.DEFAULT_REGION,
) -> "gpd.GeoDataFrame":
    """
    Convert the community fault model of a region to a GeoDataFrame.

    Parameters
    ----------
    region : str, optional
        The region key (see `source_modelling.regions`), ``"nz"`` by default.

    Returns
    -------
    gpd.GeoDataFrame
        A GeoDataFrame containing the community fault model data, with the
        coordinate reference system of the fault model (EPSG:2193 for
        ``"nz"``) and the geometry column set to 'trace'. The index is set
        to the fault names.
    """
    # geopandas is imported here so that the other functions of the cfm module
    # may be used without requiring it be installed.
    try:
        import geopandas as gpd
    except ImportError as e:
        e.add_note(
            "GeoPandas can be installed using the optional dependency group geopandas, pip install source-modelling[geopandas]."
        )
        raise

    model = get_community_fault_model(region)
    crs = model[0].crs if model else CFM_CRS
    return gpd.GeoDataFrame(
        [
            {key: value for key, value in vars(fault).items() if key != "crs"}
            for fault in model
        ],
        geometry="trace",
        crs=crs,
    ).set_index("name")


def parse_timeframe_unit(unit: str) -> int | None:
    """Parse the timeframe unit from a string.

    Parameters
    ----------
    unit : str
        The unit string.

    Returns
    -------
    int | None
        The parsed unit as an integer, or None if not applicable.
    """
    if not unit:
        return None
    if "Ma" in unit:
        return int(1e6)

    match = re.match(r"(([\d,]+)s? )?yrs", unit)
    if match:
        return int(match.group(2).replace(",", "")) if match.group(2) else 1

    raise ValueError(f"Unknown time unit {unit}")


def fault_sense_parse(sense: str) -> MovementSense:
    """Parse the fault sense from a string.

    Parameters
    ----------
    sense : str
        The sense string.

    Returns
    -------
    MovementSense
        The parsed MovementSense.
    """
    parsed_sense = MovementSense(0)
    if "dextral" in sense:
        parsed_sense |= MovementSense.DEXTRAL
    if "reverse" in sense:
        parsed_sense |= MovementSense.REVERSE
    if "sinistral" in sense:
        parsed_sense |= MovementSense.SINISTRAL
    if "normal" in sense:
        parsed_sense |= MovementSense.NORMAL
    return parsed_sense


def most_likely_nodal_plane(
    faults: list[CommunityFault],
    centroid: npt.NDArray,
    nodal_plane_1: NodalPlane,
    nodal_plane_2: NodalPlane,
    region: str = regions.DEFAULT_REGION,
) -> NodalPlane:
    """Find the nodal plane most likely to be the fault plane.

    This delegates to `source_modelling.focal_mechanism.CMTClassifier`,
    which scores each plane against nearby faults in the community fault
    model: strike, dip direction, dip, rake and the up-dip projection of
    the plane onto the mapped trace.

    Parameters
    ----------
    faults : list[CommunityFault]
        A list of CommunityFault objects.
    centroid : npt.NDArray
        The centroid as (latitude, longitude, depth_km). If the depth is
        omitted a default depth is assumed with a warning.
    nodal_plane_1 : NodalPlane
        The first nodal plane.
    nodal_plane_2 : NodalPlane
        The second nodal plane.
    region : str, optional
        The region key of the nodal plane model (see
        `source_modelling.regions`), ``"nz"`` by default. Use the region the
        faults come from. The slab and Moho grids are global.

    Returns
    -------
    NodalPlane
        The most likely nodal plane.
    """
    from source_modelling.focal_mechanism import CMTClassifier

    classifier = CMTClassifier.from_faults(
        faults, regions.get_region(region).nodal_plane_model_path
    )
    return classifier.most_likely_nodal_plane(centroid, nodal_plane_1, nodal_plane_2)


def line_segment_strike(
    point_a: npt.ArrayLike, point_b: npt.ArrayLike, crs: pyproj.CRS = CFM_CRS
) -> float:
    """Calculate the strike of a line segment defined by two points.

    Parameters
    ----------
    point_a : npt.ArrayLike
        The first point of the line segment, in (easting, northing) in
        ``crs``.
    point_b : npt.ArrayLike
        The second point of the line segment, in (easting, northing) in
        ``crs``.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS of the points.

    Returns
    -------
    float
        The strike of the line segment: the true (WGS84) bearing of the
        direction from ``point_a`` to ``point_b``, evaluated at ``point_a``,
        in degrees in [0, 360).
    """
    point_a = np.asarray(point_a, dtype=float)
    point_b = np.asarray(point_b, dtype=float)
    return grid_to_true_bearing(
        projected_to_wgs_depth(point_a, crs),
        grid_bearing(point_b - point_a),
        crs,
    )
