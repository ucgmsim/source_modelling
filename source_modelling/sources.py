"""Module for representing the geometry of seismic sources: point sources, fault planes and faults.

This module provides classes and functions for representing fault planes and
faults, along with methods for calculating various properties such as
dimensions, orientation, and coordinate transformations.

Classes: ``Point`` (a point source), ``Plane`` (a single fault plane),
``Fault`` (a fault consisting of one or more planes).

Each source holds a projected coordinate reference system (``crs``, a
:class:`pyproj.CRS`, EPSG:2193 NZTM by default) and stores its geometry
(``bounds``) in that CRS as (easting, northing, depth) coordinates, with
depth in metres (positive down). Lengths, widths, areas, dips and
distances are calculated in the projected CRS, so the CRS should be one
with little scale distortion over the region of interest (for example the
local UTM zone). Functions that take two or more sources require every
source to have the same CRS.

Bearings with the suffix ``_grid`` (``strike_grid``, ``dip_dir_grid``) are
measured clockwise from grid north of the projected CRS. Bearings without
a suffix (``strike``, ``dip_dir``) are measured clockwise from true north.
"""

import copy
import dataclasses
import functools
import itertools
import json
import warnings
from collections.abc import Sequence
from typing import NamedTuple, Self

import networkx as nx
import numpy as np
import numpy.typing as npt
import pyproj
import scipy as sp
import shapely

from qcore import geo
from source_modelling import gc2_distances

_KM_TO_M = 1000

DEFAULT_CRS = pyproj.CRS.from_epsg(2193)
"""pyproj.CRS: The default projected CRS of a source (EPSG:2193, NZTM2000)."""

_WGS84 = pyproj.CRS.from_epsg(4326)


@functools.cache
def _transformers_for_srs(
    srs: str,
) -> tuple[pyproj.Transformer, pyproj.Transformer]:
    """Build the (WGS84 to CRS, CRS to WGS84) transformers for a CRS string.

    Parameters
    ----------
    srs : str
        The string form of the projected CRS (:attr:`pyproj.CRS.srs`).

    Returns
    -------
    to_projected : pyproj.Transformer
        Transformer from WGS84 (lon, lat) to the CRS (easting, northing).
    to_wgs84 : pyproj.Transformer
        Transformer from the CRS (easting, northing) to WGS84 (lon, lat).
    """
    crs = pyproj.CRS.from_user_input(srs)
    return (
        pyproj.Transformer.from_crs(_WGS84, crs, always_xy=True),
        pyproj.Transformer.from_crs(crs, _WGS84, always_xy=True),
    )


def _transformers(
    crs: pyproj.CRS,
) -> tuple[pyproj.Transformer, pyproj.Transformer]:
    """Return the (WGS84 to ``crs``, ``crs`` to WGS84) transformers for a CRS.

    The transformers are cached per CRS, because building one is far
    slower than using one and some functions (for example
    :func:`closest_point_between_sources`) convert coordinates inside an
    optimisation loop.

    Parameters
    ----------
    crs : pyproj.CRS
        The projected CRS.

    Returns
    -------
    to_projected : pyproj.Transformer
        Transformer from WGS84 (lon, lat) to ``crs`` (easting, northing).
    to_wgs84 : pyproj.Transformer
        Transformer from ``crs`` (easting, northing) to WGS84 (lon, lat).
    """
    # The cache key is ``crs.srs`` (the string the CRS was made from) and
    # not the CRS. Hashing a pyproj.CRS serialises it to WKT, about 13 us
    # for every lookup, which made closest_point_between_sources 1.5x
    # slower than with qcore's module-level transformers (239 ms against
    # 159 ms for five pairs of three-point faults). Reading ``srs`` takes
    # about 30 ns.
    return _transformers_for_srs(crs.srs)


@functools.cache
def _proj_for_srs(srs: str) -> pyproj.Proj:
    """Build the :class:`pyproj.Proj` for a CRS string.

    Parameters
    ----------
    srs : str
        The string form of the projected CRS (:attr:`pyproj.CRS.srs`).

    Returns
    -------
    pyproj.Proj
        The projection for the CRS.
    """
    return pyproj.Proj(pyproj.CRS.from_user_input(srs))


def _proj(crs: pyproj.CRS) -> pyproj.Proj:
    """Return a cached :class:`pyproj.Proj` for a CRS.

    Parameters
    ----------
    crs : pyproj.CRS
        The projected CRS.

    Returns
    -------
    pyproj.Proj
        The projection for ``crs``.
    """
    # Keyed on ``crs.srs`` for the same reason as _transformers.
    return _proj_for_srs(crs.srs)


def _validate_crs(crs: pyproj.CRS | str | int) -> pyproj.CRS:
    """Convert a CRS-like value to a projected :class:`pyproj.CRS`.

    Parameters
    ----------
    crs : pyproj.CRS | str | int
        Anything :meth:`pyproj.CRS.from_user_input` accepts.

    Returns
    -------
    pyproj.CRS
        The CRS.

    Raises
    ------
    ValueError
        If the CRS is not a projected CRS.
    """
    crs = pyproj.CRS.from_user_input(crs)
    if not crs.is_projected:
        raise ValueError(f"Source CRS must be a projected CRS, got {crs.name!r}.")
    return crs


def _wgs_depth_to_projected(
    wgs_depth_coordinates: npt.ArrayLike, crs: pyproj.CRS = DEFAULT_CRS
) -> np.ndarray:
    """Convert (lat, lon[, depth]) coordinates to projected coordinates.

    Parameters
    ----------
    wgs_depth_coordinates : npt.ArrayLike
        WGS84 coordinates with shape (2,), (3,), (n, 2) or (n, 3), in
        (lat, lon) or (lat, lon, depth) order. Depth passes through
        unchanged.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    np.ndarray
        Coordinates in (easting, northing) or (easting, northing, depth)
        order, with the same shape as the input.

    Raises
    ------
    ValueError
        If the coordinates cannot be projected (for example lon, lat order
        was given instead of lat, lon).

    Examples
    --------
    >>> _wgs_depth_to_projected(np.array([-43.5320, 172.6366])).round(1)
    array([1570636.7, 5180040.6])
    """
    wgs_depth_coordinates = np.asarray(wgs_depth_coordinates, dtype=np.float64)
    to_projected, _ = _transformers(crs)
    easting, northing = to_projected.transform(
        wgs_depth_coordinates[..., 1], wgs_depth_coordinates[..., 0]
    )
    projected = wgs_depth_coordinates.copy()
    projected[..., 0] = easting
    projected[..., 1] = northing
    if not np.all(np.isfinite(projected)):
        raise ValueError(
            "Latitude and longitude coordinates given are invalid"
            " (did you input lon, lat instead of lat, lon?)"
        )
    return projected


def _projected_to_wgs_depth(
    projected_coordinates: npt.ArrayLike, crs: pyproj.CRS = DEFAULT_CRS
) -> np.ndarray:
    """Convert projected (easting, northing[, depth]) coordinates to WGS84.

    Parameters
    ----------
    projected_coordinates : npt.ArrayLike
        Projected coordinates with shape (2,), (3,), (n, 2) or (n, 3), in
        (easting, northing) or (easting, northing, depth) order. Depth
        passes through unchanged.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    np.ndarray
        Coordinates in (lat, lon) or (lat, lon, depth) order, with the
        same shape as the input.

    Raises
    ------
    ValueError
        If the coordinates cannot be converted.

    Examples
    --------
    >>> _projected_to_wgs_depth(np.array([1570636.7, 5180040.6])).round(4)
    array([-43.532 , 172.6366])
    """
    projected_coordinates = np.asarray(projected_coordinates, dtype=np.float64)
    _, to_wgs84 = _transformers(crs)
    lon, lat = to_wgs84.transform(
        projected_coordinates[..., 0], projected_coordinates[..., 1]
    )
    wgs = projected_coordinates.copy()
    wgs[..., 0] = lat
    wgs[..., 1] = lon
    if not np.all(np.isfinite(wgs)):
        raise ValueError(
            "Projected coordinates given are invalid"
            " (did you input northing, easting instead of easting, northing?)"
        )
    return wgs


def _grid_bearing(direction: np.ndarray) -> float:
    """Return the grid bearing of an (easting, northing[, depth]) direction.

    Parameters
    ----------
    direction : np.ndarray
        The direction vector. Only the first two components are used.

    Returns
    -------
    float
        The bearing clockwise from grid north, in degrees, in [0, 360).
    """
    bearing = float(np.degrees(np.arctan2(direction[0], direction[1])) % 360)
    return 0.0 if bearing == 360.0 else bearing


def _grid_convergence(lat_lon: np.ndarray, crs: pyproj.CRS) -> float:
    """Return the meridian (grid) convergence of a CRS at a point.

    Parameters
    ----------
    lat_lon : np.ndarray
        The point, in (lat, lon[, depth]) order.
    crs : pyproj.CRS
        The projected CRS.

    Returns
    -------
    float
        The angle (degrees) to add to a grid bearing to obtain the true
        bearing at ``lat_lon``.
    """
    factors = _proj(crs).get_factors(float(lat_lon[1]), float(lat_lon[0]))
    return float(factors.meridian_convergence)


def _grid_to_true_bearing(
    lat_lon: np.ndarray, grid_bearing: float, crs: pyproj.CRS
) -> float:
    """Convert a grid bearing at a point to a true (geodetic) bearing.

    Parameters
    ----------
    lat_lon : np.ndarray
        The point, in (lat, lon[, depth]) order.
    grid_bearing : float
        Bearing clockwise from grid north (degrees).
    crs : pyproj.CRS
        The projected CRS.

    Returns
    -------
    float
        Bearing clockwise from true north (degrees), in [0, 360).
    """
    return float((grid_bearing + _grid_convergence(lat_lon, crs)) % 360)


def _true_to_grid_bearing(
    lat_lon: np.ndarray, true_bearing: float, crs: pyproj.CRS
) -> float:
    """Convert a true (geodetic) bearing at a point to a grid bearing.

    Parameters
    ----------
    lat_lon : np.ndarray
        The point, in (lat, lon[, depth]) order.
    true_bearing : float
        Bearing clockwise from true north (degrees).
    crs : pyproj.CRS
        The projected CRS.

    Returns
    -------
    float
        Bearing clockwise from grid north (degrees), in [0, 360).
    """
    return float((true_bearing - _grid_convergence(lat_lon, crs)) % 360)


def _check_same_crs(*sources: "IsSource") -> pyproj.CRS:
    """Check that every source has the same CRS.

    Parameters
    ----------
    *sources : IsSource
        The sources to check. At least one is required.

    Returns
    -------
    pyproj.CRS
        The common CRS.

    Raises
    ------
    ValueError
        If the sources do not all have the same CRS.
    """
    crs = sources[0].crs
    for source in sources[1:]:
        if source.crs != crs:
            raise ValueError(
                "Sources must have the same CRS, got"
                f" {crs.name!r} and {source.crs.name!r}."
            )
    return crs


def _geojson(geometry: shapely.Geometry, crs: pyproj.CRS) -> str:
    """Return a GeoJSON string of a projected geometry in WGS84 (lon, lat).

    Parameters
    ----------
    geometry : shapely.Geometry
        The geometry in (easting, northing) coordinates of ``crs``.
    crs : pyproj.CRS
        The projected CRS of ``geometry``.

    Returns
    -------
    str
        The GeoJSON representation of the geometry.
    """
    _, to_wgs84 = _transformers(crs)
    return shapely.to_geojson(
        shapely.transform(
            geometry,
            lambda coords: np.column_stack(
                to_wgs84.transform(coords[:, 0], coords[:, 1])
            ),
        )
    )


def _warn_deprecated(old: str, new: str) -> None:
    """Emit a :class:`DeprecationWarning` for a renamed name.

    Parameters
    ----------
    old : str
        The deprecated name.
    new : str
        The name that replaces it.
    """
    warnings.warn(
        f"{old} is deprecated, use {new} instead.",
        DeprecationWarning,
        stacklevel=3,
    )


class CoordinatesNotOnPlaneError(ValueError):
    """Raised when global coordinates do not lie within a plane.

    Subclasses :class:`ValueError` for backwards compatibility. It exists so
    that "this point is not on this plane" can be told apart from "this point
    cannot be located on this plane", which callers iterating over planes must
    not treat as a miss.
    """


@dataclasses.dataclass
class Point:
    """A representation of a point source.

    Attributes
    ----------
    bounds : np.ndarray
        The coordinates of the point source in ``crs``, in (easting,
        northing, depth) order. Depth is in metres.
    length_m : float
        Length used to approximate the point source as a small planar patch (metres).
    width_m : float
        Width used to approximate the point source as a small planar patch (metres).
    strike : float
        The strike angle of the point source in degrees.
    dip : float
        The dip angle of the point source in degrees.
    dip_dir : float
        The dip direction of the point source in degrees.
    crs : pyproj.CRS
        The projected CRS of ``bounds``. Defaults to EPSG:2193 (NZTM).
    """

    # The bounds of a point source are just the coordinates of the point
    bounds: np.ndarray
    # used to approximate point source as a small planar patch (metres).
    length_m: float
    width_m: float
    # The usual strike, dip, dip direction, etc cannot be calculated
    # from a point source and so must be provided by the user.
    strike: float
    dip: float
    dip_dir: float
    crs: pyproj.CRS = DEFAULT_CRS

    def __post_init__(self) -> None:
        """Normalise and check the CRS.

        Raises
        ------
        ValueError
            If the CRS is not a projected CRS.
        """
        self.crs = _validate_crs(self.crs)

    @property
    def top_m(self) -> float:
        """float: The top of the point source pseudo-geometry"""
        centroid_depth = self.bounds[-1]
        #   -------------------------+--------
        #     \-       /             |
        #       \--   / dip          |
        #          \-/               |
        #            \--             |
        #       fault   o------------+ centroid depth
        #                 \--        |
        #                    \-      |  sin(dip) / 2 * width
        #                      \--   |
        #                         \- |
        #                           \+

        return centroid_depth - self.width_m * np.sin(np.radians(self.dip)) / 2

    @property
    def bottom_m(self) -> float:
        """float: The bottom of the point source pseudo-geometry"""
        centroid_depth = self.bounds[-1]

        return centroid_depth + self.width_m * np.sin(np.radians(self.dip)) / 2

    @classmethod
    def from_lat_lon_depth(
        cls,
        point_coordinates: np.ndarray,
        crs: pyproj.CRS = DEFAULT_CRS,
        **kwargs,
    ) -> Self:
        """Construct a point source from a lat, lon, depth format.

        Parameters
        ----------
        point_coordinates : np.ndarray
            The coordinates of the point in lat, lon, depth format.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the point source.
        **kwargs : dict
            The remaining point source arguments (see the class-level docstring).

        Returns
        -------
        Point
            The Point source representing this geometry.

        """
        crs = _validate_crs(crs)
        return cls(
            bounds=_wgs_depth_to_projected(point_coordinates, crs), crs=crs, **kwargs
        )

    @property
    def coordinates(self) -> np.ndarray:
        """np.ndarray: The coordinates of the point in (lat, lon, depth) format. Depth is in metres."""
        return _projected_to_wgs_depth(self.bounds, self.crs)

    @property
    def length(self) -> float:
        """float: The length of the approximating planar patch (in kilometres)."""
        return self.length_m / _KM_TO_M

    @property
    def width(self) -> float:
        """float: The width of the approximating planar patch (in kilometres)."""
        return self.width_m / _KM_TO_M

    @property
    def centroid(self) -> np.ndarray:
        """np.ndarray: The centroid of the point source (which is just the point's coordinates)."""
        return self.coordinates

    @property
    def geometry(self) -> shapely.Point:
        """shapely.Point: A shapely geometry for the point (projected onto the surface)."""
        return shapely.Point(self.bounds)

    @property
    def geojson(self) -> str:
        """str: A GeoJSON representation of the fault."""
        return _geojson(self.geometry, self.crs)

    def fault_coordinates_to_wgs_depth_coordinates(
        self, fault_coordinates: np.ndarray
    ) -> np.ndarray:
        """Convert fault-local coordinates to global (lat, lon, depth) coordinates.

        Parameters
        ----------
        fault_coordinates : np.ndarray
            The local fault coordinates

        Returns
        -------
        np.ndarray
            The global coordinates for these fault-local
            coordinates. Because this is a point-source, the global
            coordinates are just the location of the point source.
        """
        return self.coordinates

    def wgs_depth_coordinates_to_fault_coordinates(
        self, wgs_depth_coordinates: np.ndarray
    ) -> np.ndarray:
        """Convert global coordinates into fault-local coordinates.

        Parameters
        ----------
        wgs_depth_coordinates : np.ndarray
            The global coordinates to convert.

        Returns
        -------
        np.ndarray
            The fault-local coordinates. Because this is a
            point-source, the local coordinates are simply (1/2, 1/2)
            near the source point and undefined elsewhere.

        Raises
        ------
        ValueError
            If the point is not near the source point.
        """
        projected_coordinates = _wgs_depth_to_projected(wgs_depth_coordinates, self.crs)
        distance = np.abs(projected_coordinates - self.bounds).max() / _KM_TO_M
        if distance < self.length / 2 or np.isclose(distance, self.length / 2):
            return np.array([1 / 2, 1 / 2])  # Point is in the centre of the small patch
        raise ValueError("Given global coordinates out of bounds for point source.")

    def rrup_distance(self, point: np.ndarray) -> float:
        """Compute RRup Distance between a fault and a point.

        Parameters
        ----------
        point : np.ndarray
            The point to compute distance to (in lat, lon, depth format)


        Returns
        -------
        float
            The rrup distance (in metres) between the point and the fault geometry.
        """
        return float(
            np.linalg.norm(_wgs_depth_to_projected(point, self.crs) - self.bounds)
        )

    def rjb_distance(self, point: np.ndarray) -> float:
        """Return the closest projected distance between the fault and the point.

        Parameters
        ----------
        point : np.ndarray
            The point to compute distance to.


        Returns
        -------
        float
            The Rjb distance (in metres) to the point.
        """
        return self.geometry.distance(
            shapely.Point(_wgs_depth_to_projected(point, self.crs))
        )


@dataclasses.dataclass
class Plane:
    """A representation of a single plane of a Fault.

    This class represents a single plane of a fault, providing various
    properties and methods for calculating its dimensions, orientation, and
    converting coordinates between different reference frames.

    Attributes
    ----------
    bounds : np.ndarray
        The corners of the fault plane in ``crs``, in (easting, northing,
        depth) order, with depth in metres. The order of the corners is
        given clockwise from the top left (according to strike and dip).
        See the diagram below.

         0            1
          ┌──────────┐
          │          │
          │          │
          │          │
          │          │
          │          │
          │          │
          │          │
          └──────────┘
         3            2
    crs : pyproj.CRS
        The projected CRS of ``bounds``. Defaults to EPSG:2193 (NZTM).
    """

    bounds: npt.NDArray[np.float32]
    crs: pyproj.CRS = DEFAULT_CRS

    def _check_bounds_form_plane(self):
        """Check that the bounds form a plane.

        The checks performed are:
            1. Two points with a minimum depth.
            2. Two points with a maximum depth.
            3. Four points total, spanning exactly a plane. Not a line or a point.

        Raises
        ------
        ValueError
            If the bounds do not form a plane.
        """
        top_mask = np.isclose(self.bounds[:, 2], self.bounds[:, 2].min())
        top = self.bounds[top_mask]
        bottom = self.bounds[~top_mask]
        # The rank is taken of the corners relative to the first corner. The
        # rank of the corners themselves drops when the plane passes through
        # the origin of the CRS, which is a valid plane (a vertical fault
        # through the centre of a local projection, for example).
        if (
            np.linalg.matrix_rank(self.bounds - self.bounds[0]) < 2
            or len(top) != 2
            or len(self.bounds) != 4
            or not np.isclose(bottom[0, 2], bottom[1, 2])
        ):
            raise ValueError("Bounds do not form a plane.")

    def __post_init__(self):
        """Check that the plane bounds are consistent and in the correct order.

        These checks are performed to ensure that the corners of the plane
        actually form a plane, and the order of the points is in the order
        required for the plane coordinates to make sense. The plane coordinates
        require the first two points to be the top left and top right corners
        (with respect to strike), and the last two points to be the bottom right
        and bottom left corners (with respect to strike).

        These checks are non-trivial which is why we implement them here instead
        of requiring the caller to verify this themselves.

        Raises
        ------
        ValueError
            If the bounds do not form a plane, or the CRS is not a
            projected CRS.
        """
        self.crs = _validate_crs(self.crs)
        self._check_bounds_form_plane()

        top_mask = np.isclose(self.bounds[:, 2], self.bounds[:, 2].min())
        top = self.bounds[top_mask]
        bottom = self.bounds[~top_mask]
        # We want to ensure that the bottom and top are pointing in roughly the
        # same direction. To do this, we compare the dot product of the top and
        # bottom vectors. If the dot product is positive then they are pointing
        # in roughly the same direction, if it is negative then they are
        # pointing in opposite directions.
        if np.dot(top[1] - top[0], bottom[0] - bottom[1]) < 0:
            bottom = bottom[::-1]
        orientation = np.linalg.det(
            np.array([top[1] - top[0], bottom[1] - top[0]])[:, :-1]
        )

        # In (easting, northing) coordinates the determinant is negative
        # when the dip direction is clockwise from (to the right of) the
        # strike direction. If the orientation is not close to 0 and is
        # positive, then dip direction is to the left of the strike
        # direction, so we reverse the order of the top and bottom corners.
        if not np.isclose(orientation, 0, atol=1e-3) and orientation > 0:
            top = top[::-1]
            bottom = bottom[::-1]
        self.bounds = np.array([top[0], top[1], bottom[0], bottom[1]])

    @classmethod
    def from_corners(cls, corners: np.ndarray, crs: pyproj.CRS = DEFAULT_CRS) -> Self:
        """Construct a plane point source from its corners.

        Parameters
        ----------
        corners : np.ndarray
            The corners in lat, lon, depth format. Has shape (4 x 3).
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the plane.

        Returns
        -------
        Plane
            The plane source representing this geometry.
        """
        crs = _validate_crs(crs)
        return cls(_wgs_depth_to_projected(corners, crs), crs=crs)

    @property
    def corners(self) -> np.ndarray:
        """np.ndarray: The corners of the fault plane in (lat, lon, depth) format. The corners are in the same order as in ``bounds``."""
        return _projected_to_wgs_depth(self.bounds, self.crs)

    @property
    def length_m(self) -> float:
        """float: The length of the fault plane (in metres)."""
        return float(np.linalg.norm(self.bounds[1] - self.bounds[0]))

    @property
    def width_m(self) -> float:
        """float: The width of the fault plane (in metres)."""
        return float(np.linalg.norm(self.bounds[-1] - self.bounds[0]))

    @property
    def bottom_m(self) -> float:
        """float: The bottom depth (in metres)."""
        return self.bounds[-1, -1]

    @property
    def top_m(self) -> float:
        """float: The top depth of the fault."""
        return self.bounds[0, -1]

    @property
    def width(self) -> float:
        """float: The width of the fault plane (in kilometres)."""
        return self.width_m / _KM_TO_M

    @property
    def length(self) -> float:
        """float: The length of the fault plane (in kilometres)."""
        return self.length_m / _KM_TO_M

    @property
    def area(self) -> float:
        """float: The area of the plane (in km^2)."""
        return float(
            0.5
            * np.linalg.norm(
                np.cross(
                    self.bounds[2] - self.bounds[0], self.bounds[1] - self.bounds[3]
                )
            )
            / _KM_TO_M**2
        )

    @property
    def projected_width_m(self) -> float:
        """float: The projected width of the fault plane (in metres)."""
        return self.width_m * np.cos(np.radians(self.dip))

    @property
    def projected_width(self) -> float:
        """float: The projected width of the fault plane (in kilometres)."""
        return self.projected_width_m / _KM_TO_M

    @property
    def strike(self) -> float:
        """float: The true bearing of the strike direction of the fault (from north; in degrees)."""
        return _grid_to_true_bearing(self.corners[0], self.strike_grid, self.crs)

    @property
    def strike_grid(self) -> float:
        """float: The bearing of the strike direction of the fault from grid north of ``crs`` (in degrees)."""
        return _grid_bearing(self.bounds[1] - self.bounds[0])

    @property
    def strike_nztm(self) -> float:
        """float: Deprecated alias of ``strike_grid``.

        The NZTM bearing only when ``crs`` is EPSG:2193 (the default).
        """
        _warn_deprecated("Plane.strike_nztm", "Plane.strike_grid")
        return self.strike_grid

    @property
    def dip_dir(self) -> float:
        """float: The true bearing of the dip direction of the fault (from north; in degrees)."""
        if np.isclose(self.dip, 90):
            return 0.0

        return _grid_to_true_bearing(self.corners[0], self.dip_dir_grid, self.crs)

    @property
    def dip_dir_grid(self) -> float:
        """float: The bearing of the dip direction from grid north of ``crs`` (in degrees)."""
        if np.isclose(self.dip, 90):
            return 0.0  # TODO: Is this right for this case?
        return _grid_bearing(self.bounds[-1] - self.bounds[0])

    @property
    def dip_dir_nztm(self) -> float:
        """float: Deprecated alias of ``dip_dir_grid``.

        The NZTM bearing only when ``crs`` is EPSG:2193 (the default).
        """
        _warn_deprecated("Plane.dip_dir_nztm", "Plane.dip_dir_grid")
        return self.dip_dir_grid

    @property
    def dip(self) -> float:
        """float: The dip angle of the fault."""
        return np.degrees(np.arcsin(np.abs(self.bottom_m - self.top_m) / self.width_m))

    @property
    def geometry(self) -> shapely.Geometry:
        """shapely.Polygon or LineString: A shapely geometry for the plane (projected onto the surface).

        Coordinates are (easting, northing) in ``crs``. Geometry will be
        a LineString if `dip = 90`.
        """
        if self.dip == 90:
            return shapely.LineString(self.bounds[:2])
        return shapely.Polygon(self.bounds)

    @property
    def trace(self) -> np.ndarray:
        """np.ndarray: The trace of the fault plane on the surface, in (easting, northing, depth) order."""
        return self.bounds[:2]

    @property
    def trace_geometry(self) -> shapely.LineString:
        """shapely.LineString: The trace of the fault plane on the surface."""
        return shapely.LineString(self.trace)

    @property
    def geojson(self) -> str:
        """str: A GeoJSON representation of the fault."""
        return _geojson(self.geometry, self.crs)

    @classmethod
    def from_projected_trace(
        cls,
        trace_points: npt.NDArray[np.float64],
        dtop: float,
        dbottom: float,
        dip: float,
        dip_dir: float | None = None,
        dip_dir_grid: float | None = None,
        *,
        crs: pyproj.CRS = DEFAULT_CRS,
    ) -> Self:
        """Create a fault plane from the surface trace, depth parameters,
        dip and dip direction.

        Note: Strike is defined by the dip direction, not the order of the trace points!

        Parameters
        ----------
        trace_points : np.ndarray
            The surface trace of the fault in ``crs``, in (easting,
            northing) order. Has shape (2, 2). The order of the points
            is not important, as strike, and therefore the correct
            order, is determined from dip direction.
        dtop : float
            The top depth of the plane (in km).
        dbottom : float
            The bottom depth of the plane (in km).
        dip : float
            The dip of the fault plane (degrees).
        dip_dir : float, optional
            Plane dip direction, the true bearing (degrees).
            One of `dip_dir` or `dip_dir_grid` must be provided.

            Note: If combining multiple planes into a fault using the true
            bearing dip direction will cause issues, as the grid dip
            direction across the Planes will not be consistent.
        dip_dir_grid : float, optional
            Plane dip direction from grid north of ``crs`` (degrees).
            One of `dip_dir` or `dip_dir_grid` must be provided.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of ``trace_points`` and of the plane.

        Returns
        -------
        Plane
            The fault plane with the given parameters.
        """
        crs = _validate_crs(crs)
        if dip_dir is not None and dip_dir_grid is not None:
            raise ValueError("Must supply at most one of dip_dir or dip_dir_grid.")

        if dip_dir_grid is None and dip_dir is None:
            raise ValueError("Must supply at least one of dip_dir or dip_dir_grid.")

        trace_points = np.asarray(trace_points, dtype=np.float64)
        if trace_points.shape != (2, 2):
            raise ValueError("Trace points must be a 2x2 array.")

        if dip_dir_grid is None and dip_dir is not None:
            if np.isclose(dip, 90):
                dip_dir_grid = 0
            else:
                dip_dir_grid = _true_to_grid_bearing(
                    _projected_to_wgs_depth(trace_points[0], crs), dip_dir, crs
                )

        if np.isclose(dip, 90) and dip_dir_grid != 0:
            raise ValueError("Dip direction must be 0 for vertical faults.")

        dtop, dbottom = dtop * _KM_TO_M, dbottom * _KM_TO_M

        # Define the trace corners in (easting, northing, depth) coordinates
        corners_top = np.column_stack((trace_points, np.array([dtop, dtop])))

        # Compute remaining corners
        if np.isclose(dip, 90):
            corners_bottom = np.column_stack(
                (trace_points, np.array([dbottom, dbottom]))
            )
        else:
            # Non-None guaranteed by validation above; assert narrows type for ty.
            assert dip_dir_grid is not None
            dip_dir_grid_rad = np.deg2rad(dip_dir_grid)
            proj_width = (dbottom - dtop) / np.tan(np.deg2rad(dip))

            displacement = np.array(
                [
                    np.sin(dip_dir_grid_rad) * proj_width,
                    np.cos(dip_dir_grid_rad) * proj_width,
                    dbottom - dtop,
                ]
            )

            # Apply displacement to trace points to get c3 and c4
            corners_bottom = corners_top + displacement

        # Flip the order of the bottom corners
        corners_bottom = corners_bottom[::-1]

        return cls(np.vstack((corners_top, corners_bottom)), crs=crs)

    @classmethod
    def from_nztm_trace(
        cls,
        trace_points_nztm: npt.NDArray[np.float64],
        dtop: float,
        dbottom: float,
        dip: float,
        dip_dir: float | None = None,
        dip_dir_nztm: float | None = None,
    ) -> Self:
        """Create a fault plane from an NZTM (northing, easting) surface trace.

        .. deprecated::
            Use :meth:`Plane.from_projected_trace`, which takes the trace
            in (easting, northing) order.

        Parameters
        ----------
        trace_points_nztm : np.ndarray
            The surface trace of the fault in NZTM (northing, easting)
            order. Has shape (2, 2).
        dtop : float
            The top depth of the plane (in km).
        dbottom : float
            The bottom depth of the plane (in km).
        dip : float
            The dip of the fault plane (degrees).
        dip_dir : float, optional
            Plane dip direction, the true bearing (degrees).
        dip_dir_nztm : float, optional
            Plane NZTM dip direction (degrees).

        Returns
        -------
        Plane
            The fault plane with the given parameters, in EPSG:2193.
        """
        _warn_deprecated("Plane.from_nztm_trace", "Plane.from_projected_trace")
        trace_points_nztm = np.asarray(trace_points_nztm, dtype=np.float64)
        return cls.from_projected_trace(
            trace_points_nztm[..., ::-1],
            dtop,
            dbottom,
            dip,
            dip_dir=dip_dir,
            dip_dir_grid=dip_dir_nztm,
            crs=pyproj.CRS.from_epsg(2193),
        )

    @classmethod
    def from_centroid_strike_dip(
        cls,
        centroid: np.ndarray,
        dip: float,
        length: float,
        width: float,
        dtop: float | None = None,
        dbottom: float | None = None,
        strike: float | None = None,
        dip_dir: float | None = None,
        strike_grid: float | None = None,
        dip_dir_grid: float | None = None,
        *,
        crs: pyproj.CRS = DEFAULT_CRS,
        strike_nztm: float | None = None,
        dip_dir_nztm: float | None = None,
    ) -> Self:
        """Create a fault plane from the centroid, strike, dip_dir, top, bottom, length, and width.

        This is used for older descriptions of sources. Internally
        converts everything to corners so self.strike ~ strike (but
        not exactly due to rounding errors).

        Parameters
        ----------
        centroid : np.ndarray
            The centre of the fault plane in lat, lon, and optionally depth (km) coordinates.
        dip : float
            The dip of the fault (in degrees).
        length : float
            The length of the fault plane (in km).
        width : float
            The width of the fault plane (in km).
        dtop : float | None
            The top depth of the plane (in km).
        dbottom : float | None
            The bottom depth of the plane (in km).
        strike : float | None
            The true strike bearing of the fault (in degrees).
        dip_dir : float | None
            The true dip direction bearing of the fault (in degrees). If None, this is assumed to be strike + 90 degrees.
        strike_grid : float | None
            The strike of the fault from grid north of ``crs`` (in degrees).
        dip_dir_grid : float | None
            The dip direction of the fault from grid north of ``crs`` (in degrees).
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the plane.
        strike_nztm : float | None
            Deprecated alias of `strike_grid`.
        dip_dir_nztm : float | None
            Deprecated alias of `dip_dir_grid`.

        Returns
        -------
        Plane
            The fault plane with center at `centroid`, and where the
            parameters strike, dip_dir, top, bottom, length and width
            match what is passed to this function.

        Note
        ----
        You must supply at least one of `dtop`, `dbottom` or centroid
        depth (i.e. adding a third component to `centroid` for the
        depth). If you provide more than one, they must be consistent
        with each other with respect to dip. These conditions are
        checked by the method.

        Valid combinations of `strike` and `strike_grid`:
        - Must supply exactly one of `strike` or `strike_grid`.

        Valid combinations of `dip_dir` and `dip_dir_grid`:
        - Must supply at most one of `dip_dir` or `dip_dir_grid`.
        - If neither is supplied, `dip_dir` is assumed to be `strike + 90`.
        """
        crs = _validate_crs(crs)
        if strike_nztm is not None:
            _warn_deprecated("strike_nztm", "strike_grid")
            if strike_grid is not None:
                raise ValueError(
                    "Must supply at most one of strike_grid or strike_nztm."
                )
            strike_grid = strike_nztm
        if dip_dir_nztm is not None:
            _warn_deprecated("dip_dir_nztm", "dip_dir_grid")
            if dip_dir_grid is not None:
                raise ValueError(
                    "Must supply at most one of dip_dir_grid or dip_dir_nztm."
                )
            dip_dir_grid = dip_dir_nztm

        # Check that dtop, dbottom and centroid depth are consistent
        if (
            dtop is not None
            and dbottom is not None
            and not np.isclose(dbottom - dtop, np.sin(np.radians(dip)) * width)
        ):
            raise ValueError(
                "Top and bottom depths are not consistent with dip and width parameters."
            )
        elif (
            len(centroid) == 3
            and dtop is not None
            and dbottom is not None
            and not np.isclose(centroid[2], (dtop + dbottom) / 2)
        ):
            raise ValueError(
                "Top and bottom depths are not consistent with centroid depth."
            )
        elif dtop is None and dbottom is None and len(centroid) == 2:
            raise ValueError(
                "At least one of top, bottom, or centroid depth must be given."
            )
        elif (
            dtop is not None
            and len(centroid) == 3
            and not np.isclose(centroid[2] - dtop, np.sin(np.radians(dip)) * width / 2)
        ):
            raise ValueError("Centroid depth and dtop are inconsistent.")
        elif (
            dbottom is not None
            and len(centroid) == 3
            and not np.isclose(
                dbottom - centroid[2], np.sin(np.radians(dip)) * width / 2
            )
        ):
            raise ValueError("Centroid depth and dbottom are inconsistent.")
        elif not ((strike is None) ^ (strike_grid is None)):
            raise ValueError("Must supply exactly one of strike or grid strike.")
        elif dip_dir is not None and dip_dir_grid is not None:
            raise ValueError(
                "Must supply at most one of dip direction or grid dip direction."
            )

        if strike_grid is None:
            strike_grid = _true_to_grid_bearing(
                centroid,
                strike,  # type: ignore
                crs,
            )

        if dip_dir_grid is None and dip_dir is not None:
            dip_dir_grid = _true_to_grid_bearing(centroid, dip_dir, crs)
        elif dip_dir_grid is None:
            dip_dir_grid = strike_grid + 90

        # Values are definitely consistent, now infer dtop and dbottom
        # based on what we have.
        if dtop is None and dbottom is None:
            dtop = centroid[2] - width / 2 * np.sin(np.radians(dip))
            dbottom = centroid[2] + width / 2 * np.sin(np.radians(dip))
        elif dtop is not None:
            dbottom = dtop + width * np.sin(np.radians(dip))
        elif dbottom is not None:
            dtop = dbottom - width * np.sin(np.radians(dip))

        projected_width = width * np.cos(np.radians(dip))
        # Corners in (easting, northing) order: top left, top right,
        # bottom left and bottom right (by strike). The constructor puts
        # them in the order of ``bounds``.
        strike_direction = np.array(
            [np.sin(np.radians(strike_grid)), np.cos(np.radians(strike_grid))]
        )
        dip_direction = np.array(
            [np.sin(np.radians(dip_dir_grid)), np.cos(np.radians(dip_dir_grid))]
        )
        basis = (
            np.array(
                [[-1 / 2, -1 / 2], [1 / 2, -1 / 2], [-1 / 2, 1 / 2], [1 / 2, 1 / 2]]
            )
            * np.array([length, projected_width])
            * _KM_TO_M
        )
        centroid_projected = _wgs_depth_to_projected(np.asarray(centroid)[:2], crs)
        corners = centroid_projected + basis @ np.array(
            [strike_direction, dip_direction]
        )
        depths = np.array([dtop, dtop, dbottom, dbottom]) * _KM_TO_M
        return cls(np.column_stack((corners, depths)), crs=crs)

    @property
    def centroid(self) -> np.ndarray:
        """np.ndarray: The center of the fault plane."""
        return self.fault_coordinates_to_wgs_depth_coordinates(np.array([1 / 2, 1 / 2]))

    def fault_coordinates_to_wgs_depth_coordinates(
        self, plane_coordinates: np.ndarray
    ) -> np.ndarray:
        """Convert plane coordinates to global (lat, lon, depth) coordinates.

        Parameters
        ----------
        plane_coordinates : np.ndarray
            Plane coordinates to convert. Plane coordinates are
            2D coordinates (x, y) given for a fault plane (a plane), where x
            represents displacement along the strike, and y
            displacement along the dip (see diagram below). The
            origin for plane coordinates is the center of the fault.

                          +x
             0 0   ─────────────────>
                ┌─────────────────────┐ │
                │      < strike >     │ │
                │                 ^   │ │
                │                dip  │ │ +y
                │                 v   │ │
                │                     │ │
                └─────────────────────┘ ∨
                                       1,1

        Returns
        -------
        np.ndarray
            A 3d-vector of (lat, lon, depth) transformed coordinates.
        """
        origin = self.bounds[0]
        top_right = self.bounds[1]
        bottom_left = self.bounds[-1]
        frame = np.vstack((top_right - origin, bottom_left - origin))

        return _projected_to_wgs_depth(origin + plane_coordinates @ frame, self.crs)

    def wgs_depth_coordinates_to_fault_coordinates(
        self,
        global_coordinates: np.ndarray,
    ) -> np.ndarray:
        """Convert coordinates (lat, lon, depth) to plane coordinates (x, y).

        See plane_coordinates_to_global_coordinates for a description of
        plane coordinates.

        Parameters
        ----------
        global_coordinates : np.ndarray
            Global coordinates to convert.

        Returns
        -------
        np.ndarray
            The plane coordinates (x, y) representing the position of
            global_coordinates on the fault plane.

        Raises
        ------
        CoordinatesNotOnPlaneError
            If the given coordinates do not lie in the fault plane.
        ValueError
            If the plane is vertical (``dip == 90``) and no depth is given,
            because the dip coordinate is then undetermined.

        Notes
        -----
        While not passing depth information is supported, depth information
        *greatly* improves the accuracy of the estimation. No guarantees
        are made about the accuracy of the inversion if you do not pass
        depth information. Vertical planes are the exception: they project
        onto a line in plan view, so depth is required rather than merely
        recommended.
        """
        coordinate_length = 3 if global_coordinates.shape[-1] == 3 else 2
        if coordinate_length == 2 and self.dip == 90:
            # A vertical plane projects onto a line in plan view, so a
            # (lat, lon) pair maps to every depth on the plane and the dip
            # coordinate is genuinely undetermined. Fail loudly rather than
            # invent one.
            raise ValueError(
                "Depth is required to locate coordinates on a vertical plane "
                "(dip == 90); the dip coordinate is undetermined without it."
            )
        strike_direction = (
            self.bounds[1, :coordinate_length] - self.bounds[0, :coordinate_length]
        )
        dip_direction = (
            self.bounds[-1, :coordinate_length] - self.bounds[0, :coordinate_length]
        )
        offset = (
            _wgs_depth_to_projected(global_coordinates[:coordinate_length], self.crs)
            - self.bounds[0, :coordinate_length]
        )
        fault_local_coordinates, _, _, _ = np.linalg.lstsq(
            np.array([strike_direction, dip_direction]).T, offset, rcond=None
        )
        tolerance = 1e-6 if coordinate_length == 3 else 1e-4
        if not np.all(
            (
                (fault_local_coordinates > 0)
                | np.isclose(fault_local_coordinates, 0, atol=tolerance)
            )
            & (
                (fault_local_coordinates < 1)
                | np.isclose(fault_local_coordinates, 1, atol=tolerance)
            )
        ):
            raise CoordinatesNotOnPlaneError(
                "Specified coordinates do not lie in plane"
            )
        return np.clip(fault_local_coordinates, 0, 1)

    def rrup_distance(self, points: np.ndarray) -> np.ndarray | float:
        """Compute RRup Distance between a fault and a point.

        Parameters
        ----------
        points : np.ndarray
            The points to compute distance to.
            Shape [N, 3] where N is the number of points
                and each point is in (lat, lon, depth) format.

        Returns
        -------
        float
            The rrup distance (in metres) between the point and the fault geometry.
        """
        points_projected = _wgs_depth_to_projected(np.atleast_2d(points), self.crs)
        frame = np.array(
            [self.bounds[1] - self.bounds[0], self.bounds[-1] - self.bounds[0]]
        )
        local_coords, _, _, _ = np.linalg.lstsq(
            frame.T,
            (points_projected - self.bounds[0]).T,
            rcond=None,
        )
        local_coords = local_coords.T
        projected_points = local_coords @ frame + self.bounds[0]
        out_of_plane_distance = np.linalg.norm(
            points_projected - projected_points, axis=1
        )

        projected_points_in_bounds = np.all(
            np.isclose(local_coords, np.clip(local_coords, 0, 1)), axis=1
        )

        rrup = np.zeros(points_projected.shape[0])
        if np.any(projected_points_in_bounds):
            rrup[projected_points_in_bounds] = out_of_plane_distance[
                projected_points_in_bounds
            ]

        if np.any(projected_points_out_bounds := ~projected_points_in_bounds):
            in_plane_distance = np.minimum.reduce(
                [
                    geo.point_to_segment_distance(
                        projected_points[projected_points_out_bounds],
                        self.bounds[i],
                        self.bounds[(i + 1) % 4],
                    )
                    for i in range(4)
                ]
            )
            rrup[projected_points_out_bounds] = np.sqrt(
                in_plane_distance**2
                + out_of_plane_distance[projected_points_out_bounds] ** 2
            )

        if rrup.shape[0] == 1:
            return float(rrup[0])
        return rrup

    def rjb_distance(self, points: np.ndarray) -> np.ndarray | float:
        """Return the closest projected distance between the fault and the points.

        Parameters
        ----------
        points : np.ndarray
            The points to compute distance to.
            Shape [N, 3] where N is the number of points
                and each point is in (lat, lon, depth) format.

        Returns
        -------
        float
            The Rjb distance (in metres) to the points.
        """
        points_projected = _wgs_depth_to_projected(np.atleast_2d(points), self.crs)
        rjb = np.atleast_1d(
            shapely.distance(self.geometry, shapely.points(points_projected))
        )

        if rjb.shape[0] == 1:
            return float(rjb[0])
        return rjb

    def rx_ry_distance(self, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calculate the rx and ry distance between the fault and a given set of points

        Parameters
        ----------
        point : np.ndarray
            Points to calculate distance to, has shape (n, 2).

        Returns
        -------
        rx : np.ndarray
            The generalised rx distance (in metres) between the faults and the points. Has shape (n,)
        ry : np.ndarray
            The generalised ry distance (in metres) between the faults and the points. Has shape (n,)
        """

        trace = self.bounds[:2, :2]
        point = _wgs_depth_to_projected(point, self.crs)[..., :2]
        rx, ry = gc2_distances.segment_rx_ry(trace, point)
        return rx.squeeze(), ry.squeeze()

    def rx_distance(self, point: np.ndarray) -> np.ndarray:
        """Calculate the rx distance between the fault and a given set of points

        Parameters
        ----------
        point : np.ndarray
            Points to calculate distance to, has shape (n, 2).

        Returns
        -------
        np.ndarray
            The generalised rx distance (in metres) between the faults and the points. Has shape (n,)
        """

        return self.rx_ry_distance(point)[0]

    def ry_distance(self, point: np.ndarray) -> np.ndarray:
        """Calculate the ry distance between the fault and a given set of points

        Parameters
        ----------
        point : np.ndarray
            Points to calculate distance to, has shape (n, 2).

        Returns
        -------
        np.ndarray
            The generalised ry distance (in metres) between the faults and the points. Has shape (n,)
        """
        return self.rx_ry_distance(point)[1]


@dataclasses.dataclass
class Fault:
    """A representation of a fault, consisting of one or more Planes.

    This class represents a fault, which is composed of one or more Planes.
    It provides methods for computing the area of the fault, getting the widths and
    lengths of all fault planes, retrieving all corners of the fault, converting
    global coordinates to fault coordinates, converting fault coordinates to global
    coordinates, generating a random hypocenter location within the fault, and
    computing the expected fault coordinates.

    Attributes
    ----------
    planes : list[Plane]
        A list containing all the Planes that constitute the fault. Every
        plane must have the same CRS.
    """

    planes: list[Plane]

    @property
    def crs(self) -> pyproj.CRS:
        """pyproj.CRS: The projected CRS of the fault (the CRS of its planes)."""
        return self.planes[0].crs

    def _basic_consistency_checks(self):
        """Check that the planes are consistent in dip and width.

        Raises
        ------
        ValueError
            If the planes are not consistent in dip or width."""
        # Planes can only have one dip, dip direction, and width.
        for plane in self.planes[1:]:
            if not (np.isclose(plane.width, self.planes[0].width)):
                raise ValueError("Fault must have constant width.")
            if not (np.isclose(plane.dip, self.planes[0].dip, atol=0.1)):
                raise ValueError(
                    f"Fault must have a constant dip (plane dip = {plane.dip}, fault dip is {self.planes[0].dip})."
                )

    def _validate_fault_plane_connectivity(self, connection_graph: nx.DiGraph):
        """Validate that the fault planes are connected in a line.

        This function checks that the fault planes form a connected line. It
        ensures that the planes are connected end-to-end along the strike
        direction, with exactly one start node and one end node. This is the
        case if `connection_graph` satisfies the following conditions:

        1. It is connected (weakly, i.e. ignoring the direction of the edges).
        2. There is exactly one node with an in-degree of 0 and out-degree of 1.
           - This is the first node by strike, as nothing points into it.

           plane 0 -> plane 1

        3. There is exactly one node with an in-degree of 1 and out-degree of 0.
           - This is the last node by strike, as nothing points out of it.

           plane (n - 1) -> plane n

        4. Every other node has an in-degree of 1 and out-degree of 1.

           plane (i - 1) -> plane i -> plane (i + 1)


        Parameters
        ----------
        connection_graph : nx.DiGraph[int]
            A directed graph representing the connectivity of the fault planes.

        Raises
        ------
        ValueError
            If the fault planes are not connected in a line.
        """
        if not nx.is_weakly_connected(connection_graph):
            raise ValueError("Fault planes must be connected.")

        start_nodes = 0
        end_nodes = 0
        for node in connection_graph.nodes:
            in_degree = connection_graph.in_degree(node)
            out_degree = connection_graph.out_degree(node)

            if in_degree == 0 and out_degree == 1:
                start_nodes += 1
            elif in_degree == 1 and out_degree == 0:
                end_nodes += 1
            elif in_degree == 1 and out_degree == 1:
                continue
            else:
                raise ValueError("Fault planes must be connected in a line.")

        if not (start_nodes == 1 and end_nodes == 1):
            raise ValueError("Fault planes must be connected in a line.")

    def __post_init__(self) -> None:
        """Ensure that planes are ordered along strike end-to-end.

        The intention of this method is to ensure that the planes given are:

        1. Consistent in dip direction and width. You cannot have a fault with
        differing dip directions or widths because this would imply that the
        fault is not a single fault.

        2. Connected end-to-end along strike. This is to ensure that the fault
        is a single fault and not a series of disconnected faults, or multiple
        faults that splay off from one another.

        The above two checks ensure that the corners of planes line up in such a
        way that the fault can have a fault coordinate system applied to it.
        This is essential for computing the shortest distances between faults.

        Raises
        ------
        ValueError
            If the planes do not have the same CRS, or are not consistent
            or not connected end-to-end.
        """
        # The trivial case where the number of planes is one should be ignored
        if len(self.planes) <= 1:
            return

        _check_same_crs(*self.planes)

        self._basic_consistency_checks()
        # We need to check that the plane given is a series of connected planes
        # that meet end-to-end. There are then two cases:
        # 1. The fault splays or is disconnected. We should raise a ValueError in this case.
        # 2. The fault is a line, but just lacks the correct order. Then we should re-order it to be a connected line.
        # The "correct" order for a fault is one that is oriented with each plane end-to-end along strike, that is
        #
        # ">" strike order
        # ┌─────>──┬─────>──┬────>──┐
        # │        │        │       │
        # │        │        │       │
        # │        │        │       │
        # │   0    │   1    │   2   │
        # │        │        │       │
        # │        │        │       │
        # │        │        │       │
        # └────────┴────────┴───────┘
        points_into_relation: dict[int, list[int]] = {
            i: [] for i in range(len(self.planes))
        }

        for i, j in itertools.product(range(len(self.planes)), repeat=2):
            if i == j:
                continue
            # A plane i points into a plane j if the right-edge (by strike)
            # of plane i is close to the left-edge (by strike) of plane j.
            if np.linalg.norm(self.planes[i].bounds[1] - self.planes[j].bounds[0]) < 10:
                points_into_relation[j].append(i)  # Plane i points into plane j

        # This relation can now be used to identify if the list of planes given is a line.
        points_into_graph: nx.DiGraph = nx.from_dict_of_lists(
            points_into_relation,  # ty: ignore[invalid-argument-type]
            create_using=nx.DiGraph,
        )
        try:
            self._validate_fault_plane_connectivity(points_into_graph)
        except ValueError:
            # A cyclic graph cannot be reduced (transitive reduction
            # requires a DAG), so it can never be a line.
            if not nx.is_directed_acyclic_graph(points_into_graph):
                raise
            # Sometimes, faults with small segments can confuse the
            # connectivity check, so we can apply a transitive
            # reduction and then do the check again (with a warning).
            warnings.warn(
                "Fault planes are connected, but not in a line."
                " This can occur with very short segments."
                " Trying to safely reduce the connectivity graph."
                " Check the output fault carefully."
            )
            self._validate_fault_plane_connectivity(
                nx.transitive_reduction(points_into_graph)
            )

        # Now that we have established the planes line up correctly, we can
        # obtain the line in question with a topological sort, which will
        # return the correct order of planes
        self.planes = [
            self.planes[i]
            for i in reversed(list(nx.topological_sort(points_into_graph)))
        ]
        # Now check that the plane edges line up.
        for i in range(1, len(self.planes)):
            dip_dir = self.planes[i].bounds[-1] - self.planes[i].bounds[0]
            dip_dir_prev = self.planes[i - 1].bounds[-1] - self.planes[i - 1].bounds[0]
            diff = sp.spatial.distance.cosine(dip_dir, dip_dir_prev)
            if not np.isclose(diff, 0, atol=1e-4):
                raise ValueError(
                    f"Fault must have a constant dip direction, plane {i} has dip direction {dip_dir}, but plane {i - 1} hase dip direction {dip_dir_prev}"
                )

    @property
    def top_m(self) -> float:
        """float: The top-depth of the fault"""
        return self.planes[0].top_m

    @property
    def bottom_m(self) -> float:
        """float: The bottom-depth of the fault"""
        return self.planes[0].bottom_m

    @property
    def dip(self) -> float:
        """float: The dip angle of the fault."""
        return self.planes[0].dip

    @property
    def dip_dir(self) -> float:
        """float: The dip direction of the fault."""
        return self.planes[0].dip_dir

    @property
    def dip_dir_grid(self) -> float:
        """float: The dip direction of the fault from grid north of ``crs`` (in degrees)."""
        return self.planes[0].dip_dir_grid

    @property
    def dip_dir_nztm(self) -> float:
        """float: Deprecated alias of ``dip_dir_grid``.

        The NZTM bearing only when ``crs`` is EPSG:2193 (the default).
        """
        _warn_deprecated("Fault.dip_dir_nztm", "Fault.dip_dir_grid")
        return self.dip_dir_grid

    @classmethod
    def from_corners(
        cls, fault_corners: np.ndarray, crs: pyproj.CRS = DEFAULT_CRS
    ) -> Self:
        """Construct a plane source geometry from the corners of the plane.

        Parameters
        ----------
        fault_corners : np.ndarray
            The corners of the plane in lat, lon, depth format. Has shape (n x 4 x 3).
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the fault.

        Returns
        -------
        Fault
            The fault object representing this geometry.
        """
        return cls([Plane.from_corners(corners, crs=crs) for corners in fault_corners])

    @classmethod
    def from_trace_points(
        cls,
        trace_points: np.ndarray,
        dtop: float,
        dbottom: float,
        dip: float,
        dip_dir: float | None = None,
        dip_dir_grid: float | None = None,
        *,
        crs: pyproj.CRS = DEFAULT_CRS,
        dip_dir_nztm: float | None = None,
    ) -> Self:
        """Construct a fault from the trace points of the fault.

        This assumes that the fault is a series of connected planes,
        and that the planes have the same dtop, dbottom, dip and dip_dir.

        Parameters
        ----------
        trace_points : np.ndarray
            The trace points of the fault in lat, lon format. Has shape (n x 2).
        dtop : float
            The top depth of the fault (in km).
        dbottom : float
            The bottom depth of the fault (in km).
        dip : float
            The dip of the fault (in degrees).
        dip_dir : float, optional
            Fault dip direction, the true bearing (degrees).
            One of `dip_dir` or `dip_dir_grid` must be provided.
        dip_dir_grid : float, optional
            Fault dip direction from grid north of ``crs`` (degrees).
            One of `dip_dir` or `dip_dir_grid` must be provided.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the fault.
        dip_dir_nztm : float, optional
            Deprecated alias of `dip_dir_grid`.

        Returns
        -------
        Fault
            The fault object representing this geometry.
        """
        if dip_dir_nztm is not None:
            _warn_deprecated("dip_dir_nztm", "dip_dir_grid")
            if dip_dir_grid is not None:
                raise ValueError(
                    "Must supply at most one of dip_dir_grid or dip_dir_nztm."
                )
            dip_dir_grid = dip_dir_nztm
        crs = _validate_crs(crs)
        trace_points_projected = _wgs_depth_to_projected(trace_points, crs)

        n_planes = trace_points.shape[0] - 1
        return cls(
            [
                Plane.from_projected_trace(
                    trace_points_projected[i : i + 2, :2],
                    dtop,
                    dbottom,
                    dip,
                    dip_dir=dip_dir,
                    dip_dir_grid=dip_dir_grid,
                    crs=crs,
                )
                for i in range(n_planes)
            ]
        )

    def area(self) -> float:
        """Compute the area of a fault.

        Returns
        -------
        float
            The area of the fault.
        """
        return sum(plane.area for plane in self.planes)

    @property
    def lengths(self) -> np.ndarray:
        """np.ndarray: A numpy array of each plane length (in km)."""
        return np.array([fault.length for fault in self.planes])

    @property
    def length(self) -> float:
        """float: The total length of each fault plane."""
        return self.lengths.sum()

    @property
    def width(self) -> float:
        """The width of the fault.

        Returns
        -------
        float
            The width of the first fault plane (A fault is assumed to
            have planes of constant width).
        """
        return self.planes[0].width

    @property
    def corners(self) -> np.ndarray:
        """np.ndarray of shape (4n x 3): The corners in (lat, lon, depth) format of each fault plane in the fault, stacked vertically."""
        return np.vstack([plane.corners for plane in self.planes])

    @property
    def bounds(self) -> np.ndarray:
        """np.ndarray of shape (4n x 3): The corners of each fault plane in ``crs``, in (easting, northing, depth) order, stacked vertically."""
        return np.vstack([plane.bounds for plane in self.planes])

    @property
    def centroid(self) -> np.ndarray:
        """np.ndarray: The center of the fault."""
        return self.fault_coordinates_to_wgs_depth_coordinates(np.array([1 / 2, 1 / 2]))

    @property
    def geometry(
        self,
    ) -> shapely.Geometry:
        """shapely.Polygon or LineString: A shapely geometry for the fault (projected onto the surface).

        Geometry will be LineString if `dip = 90`.
        """
        geometry = shapely.normalize(
            shapely.union_all([plane.geometry for plane in self.planes])
        )

        return geometry

    @property
    def trace(self) -> np.ndarray:
        """np.ndarray: The trace of the fault on the surface, in (easting, northing, depth) order."""
        return np.vstack([plane.trace for plane in self.planes])

    @property
    def trace_geometry(self) -> shapely.LineString:
        """shapely.LineString: The trace of the fault plane on the surface."""
        return shapely.LineString(self.trace)

    def wgs_depth_coordinates_to_fault_coordinates(
        self, global_coordinates: np.ndarray
    ) -> np.ndarray:
        """Convert global coordinates in (lat, lon, depth) format to fault coordinates.

        Fault coordinates are a tuple (s, d) where s is the distance
        from the top left, and d the distance from the top of the
        fault (refer to the diagram). The coordinates are normalized
        such that (0, 0) is the top left and (1, 1) the bottom right.

        (0, 0)
          ┌──────────────────────┬──────┐
          │          |           │      │
          │          |           │      │
          │          | d         │      │
          │          |           │      │
          ├----------*           │      │
          │    s     ^           │      │
          │          |           │      │
          │          |           │      │
          │          |           │      │
          └──────────|───────────┴──────┘
                     +                    (1, 1)
                  point: (s, d)

        Parameters
        ----------
        global_coordinates : np.ndarray of shape (1 x 3)
            The global coordinates to convert.

        Returns
        -------
        np.ndarray
            The fault coordinates.

        Raises
        ------
        ValueError
            If the given point does not lie on the fault.

        """
        # the left edges as a cumulative proportion of the fault length (e.g. [0.1, ..., 0.8])
        left_edges = self.lengths.cumsum() / self.length
        left_edges = np.insert(left_edges, 0, 0)
        for i, plane in enumerate(self.planes):
            try:
                plane_coordinates = plane.wgs_depth_coordinates_to_fault_coordinates(
                    global_coordinates
                )
                return np.array([left_edges[i], 0]) + plane_coordinates * np.array(
                    [left_edges[i + 1] - left_edges[i], 1]
                )
            except CoordinatesNotOnPlaneError:
                continue
        raise ValueError("Given coordinates are not on fault.")

    @property
    def geojson(self) -> str:
        """str: A GeoJSON representation of the fault."""
        return _geojson(self.geometry, self.crs)

    def rrup_distance(self, points: np.ndarray) -> np.ndarray | float:
        """Compute RRup Distance between a fault and a point.

        Parameters
        ----------
        points : np.ndarray
            The points to compute distance.
            Shape [N, 3] where N is the number of points
                and each point is in (lat, lon, depth) format.

        Returns
        -------
        float
            The rrup distances (in metres) between the points and the fault geometry.
        """
        rrup = np.min(
            [np.atleast_1d(plane.rrup_distance(points)) for plane in self.planes],
            axis=0,
        )
        if rrup.shape[0] == 1:
            return float(rrup[0])
        return rrup

    def fault_coordinates_to_wgs_depth_coordinates(
        self, fault_coordinates: np.ndarray
    ) -> np.ndarray:
        """Convert fault coordinates to global coordinates.

        See global_coordinates_to_fault_coordinates for a description of fault
        coordinates.

        Parameters
        ----------
        fault_coordinates : np.ndarray
            The fault coordinates of the point.

        Returns
        -------
        np.ndarray
            The global coordinates (lat, lon, depth) for this point.
        """
        # the right edges as a cumulative proportion of the fault length (e.g. [0.1, ..., 0.8])
        right_edges = self.lengths.cumsum() / self.length
        for i in range(len(self.planes)):
            if fault_coordinates[0] < right_edges[i] or np.isclose(
                fault_coordinates[0], right_edges[i]
            ):
                break
        fault_segment_index = i
        left_proportion = (
            right_edges[fault_segment_index - 1] if fault_segment_index > 0 else 0
        )
        right_proportion = right_edges[fault_segment_index]
        segment_proportion = (fault_coordinates[0] - left_proportion) / (
            right_proportion - left_proportion
        )

        return self.planes[
            fault_segment_index
        ].fault_coordinates_to_wgs_depth_coordinates(
            np.array([segment_proportion, fault_coordinates[1]])
        )

    def rjb_distance(self, points: np.ndarray) -> np.ndarray | float:
        """Return the closest projected distance between the fault and the points.

        Parameters
        ----------
        points : np.ndarray
            The points to compute distance to.
            Shape [N, 3] where N is the number of points
                and each point is in (lat, lon, depth) format.

        Returns
        -------
        float
            The Rjb distance (in metres) to the points.
        """
        points_projected = _wgs_depth_to_projected(np.atleast_2d(points), self.crs)
        rjb = np.atleast_1d(
            shapely.distance(self.geometry, shapely.points(points_projected))
        )

        if rjb.shape[0] == 1:
            return float(rjb[0])
        return rjb

    def rx_ry_distance(self, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calculate the rx and ry distance between the fault and a given set of points

        Parameters
        ----------
        point : np.ndarray
            Points to calculate distance to, has shape (n, 2).

        Returns
        -------
        rx : np.ndarray
            The generalised rx distance (in metres) between the faults and the points. Has shape (n,)
        ry : np.ndarray
            The generalised ry distance (in metres) between the faults and the points. Has shape (n,)
        """
        trace = self.trace[:, :2].reshape((-1, 2, 2))
        point = _wgs_depth_to_projected(point, self.crs)[..., :2]

        rx, ry = gc2_distances.segment_rx_ry(trace, point)
        p_start = trace[:, 0, :]
        p_end = trace[:, 1, :]
        trace_lengths = np.linalg.norm(p_end - p_start, axis=-1)
        origins = np.cumulative_sum(trace_lengths[:-1], include_initial=True)
        t, u = gc2_distances.generalised_t_u_coordinates(trace_lengths, rx, ry, origins)
        return t.squeeze(), u.squeeze()

    def rx_distance(self, point: np.ndarray) -> np.ndarray:
        """Calculate the rx distance between the fault and a given set of points

        Parameters
        ----------
        point : np.ndarray
            Points to calculate distance to, has shape (n, 2).

        Returns
        -------
        np.ndarray
            The generalised rx distance (in metres) between the faults and the points. Has shape (n,)
        """

        return self.rx_ry_distance(point)[0]

    def ry_distance(self, point: np.ndarray) -> np.ndarray:
        """Calculate the ry distance between the fault and a given set of points

        Parameters
        ----------
        point : np.ndarray
            Points to calculate distance to, has shape (n, 2).

        Returns
        -------
        np.ndarray
            The generalised ry distance (in metres) between the faults and the points. Has shape (n,)
        """
        return self.rx_ry_distance(point)[1]


def _multi_fault_traces(
    faults: Sequence[Fault | Plane],
) -> tuple[np.ndarray, np.ndarray]:
    """Combine the fault traces of a multi-fault rupture for GC2 calculations.

    Parameters
    ----------
    faults : Sequence[Fault | Plane]
        Faults to combine.

    Returns
    -------
    trace_points : np.ndarray
        The projected (easting, northing) trace points of every fault,
        with discordant traces reversed.
    trace_indices : np.ndarray
        The index of the start of each trace in ``trace_points``, plus the total number of points.
    """
    traces = [fault.trace[:, :2] for fault in faults]
    trace_points = np.concatenate(traces, axis=0)
    trace_indices = np.cumulative_sum(
        [len(trace) for trace in traces], include_initial=True
    )
    return (
        gc2_distances.strike_corrected_traces(trace_points, trace_indices),
        trace_indices,
    )


def multi_fault_rx_ry_distance(
    faults: list[Fault | Plane], point: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the rx-ry distance between a set of (possibly disconnected) faults and a set of points.

    Parameters
    ----------
    faults : list[Fault | Plane]
        Faults to calculate distances from.
    point : np.ndarray
        Points to calculate to, has shape (n, 2).

    Returns
    -------
    rx : np.ndarray
        The generalised rx distance (in metres) between the faults and the points. Has shape (n,)
    ry : np.ndarray
        The generalised ry distance (in metres) between the faults and the points. Has shape (n,)

    Raises
    ------
    ValueError
        If the faults do not all have the same CRS.
    """
    crs = _check_same_crs(*faults)
    point = _wgs_depth_to_projected(point[..., :2], crs)
    trace_points, trace_indices = _multi_fault_traces(faults)
    rx, ry = gc2_distances.segment_rx_ry(trace_points, point)
    return gc2_distances.multi_trace_rx_ry(trace_points, trace_indices, rx, ry)


def ry0_distance(
    faults: Fault | Plane | Sequence[Fault | Plane], point: np.ndarray
) -> np.ndarray:
    """Calculate the Ry0 distance between a rupture and a set of points.

    Ry0 is the distance from the point to the ends of the rupture
    measured parallel to strike, i.e. Ry0 = max(0, -U, U - L) where U
    is the generalised ry distance and L is the length of the rupture
    in the U coordinate system. Points with a projection along strike
    falling within the rupture have Ry0 = 0.

    For multi-fault ruptures, the rupture is taken to span the
    range of U values covered by the fault traces. The transformation
    is not well-defined for these ruptures, so a RuntimeWarning is
    raised.

    Parameters
    ----------
    faults : Fault | Plane | Sequence[Fault | Plane]
        The fault, or faults, of the rupture.
    point : np.ndarray
        Points to calculate distance to, has shape (n, 2) or (2,).

    Returns
    -------
    np.ndarray
        The Ry0 distance (in metres) between the rupture and the
        points. Has shape (n,), or () for a single point of shape (2,).

    Raises
    ------
    ValueError
        If the faults do not all have the same CRS.
    """
    if isinstance(faults, (Fault, Plane)):
        faults = [faults]
    faults = list(faults)
    _check_same_crs(*faults)

    if len(faults) == 1:
        _, u = faults[0].rx_ry_distance(point)
        segments = faults[0].trace[:, :2].reshape((-1, 2, 2))
        u_min = 0.0
        u_max = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=-1).sum()
    else:
        warnings.warn(
            "Ry0 is not well-defined for multi-fault ruptures."
            " Using the extent of the fault traces along the GC2 U axis as the rupture length.",
            RuntimeWarning,
        )
        _, u = multi_fault_rx_ry_distance(faults, point)
        trace_points, trace_indices = _multi_fault_traces(faults)
        segment_lengths, u_origins = gc2_distances.multi_trace_u_origins(
            trace_points, trace_indices
        )
        u_min = u_origins.min()
        u_max = (u_origins + segment_lengths).max()

    ry0 = np.maximum(0.0, np.maximum(u_min - u, u - u_max))
    return ry0.reshape(np.shape(point)[:-1])


IsSource = Plane | Fault | Point


def sources_as_geojson_features(sources: Sequence[IsSource]) -> str:
    """Convert a list of sources to a GeoJSON FeatureCollection.

    Parameters
    ----------
    sources : Sequence[IsSource]
            The sources to convert.

    Returns
    -------
    str
            The GeoJSON FeatureCollection representation of the sources.
    """
    geometries = [json.loads(source.geojson) for source in sources]
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": geometry,
                    "properties": {"id": i},
                }
                for i, geometry in enumerate(geometries)
            ],
        }
    )


class CoordinateBounds(NamedTuple):
    """A class representing the coordinate bounds of a source."""

    min_strike: float
    """float: Minimum normalised strike coordinate, in the range of [0, 1]."""
    min_dip: float
    """float: Minimum normalised dip coordinate, in the range of [0, 1]."""
    max_strike: float
    """float: Maximum normalised strike coordinate, in the range of [0, 1]."""
    max_dip: float
    """float: Maximum normalised dip coordinate, in the range of [0, 1]."""


DEFAULT_BOUNDS = CoordinateBounds(min_strike=0, min_dip=0, max_strike=1, max_dip=1)


def closest_point_between_sources(
    source_a: IsSource,
    source_b: IsSource,
    source_a_coordinate_bounds: CoordinateBounds = DEFAULT_BOUNDS,
    source_b_coordinate_bounds: CoordinateBounds = DEFAULT_BOUNDS,
    seed_points: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the closest point between two sources that have local coordinates.

    The distance between two multi-plane faults is not convex in their
    fault coordinates, so a local optimiser can stop at a local minimum.
    The optimiser is therefore run from the closest pair on a coarse grid of
    points on each source and from the midpoints, and the closer of the two
    results is returned.

    Parameters
    ----------
    source_a : IsSource
        The first source. Must have a two-dimensional fault coordinate system.
    source_b : IsSource
        The second source. Must have a two-dimensional fault coordinate system.
    source_a_coordinate_bounds : CoordinateBounds, optional
        The coordinate bounds of the first source. Default is unconstrained.
    source_b_coordinate_bounds : CoordinateBounds, optional
        The coordinate bounds of the second source. Default is unconstrained.
    seed_points : int, optional
        Number of grid points along strike and along dip on each source
        from which the starting point is chosen.

    Raises
    ------
    ValueError
        Raised when we are unable to converge on the closest points between
        sources, or when the sources do not have the same CRS.

    Returns
    -------
    source_a_coordinates : np.ndarray
        The source-local coordinates of the closest point on source a.
    source_b_coordinates : np.ndarray
        The source-local coordinates of the closest point on source b.
    """
    crs = _check_same_crs(source_a, source_b)

    def fault_coordinate_distance(
        fault_coordinates: np.ndarray,
    ) -> float:  # numpydoc ignore=GL08
        source_a_global_coordinates = (
            source_a.fault_coordinates_to_wgs_depth_coordinates(fault_coordinates[:2])
        )
        source_b_global_coordinates = (
            source_b.fault_coordinates_to_wgs_depth_coordinates(fault_coordinates[2:])
        )
        return _wgs_depth_to_projected(
            source_a_global_coordinates, crs
        ) - _wgs_depth_to_projected(source_b_global_coordinates, crs)

    # We could use the named accessor here, but this method works with
    # both namedtuples or regular tuples, in case those are passed by
    # mistake.
    min_bounds = list(source_a_coordinate_bounds[:2]) + list(
        source_b_coordinate_bounds[:2]
    )
    max_bounds = list(source_a_coordinate_bounds[2:]) + list(
        source_b_coordinate_bounds[2:]
    )

    def seed_grid(bounds: CoordinateBounds) -> np.ndarray:  # numpydoc ignore=GL08
        # The midpoint comes first, so that where several seeds are equally
        # close (e.g. coincident sources) the start is the midpoint, as in
        # earlier versions.
        midpoint = [
            (bounds.min_strike + bounds.max_strike) / 2,
            (bounds.min_dip + bounds.max_dip) / 2,
        ]
        if seed_points <= 1:
            return np.array([midpoint])
        strike = np.linspace(bounds.min_strike, bounds.max_strike, seed_points)
        dip = np.linspace(bounds.min_dip, bounds.max_dip, seed_points)
        return np.array([midpoint, *([s, d] for s in strike for d in dip)])

    seeds_a = seed_grid(CoordinateBounds(*source_a_coordinate_bounds))
    seeds_b = seed_grid(CoordinateBounds(*source_b_coordinate_bounds))
    projected_a = _wgs_depth_to_projected(
        np.array(
            [source_a.fault_coordinates_to_wgs_depth_coordinates(p) for p in seeds_a]
        ),
        crs,
    )
    projected_b = _wgs_depth_to_projected(
        np.array(
            [source_b.fault_coordinates_to_wgs_depth_coordinates(p) for p in seeds_b]
        ),
        crs,
    )
    separation = np.linalg.norm(
        projected_a[:, None, :] - projected_b[None, :, :], axis=-1
    )
    seed_a, seed_b = np.unravel_index(np.argmin(separation), separation.shape)

    # The optimiser is run from the closest seed pair and from the midpoints
    # (the first seed of each grid), and the closer result is kept. The
    # closest seed pair often lies on an edge of a source, and started there
    # the optimiser can stall (Cape Foulwind 1 to Hohonu: South in the NZ
    # NSHM 2022 gives 15.44 km from the edge seed and 14.49 km from the
    # midpoints), so the midpoint start ensures the result is never further
    # than the earlier midpoint-only search.
    starts = [(seed_a, seed_b)] + ([(0, 0)] if (seed_a, seed_b) != (0, 0) else [])
    res = min(
        (
            sp.optimize.least_squares(
                fault_coordinate_distance,
                np.array([*seeds_a[start_a], *seeds_b[start_b]]),
                bounds=(min_bounds, max_bounds),
                gtol=1e-5,
                ftol=1e-5,
                xtol=1e-5,
            )
            for start_a, start_b in starts
        ),
        key=lambda result: result.cost,
    )

    if not res.success and res.status != 0:
        raise ValueError(
            f"Optimisation failed to converge for provided sources: {res.message} with x = {res.x}"
        )
    return res.x[:2], res.x[2:]


def closest_points_beneath(
    source_a: IsSource, source_b: IsSource, min_depth: float
) -> tuple[np.ndarray, np.ndarray]:
    """Find the closest points between two sources beneath a minimum depth.

    Parameters
    ----------
    source_a : fault or plane
        The first source.
    source_b : fault or plane
        The second source.
    min_depth : float
        The minimum depth to compare between the faults, in kilometres.

    Returns
    -------
    source_a_coordinates : np.ndarray
        The source-local coordinates of the closest point on source a.
    source_b_coordinates : np.ndarray
        The source-local coordinates of the closest point on source b.

    Raises
    ------
    ValueError
        If `min_depth` is below the bottom depth of either `source_a` or
        `source_b`, or the sources do not have the same CRS.
    """

    min_depth *= _KM_TO_M

    if min_depth >= min(source_a.bottom_m, source_b.bottom_m):
        raise ValueError(
            "The specified minimum depth exceeds the bottom depth of at least one of the sources "
            f"{min_depth=}m {source_a.bottom_m=}m {source_b.bottom_m=}m."
        )

    # The minimum dip coordinate is found via similar triangles.
    dip_coordinate_a = np.clip(
        (min_depth - source_a.top_m) / (source_a.bottom_m - source_a.top_m),
        0,
        0.99,
    )
    dip_coordinate_b = np.clip(
        (min_depth - source_b.top_m) / (source_b.bottom_m - source_b.top_m),
        0,
        0.99,
    )

    source_a_coordinate_bounds = CoordinateBounds(
        min_strike=0, max_strike=1, min_dip=dip_coordinate_a, max_dip=1
    )
    source_b_coordinate_bounds = CoordinateBounds(
        min_strike=0, max_strike=1, min_dip=dip_coordinate_b, max_dip=1
    )
    return closest_point_between_sources(
        source_a, source_b, source_a_coordinate_bounds, source_b_coordinate_bounds
    )


def absorb_planes(plane: Plane, other: Plane) -> Plane:
    """Return a plane containing the left-most and right-most corners of two planes.

    Parameters
    ----------
    plane : Plane
        The first plane.
    other : Plane
        The second plane.

    Returns
    -------
    Plane
        A plane containing the left-most and right-most corners of the two planes.

    Raises
    ------
    ValueError
        If the planes do not have the same CRS.
    """
    crs = _check_same_crs(plane, other)
    return Plane(np.vstack((plane.bounds[[0, -1]], other.bounds[[1, 2]])), crs=crs)


def simplify_fault(fault: Fault, length_tolerance: float) -> Fault:
    """Simplify a fault geometry to remove all segments with length less than a tolerance.

    Parameters
    ----------
    fault : Fault
        The fault to simplify
    length_tolerance : float
        The tolerated length (in km). The returned fault will have no
        segments with length less than this value.


    Returns
    -------
    Fault
        The simplified fault geometry.
    """
    planes = copy.deepcopy(fault.planes)
    if len(planes) == 1:
        return Fault(planes)

    while len(planes) > 1:
        lengths = [plane.length for plane in planes]
        if all(
            length > length_tolerance or np.isclose(length, length_tolerance)
            for length in lengths
        ):
            break

        min_length_index = np.argmin(lengths)
        if min_length_index == len(planes) - 1:
            plane = planes.pop()
            other = planes.pop()
            planes.append(absorb_planes(other, plane))
        elif min_length_index == 0:
            other = planes.pop(1)
            plane = planes.pop(0)
            planes.insert(0, absorb_planes(plane, other))
        else:
            left = planes[min_length_index - 1]
            right = planes[min_length_index + 1]
            plane = planes[min_length_index]
            # Test which plane to absorb into by total deviation.
            # Calculated by finding the perpendicular distance between
            # the vertex that would disappear and the new edge that
            # would replace it.
            if geo.point_to_segment_distance(
                plane.bounds[0], plane.bounds[1], left.bounds[0]
            ) < geo.point_to_segment_distance(
                plane.bounds[1], plane.bounds[0], right.bounds[1]
            ):
                planes = (
                    planes[: min_length_index - 1]
                    + [absorb_planes(left, plane)]
                    + planes[min_length_index + 1 :]
                )
            else:
                planes = (
                    planes[:min_length_index]
                    + [absorb_planes(plane, right)]
                    + planes[min_length_index + 2 :]
                )

    return Fault(planes)
