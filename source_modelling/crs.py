"""Coordinate reference system (CRS) utilities for seismic sources.

This module holds the conversions between WGS84 (lat, lon) coordinates and
the projected CRS of a source, and between grid and true bearings. The rest
of the package uses these functions in place of ``qcore.coordinates`` so
that sources may be in any projected CRS, not only NZTM.

Conventions
-----------
Axis order
    Projected coordinates are (easting, northing[, depth]), the
    traditional GIS (x, y) order, whatever axis order the CRS definition
    declares (pyproj is always called with ``always_xy=True``). WGS84
    coordinates are (lat, lon[, depth]), the order the rest of the package
    uses.
Units
    Easting and northing are in the units of the CRS (metres for every CRS
    this package is used with). Latitude and longitude are in degrees.
    Depth is in metres, positive down, and passes through every conversion
    unchanged. Bearings and convergences are in degrees.
Grid and true bearings
    A *grid* bearing is measured clockwise from grid north, the direction
    of the northing axis of the projected CRS. A *true* bearing is measured
    clockwise from true (geodetic) north at a point, the direction of the
    meridian through that point; it is the WGS84 ellipsoidal azimuth.
Convergence
    The grid (meridian) convergence at a point is the true bearing of grid
    north at that point, as returned by
    :meth:`pyproj.Proj.get_factors` (``meridian_convergence``). So

    ``true bearing = grid bearing + convergence``.

    For a transverse Mercator CRS it is zero on the central meridian, and
    positive east of it in the northern hemisphere and negative east of it
    in the southern hemisphere (for example about -1.3 degrees at 175E,
    41S in NZTM).

A source CRS must be projected: :func:`validate_crs` rejects a geographic
CRS. Choose one with little scale distortion over the region of interest
(for example the local UTM zone), because lengths, areas and distances are
measured in it.
"""

import functools
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pyproj

DEFAULT_CRS = pyproj.CRS.from_epsg(2193)
"""pyproj.CRS: The default projected CRS of a source (EPSG:2193, NZTM2000)."""

_WGS84 = pyproj.CRS.from_epsg(4326)


class HasCRS(Protocol):
    """An object with a projected CRS, such as a source."""

    @property
    def crs(self) -> pyproj.CRS:
        """pyproj.CRS: The projected CRS."""
        ...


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


def transformers(
    crs: pyproj.CRS,
) -> tuple[pyproj.Transformer, pyproj.Transformer]:
    """Return the (WGS84 to ``crs``, ``crs`` to WGS84) transformers for a CRS.

    The transformers are cached per CRS, because building one is far
    slower than using one and some functions (for example
    :func:`source_modelling.sources.closest_point_between_sources`)
    convert coordinates inside an optimisation loop. Both use
    ``always_xy=True``, so they take and return (lon, lat) and
    (easting, northing).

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
    # about 30 ns. Two equal CRSs written differently get separate entries.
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
    # Keyed on ``crs.srs`` for the same reason as transformers.
    return _proj_for_srs(crs.srs)


def validate_crs(crs: pyproj.CRS | str | int) -> pyproj.CRS:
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


def check_same_crs(*objects: HasCRS) -> pyproj.CRS:
    """Check that every object (for example every source) has the same CRS.

    Parameters
    ----------
    *objects : HasCRS
        The objects to check. At least one is required.

    Returns
    -------
    pyproj.CRS
        The common CRS.

    Raises
    ------
    ValueError
        If the objects do not all have the same CRS.
    """
    crs = objects[0].crs
    for other in objects[1:]:
        if other.crs is not crs and other.crs != crs:
            raise ValueError(
                "Sources must have the same CRS, got"
                f" {crs.name!r} and {other.crs.name!r}."
            )
    return crs


def wgs_depth_to_projected(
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
    >>> wgs_depth_to_projected(np.array([-43.5320, 172.6366])).round(1)
    array([1570636.7, 5180040.6])
    """
    wgs_depth_coordinates = np.asarray(wgs_depth_coordinates, dtype=np.float64)
    to_projected, _ = transformers(crs)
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


def projected_to_wgs_depth(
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
    >>> projected_to_wgs_depth(np.array([1570636.7, 5180040.6])).round(4)
    array([-43.532 , 172.6366])
    """
    projected_coordinates = np.asarray(projected_coordinates, dtype=np.float64)
    _, to_wgs84 = transformers(crs)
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


def grid_bearing(direction: npt.ArrayLike) -> float:
    """Return the grid bearing of an (easting, northing[, depth]) direction.

    Parameters
    ----------
    direction : npt.ArrayLike
        The direction vector in a projected CRS. Only the first two
        components are used.

    Returns
    -------
    float
        The bearing clockwise from grid north, in degrees, in [0, 360).

    Examples
    --------
    >>> grid_bearing([1.0, 0.0])
    90.0
    """
    direction = np.asarray(direction, dtype=np.float64)
    bearing = float(np.degrees(np.arctan2(direction[0], direction[1])) % 360)
    return 0.0 if bearing == 360.0 else bearing


def grid_convergence(lat_lon: npt.ArrayLike, crs: pyproj.CRS = DEFAULT_CRS) -> float:
    """Return the grid (meridian) convergence of a CRS at a point.

    Parameters
    ----------
    lat_lon : npt.ArrayLike
        The point, in (lat, lon[, depth]) order.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    float
        The true bearing of grid north at ``lat_lon`` (degrees): the angle
        to add to a grid bearing to obtain the true bearing.

    Raises
    ------
    ValueError
        If the CRS has no convergence at the point, because the point is
        outside the area the CRS can project.
    """
    lat_lon = np.asarray(lat_lon, dtype=np.float64)
    factors = _proj(crs).get_factors(float(lat_lon[1]), float(lat_lon[0]))
    convergence = float(factors.meridian_convergence)
    if not np.isfinite(convergence):
        raise ValueError(
            f"{crs.name!r} has no grid convergence at latitude {lat_lon[0]},"
            f" longitude {lat_lon[1]}: the point is outside the area the CRS"
            " can project. Use a CRS that covers the point."
        )
    return convergence


def grid_to_true_bearing(
    lat_lon: npt.ArrayLike, grid_bearing: float, crs: pyproj.CRS = DEFAULT_CRS
) -> float:
    """Convert a grid bearing at a point to a true (geodetic) bearing.

    Parameters
    ----------
    lat_lon : npt.ArrayLike
        The point, in (lat, lon[, depth]) order.
    grid_bearing : float
        Bearing clockwise from grid north (degrees).
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    float
        Bearing clockwise from true north (degrees), in [0, 360).

    Raises
    ------
    ValueError
        If the CRS has no convergence at the point (see
        :func:`grid_convergence`).
    """
    return float((grid_bearing + grid_convergence(lat_lon, crs)) % 360)


def true_to_grid_bearing(
    lat_lon: npt.ArrayLike, true_bearing: float, crs: pyproj.CRS = DEFAULT_CRS
) -> float:
    """Convert a true (geodetic) bearing at a point to a grid bearing.

    Parameters
    ----------
    lat_lon : npt.ArrayLike
        The point, in (lat, lon[, depth]) order.
    true_bearing : float
        Bearing clockwise from true north (degrees).
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    float
        Bearing clockwise from grid north (degrees), in [0, 360).

    Raises
    ------
    ValueError
        If the CRS has no convergence at the point (see
        :func:`grid_convergence`).
    """
    return float((true_bearing - grid_convergence(lat_lon, crs)) % 360)


def wrap_longitude(lon: float, start: float) -> float:
    """Wrap a longitude into the 360 degrees from ``start``.

    Querying a geographic grid at ``wrap_longitude(lon, grid_lon[0])``
    works whatever the longitude convention of the grid and of ``lon``.

    Parameters
    ----------
    lon : float
        Longitude in degrees, in any convention.
    start : float
        Start of the range in degrees.

    Returns
    -------
    float
        The longitude in degrees, in ``[start, start + 360)``.

    Examples
    --------
    >>> wrap_longitude(-170.0, start=0.0)
    190.0
    >>> wrap_longitude(190.0, start=-180.0)
    -170.0
    """
    return start + (lon - start) % 360.0
