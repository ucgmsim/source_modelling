"""
Stoch file handling module.

This module provides functionality for reading and working with
stochastic slip models, which are down-sampled slip models used for
high frequency inputs in seismic modelling. It includes classes for
representing stochastic planes and associated metadata. See the
wiki[0]_ for a description of the stoch file format.

A stoch file stores WGS84 latitudes and longitudes and true (geodetic)
strikes, but no projected CRS. ``StochFile.planes`` and
``StochFile.patch_centres`` are built in the projected CRS ``StochFile.crs``,
EPSG:2193 (NZTM) unless another is passed to ``StochFile.from_file``. Use a
CRS with little scale distortion over the rupture, for example the local UTM
zone outside New Zealand. See :mod:`source_modelling.crs` for the
conventions.

References
----------
.. [0] https://wiki.canterbury.ac.nz/display/QuakeCore/File+Formats+Used+In+Ground+Motion+Simulation#FileFormatsUsedInGroundMotionSimulation-Stochformat
"""

import dataclasses
from pathlib import Path
from typing import IO, NamedTuple, Self, TextIO, cast

import numpy as np
import pyproj
from numpy.typing import NDArray

from source_modelling import parse_utils
from source_modelling.crs import (
    DEFAULT_CRS,
    true_to_grid_bearing,
    validate_crs,
    wgs_depth_to_projected,
)
from source_modelling.sources import Plane

# Type aliases for NumPy arrays with specific shapes and dtypes
type FloatArray2D = NDArray[np.float32]  # 2D array of float32
type LatLonArray = NDArray[np.float64]  # Array for latitude/longitude
type CoordinateArray = NDArray[np.float64]  # Array for coordinates


class StochHeader(NamedTuple):
    """
    Named tuple containing header information for stochastic plane models.
    """

    longitude: float
    """Longitude of the midpoint of the plane's top edge."""
    latitude: float
    """Latitude of the midpoint of the plane's top edge."""
    nx: int
    """Number of grid points in the x-direction."""
    ny: int
    """Number of grid points in the y-direction."""
    dx: float
    """Grid spacing in the strike-direction (km)."""
    dy: float
    """Grid spacing in the dip-direction (km)."""
    strike: int
    """Strike angle of the fault plane (degrees)."""
    dip: int
    """Dip angle of the fault plane (degrees)."""
    average_rake: int
    """Average rake angle for the slip on the fault plane (degrees)."""
    dtop: float
    """Depth to the top of the fault plane (km)."""
    shypo: float
    """Along-strike distance to the hypocentre (km) from top centre."""
    dhypo: float
    """Down-dip distance to the hypocentre (km)."""


class StochPlane(NamedTuple):
    """
    Named tuple representing a stochastic slip plane with its properties.
    """

    header: StochHeader
    """Metadata for the stochastic plane."""
    slip: FloatArray2D
    """2D array of slip values with shape (ny, nx)."""
    rise: FloatArray2D
    """2D array of rise time values with shape (ny, nx)."""
    trup: FloatArray2D
    """2D array of rupture time values with shape (ny, nx)."""


def _read_stoch_header(handle: TextIO) -> StochHeader:
    """
    Read the header information from a stochastic file.

    Parameters
    ----------
    handle : TextIO
        Text file handle positioned at the start of header information.

    Returns
    -------
    StochHeader
        Named tuple containing the parsed header information.
    """
    longitude = parse_utils.read_float(handle, "longitude")
    latitude = parse_utils.read_float(handle, "latitude")
    nx = parse_utils.read_int(handle, "nx")
    ny = parse_utils.read_int(handle, "ny")
    dx = parse_utils.read_float(handle, "dx")
    dy = parse_utils.read_float(handle, "dy")
    strike = parse_utils.read_int(handle, "strike")
    dip = parse_utils.read_int(handle, "dip")
    average_rake = parse_utils.read_int(handle, "average_rake")
    dtop = parse_utils.read_float(handle, "dtop")
    shypo = parse_utils.read_float(handle, "shypo")
    dhypo = parse_utils.read_float(handle, "dhypo")
    return StochHeader(
        longitude,
        latitude,
        nx,
        ny,
        dx,
        dy,
        strike,
        dip,
        average_rake,
        dtop,
        shypo,
        dhypo,
    )


def _read_array(handle: TextIO, header: StochHeader, label: str) -> FloatArray2D:
    """
    Read a single (ny, nx) data array of a stochastic plane.

    Parameters
    ----------
    handle : TextIO
        Text file handle positioned at the start of the array.
    header : StochHeader
        Header of the plane, giving the array dimensions.
    label : str
        Name of the array being read, used in error messages.

    Returns
    -------
    FloatArray2D
        The array, with shape (ny, nx).

    Raises
    ------
    parse_utils.ParseError
        If fewer than nx * ny values could be read.
    """
    n = header.nx * header.ny
    array = np.fromfile(handle, dtype=np.float32, sep=" ", count=n)
    if array.size != n:
        raise parse_utils.ParseError(
            f"Expected {n} values for {label}, got {array.size}"
        )
    return cast(FloatArray2D, array.reshape((header.ny, header.nx)))


def _read_stoch_plane(handle: TextIO) -> StochPlane:
    """
    Read a complete stochastic plane from a file.

    Parameters
    ----------
    handle : TextIO
        Text file handle positioned at the start of a plane definition.

    Returns
    -------
    StochPlane
        Named tuple containing the plane's header and data arrays (slip, rise, trup).
    """
    header = _read_stoch_header(handle)
    slip = _read_array(handle, header, "slip")
    rise = _read_array(handle, header, "rise")
    trup = _read_array(handle, header, "trup")

    return StochPlane(header, slip, rise, trup)


def _plane_from_header(header: StochHeader, crs: pyproj.CRS) -> Plane:
    """Build the plane a stoch header describes, anchored at its top-centre.

    Parameters
    ----------
    header : StochHeader
        The stoch plane header.
    crs : pyproj.CRS
        The projected CRS of the plane.

    Returns
    -------
    Plane
        The plane spanning ``nx * dx`` along strike, centred on the header's
        (latitude, longitude), and ``ny * dy`` down dip from ``dtop``.
    """
    length = header.dx * header.nx
    width = header.dy * header.ny
    top_centre = np.array([header.latitude, header.longitude])
    # The header strike is a true bearing; convert it to a grid bearing with
    # the convergence at the header point.
    strike_grid = true_to_grid_bearing(top_centre, header.strike, crs)
    strike_rad = np.radians(strike_grid)
    # Projected coordinates are (easting, northing), in metres.
    half_trace = 1000 * length / 2 * np.array([np.sin(strike_rad), np.cos(strike_rad)])
    top_centre_projected = wgs_depth_to_projected(top_centre, crs)
    vertical = np.isclose(header.dip, 90)
    return Plane.from_projected_trace(
        np.vstack(
            [top_centre_projected - half_trace, top_centre_projected + half_trace]
        ),
        dtop=header.dtop,
        dbottom=header.dtop + width * np.sin(np.radians(header.dip)),
        dip=header.dip,
        dip_dir_grid=0.0 if vertical else (strike_grid + 90) % 360,
        crs=crs,
    )


@dataclasses.dataclass
class StochFile:
    """
    Class for reading and accessing stochastic slip model files.

    This class handles the parsing of stochastic slip model files and provides
    access to the contained planes and their properties.

    Examples
    --------
    >>> # Assuming 'stoch_model.stoch' exists with valid stochastic slip model data
    >>> stoch_file = StochFile.from_file('stoch_model.stoch')
    >>> planes = stoch_file.planes
    >>> slips = stoch_file.slip
    >>> rise_times = stoch_file.rise
    >>> rupture_times = stoch_file.trup
    >>> patch_centers = stoch_file.patch_centres
    >>> print(f"Number of planes: {len(planes)}")
    >>> if len(slips) > 0:
    ...     print(f"Slip array shape for the first plane: {slips[0].shape}")
    """

    data: list[StochPlane]
    """list[StochPlane]: The planes contained in this stoch file."""

    crs: pyproj.CRS = DEFAULT_CRS
    """pyproj.CRS: The projected CRS of ``planes`` and ``patch_centres``.

    The stoch format does not record a CRS, so it is set by ``from_file``
    or here. It is not written to disk.
    """

    def __post_init__(self) -> None:
        """Check that the CRS is a projected CRS.

        Raises
        ------
        ValueError
            If ``crs`` is not a projected CRS.
        """
        self.crs = validate_crs(self.crs)

    @classmethod
    def from_file(cls, filename: Path, *, crs: pyproj.CRS = DEFAULT_CRS) -> Self:
        """
        Initialise a StochFile instance by reading data from the specified file.

        Parameters
        ----------
        filename : Path
            Path to the stochastic slip model file.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the planes and patch centres. The stoch
            format does not record one.

        Returns
        -------
        StochFile
            The stoch file parsed from the filename.

        Raises
        ------
        parse_utils.ParseError
            If the number of planes specified in the file is not a positive
            integer, or if the file contains truncated or malformed data.
        ValueError
            If ``crs`` is not a projected CRS.
        """
        filename = Path(filename)
        with open(filename, "r") as handle:
            n_planes = parse_utils.read_int(handle, "n_planes")
            if n_planes <= 0:
                raise parse_utils.ParseError(
                    f"Expected positive integer number of planes, received: {n_planes}."
                )
            planes = [_read_stoch_plane(handle) for _ in range(n_planes)]
            return cls(planes, crs=crs)

    def dump(self, handle: IO[str]) -> None:
        """Write a stoch file to a file-like object.

        Parameters
        ----------
        handle : File-like object
          The object to write the stoch file output to.
        """
        if not self.data:
            raise ValueError("Cannot dump empty stoch file")
        handle.write(f"{len(self.data)}\n")
        for plane in self.data:
            header = plane.header
            handle.write(
                f"{header.longitude:10.4f} {header.latitude:10.4f} {header.nx:5d} {header.ny:5d} {header.dx:8.2f} {header.dy:8.2f}\n"
            )
            handle.write(
                f"{header.strike:4.0f} {header.dip:4.0f} {header.average_rake:4.0f} {header.dtop:8.2f} {header.shypo:8.2f} {header.dhypo:8.2f}\n"
            )
            np.savetxt(
                handle,
                np.vstack((plane.slip, plane.rise, plane.trup)),
                fmt="%13.5e",
                delimiter="",
            )

    @property
    def planes(self) -> list[Plane]:
        """
        Get a list of Plane objects for the stoch file.

        The header's (longitude, latitude) is the midpoint of the plane's top
        edge, not its centroid: the grid runs ``nx * dx`` along strike centred
        on that point, and ``ny * dy`` down dip from ``dtop``. This is how
        hb_high places the subfaults.

        Returns
        -------
        list[Plane]
            List of Plane objects representing the fault planes in the stochastic model.

        Examples
        --------
        >>> stoch_file = StochFile.from_file('stoch_model.stoch')
        >>> planes = stoch_file.planes
        >>> print(f"Number of planes: {len(planes)}")
        """
        return [_plane_from_header(plane.header, self.crs) for plane in self.data]

    @property
    def slip(self) -> list[FloatArray2D]:
        """
        Get a list of slip arrays for all planes.

        Returns
        -------
        list[FloatArray2D]
            List of 2D numpy arrays containing slip values for each plane.

        Examples
        --------
        >>> stoch_file = StochFile('stoch_model.stoch')
        >>> slips = stoch_file.slip
        >>> if len(slips) > 0:
        ...     print(f"Slip array shape for the first plane: {slips[0].shape}")
        """
        return [plane.slip for plane in self.data]

    @property
    def patch_centres(self) -> list[CoordinateArray]:
        """Get a numpy array of the patch centres for each plane.

        Returns
        -------
        list[CoordinateArray]
            List of 2D numpy arrays containing the patch centres for each plane.

        Examples
        --------
        >>> stoch_file = StochFile('stoch_model.stoch')
        >>> patch_centers = stoch_file.patch_centres
        >>> if len(patch_centers) > 0:
        ...     print(f"Patch centers array shape for the first plane: {patch_centers[0].shape}")
        """
        return [
            cast(
                CoordinateArray,
                plane.patch_centres(
                    plane_description.header.nx, plane_description.header.ny
                ),
            )
            for plane_description, plane in zip(self.data, self.planes)
        ]

    @property
    def rise(self) -> list[FloatArray2D]:
        """
        Get a list of rise time arrays for all planes.

        Returns
        -------
        list[FloatArray2D]
            List of 2D numpy arrays containing rise time values for each plane.

        Examples
        --------
        >>> stoch_file = StochFile('stoch_model.stoch')
        >>> rise_times = stoch_file.rise
        >>> if len(rise_times) > 0:
        ...     print(f"Rise time array shape for the first plane: {rise_times[0].shape}")
        """
        return [plane.rise for plane in self.data]

    @property
    def trup(self) -> list[FloatArray2D]:
        """
        Get a list of rupture time arrays for all planes.

        Returns
        -------
        list[FloatArray2D]
            List of 2D numpy arrays containing rupture time values for each plane.

        Examples
        --------
        >>> stoch_file = StochFile('stoch_model.stoch')
        >>> rupture_times = stoch_file.trup
        >>> if len(rupture_times) > 0:
        ...     print(f"Rupture time array shape for the first plane: {rupture_times[0].shape}")
        """
        return [plane.trup for plane in self.data]
