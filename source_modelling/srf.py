"""Module for handling SRF (Standard Rupture Format) files.

This module provides classes and functions for reading and writing SRF files,
as well as representing their contents.
See https://wiki.canterbury.ac.nz/display/QuakeCore/File+Formats+Used+On+GM
for details on the SRF format.

**Why not qcore.srf?**

You might use this module instead of the `qcore.srf` module because:

1. The `qcore.srf` module does not support writing SRF files.

2. Exposing SRF points as a pandas dataframe allows manipulation of
   the points using efficient vectorised operations. We use this in
   rupture propagation to delay ruptures by adding to the `tinit` column.

3. There is better documentation for the new module than the old one.

You should use `qcore.srf` if you do not eventually intend to read all
points of the SRF file (it is memory efficient), or you are working
with code that already uses `qcore.srf`.

Classes: ``SrfFile`` (representation of an SRF file).

Functions: ``read_srf`` (read an SRF file into memory), ``write_srf`` (write an SRF
object to a filepath).

**Coordinate reference system**

An SRF file stores WGS84 latitudes and longitudes, and true (geodetic)
strikes, but no projected CRS. ``SrfFile.planes`` and ``SrfFile.geometry``
are in a projected CRS, the ``crs`` of the ``SrfFile``. It is EPSG:2193
(NZTM) unless you pass another to ``read_srf`` (or ``SrfFile.from_file``,
``SrfFile.from_hdf5``, or the ``SrfFile`` constructor). Use a CRS with
little scale distortion over the rupture, for example the local UTM zone
outside New Zealand. See :mod:`source_modelling.crs` for the conventions.

Examples
--------
>>> srf_file = srf.read_srf('/path/to/srf')
>>> srf_file.points['tinit'].max() # get the last time any point in the SRF ruptures
>>> srf_file.points['tinit'] += 1 # delay all points by one second
>>> crs.wgs_depth_to_projected(srf_file.header[['elat', 'elon']].to_numpy(), srf_file.crs)
#   ^ get the (easting, northing) of all the fault plane centres in the SRF's CRS
# etc...
>>> chile_srf = srf.read_srf('/path/to/chile.srf', crs=pyproj.CRS.from_epsg(32719))
#   ^ planes and geometry in UTM zone 19S
>>> srf.write_srf('/path/to/srf', srf_file)
"""

import dataclasses
import mmap
from collections.abc import Buffer, Sequence
from pathlib import Path
from types import ModuleType
from typing import Self

import numpy as np
import pandas as pd
import pyproj
import scipy as sp
import shapely
import xarray as xr

from source_modelling import parse_utils, srf_parser
from source_modelling.crs import (
    DEFAULT_CRS,
    true_to_grid_bearing,
    validate_crs,
    wgs_depth_to_projected,
)
from source_modelling.sources import Plane

SW4_PLANE_DTYPE = np.dtype(
    [
        ("ELON", "f4"),
        ("ELAT", "f4"),
        ("NSTK", "i4"),
        ("NDIP", "i4"),
        ("LEN", "f4"),
        ("WID", "f4"),
        ("STK", "f4"),
        ("DIP", "f4"),
        ("DTOP", "f4"),
        ("SHYP", "f4"),
        ("DHYP", "f4"),
    ]
)

SW4_POINTS_DTYPE = np.dtype(
    [
        ("LON", "f4"),
        ("LAT", "f4"),
        ("DEP", "f4"),
        ("STK", "f4"),
        ("DIP", "f4"),
        ("AREA", "f4"),
        ("TINIT", "f4"),
        ("DT", "f4"),
        ("VS", "f4"),
        ("DEN", "f4"),
        ("RAKE", "f4"),
        ("SLIP1", "f4"),
        ("NT1", "i4"),
        ("SLIP2", "f4"),
        ("NT2", "i4"),
        ("SLIP3", "f4"),
        ("NT3", "i4"),
    ]
)

_SW4_POINTS_EXTERNAL_FIELDS = {"VS", "DEN", "NT1", "SLIP2", "NT2", "SLIP3", "NT3"}


def _import_hdf5() -> ModuleType:
    """Import the optional HDF5 dependencies.

    h5py and h5netcdf are imported here rather than at module level so
    the rest of the srf module may be used without them installed.

    Returns
    -------
    ModuleType
        The h5py module.

    Raises
    ------
    ImportError
        If h5py or h5netcdf is not installed.
    """
    try:
        import h5netcdf  # noqa: F401 (xarray loads it via engine="h5netcdf")
        import h5py
    except ImportError as e:
        e.add_note(
            "HDF5 support can be installed using the optional dependency group hdf5, pip install source-modelling[hdf5]."
        )
        raise
    return h5py


class Segments(Sequence):
    """A read-only view for SRF segments.

    Parameters
    ----------
    header : pd.DataFrame
        The header of the SRF file.
    points : pd.DataFrame
        The points of the SRF file.
    """

    def __init__(self, header: pd.DataFrame, points: pd.DataFrame) -> None:
        """Initialise the Segments object.

        Parameters
        ----------
        header : pd.DataFrame
            The header of the SRF file.
        points : pd.DataFrame
            The points of the SRF file.
        """
        self._header = header
        self._points = points

    # ty: slice overload missing to satisfy Sequence LSP; fix by adding
    # @overload stubs for int and slice once slice support is implemented.
    def __getitem__(self, index: int) -> pd.DataFrame:  # ty: ignore[invalid-method-override]
        """Get the nth segment in the SRF.

        Parameters
        ----------
        index : int
            The index of the segment.

        Returns
        -------
        pd.DataFrame
            The points of the nth segment in the SRF.
        """
        if not isinstance(index, int):
            # NOTE: We are not covering this in test coverage because
            # we intend to support slicing in the future.
            raise TypeError(
                "Segment index must an integer, not slice or tuple"
            )  # pragma: no cover
        n = len(self)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("segment index out of range")
        points_offset = (self._header["nstk"] * self._header["ndip"]).cumsum()
        if index == 0:
            return self._points.iloc[: points_offset.iloc[index]]
        return self._points.iloc[
            points_offset.iloc[index - 1] : points_offset.iloc[index]
        ]

    def __len__(self) -> int:
        """
        Returns
        -------
        int
            The number of segments in the SRF.
        """
        return len(self._header)


@dataclasses.dataclass
class SrfFile:
    """
    Representation of an SRF file.

    Attributes
    ----------
    version : str
        The version of this SrfFile
    header : pd.DataFrame
        A dataframe describing the planes (segments) in the SRF file.
        The columns of the header are:

        - elon: The centre longitude of the plane.
        - elat: The centre latitude of the plane.
        - nstk: The number of patches along strike for the plane.
        - ndip: The number of patches along dip for the plane.
        - len: The length of the plane (in km).
        - wid: The width of the plane (in km).
        - stk: The plane strike.
        - dip: The plane dip.
        - dtop: The top of the plane.
        - shyp: The hypocentre location in strike coordinates.
        - dhyp: The hypocentre location in dip coordinates.


    points : pd.DataFrame
        A dataframe of the points (subfaults) in the SRF file. The columns are:

        - lon: longitude of the patch.
        - lat: latitude of the patch.
        - dep: depth of the patch (in kilometres).
        - stk: local strike.
        - dip: local dip.
        - area: area of the patch (in cm^2).
        - tinit: initial rupture time for this patch (in seconds).
        - dt: the timestep for all slipt columns (in seconds).
        - vs: shear-wave velocity at the patch (in cm/s). Version 2.0 only.
        - den: density at the patch (in g/cm^3). Version 2.0 only.
        - rake: local rake.
        - slip: total slip (in cm).
        - rise: total rise time (in seconds), computed as nt * dt.

        The vs and den columns are only present when version is "2.0". The
        rise column is computed from the SRF and is not written to disk. See
        the linked documentation on the SRF format for more details.

    slipt1_array : csr_array
        A sparse array containing the slip rate (cm/s) for each point and at each
        timestep, where slipt1_array[i, j] is the slip rate for the ith patch at
        absolute time t = j * dt. The non-zero entries of row i start at column
        floor(tinit / dt), where tinit is the rupture initiation time of the ith patch.

    crs : pyproj.CRS, default EPSG:2193
        The projected CRS of ``planes`` and ``geometry``. The SRF format
        does not record a CRS, so it is set by the reader (``read_srf``,
        ``from_file`` or ``from_hdf5``) or here. It is not written to disk.

    References
    ----------
    SRF File Format Doc: https://wiki.canterbury.ac.nz/display/QuakeCore/File+Formats+Used+On+GM
    """

    version: str
    header: pd.DataFrame
    points: pd.DataFrame
    slipt1_array: sp.sparse.csr_array
    crs: pyproj.CRS = DEFAULT_CRS

    def __post_init__(self) -> None:
        """Check that the CRS is a projected CRS.

        Raises
        ------
        ValueError
            If ``crs`` is not a projected CRS.
        """
        self.crs = validate_crs(self.crs)

    @classmethod
    def from_file(
        cls, srf_ffp: Path | str | Buffer, *, crs: pyproj.CRS = DEFAULT_CRS
    ) -> Self:
        """Read an srf file from a filepath.

        Parameters
        ----------
        srf_ffp : Path | str | Buffer
            Either a path-like pointing to a file, or a buffer containing raw SRF bytes.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the planes and geometry of the SRF. The
            file does not record one.

        Returns
        -------
        Self
            The SRFFile instance for this path.
        """
        try:
            if isinstance(srf_ffp, (Path, str)):
                with (
                    open(srf_ffp, "rb") as f,
                    mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm,
                ):
                    # Windows doesn't have madvise
                    if hasattr(mm, "madvise"):
                        mm.madvise(mmap.MADV_SEQUENTIAL)
                    py_srf = srf_parser.parse_srf(mm)
            else:
                py_srf = srf_parser.parse_srf(srf_ffp)
        except ValueError as parse_error:
            raise parse_utils.ParseError(str(parse_error)) from parse_error

        version = "2.0" if py_srf.metadata.vs is not None else "1.0"

        headers = pd.DataFrame(
            [
                {
                    "elon": plane.elon,
                    "elat": plane.elat,
                    "nstk": plane.nstk,
                    "ndip": plane.ndip,
                    "len": plane.len,
                    "wid": plane.wid,
                    "stk": plane.stk,
                    "dip": plane.dip,
                    "dtop": plane.dtop,
                    "shyp": plane.shyp,
                    "dhyp": plane.dhyp,
                }
                for plane in py_srf.planes
            ]
        )
        headers["nstk"] = headers["nstk"].astype(int)
        headers["ndip"] = headers["ndip"].astype(int)

        metadata = py_srf.metadata
        points_data = {
            "lon": metadata.lon,
            "lat": metadata.lat,
            "dep": metadata.dep,
            "stk": metadata.stk,
            "dip": metadata.dip,
            "area": metadata.area,
            "tinit": metadata.tinit,
            "dt": metadata.dt,
        }
        if version == "2.0":
            points_data["vs"] = metadata.vs
            points_data["den"] = metadata.density
        points_data["rake"] = metadata.rake
        points_data["slip"] = metadata.slip1
        points_data["rise"] = metadata.rise
        points_df = pd.DataFrame(points_data)

        row_ptr = py_srf.slipt1.row_ptr
        data = py_srf.slipt1.data
        indices = py_srf.slipt1.indices

        n_timesteps = int(indices.max()) + 1 if len(indices) else 0
        slipt1_array = sp.sparse.csr_array(
            (data, indices, row_ptr), shape=(len(row_ptr) - 1, n_timesteps)
        )

        return cls(
            version,
            headers,
            points_df,
            slipt1_array,
            crs=crs,
        )

    def write_srf(self, srf_ffp: str | Path) -> None:
        """Write an SRFFile object to a file.

        Parameters
        ----------
        srf_ffp : str | Path
            The path to the output SRF.

        """

        planes = [
            srf_parser.PySrfPlane(
                elon=row["elon"],
                elat=row["elat"],
                nstk=int(row["nstk"]),
                ndip=int(row["ndip"]),
                len=row["len"],
                wid=row["wid"],
                stk=row["stk"],
                dip=row["dip"],
                dtop=row["dtop"],
                shyp=row["shyp"],
                dhyp=row["dhyp"],
            )
            for _, row in self.header.iterrows()
        ]

        metadata = srf_parser.PySrfMetadata(
            lon=self.points["lon"].to_numpy(dtype=np.float32),
            lat=self.points["lat"].to_numpy(dtype=np.float32),
            dep=self.points["dep"].to_numpy(dtype=np.float32),
            stk=self.points["stk"].to_numpy(dtype=np.float32),
            dip=self.points["dip"].to_numpy(dtype=np.float32),
            area=self.points["area"].to_numpy(dtype=np.float32),
            tinit=self.points["tinit"].to_numpy(dtype=np.float32),
            dt=self.points["dt"].to_numpy(dtype=np.float32),
            rake=self.points["rake"].to_numpy(dtype=np.float32),
            slip1=self.points["slip"].to_numpy(dtype=np.float32),
            rise=self.points["rise"].to_numpy(dtype=np.float32),
            vs=self.points["vs"].to_numpy(dtype=np.float32)
            if "vs" in self.points
            else None,
            density=self.points["den"].to_numpy(dtype=np.float32)
            if "den" in self.points
            else None,
        )

        slipt1 = srf_parser.PyCsrMatrix(
            row_ptr=self.slip.indptr.astype(np.uint64),
            indices=self.slip.indices.astype(np.uint64),
            data=self.slip.data.astype(np.float32),
        )

        py_srf_file = srf_parser.PySrfFile(planes, metadata, slipt1)
        srf_parser.write_srf(py_srf_file, str(srf_ffp))

    def write_sw4_hdf5(
        self,
        output_ffp: Path | str,
    ) -> None:
        """Write the SRF file in SW4's SRF-HDF5 format.

        Parameters
        ----------
        output_ffp : Path
            The path to the output HDF5 file.

        References
        ----------
        .. [1] Petersson, N.A. and B. Sjogreen (2017). SW4 v2.0.
           Computational Infrastructure of Geodynamics, Davis, CA.
           DOI: 10.5281/zenodo.1045297.
        .. [2] Petersson, N.A. and B. Sjogreen (2017). User's guide to
           SW4, version 2.0. Technical report LLNL-SM-741439, Lawrence
           Livermore National Laboratory, Livermore, CA.
           https://github.com/geodynamics/sw4/blob/master/doc/SW4_UsersGuide.pdf
        """
        h5py = _import_hdf5()
        plane_data = np.empty(len(self.header), dtype=SW4_PLANE_DTYPE)
        assert SW4_PLANE_DTYPE.names is not None
        for field in SW4_PLANE_DTYPE.names:
            plane_data[field] = self.header[field.lower()].values.astype(
                SW4_PLANE_DTYPE[field].type
            )

        # Build POINTS structured array
        points_data: np.ndarray = np.zeros(len(self.points), dtype=SW4_POINTS_DTYPE)
        assert SW4_POINTS_DTYPE.names is not None
        for field in SW4_POINTS_DTYPE.names:
            if field in _SW4_POINTS_EXTERNAL_FIELDS:
                continue
            points_data[field] = self.points[
                "slip" if field == "SLIP1" else field.lower()
            ].values.astype(SW4_POINTS_DTYPE[field].type)

        # SW4 reads NT1 contiguous samples per point, so write each row from
        # its first stored column to its last, filling unstored entries with 0.
        slipt1 = self.slipt1_array.copy()
        slipt1.sum_duplicates()  # sorts indices and merges duplicate entries
        row_nnz = np.diff(slipt1.indptr)
        non_empty = row_nnz > 0
        first_col = np.zeros(len(row_nnz), dtype=np.int64)
        last_col = np.full(len(row_nnz), -1, dtype=np.int64)
        first_col[non_empty] = slipt1.indices[slipt1.indptr[:-1][non_empty]]
        last_col[non_empty] = slipt1.indices[slipt1.indptr[1:][non_empty] - 1]
        nt1 = last_col - first_col + 1
        row_offset = np.concatenate(([0], np.cumsum(nt1)))
        sr1 = np.zeros(row_offset[-1], dtype=np.float32)
        rows = np.repeat(np.arange(len(row_nnz)), row_nnz)
        sr1[row_offset[rows] + slipt1.indices - first_col[rows]] = slipt1.data
        points_data["NT1"] = nt1.astype(np.int32)
        if (
            self.version == "2.0"
        ):  # vs/den are mandatory in 2.0; missing columns will fail loudly
            points_data["VS"] = self.points["vs"].to_numpy().astype(np.float32)
            points_data["DEN"] = self.points["den"].to_numpy().astype(np.float32)

        with h5py.File(output_ffp, "w") as h5file:
            h5file.attrs.create("VERSION", np.float32(self.version))
            h5file.attrs.create("PLANE", plane_data)
            h5file.create_dataset("POINTS", data=points_data)
            h5file.create_dataset("SR1", data=sr1)

    def write_hdf5(
        self, hdf5_ffp: Path, include_slip_time_function: bool = True
    ) -> None:
        """Write an SRFFile to disk in an HDF5 format using xarray's to_netcdf.

        Parameters
        ----------
        hdf5_ffp : Path
            The path to the HDF5 file to save to.
        include_slip_time_function : bool
            If True, include the slip time function in the HDF5
            output. Slower and outputs larger files.
        """
        _import_hdf5()
        self.to_xarray(include_slip_time_function=include_slip_time_function).to_netcdf(
            hdf5_ffp,
            engine="h5netcdf",
            encoding={
                # Apply compression to the 'data' variable of the sparse array
                "data": {"compression": "zlib", "complevel": 9},
                # Apply compression to the 'indices' variable of the sparse array
                "indices": {"compression": "zlib", "complevel": 9},
            }
            if include_slip_time_function
            else None,
        )

    @classmethod
    def from_hdf5(cls, hdf5_ffp: Path, *, crs: pyproj.CRS = DEFAULT_CRS) -> Self:
        """
        Reads an SRFFile object from an HDF5 file.

        Parameters
        ----------
        hdf5_ffp : Path
            The file path to the HDF5 file.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of the planes and geometry of the SRF. The
            file does not record one.

        Returns
        -------
        SrfFile
            An instance of the SrfFile class reconstructed from the HDF5 data.
            If the file was written with ``include_slip_time_function=False``,
            the resulting ``slipt1_array`` has no columns (shape ``(n, 0)``).
        """
        _import_hdf5()
        with xr.open_dataset(hdf5_ffp, engine="h5netcdf") as ds:
            header_data = {
                var_name[len("plane_") :]: ds[var_name].values
                for var_name in ds.data_vars
                if isinstance(var_name, str) and var_name.startswith("plane_")
            }
            header_df = pd.DataFrame(header_data)
            header_df[["nstk", "ndip"]] = header_df[["nstk", "ndip"]].astype(int)

            points_data = {
                col: ds[col].values
                for col in ds.data_vars
                if isinstance(col, str)
                and not col.startswith("plane_")
                and col not in {"data", "indices", "indptr"}
            }
            points_df = pd.DataFrame(points_data)

            if "data" in ds.data_vars:
                data = ds["data"].values
                indices = ds["indices"].values
                indptr_saved = ds["indptr"].values
                reconstructed_indptr = np.append(indptr_saved, len(data))

                slipt1_array = sp.sparse.csr_array(
                    (data, indices, reconstructed_indptr),
                    shape=(len(indptr_saved), ds.sizes["col"]),
                )
            else:
                slipt1_array = sp.sparse.csr_array((len(points_df), 0))

            version = ds.attrs["version"]

        return cls(
            version=version,
            header=header_df,
            points=points_df,
            slipt1_array=slipt1_array,
            crs=crs,
        )

    def to_xarray(self, include_slip_time_function: bool = True) -> xr.Dataset:
        """Convert an SRFFile into an xarray dataset.

        Parameters
        ----------
        include_slip_time_function : bool, default True
            If True, include the slip time functions as well as the
            slip summaries in the SRF. Slower.

        Returns
        -------
        xr.Dataset
            An xarray dataset containing the information from an SRF
            file.
        """
        # Prepare data variables and coordinates for the header Dataset
        header_data_vars = {
            f"plane_{col}": ("segment", self.header[col].values)
            for col in self.header.columns
        }
        header_coords = {"segment": np.arange(len(self.header))}
        header_ds = xr.Dataset(header_data_vars, coords=header_coords)

        points_data_vars = {
            col: ("patch", self.points[col].values) for col in self.points.columns
        }
        points_coords = {"patch": np.arange(len(self.points))}
        points_ds = xr.Dataset(points_data_vars, coords=points_coords)

        datasets = [header_ds, points_ds]
        if include_slip_time_function:
            n_patches, n_timesteps = self.slipt1_array.shape
            slip_ds = xr.Dataset(
                {
                    "data": (("nz_idx",), self.slipt1_array.data),
                    "indices": (("nz_idx",), self.slipt1_array.indices),
                    "indptr": (
                        ("row",),
                        self.slipt1_array.indptr[:-1],
                    ),  # Apply slicing to the data
                },
                coords={
                    "row": np.arange(n_patches),
                    "col": np.arange(n_timesteps),
                },
                attrs={
                    "sparse_format": "csr",
                    "original_shape": self.slipt1_array.shape,
                    "units": "cm/s",
                    "description": "Slip rate for each patch at each timestep",
                },
            )
            datasets.append(slip_ds)
        ds = xr.merge(datasets)
        ds.attrs["version"] = self.version

        return ds

    @property
    def slip(self):
        "csr_array: A sparse array containing slip-rate functions (cm/s) for each point."
        return self.slipt1_array

    @property
    def geometry(self) -> shapely.Geometry:
        """shapely.Geometry: The geometry of all segments in the SRF.

        In (easting, northing) coordinates of ``crs``, the same order as
        :attr:`source_modelling.sources.Plane.geometry`.
        """
        polygons = []
        for i, segment in enumerate(self.segments):
            header = self.header.iloc[i]
            nstk = header["nstk"]
            ndip = header["ndip"]
            corners = (
                segment[["lat", "lon"]]
                .iloc[[0, nstk - 1, nstk * (ndip - 1), nstk * ndip - 1]]
                .values
            )
            if header["dip"] == 90:
                polygons.append(
                    shapely.LineString(wgs_depth_to_projected(corners[:2], self.crs))
                )
            else:
                polygons.append(
                    shapely.convex_hull(
                        shapely.MultiPoint(wgs_depth_to_projected(corners, self.crs))
                    )
                )
        return shapely.union_all(polygons).normalize()

    @property
    def nt(self):
        """int: The number of timeslices in the SRF."""
        return self.slipt1_array.shape[1]

    @property
    def dt(self):
        """float: time resolution of SRF."""
        return self.points["dt"].iloc[0]

    @property
    def segments(self) -> Segments:
        """Segments: A sequence of segments in the SRF."""
        return Segments(self.header, self.points)

    @property
    def planes(self) -> list[Plane]:
        """list[Plane]: The list of planes in the SRF, in the CRS ``crs``."""
        # The following method relies as little as possible on the SRF header
        # values. This is because they frequently lie! See the darfield SRF
        # in the test cases for examples of this
        planes = []
        for (_, segment_header), segment in zip(self.header.iterrows(), self.segments):
            nstk = segment_header["nstk"]
            ndip = segment_header["ndip"]
            if nstk == 1 and ndip > 1:
                # If the number of strike points is 1, we have to rely on the segment header for strike.
                # The header strike is a true bearing; convert it to a grid
                # bearing with the convergence at the header centroid.
                centroid = segment_header[["elat", "elon"]].to_numpy()
                strike_grid = true_to_grid_bearing(
                    centroid, segment_header["stk"], self.crs
                )
                strike_direction = (
                    segment_header["len"]
                    * 1000
                    / 2
                    * np.array(
                        [
                            np.sin(np.radians(strike_grid)),
                            np.cos(np.radians(strike_grid)),
                            0,
                        ]
                    )
                )
                top, next, bottom = wgs_depth_to_projected(
                    segment[["lat", "lon", "dep"]].iloc[[0, 1, -1]].values
                    * np.array([1, 1, 1000]),
                    self.crs,
                )
                dip_direction = (next - top) / 2
                planes.append(
                    Plane(
                        np.array(
                            [
                                top - strike_direction - dip_direction,
                                top + strike_direction - dip_direction,
                                bottom - strike_direction + dip_direction,
                                bottom + strike_direction + dip_direction,
                            ]
                        ),
                        crs=self.crs,
                    )
                )
            elif ndip == 1:
                # If the number of dip points is 1, we have to rely on the
                # segment header for dip direction. We will assume that dip
                # direction = strike + 90.
                centroid = segment_header[["elat", "elon"]].to_numpy()
                planes.append(
                    Plane.from_centroid_strike_dip(
                        centroid,
                        segment_header["dip"],
                        segment_header["len"],
                        segment_header["wid"],
                        dtop=segment_header["dtop"],
                        strike=segment_header["stk"],
                        crs=self.crs,
                    )
                )
            else:
                # These points are the outer-most points and centres of the
                # corner patches in the SRF (* in the diagram below).
                corners = wgs_depth_to_projected(
                    segment[["lat", "lon", "dep"]]
                    .iloc[[0, nstk - 1, nstk * (ndip - 1), nstk * ndip - 1]]
                    .values,
                    self.crs,
                ) * np.array([1, 1, 1000])
                # These points are the next step inside the SRF from the corners
                # (marked . in the diagram below).
                interior = wgs_depth_to_projected(
                    segment[["lat", "lon", "dep"]]
                    .iloc[
                        [
                            nstk + 1,
                            2 * (nstk - 1),
                            (ndip - 2) * nstk + 1,
                            nstk * (ndip - 1) - 2,
                        ]
                    ]
                    .values,
                    self.crs,
                ) * np.array([1, 1, 1000])
                #
                # ┌─────────────────┐
                # │*               *│             * - corner patch centres
                # │                 │             . - interior patch centres
                # │  .           .  │             | - actual geometry
                # │                 │
                # │                 │
                # │                 │
                # │                 │
                # │  .           .  │
                # │                 │
                # │*               *│
                # └─────────────────┘
                # the difference (corners - interior) / 2 is half the distance
                # between patch centres, distance between patch centre and patch corners.
                planes.append(Plane(corners + (corners - interior) / 2, crs=self.crs))
        return planes


def read_srf(srf_ffp: Path | str | Buffer, *, crs: pyproj.CRS = DEFAULT_CRS) -> SrfFile:
    """Read an SRF file into an SrfFile object.

    Parameters
    ----------
    srf_ffp : Path | str | Buffer
        The filepath of the SRF file, or a buffer containing raw SRF bytes.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS of the planes and geometry of the SRF. The SRF
        format does not record one, so it must be given here.

    Returns
    -------
    SrfFile
        The parsed SRF file.
    """
    return SrfFile.from_file(srf_ffp, crs=crs)


def write_srf(srf_ffp: str | Path, srf: SrfFile) -> None:
    """Write an SRF object to a filepath.

    Parameters
    ----------
    srf_ffp : str | Path
        The filepath to write the srf object to.
    srf : SrfFile
        The SRF object.
    """
    srf.write_srf(srf_ffp)
