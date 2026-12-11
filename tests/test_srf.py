import dataclasses
import gzip
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import pytest
import scipy as sp
import shapely

from qcore import geo
from source_modelling import parse_utils, srf
from source_modelling.crs import (
    DEFAULT_CRS,
    grid_to_true_bearing,
    wgs_depth_to_projected,
)
from source_modelling.sources import Plane

SRF_DIR = Path(__file__).parent / "srfs"

# HDF5 I/O needs the optional hdf5 extra (h5py and h5netcdf).
requires_hdf5 = pytest.mark.skipif(
    importlib.util.find_spec("h5py") is None
    or importlib.util.find_spec("h5netcdf") is None,
    reason="needs source-modelling[hdf5]",
)


def test_christchurch_srf():
    """Test that the SRF reader can parse the Christchurch SRF and validate basic properties."""
    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    assert christchurch_srf.version == "1.0"
    assert len(christchurch_srf.header) == 1
    assert len(christchurch_srf.points) == 14400
    assert christchurch_srf.header.iloc[0].to_dict() == pytest.approx(
        {
            "elon": 172.6966,
            "elat": -43.5446,
            "nstk": 160,
            "ndip": 90,
            "len": 16.00,
            "wid": 9.00,
            "stk": 59,
            "dip": 69,
            "dtop": 0.63,
            "shyp": -2.00,
            "dhyp": 6.00,
        }
    )
    # local strike and dip should match the header
    assert (christchurch_srf.points["dip"] == 69).all()
    assert (christchurch_srf.points["stk"] == 59).all()
    assert christchurch_srf.points["tinit"].min() == 0.0
    # For the Christchurch event, the slip is only defined in the t1 component.
    assert christchurch_srf.slipt1_array.shape[0] == len(christchurch_srf.points)
    # dt is constant for SRF
    assert christchurch_srf.dt == 2.5e-02
    # Check that the segments code correctly identifies one segment
    assert len(christchurch_srf.segments) == 1
    assert len(christchurch_srf.segments[0]) == len(christchurch_srf.points)
    # NOTE: This value is not validated in any way, it's more of a
    # regression test for future parsing changes.
    assert christchurch_srf.nt == 361

    assert christchurch_srf.points.iloc[0].to_dict() == pytest.approx(
        {
            "lon": 172.6127,
            "lat": -43.5821,
            "dep": 0.6767,
            "stk": 59,
            "dip": 69,
            "area": 1.0e08,
            "tinit": 5.7029,
            "dt": 2.5e-02,
            "rake": 102,
            "slip": 17.49,
            "rise": 0.3,
        }
    )
    tinit_index = int(christchurch_srf.points["tinit"].iloc[0] // christchurch_srf.dt)
    # have to manually slice because the sparse arrays do not support slicing
    slip_window = [
        christchurch_srf.slipt1_array[0, t]
        for t in range(tinit_index, tinit_index + 12)
    ]
    assert slip_window == [
        0.00000e00,
        2.07568e02,
        2.42313e02,
        5.90245e01,
        4.89368e01,
        4.26333e01,
        3.50411e01,
        2.68253e01,
        1.87057e01,
        1.13937e01,
        5.52983e00,
        1.62786e00,
    ]

    # Just to check that the last row is also parsed correctly
    last_index = len(christchurch_srf.points) - 1
    end_tinit_index = int(
        christchurch_srf.points["tinit"].iloc[-1] // christchurch_srf.dt
    )
    end_slip_window = [
        christchurch_srf.slipt1_array[last_index, t]
        for t in range(end_tinit_index, end_tinit_index + 7)
    ]
    assert end_slip_window == [
        0.00000e00,
        3.97588e02,
        7.47954e01,
        6.18204e01,
        4.37692e01,
        2.48125e01,
        9.33055e00,
    ]

    for (_, header), plane in zip(
        christchurch_srf.header.iterrows(), christchurch_srf.planes
    ):
        assert header[["elat", "elon"]].values == pytest.approx(
            plane.centroid[:2], abs=0.1
        )
        assert header["wid"] == pytest.approx(plane.width, abs=0.01)
        assert header["len"] == pytest.approx(plane.length, abs=0.01)
        assert header["dip"] == pytest.approx(plane.dip, abs=0.1)
        # The header strike is a true bearing at the header centroid. The
        # grid strike of the plane is constant, but its true bearing
        # changes along the plane with the meridian convergence (by 0.13
        # degrees over these 16 km), so convert it at the centroid.
        # ``plane.strike`` is the true bearing at corners[0] (59.12).
        assert header["stk"] == pytest.approx(
            grid_to_true_bearing(plane.centroid, plane.strike_grid, plane.crs),
            abs=0.1,
        )
        assert header["dtop"] == pytest.approx(plane.corners[0, -1] / 1000, abs=0.1)


def test_darfield_srf():
    """Test that the SRF reader can parse the Darfield SRF and validate basic properties."""
    darfield_srf = srf.read_srf(SRF_DIR / "3366146.srf")
    expected_headers = [
        {
            "elon": 172.133408,
            "elat": -43.550999,
            "nstk": 50,
            "ndip": 90,
            "len": 10.0000,
            "wid": 18.0000,
            "stk": 40,
            "dip": 75,
            "dtop": 1.0000,
            "shyp": 1.0000,
            "dhyp": 10.0000,
        },
        {
            "elon": 172.003906,
            "elat": -43.568298,
            "nstk": 60,
            "ndip": 90,
            "len": 12.0000,
            "wid": 18.0000,
            "stk": 121,
            "dip": 105,
            "dtop": 0.0000,
            "shyp": 6.0000,
            "dhyp": 6.0000,
        },
        {
            "elon": 172.194901,
            "elat": -43.588299,
            "nstk": 100,
            "ndip": 90,
            "len": 20.0000,
            "wid": 18.0000,
            "stk": 87,
            "dip": 85,
            "dtop": 0.0000,
            "shyp": -10.0000,
            "dhyp": 6.0000,
        },
        {
            "elon": 172.379898,
            "elat": -43.571301,
            "nstk": 70,
            "ndip": 90,
            "len": 14.0000,
            "wid": 18.0000,
            "stk": 87,
            "dip": 85,
            "dtop": 0.0000,
            "shyp": -7.0000,
            "dhyp": 6.0000,
        },
        {
            "elon": 171.944305,
            "elat": -43.578400,
            "nstk": 35,
            "ndip": 90,
            "len": 7.0000,
            "wid": 18.0000,
            "stk": 216,
            "dip": 50,
            "dtop": 0.0000,
            "shyp": 3.5000,
            "dhyp": 6.0000,
        },
        {
            "elon": 172.309799,
            "elat": -43.549900,
            "nstk": 55,
            "ndip": 90,
            "len": 11.0000,
            "wid": 18.0000,
            "stk": 40,
            "dip": 80,
            "dtop": 0.0000,
            "shyp": -5.5000,
            "dhyp": 6.0000,
        },
        {
            "elon": 172.182205,
            "elat": -43.508999,
            "nstk": 40,
            "ndip": 90,
            "len": 8.0000,
            "wid": 18.0000,
            "stk": 150,
            "dip": 54,
            "dtop": 0.0000,
            "shyp": 4.0000,
            "dhyp": 6.0000,
        },
    ]
    actual_headers = darfield_srf.header.to_dict(orient="records")
    assert len(actual_headers) == len(expected_headers)
    for actual, expected in zip(actual_headers, expected_headers):
        assert actual == pytest.approx(expected)
    # Will not test the basic properties again because that is tested
    # in the Christchurch case pretty thoroughly. Will, however, test
    # the segment iteration thoroughly
    assert len(darfield_srf.segments) == len(darfield_srf.header)
    for i, segment in enumerate(darfield_srf.segments):
        segment_header = darfield_srf.header.iloc[i]
        segment = darfield_srf.segments[i]
        assert len(segment) == segment_header["nstk"] * segment_header["ndip"]
        assert (segment["dip"] == segment_header["dip"]).all()
        assert (segment["stk"] == segment_header["stk"]).all()
    n_segments = len(darfield_srf.segments)
    assert darfield_srf.segments[-1].equals(darfield_srf.segments[n_segments - 1])
    assert darfield_srf.segments[-n_segments].equals(darfield_srf.segments[0])
    with pytest.raises(IndexError):
        darfield_srf.segments[n_segments]
    with pytest.raises(IndexError):
        darfield_srf.segments[-n_segments - 1]
    for (_, header), plane in zip(darfield_srf.header.iterrows(), darfield_srf.planes):
        assert header[["elat", "elon"]].values == pytest.approx(
            plane.centroid[:2], abs=0.1
        )
        assert header["wid"] == pytest.approx(plane.width, abs=0.01)
        assert header["len"] == pytest.approx(plane.length, abs=0.025)
        # assert header["dip"] == pytest.approx(plane.dip, abs=0.1)
        # assert header["stk"] == pytest.approx(plane.strike, abs=0.1)
        assert header["dtop"] == pytest.approx(plane.corners[0, -1] / 1000, abs=0.1)


def test_srf_geometry():
    """Test the geometry property of the SrfFile class."""
    # Mocking SRF header data
    header_data = {
        "elon": [172.6966],
        "elat": [-43.5446],
        "nstk": [2],
        "ndip": [2],
        "len": [16.00],
        "wid": [9.00],
        "stk": [59],
        "dip": [69],
        "dtop": [0.63],
        "shyp": [-2.00],
        "dhyp": [6.00],
    }
    header = pd.DataFrame(header_data)

    # Mocking points data
    points_data = {
        "lon": [172.6127, 172.6130, 172.6140, 172.6150],
        "lat": [-43.5821, -43.5825, -43.5830, -43.5835],
        "dep": [0.6767, 0.6767, 0.8000, 0.8000],
        "stk": [59, 59, 59, 59],
        "dip": [69, 69, 69, 69],
        "area": [1.0e08] * 4,
        "tinit": [5.7029, 5.8000, 5.9000, 6.0000],
        "dt": [0.025] * 4,
        "rake": [102] * 4,
        "slip": [17.49, 18.00, 19.00, 20.00],
    }
    points = pd.DataFrame(points_data)

    # Mocking sparse arrays
    slipt1_array = sp.sparse.csr_array(np.random.rand(4, 10))

    # Create SrfFile instance
    srf_file = srf.SrfFile(
        version="1.0",
        header=header,
        points=points,
        slipt1_array=slipt1_array,
    )

    # Get geometry
    geometry = srf_file.geometry

    # Check that the geometry is a valid shapely object
    assert isinstance(geometry, shapely.Polygon)
    assert not geometry.is_empty, "Geometry should not be empty"
    assert geometry.is_valid, "Geometry should be valid"

    # Check that geometry roughly matches expected bounds, in (easting,
    # northing) order.
    projected_points = wgs_depth_to_projected(points[["lat", "lon"]].values)
    (min_x, min_y, max_x, max_y) = shapely.bounds(geometry)
    assert min_x == projected_points[:, 0].min()
    assert min_y == projected_points[:, 1].min()
    assert max_x == projected_points[:, 0].max()
    assert max_y == projected_points[:, 1].max()


def test_srf_dip_90_geometry():
    """Test the geometry property of the SrfFile class."""
    # Mocking SRF header data
    header_data = {
        "elon": [172.6966],
        "elat": [-43.5446],
        "nstk": [2],
        "ndip": [2],
        "len": [16.00],
        "wid": [9.00],
        "stk": [59],
        "dip": [90],
        "dtop": [0.63],
        "shyp": [-2.00],
        "dhyp": [6.00],
    }
    header = pd.DataFrame(header_data)

    # Mocking points data
    points_data = {
        "lon": [172.6127, 172.6130, 172.6127, 172.6130],
        "lat": [-43.5821, -43.5825, -43.5821, -43.5825],
        "dep": [0.6767, 0.7000, 0.7500, 0.8000],
        "stk": [59, 59, 59, 59],
        "dip": [90, 90, 90, 90],
        "area": [1.0e08] * 4,
        "tinit": [5.7029, 5.8000, 5.9000, 6.0000],
        "dt": [0.025] * 4,
        "rake": [102] * 4,
        "slip": [17.49, 18.00, 19.00, 20.00],
    }
    points = pd.DataFrame(points_data)

    # Mocking sparse arrays
    slipt1_array = sp.sparse.csr_array(np.random.rand(4, 10))
    # Create SrfFile instance
    srf_file = srf.SrfFile(
        version="1.0",
        header=header,
        points=points,
        slipt1_array=slipt1_array,
    )

    # Get geometry
    geometry = srf_file.geometry

    # For dip = 90, shapely geometry should be a line string rather than a polygon because shapely is 2d.
    assert isinstance(geometry, shapely.LineString)
    assert not geometry.is_empty, "Geometry should not be empty"
    assert geometry.is_valid, "Geometry should be valid"

    # Check that geometry roughly matches expected bounds, in (easting,
    # northing) order.
    projected_points = wgs_depth_to_projected(points[["lat", "lon"]].values)
    for point in projected_points:
        assert shapely.contains(geometry, shapely.Point(point)) or shapely.contains(
            shapely.boundary(geometry), shapely.Point(point)
        )


def test_junk_srfs():
    """Test that malformed SRFs raise srf parsing errors."""
    with pytest.raises(parse_utils.ParseError):
        srf.read_srf(SRF_DIR / "empty.srf")

    with pytest.raises(parse_utils.ParseError):
        srf.read_srf(SRF_DIR / "bad_int.srf")

    with pytest.raises(parse_utils.ParseError):
        srf.read_srf(SRF_DIR / "bad_float.srf")

    with pytest.raises(parse_utils.ParseError):
        srf.read_srf(SRF_DIR / "no_points.srf")

    with pytest.raises(parse_utils.ParseError):
        srf.read_srf(SRF_DIR / "bad_plane.srf")


def test_writing_christchurch():
    """Check that writing a copy an SRF produces an SRF with the same values."""
    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    with tempfile.NamedTemporaryFile() as tmp_christchurch_srf_handle:
        srf.write_srf(tmp_christchurch_srf_handle.name, christchurch_srf)
        christchurch_srf_tmp = srf.read_srf(tmp_christchurch_srf_handle.name)
        assert christchurch_srf.header.equals(christchurch_srf_tmp.header)
        assert christchurch_srf.points.equals(christchurch_srf_tmp.points)
        assert (christchurch_srf.slip != christchurch_srf_tmp.slip).nnz == 0


def test_write_srf_rejects_points_header_mismatch(tmp_path: Path):
    """write_srf must reject points whose count disagrees with the PLANE header."""
    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    truncated = dataclasses.replace(
        christchurch_srf, points=christchurch_srf.points.iloc[:-10]
    )
    with pytest.raises(ValueError):
        truncated.write_srf(tmp_path / "truncated_points.srf")


def test_write_srf_rejects_slip_points_mismatch(tmp_path: Path):
    """write_srf must reject a slipt1_array with a different row count than points."""
    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    truncated = dataclasses.replace(
        christchurch_srf, slipt1_array=christchurch_srf.slip[:-10]
    )
    with pytest.raises(ValueError):
        truncated.write_srf(tmp_path / "truncated_slip.srf")


def test_planes_nstk_1_ndip_gt_1():
    """Test plane recovery when nstk == 1 and ndip > 1."""
    header = pd.DataFrame(
        [
            {
                "elon": 172.5,
                "elat": -43.5,
                "nstk": 1,
                "ndip": 5,
                "len": 10.0,
                "wid": 21.235,
                "stk": 45,
                "dip": 60,
            }
        ]
    )

    points = pd.DataFrame(
        {
            "lon": np.linspace(172.5, 172.6, 5),
            "lat": np.linspace(-43.5, -43.6, 5),
            "dep": np.linspace(5, 15, 5),
        }
    )

    mock_srf = srf.SrfFile(
        version="1.0",
        header=header,
        points=points,
        slipt1_array=None,  # ty: ignore[invalid-argument-type]
    )

    planes = mock_srf.planes

    assert len(planes) == 1
    plane = planes[0]

    assert plane.strike == pytest.approx(45, abs=1)
    assert plane.length == pytest.approx(10.0, abs=1e-3)
    assert plane.width == pytest.approx(21.235, abs=1e-3)


def _nstk_1_srf(
    stk: float, dip: float = 60.0, length: float = 10.0, width: float = 21.235
) -> srf.SrfFile:
    """Build an nstk == 1 SRF whose point column runs down-dip from stk + 90."""
    elat, elon = -43.5, 172.5
    ndip = 5
    dw = width / ndip
    lats, lons, deps = [], [], []
    for i in range(ndip):
        distance = (i + 0.5) * dw
        lon_i, lat_i = geo.ll_shift(
            elat, elon, distance * np.cos(np.radians(dip)), (stk + 90.0) % 360.0
        )[::-1]
        lats.append(lat_i)
        lons.append(lon_i)
        deps.append(distance * np.sin(np.radians(dip)))
    return srf.SrfFile(
        version="1.0",
        header=pd.DataFrame(
            [
                {
                    "elon": elon,
                    "elat": elat,
                    "nstk": 1,
                    "ndip": ndip,
                    "len": length,
                    "wid": width,
                    "stk": stk,
                    "dip": dip,
                }
            ]
        ),
        points=pd.DataFrame({"lon": lons, "lat": lats, "dep": deps}),
        slipt1_array=None,  # ty: ignore[invalid-argument-type]
    )


@pytest.mark.parametrize("stk", [0.0, 20.0, 45.0, 90.0, 135.0, 200.0, 270.0, 330.0])
def test_planes_nstk_1_strike_recovered(stk: float):
    """The nstk == 1 branch must recover the header strike for any bearing.

    Regression test: the along-strike offset was built from
    ``np.cos(strike_nztm)`` without converting the NZTM bearing from degrees
    to radians, which left the plane pointing in an unrelated direction for
    every strike except values near 45 degrees, where the error happens to
    almost cancel.
    """
    plane = _nstk_1_srf(stk).planes[0]

    assert (plane.strike - stk + 180) % 360 - 180 == pytest.approx(0, abs=0.1)
    assert plane.length == pytest.approx(10.0, abs=1e-3)


def test_planes_nstk_1_ndip_1():
    """Test plane recovery when nstk == ndip == 1."""
    header = pd.DataFrame(
        [
            {
                "elon": 172.5,
                "elat": -43.5,
                "nstk": 1,
                "ndip": 1,
                "len": 10.0,
                "wid": 15.0,
                "dtop": 0.0,
                "stk": 45,
                "dip": 60,
            }
        ]
    )

    points = pd.DataFrame(
        {
            "lon": [172.5],
            "lat": [-43.5],
            "dep": [6.49519052838],
        }
    )  # One point in the centre of the patch.

    mock_srf = srf.SrfFile(
        version="1.0",
        header=header,
        points=points,
        slipt1_array=None,  # ty: ignore[invalid-argument-type]
    )

    planes = mock_srf.planes

    assert len(planes) == 1
    plane = planes[0]
    assert plane.centroid[:2] == pytest.approx(
        [header["elat"].iloc[0], header["elon"].iloc[0]], abs=0.1
    )
    assert plane.strike == pytest.approx(45, abs=1)
    assert plane.dip == pytest.approx(60, abs=1)
    assert plane.length == pytest.approx(10.0, abs=1e-3)
    assert plane.width == pytest.approx(15.0, abs=1e-3)
    assert plane.wgs_depth_coordinates_to_fault_coordinates(
        points[["lat", "lon", "dep"]].iloc[0].values * np.array([1, 1, 1000])
    ) == pytest.approx(np.array([0.5, 0.5]), abs=1e-3)


@requires_hdf5
def test_hdf5_read_write():
    """
    Test that writing an SRF to HDF5 and reading it back produces an SrfFile
    with identical properties (version, header, points, slipt1_array).
    """
    original_srf = srf.read_srf(SRF_DIR / "3468575.srf")

    with tempfile.NamedTemporaryFile(suffix=".hdf5") as tmp_hdf5_file:
        hdf5_ffp = Path(tmp_hdf5_file.name)

        original_srf.write_hdf5(hdf5_ffp)

        reconstructed_srf = srf.SrfFile.from_hdf5(hdf5_ffp)

        assert original_srf.version == reconstructed_srf.version, "Version mismatch"
        assert original_srf.header.equals(reconstructed_srf.header), "Header mismatch"
        assert original_srf.points.equals(reconstructed_srf.points), "Points mismatch"

        assert (
            original_srf.slipt1_array.shape == reconstructed_srf.slipt1_array.shape
        ), "slipt1_array shape mismatch"
        assert np.array_equal(
            original_srf.slipt1_array.data, reconstructed_srf.slipt1_array.data
        ), "slipt1_array data mismatch"
        assert np.array_equal(
            original_srf.slipt1_array.indices, reconstructed_srf.slipt1_array.indices
        ), "slipt1_array indices mismatch"
        assert np.array_equal(
            original_srf.slipt1_array.indptr, reconstructed_srf.slipt1_array.indptr
        ), "slipt1_array indptr mismatch"

        assert (original_srf.slipt1_array != reconstructed_srf.slipt1_array).nnz == 0, (  # ty: ignore[unresolved-attribute]
            "slipt1_array content mismatch"
        )


@requires_hdf5
def test_hdf5_read_write_no_slip_time_function():
    """Test that HDF5 files written without a slip-time function can be read back.

    Regression test for https://github.com/ucgmsim/source_modelling/issues/115:
    `from_hdf5` used to always look up the `data`/`indices`/`indptr`
    variables and raised a `KeyError` when the file was written with
    `include_slip_time_function=False`.
    """
    original_srf = srf.read_srf(SRF_DIR / "3468575.srf")

    with tempfile.NamedTemporaryFile(suffix=".hdf5") as tmp_hdf5_file:
        hdf5_ffp = Path(tmp_hdf5_file.name)

        original_srf.write_hdf5(hdf5_ffp, include_slip_time_function=False)

        reconstructed_srf = srf.SrfFile.from_hdf5(hdf5_ffp)

        assert original_srf.version == reconstructed_srf.version, "Version mismatch"
        assert original_srf.header.equals(reconstructed_srf.header), "Header mismatch"
        assert original_srf.points.equals(reconstructed_srf.points), "Points mismatch"
        assert reconstructed_srf.slipt1_array.shape == (len(original_srf.points), 0)


@requires_hdf5
def test_hdf5_read_write_preserves_nt_with_trailing_zero_timesteps():
    """Test that `from_hdf5` preserves `nt` even with trailing all-zero timesteps.

    Regression test for https://github.com/ucgmsim/source_modelling/issues/115:
    `from_hdf5` rebuilt the sparse array without an explicit `shape`, so
    scipy inferred the number of columns from the largest stored index,
    silently dropping trailing all-zero timesteps on read.
    """
    original_srf = srf.read_srf(SRF_DIR / "3468575.srf")

    n_patches, n_timesteps = original_srf.slipt1_array.shape
    padded_array = sp.sparse.csr_array(
        (
            original_srf.slipt1_array.data,
            original_srf.slipt1_array.indices,
            original_srf.slipt1_array.indptr,
        ),
        shape=(n_patches, n_timesteps + 50),
    )
    padded_srf = srf.SrfFile(
        version=original_srf.version,
        header=original_srf.header,
        points=original_srf.points,
        slipt1_array=padded_array,
    )

    with tempfile.NamedTemporaryFile(suffix=".hdf5") as tmp_hdf5_file:
        hdf5_ffp = Path(tmp_hdf5_file.name)

        padded_srf.write_hdf5(hdf5_ffp)

        reconstructed_srf = srf.SrfFile.from_hdf5(hdf5_ffp)

        assert reconstructed_srf.slipt1_array.shape == padded_srf.slipt1_array.shape


@requires_hdf5
def test_sw4_hdf5_read_write(tmp_path: Path):
    """Test that write_sw4_hdf5 preserves header, points, and slip data."""
    import h5py

    original_srf = srf.read_srf(SRF_DIR / "3468575.srf")

    output_path = tmp_path / "test.h5"
    original_srf.write_sw4_hdf5(output_path)

    with h5py.File(output_path, "r") as h5file:
        # VERSION
        assert h5file.attrs["VERSION"] == np.float32(1.0)

        plane = h5file.attrs["PLANE"]
        assert plane.shape == (len(original_srf.header),)
        assert srf.SW4_PLANE_DTYPE.names is not None
        for idx, row in original_srf.header.iterrows():
            for field in srf.SW4_PLANE_DTYPE.names:
                assert plane[idx][field] == pytest.approx(row[field.lower()], abs=1e-3)

        points = h5file["POINTS"]
        assert points.shape == (len(original_srf.points),)
        for field in (
            "LON",
            "LAT",
            "DEP",
            "STK",
            "DIP",
            "AREA",
            "TINIT",
            "DT",
            "RAKE",
        ):
            assert points[field] == pytest.approx(
                original_srf.points[field.lower()].to_numpy(), abs=1e-3
            )
        assert points["SLIP1"] == pytest.approx(
            original_srf.points["slip"].to_numpy(), abs=1e-3
        )

        # VS/DEN default to 0.0 for Version 1.0 SRF
        assert points["VS"] == pytest.approx(0.0)
        assert points["DEN"] == pytest.approx(0.0)

        # NT1 from slipt1_array.indptr
        assert points["NT1"] == pytest.approx(
            np.diff(original_srf.slipt1_array.indptr).astype(np.int32)
        )

        # SR1 slip-time function data
        assert h5file["SR1"][...] == pytest.approx(
            original_srf.slipt1_array.data.astype(np.float32)
        )

        # Unused slip components stay zero
        for zero_field in ("SLIP2", "NT2", "SLIP3", "NT3"):
            assert points[zero_field] == pytest.approx(0)


def test_read_srf_v2():
    """Read a minimal hand-written version 2.0 SRF and verify every parsed value.

    The 2-point source file is small enough that all the expected values here,
    including the complete slip-rate sparse-matrix structure, can be checked by
    eye against the file. See test_read_real_srf_v2 for the complementary test
    on a real (genslip-generated) version 2.0 SRF.
    """
    srf_v2 = srf.read_srf(SRF_DIR / "point_source_v2.srf")
    assert srf_v2.version == "2.0"
    assert len(srf_v2.points) == 2
    assert "vs" in srf_v2.points
    assert "den" in srf_v2.points
    assert srf_v2.points["vs"].tolist() == pytest.approx([3.5e5, 3.6e5])
    assert srf_v2.points["den"].tolist() == pytest.approx([2.7, 2.8])
    assert srf_v2.points.iloc[0].to_dict() == pytest.approx(
        {
            "lon": 172.0,
            "lat": -43.0,
            "dep": 0.5,
            "stk": 45,
            "dip": 80,
            "area": 1.0e10,
            "tinit": 0.0,
            "dt": 0.1,
            "vs": 3.5e5,
            "den": 2.7,
            "rake": 90,
            "slip": 10.0,
            "rise": 0.2,
        }
    )
    # 2 points (rows) x 3 time-step columns. Columns are 0-indexed, so the column
    # count is (highest filled column index) + 1 = 2 + 1 = 3 (columns 0, 1, 2).
    assert srf_v2.slipt1_array.shape == (2, 3)
    # the stored values, row by row; each point starts with a slip-rate of 0.0.
    assert srf_v2.slipt1_array.data.tolist() == pytest.approx([0.0, 5.0, 0.0, 6.0])
    # each sample's column = floor(tinit / dt) + offset, where offset is the
    # sample's index within its point's slip-rate function (0 to nt1 - 1):
    # point 0 (floor(0.0/0.1)=0) fills cols 0,1; point 1 (floor(0.1/0.1)=1) fills cols 1,2.
    assert srf_v2.slipt1_array.indices.tolist() == [0, 1, 1, 2]
    # row boundaries into data/indices: nt1 = 2 per point, so cuts at 0, 2, 4.
    assert srf_v2.slipt1_array.indptr.tolist() == [0, 2, 4]


def test_read_real_srf_v2(tmp_path: Path):
    """Read a real genslip-generated version 2.0 SRF end to end.

    Complements the hand-verifiable test_read_srf_v2 by covering what only a
    real file exercises: the comment lines genslip writes after the version
    line, and a full-size (2601-point) rupture. The expected values below are
    spot checks transcribed from the first, middle and last point blocks of
    the file. Because the parser consumes the file as one sequential token
    stream, a correct last point implies it stayed aligned through every
    preceding block.
    """
    srf_ffp = tmp_path / "test_v2.srf"
    srf_ffp.write_bytes(
        gzip.decompress(
            (Path(__file__).parent / "srfs" / "test_v2.srf.gz").read_bytes()
        )
    )
    real_srf = srf.read_srf(srf_ffp)
    assert real_srf.version == "2.0"
    assert real_srf.header.iloc[0].to_dict() == pytest.approx(
        {
            "elon": 176.514603,
            "elat": -38.006092,
            "nstk": 51,
            "ndip": 51,
            "len": 5.0699,
            "wid": 5.0699,
            "stk": 240,
            "dip": 88,
            "dtop": 0.0,
            "shyp": 0.0,
            "dhyp": 2.5350,
        }
    )
    assert len(real_srf.points) == 2601
    assert real_srf.points.iloc[0].to_dict() == pytest.approx(
        {
            "lon": 176.539108,
            "lat": -37.994919,
            "dep": 4.96747e-02,
            "stk": 240,
            "dip": 88,
            "area": 9.88234e07,
            "tinit": 5.815377,
            "dt": 5.0e-03,
            "vs": 3.8e04,
            "den": 1.81,
            "rake": -16,
            "slip": 94.2758,
            "rise": 64 * 5.0e-03,
        }
    )
    assert real_srf.points.iloc[1300].to_dict() == pytest.approx(
        {
            "lon": 176.514099,
            "lat": -38.005402,
            "dep": 2.53341,
            "stk": 240,
            "dip": 88,
            "area": 9.88234e07,
            "tinit": 9.254894e-02,
            "dt": 5.0e-03,
            "vs": 2.28e05,
            "den": 2.40,
            "rake": -15,
            "slip": 49.4048,
            "rise": 59 * 5.0e-03,
        }
    )
    assert real_srf.points.iloc[2600].to_dict() == pytest.approx(
        {
            "lon": 176.489090,
            "lat": -38.015869,
            "dep": 5.01714,
            "stk": 240,
            "dip": 88,
            "area": 9.88234e07,
            "tinit": 2.567641,
            "dt": 5.0e-03,
            "vs": 3.6e05,
            "den": 2.72,
            "rake": -7,
            "slip": 15.8105,
            "rise": 3 * 5.0e-03,
        }
    )
    # the first point's slip-rate function holds nt1 = 64 samples
    assert np.diff(real_srf.slipt1_array.indptr)[0] == 64
    assert real_srf.slipt1_array.data[:3] == pytest.approx([0.0, 9.69786, 21.3934])
    # the last point's slip-rate function holds nt1 = 3 samples
    assert np.diff(real_srf.slipt1_array.indptr)[-1] == 3
    assert real_srf.slipt1_array.data[-3:] == pytest.approx([0.0, 3.16209e03, 0.0])


def test_read_srf_v1_has_no_vs_den():
    """Regression: version 1.0 SRFs must not gain vs/den columns."""
    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    assert "vs" not in christchurch_srf.points
    assert "den" not in christchurch_srf.points
    assert christchurch_srf.points.shape[1] == 11


def test_unsupported_version_srf(tmp_path: Path):
    """An otherwise-valid SRF whose version is neither 1.0 nor 2.0 is rejected."""
    bad_srf = tmp_path / "v9.srf"
    bad_srf.write_text(
        "9.0\n"
        "PLANE 1\n"
        "  172.0  -43.0   1   1   1.0   1.0\n"
        "  45   80   0.0   0.0   0.5\n"
        "POINTS 1\n"
        "  172.0  -43.0   0.5   45   80   1.0e10   0.0   0.1\n"
        "  90   10.0   1   0.0   0   0.0   0\n"
        "  0.0\n"
    )
    with pytest.raises(parse_utils.ParseError):
        srf.read_srf(bad_srf)


def test_write_read_srf_v2(tmp_path: Path):
    """Check that writing a version 2.0 SRF round-trips, including vs/den."""
    srf_v2 = srf.read_srf(SRF_DIR / "point_source_v2.srf")
    out = tmp_path / "roundtrip_v2.srf"
    srf.write_srf(out, srf_v2)
    reread = srf.read_srf(out)
    assert reread.version == "2.0"
    assert srf_v2.header.equals(reread.header)
    assert srf_v2.points.equals(reread.points)
    assert (srf_v2.slip != reread.slip).nnz == 0


@requires_hdf5
def test_sw4_hdf5_v2(tmp_path: Path):
    """Test that write_sw4_hdf5 writes vs/den for a version 2.0 SRF."""
    import h5py

    srf_v2 = srf.read_srf(SRF_DIR / "point_source_v2.srf")
    out = tmp_path / "v2.h5"
    srf_v2.write_sw4_hdf5(out)
    with h5py.File(out, "r") as h5file:
        assert h5file.attrs["VERSION"] == np.float32(2.0)
        points = h5file["POINTS"]
        assert points["VS"] == pytest.approx(srf_v2.points["vs"].to_numpy())
        assert points["DEN"] == pytest.approx(srf_v2.points["den"].to_numpy())


@requires_hdf5
def test_sw4_hdf5_fills_gaps_in_slip_rate(tmp_path: Path):
    """Test that write_sw4_hdf5 writes zeros for unstored samples inside each row's span."""
    import h5py

    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    n = len(christchurch_srf.points)
    dense = np.zeros((n, christchurch_srf.nt), dtype=np.float32)
    dense[:, 10] = 1.0
    dense[:, 20] = 2.0
    dense[0, :] = 0.0  # an empty row
    christchurch_srf.slipt1_array = sp.sparse.csr_array(dense)
    out = tmp_path / "sw4.h5"
    christchurch_srf.write_sw4_hdf5(out)
    with h5py.File(out, "r") as h5file:
        nt1 = h5file["POINTS"]["NT1"][:]
        sr1 = h5file["SR1"][:]

    expected_row = np.zeros(11, dtype=np.float32)
    expected_row[0] = 1.0
    expected_row[10] = 2.0
    assert nt1[0] == 0
    assert np.all(nt1[1:] == 11)
    assert sr1 == pytest.approx(np.tile(expected_row, n - 1))


@pytest.mark.parametrize("missing", ["h5py", "h5netcdf"])
def test_hdf5_io_without_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
):
    """Test that HDF5 I/O without the hdf5 extra raises an ImportError naming the extra."""
    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match=r"source-modelling\[hdf5\]"):
        christchurch_srf.write_hdf5(tmp_path / "srf.h5")
    with pytest.raises(ImportError, match=r"source-modelling\[hdf5\]"):
        christchurch_srf.write_sw4_hdf5(tmp_path / "sw4.h5")
    with pytest.raises(ImportError, match=r"source-modelling\[hdf5\]"):
        srf.SrfFile.from_hdf5(tmp_path / "srf.h5")


def test_read_srf_from_buffer_matches_file():
    """Reading raw SRF bytes (any buffer) gives the same SrfFile as reading the path."""
    srf_ffp = SRF_DIR / "point_source_v2.srf"
    from_path = srf.read_srf(srf_ffp)
    raw = srf_ffp.read_bytes()
    for buffer in (raw, bytearray(raw), memoryview(raw)):
        from_buffer = srf.read_srf(buffer)
        assert from_buffer.version == "2.0"
        assert from_buffer.header.equals(from_path.header)
        assert from_buffer.points.equals(from_path.points)
        assert from_buffer.slipt1_array.shape == from_path.slipt1_array.shape
        assert (from_buffer.slip != from_path.slip).nnz == 0


def test_read_srf_from_malformed_buffer_raises_parse_error():
    """Malformed SRF bytes raise ParseError just like a malformed file."""
    with pytest.raises(parse_utils.ParseError, match="invalid number"):
        srf.read_srf((SRF_DIR / "bad_int.srf").read_bytes())


def test_parse_error_preserves_parser_message():
    """The ParseError carries the parser's message, pointing at the bad line."""
    with pytest.raises(parse_utils.ParseError) as exc_info:
        srf.read_srf(SRF_DIR / "bad_int.srf")
    message = str(exc_info.value)
    assert message.startswith("line 3:")
    assert "invalid number" in message
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert str(exc_info.value.__cause__) == message


def test_read_srf_without_slip_samples():
    """An SRF whose points have no slip-rate samples has an empty (n, 0) slip array."""
    srf_bytes = (
        b"1.0\n"
        b"PLANE 1\n"
        b"  172.0  -43.0   2   1   2.0   1.0\n"
        b"  45   80   0.0   0.0   0.5\n"
        b"POINTS 2\n"
        b"  172.0  -43.0   0.5   45   80   1.0e10   0.0   0.1\n"
        b"  90   0.0   0   0.0   0   0.0   0\n"
        b"  172.01  -43.01   0.5   45   80   1.0e10   0.0   0.1\n"
        b"  90   0.0   0   0.0   0   0.0   0\n"
    )
    no_slip_srf = srf.read_srf(srf_bytes)
    assert len(no_slip_srf.points) == 2
    assert no_slip_srf.slipt1_array.shape == (2, 0)
    assert no_slip_srf.slipt1_array.nnz == 0
    assert no_slip_srf.nt == 0
    assert no_slip_srf.points["slip"].tolist() == [0.0, 0.0]
    assert no_slip_srf.points["rise"].tolist() == [0.0, 0.0]


def test_segments_indexing_bounds():
    """Segments support negative indices and reject indices outside [-n, n)."""
    darfield_srf = srf.read_srf(SRF_DIR / "3366146.srf")
    segments = darfield_srf.segments
    n = len(segments)
    assert n == len(darfield_srf.header)
    sizes = (darfield_srf.header["nstk"] * darfield_srf.header["ndip"]).tolist()
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    for i in range(n):
        expected = darfield_srf.points.iloc[offsets[i] : offsets[i + 1]]
        assert segments[i].equals(expected)
        assert segments[i - n].equals(expected)
    # The last segment ends exactly at the end of the points.
    assert segments[n - 1].index[-1] == darfield_srf.points.index[-1]
    for bad_index in (n, n + 1, -n - 1):
        with pytest.raises(IndexError, match=r"^segment index out of range$"):
            segments[bad_index]


def test_segments_rejects_non_integer_index():
    """Slicing segments is not yet supported and raises a TypeError."""
    segments = srf.read_srf(SRF_DIR / "3468575.srf").segments
    with pytest.raises(
        TypeError, match=r"^Segment index must an integer, not slice or tuple$"
    ):
        segments[0:1]  # ty: ignore[invalid-argument-type] -- slicing is deliberately unsupported


def test_hdf5_import_error_note(monkeypatch: pytest.MonkeyPatch):
    """The ImportError for missing HDF5 extras carries the exact install hint."""
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError) as exc_info:
        srf.SrfFile.from_hdf5(Path("unused.h5"))
    expected_note = (
        "HDF5 support can be installed using the optional dependency group hdf5, "
        "pip install source-modelling[hdf5]."
    )
    assert exc_info.value.__notes__ == [expected_note]


UTM_19S = pyproj.CRS.from_epsg(32719)


def _srf_from_plane(plane: Plane, nstk: int, ndip: int) -> srf.SrfFile:
    """Build an SRF whose patch centres tile ``plane`` (lat/lon only)."""
    strike_centres = (np.arange(nstk) + 0.5) / nstk
    dip_centres = (np.arange(ndip) + 0.5) / ndip
    local = np.array([[s, d] for d in dip_centres for s in strike_centres])
    lat_lon_depth = plane.fault_coordinates_to_wgs_depth_coordinates(local)
    n = len(local)
    centroid = plane.centroid
    header = pd.DataFrame(
        [
            {
                "elon": centroid[1],
                "elat": centroid[0],
                "nstk": nstk,
                "ndip": ndip,
                "len": plane.length,
                "wid": plane.width,
                "stk": plane.strike,
                "dip": plane.dip,
                "dtop": plane.top_m / 1000,
                "shyp": 0.0,
                "dhyp": plane.width / 2,
            }
        ]
    )
    points = pd.DataFrame(
        {
            "lon": lat_lon_depth[:, 1],
            "lat": lat_lon_depth[:, 0],
            "dep": lat_lon_depth[:, 2] / 1000,
            "stk": np.full(n, plane.strike),
            "dip": np.full(n, plane.dip),
            "area": np.full(n, plane.area * 1e10 / n),
            "tinit": np.zeros(n),
            "dt": np.full(n, 0.1),
            "rake": np.full(n, 90.0),
            "slip": np.ones(n),
            "rise": np.full(n, 0.1),
        }
    )
    slip = sp.sparse.csr_array(np.ones((n, 1)))
    return srf.SrfFile("1.0", header, points, slip, crs=plane.crs)


def test_read_srf_with_non_default_crs(tmp_path: Path):
    """An SRF for a Chilean fault read in UTM 19S has the correct planes."""
    source = Plane.from_centroid_strike_dip(
        np.array([-33.45, -70.66, 10.0]), 30, 40, 20, strike=20, crs=UTM_19S
    )
    out = tmp_path / "chile.srf"
    srf.write_srf(out, _srf_from_plane(source, 40, 20))

    srf_file = srf.read_srf(out, crs=UTM_19S)
    assert srf_file.crs == UTM_19S
    (plane,) = srf_file.planes
    assert plane.crs == UTM_19S
    # The geometry joins the corner patch centres, inside the plane outline.
    assert shapely.contains(shapely.buffer(plane.geometry, 1), srf_file.geometry)

    # The corners agree with the lat/lon of the source written to the file
    # (to within the SRF's float32 lat/lon precision, < 1 m).
    corners = plane.corners
    expected_corners = source.corners
    geod = pyproj.Geod(ellps="WGS84")
    _, _, corner_errors = geod.inv(
        corners[:, 1], corners[:, 0], expected_corners[:, 1], expected_corners[:, 0]
    )
    assert np.max(corner_errors) < 1.0
    assert corners[:, 2] == pytest.approx(expected_corners[:, 2], abs=1.0)
    # The corner patch centres in the file lie half a patch inside the corners.
    first_patch = srf_file.points[["lat", "lon", "dep"]].iloc[0].to_numpy()
    assert plane.wgs_depth_coordinates_to_fault_coordinates(
        first_patch * np.array([1, 1, 1000])
    ) == pytest.approx([0.5 / 40, 0.5 / 20], abs=1e-4)

    # Length and width agree with WGS84 geodesics and the header.
    _, _, top_length = geod.inv(
        corners[0, 1], corners[0, 0], corners[1, 1], corners[1, 0]
    )
    assert plane.length * 1000 == pytest.approx(top_length, rel=1e-3)
    assert plane.length == pytest.approx(srf_file.header["len"].iloc[0], rel=1e-4)
    assert plane.width == pytest.approx(srf_file.header["wid"].iloc[0], rel=1e-4)
    assert plane.strike == pytest.approx(srf_file.header["stk"].iloc[0], abs=0.01)
    assert plane.dip == pytest.approx(30, abs=0.01)

    # NZTM is the wrong CRS here: the same file read with the default CRS
    # gives a plane far too long.
    nztm_plane = srf.read_srf(out).planes[0]
    assert nztm_plane.crs == DEFAULT_CRS
    assert nztm_plane.length > 1.2 * plane.length


def test_srf_crs_default_and_validation():
    """read_srf defaults to the default CRS and rejects a geographic CRS."""
    srf_file = srf.read_srf(SRF_DIR / "3468575.srf")
    assert srf_file.crs == DEFAULT_CRS
    assert all(plane.crs == DEFAULT_CRS for plane in srf_file.planes)
    # Passing the default explicitly changes nothing.
    explicit = srf.read_srf(SRF_DIR / "3468575.srf", crs=DEFAULT_CRS)
    for plane, explicit_plane in zip(srf_file.planes, explicit.planes):
        assert plane.bounds == pytest.approx(explicit_plane.bounds)
    with pytest.raises(ValueError, match="projected CRS"):
        srf.read_srf(SRF_DIR / "3468575.srf", crs=pyproj.CRS.from_epsg(4326))


@pytest.mark.parametrize("srf_name", ["3468575.srf", "3366146.srf", "rupture_1.srf"])
def test_srf_geometry_matches_plane_geometry(srf_name: str):
    """SrfFile.geometry is in (easting, northing) order, like Plane.geometry."""
    srf_file = srf.read_srf(SRF_DIR / srf_name)
    planes_geometry = shapely.union_all([plane.geometry for plane in srf_file.planes])
    # The SRF geometry joins the corner patch centres, so it lies inside the
    # plane outlines, half a patch in from their edges.
    assert shapely.contains(shapely.buffer(planes_geometry, 1), srf_file.geometry)
    # The corner patch centres of every segment, projected to (easting,
    # northing) with pyproj, are on the geometry.
    transformer = pyproj.Transformer.from_crs(4326, 2193, always_xy=True)
    for (_, header), segment in zip(srf_file.header.iterrows(), srf_file.segments):
        nstk, ndip = header["nstk"], header["ndip"]
        lat_lon = (
            segment[["lat", "lon"]]
            .iloc[[0, nstk - 1, nstk * (ndip - 1), nstk * ndip - 1]]
            .to_numpy()
        )
        easting, northing = transformer.transform(lat_lon[:, 1], lat_lon[:, 0])
        corner_points = shapely.points(np.column_stack([easting, northing]))
        assert np.all(shapely.dwithin(srf_file.geometry, corner_points, 1e-6))


def test_srf_geometry_in_non_default_crs():
    """SrfFile.geometry is in the SRF's CRS."""
    source = Plane.from_centroid_strike_dip(
        np.array([-33.45, -70.66, 10.0]), 30, 40, 20, strike=20, crs=UTM_19S
    )
    srf_file = _srf_from_plane(source, 8, 4)
    assert shapely.contains(
        shapely.buffer(srf_file.planes[0].geometry, 1), srf_file.geometry
    )
    assert shapely.area(srf_file.geometry) == pytest.approx(
        shapely.area(source.geometry) * (7 / 8) * (3 / 4), rel=1e-3
    )


@requires_hdf5
def test_hdf5_read_with_crs(tmp_path: Path):
    """from_hdf5 takes the CRS as an argument; the file does not store it."""
    christchurch_srf = srf.read_srf(SRF_DIR / "3468575.srf")
    out = tmp_path / "christchurch.h5"
    christchurch_srf.write_hdf5(out, include_slip_time_function=False)
    assert srf.SrfFile.from_hdf5(out).crs == DEFAULT_CRS
    utm_59s = pyproj.CRS.from_epsg(32759)
    reread = srf.SrfFile.from_hdf5(out, crs=utm_59s)
    assert reread.crs == utm_59s
    assert reread.planes[0].crs == utm_59s
