import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pyproj
import pytest
import scipy as sp
import shapely
from hypothesis import assume, given, seed, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as nst

from qcore import coordinates, geo, grid
from source_modelling import sources
from source_modelling.crs import projected_to_wgs_depth, wgs_depth_to_projected
from source_modelling.sources import Fault, Plane, Point, multi_fault_rx_ry_distance

DATA_PATH = Path("tests") / "data"
np.random.seed(0)


def coordinate(lat: float, lon: float, depth: float | None = None) -> np.ndarray:
    """Create a coordinate array from latitude, longitude, and optional depth."""
    if depth is not None:
        return np.array([lat, lon, depth])
    return np.array([lat, lon])


def valid_coordinates(point_coordinates: np.ndarray) -> bool:
    """Check if the given coordinates are valid."""
    return bool(np.all(np.isfinite(wgs_depth_to_projected(point_coordinates))))


@given(
    point_coordinates=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(0, 100),
    ),
    length_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    width_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    strike=st.floats(0, 360),
    dip=st.floats(0, 180),
    dip_dir=st.floats(0, 360),
)
def test_point_construction(
    point_coordinates: np.ndarray,
    length_m: float,
    width_m: float,
    strike: float,
    dip: float,
    dip_dir: float,
):
    """Test the construction of a Point object from latitude, longitude, and depth."""
    assume(valid_coordinates(point_coordinates))
    point = sources.Point.from_lat_lon_depth(
        point_coordinates,
        length_m=length_m,
        width_m=width_m,
        strike=strike,
        dip=dip,
        dip_dir=dip_dir,
    )
    assert np.allclose(point.coordinates, point_coordinates)
    assert point.length == length_m / 1000
    assert point.width == width_m / 1000
    assert np.allclose(
        shapely.get_coordinates(point.geometry, include_z=True),
        np.atleast_2d(point.bounds),
    )
    assert np.isclose(point.width_m, point.width * 1000)
    assert np.allclose(point.centroid, point_coordinates)


def test_top_bottom_point():
    point_coordinates = np.array([-43.0, 172.0, 1000.0])
    point = Point(
        wgs_depth_to_projected(point_coordinates),
        1000.0,
        1000.0,
        0,
        60.0,
        90.0,
    )
    # Point.bounds is projected (EPSG:2193 by default), so the location must round-trip back to the
    # lat/lon/depth the test was written against.
    assert np.allclose(point.coordinates, point_coordinates)
    sin_dip = np.sqrt(3) / 2
    assert point.bottom_m == 1000.0 + sin_dip / 2 * 1000.0
    assert point.top_m == 1000.0 - sin_dip / 2 * 1000.0


@given(
    point_coordinates=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(0, 100),
    ),
    length_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    width_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    strike=st.floats(0, 360),
    dip=st.floats(0, 180),
    dip_dir=st.floats(0, 360),
    local_coordinates=nst.arrays(
        float, (2,), elements={"min_value": 0, "max_value": 1}
    ),
)
def test_point_coordinate_system(
    point_coordinates: np.ndarray,
    length_m: float,
    width_m: float,
    strike: float,
    dip: float,
    dip_dir: float,
    local_coordinates: np.ndarray,
):
    """Test the coordinate system transformation for a Point object."""
    assume(valid_coordinates(point_coordinates))

    point = sources.Point.from_lat_lon_depth(
        point_coordinates,
        length_m=length_m,
        width_m=width_m,
        strike=strike,
        dip=dip,
        dip_dir=dip_dir,
    )
    # NOTE: cannot assert invertibility coordinate mapping is not bijective
    assert np.allclose(
        point.fault_coordinates_to_wgs_depth_coordinates(local_coordinates),
        point_coordinates,
    )


@given(
    point_coordinates=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(0, 100),
    ),
    length_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    width_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    strike=st.floats(0, 360),
    dip=st.floats(0, 180),
    dip_dir=st.floats(0, 360),
    local_coordinates=nst.arrays(
        float, (2,), elements={"min_value": 0, "max_value": 1}
    ),
)
def test_point_coordinate_inversion(
    point_coordinates: np.ndarray,
    length_m: float,
    width_m: float,
    strike: float,
    dip: float,
    dip_dir: float,
    local_coordinates: np.ndarray,
):
    """Test the inversion of coordinate transformations for a Point object."""
    assume(valid_coordinates(point_coordinates))

    point = sources.Point.from_lat_lon_depth(
        point_coordinates,
        length_m=length_m,
        width_m=width_m,
        strike=strike,
        dip=dip,
        dip_dir=dip_dir,
    )
    # NOTE: cannot assert invertibility coordinate mapping is not bijective
    assert np.allclose(
        point.wgs_depth_coordinates_to_fault_coordinates(
            point.fault_coordinates_to_wgs_depth_coordinates(local_coordinates)
        ),
        np.array([1 / 2, 1 / 2]),
    )


@given(
    point_coordinates=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(0, 100),
    ),
    length_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    width_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    strike=st.floats(0, 360),
    dip=st.floats(0, 180),
    dip_dir=st.floats(0, 360),
    other_point=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(0, 100),
    ),
)
def test_point_rrup(
    point_coordinates: np.ndarray,
    length_m: float,
    width_m: float,
    strike: float,
    dip: float,
    dip_dir: float,
    other_point: np.ndarray,
):
    assume(valid_coordinates(point_coordinates))

    point = sources.Point.from_lat_lon_depth(
        point_coordinates,
        length_m=length_m,
        width_m=width_m,
        strike=strike,
        dip=dip,
        dip_dir=dip_dir,
    )
    assert np.isclose(
        point.rrup_distance(other_point),
        coordinates.distance_between_wgs_depth_coordinates(
            point_coordinates, other_point
        ),
    )


@given(
    point_coordinates=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(0, 100),
    ),
    length_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    width_m=st.floats(1e-16, allow_nan=False, allow_infinity=False),
    strike=st.floats(0, 360),
    dip=st.floats(0, 180),
    dip_dir=st.floats(0, 360),
    distance=st.floats(1, 1000),
)
def test_point_rjb(
    point_coordinates: np.ndarray,
    length_m: float,
    width_m: float,
    strike: float,
    dip: float,
    dip_dir: float,
    distance: float,
):
    assume(valid_coordinates(point_coordinates))

    point = sources.Point.from_lat_lon_depth(
        point_coordinates,
        length_m=length_m,
        width_m=width_m,
        strike=strike,
        dip=dip,
        dip_dir=dip_dir,
    )
    buffer = shapely.buffer(point.geometry, distance * 1000)
    for other_point in projected_to_wgs_depth(np.array(buffer.exterior.coords)):
        assert np.isclose(
            point.rjb_distance(other_point),
            distance * 1000,
            atol=1e-4,
        )


def test_point_distances_vectorised():
    point = sources.Point.from_lat_lon_depth(
        np.array([-43.5, 172.6, 5000.0]),
        length_m=100,
        width_m=100,
        strike=0,
        dip=90,
        dip_dir=0,
    )
    sites = np.array([[-43.5, 172.6, 0.0], [-43.6, 172.6, 0.0], [-43.7, 172.6, 0.0]])
    rrup = point.rrup_distance(sites)
    rjb = point.rjb_distance(sites)
    assert isinstance(rrup, np.ndarray) and rrup.shape == (3,)
    assert isinstance(rjb, np.ndarray) and rjb.shape == (3,)
    np.testing.assert_allclose(rrup, [point.rrup_distance(site) for site in sites])
    np.testing.assert_allclose(rjb, [point.rjb_distance(site) for site in sites])
    assert rrup[0] == pytest.approx(5000)
    assert isinstance(point.rrup_distance(sites[:1]), float)
    assert isinstance(point.rjb_distance(sites[:1]), float)


@given(
    length=st.floats(0.1, 1000),
    width=st.floats(0.1, 1000),
    strike=st.floats(0, 179),
    dip_dir=st.floats(0, 179),
    dip=st.floats(0.1, 90),
    centroid=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(1, 10),
    ),
)
def test_plane_construction(
    length: float,
    width: float,
    strike: float,
    dip: float,
    dip_dir: float,
    centroid: np.ndarray,
):
    """Test the construction of a Plane object from centroid, strike, and dip."""
    assume(valid_coordinates(centroid))
    assume(dip_dir > strike + 1)
    plane = Plane.from_centroid_strike_dip(
        centroid,
        dip,
        length,
        width,
        strike_grid=strike,
        dip_dir_grid=dip_dir,
    )
    assert np.isclose(plane.length, length, atol=1e-6)
    assert np.isclose(plane.width, width, atol=1e-6)
    assert np.isclose(
        plane.projected_width, plane.width * np.cos(np.radians(plane.dip)), atol=1e-6
    )
    if plane.dip == 90:
        assert shapely.get_coordinates(plane.geometry, include_z=True) == pytest.approx(
            plane.bounds[:2]
        )
    else:
        assert shapely.get_coordinates(plane.geometry, include_z=True)[
            :-1
        ] == pytest.approx(plane.bounds)

    assert np.isclose(plane.strike_grid, strike, atol=1e-6)

    # Check that the plane bounds orientation makes sense.
    assert (
        np.dot(plane.bounds[1] - plane.bounds[0], plane.bounds[2] - plane.bounds[3]) > 0
    )
    assert np.isclose(plane.strike_grid, strike, atol=1e-6)
    if plane.dip != 90:
        assert np.isclose(plane.dip_dir_grid, dip_dir, atol=1e-6)
        # The constructor should not care about plane bound orientation
        assert np.allclose(Plane(plane.bounds[::-1]).bounds, plane.bounds)
    assert np.allclose(plane.centroid, centroid * np.array([1, 1, 1000]), atol=1e-6)


# Test 1: Less than 4 points
def test_less_than_four_points():
    """Test that constructing a Plane with less than 4 points raises a ValueError."""
    bounds = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])  # Only 3 points
    with pytest.raises(ValueError, match="Bounds do not form a plane."):
        Plane(bounds)


# Test 2: More than 4 points
def test_more_than_four_points():
    """Test that constructing a Plane with more than 4 points raises a ValueError."""
    bounds = np.array(
        [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]]
    )  # 5 points
    with pytest.raises(ValueError, match="Bounds do not form a plane."):
        Plane(bounds)


# Test 3: Matrix rank not equal to 3
def test_matrix_rank_not_three():
    """Test that constructing a Plane with matrix rank not equal to 3 raises a ValueError."""
    bounds = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]])  # Rank < 3
    with pytest.raises(ValueError, match="Bounds do not form a plane."):
        Plane(bounds)


def test_plane_through_crs_origin():
    """A plane that passes through the origin of its CRS is a valid plane."""
    # A transverse Mercator projection centred on Santiago, so the centroid
    # of the plane is at (0, 0) and the vertical plane contains the origin.
    crs = pyproj.CRS.from_proj4(
        "+proj=tmerc +lat_0=-33.45 +lon_0=-70.66 +k=1 +x_0=0 +y_0=0 +datum=WGS84"
    )
    plane = Plane.from_centroid_strike_dip(
        np.array([-33.45, -70.66, 5.0]), dip=90, length=20, width=10, strike=30, crs=crs
    )
    assert plane.length == pytest.approx(20)
    assert plane.width == pytest.approx(10)
    assert plane.dip == pytest.approx(90)
    assert plane.strike == pytest.approx(30, abs=0.1)


# Test 4: Top points do not equal 2
def test_top_points_not_two():
    """Test that constructing a Plane with top points not equal to 2 raises a ValueError."""
    bounds = np.array(
        [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]
    )  # All points lie on the same top plane
    with pytest.raises(ValueError, match="Bounds do not form a plane."):
        Plane(bounds)


# Test 5: General invalid input (not forming a valid plane)
def test_general_invalid_input():
    """Test that constructing a Plane with invalid input raises a ValueError."""
    bounds = np.array(
        [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 2]]
    )  # Points do not form a plane
    with pytest.raises(ValueError, match="Bounds do not form a plane."):
        Plane(bounds)


def trace(
    start_trace_projected: npt.NDArray[np.float64], length: float, strike: float
) -> np.ndarray:
    # Do this in projected (easting, northing) coordinates to prevent any
    # issues with the coordinate system conversions
    strike_vec = np.array([np.sin(np.radians(strike)), np.cos(np.radians(strike))])
    end_trace_projected = start_trace_projected + strike_vec * length

    trace_projected = np.stack((start_trace_projected, end_trace_projected), axis=0)
    return projected_to_wgs_depth(trace_projected)


@st.composite
def valid_trace_definition(draw: st.DrawFn):
    trace_point_1 = draw(
        st.builds(
            coordinate,
            lat=st.floats(-50, -31),
            lon=st.floats(160, 180),
        )
    )
    assume(valid_coordinates(trace_point_1))
    trace_point_1_projected = wgs_depth_to_projected(trace_point_1)

    strike_grid = draw(st.floats(0, 359))
    strike_vec = np.array(
        [np.sin(np.radians(strike_grid)), np.cos(np.radians(strike_grid))]
    )
    length = draw(st.floats(0.1, 100)) * 1000
    trace_point_2_projected = trace_point_1_projected + strike_vec * length

    trace_points_projected = np.stack(
        (trace_point_1_projected, trace_point_2_projected), axis=0
    )
    assume(np.linalg.matrix_rank(trace_points_projected) == 2)

    dtop = draw(st.floats(0, 100))
    depth = draw(st.floats(1, 100))
    dip = draw(st.floats(1, 90))
    width = depth / np.sin(np.radians(dip))
    assume(width < 100)

    dip_dir_grid = (strike_grid + draw(st.floats(1, 179))) % 360
    assume(dip_dir_grid <= 359)
    assume(dip_dir_grid >= 1)
    if np.isclose(dip, 90):
        dip_dir_grid, dip_dir = 0, 0
    else:
        # The true bearing of a grid direction is the grid bearing plus the
        # meridian convergence at the top-left corner (trace_point_1).
        convergence = (
            pyproj.Proj(sources.DEFAULT_CRS)
            .get_factors(trace_point_1[1], trace_point_1[0])
            .meridian_convergence
        )
        dip_dir = (dip_dir_grid + convergence) % 360

    return (
        trace_points_projected,
        dtop,
        depth,
        dip,
        dip_dir,
        dip_dir_grid,
        strike_grid,
        length,
        width,
    )


@given(valid_trace_definition())
def test_plane_from_trace(data: tuple):
    (
        trace_points_projected,
        dtop,
        depth,
        dip,
        dip_dir,
        dip_dir_grid,
        strike_grid,
        length,
        width,
    ) = data

    plane = Plane.from_projected_trace(
        trace_points_projected, dtop, dtop + depth, dip, dip_dir_grid=dip_dir_grid
    )
    assert pytest.approx(plane.top_m, abs=1e-3) == dtop * 1000
    assert pytest.approx(plane.bottom_m, abs=1e-3) == (dtop + depth) * 1000
    assert pytest.approx(plane.dip, abs=1e-6) == dip
    assert pytest.approx(plane.dip_dir, abs=1e-1) == dip_dir
    assert pytest.approx(plane.dip_dir_grid, abs=1e-3) == dip_dir_grid
    assert pytest.approx(plane.strike_grid, abs=1e-6) == strike_grid
    assert pytest.approx(plane.width, abs=1e-3) == width
    assert pytest.approx(plane.length_m, abs=1e-3) == length
    assert pytest.approx(plane.projected_width, abs=1e-3) == width * np.cos(
        np.radians(dip)
    )
    if plane.dip == 90:
        assert shapely.get_coordinates(plane.geometry, include_z=True) == pytest.approx(
            plane.bounds[:2]
        )
    else:
        assert shapely.get_coordinates(plane.geometry, include_z=True)[
            :-1
        ] == pytest.approx(plane.bounds)

    # Generate plane using dip_dir
    plane = Plane.from_projected_trace(
        trace_points_projected, dtop, dtop + depth, dip, dip_dir=dip_dir
    )
    assert plane.top_m == pytest.approx(dtop * 1000, abs=1e-3)
    assert plane.bottom_m == pytest.approx((dtop + depth) * 1000, abs=1e-3)
    assert plane.dip == pytest.approx(dip, abs=1e-6)
    assert plane.dip_dir == pytest.approx(dip_dir, abs=10)
    assert plane.dip_dir_grid == pytest.approx(dip_dir_grid, abs=1)
    assert plane.strike_grid == pytest.approx(strike_grid, abs=1e-6)
    assert plane.width == pytest.approx(
        plane.projected_width / np.cos(np.radians(plane.dip)), abs=1e-6
    )
    assert pytest.approx(plane.length_m, abs=1e-3) == length
    assert shapely.get_coordinates(
        plane.trace_geometry, include_z=True
    ) == pytest.approx(plane.bounds[:2])

    if plane.dip == 90:
        assert shapely.get_coordinates(plane.geometry, include_z=True) == pytest.approx(
            plane.bounds[:2]
        )
    else:
        assert shapely.get_coordinates(plane.geometry, include_z=True)[
            :-1
        ] == pytest.approx(plane.bounds)


def test_invalid_trace_points():
    """Test that constructing a Plane with invalid trace points raises a ValueError."""
    trace_points = np.array([[0, 0], [1, 1], [2, 2]])  # 3 points
    with pytest.raises(ValueError, match="Trace points must be a 2x2 array."):
        Plane.from_projected_trace(trace_points, 0, 1, 45, 45)


def test_invalid_dip_dir_90_dip():
    """Test that constructing a Plane with an invalid dip direction raises a ValueError."""
    start_trace_point = np.asarray([-43.5321, 172.6362])
    end_trace_point = geo.ll_shift(start_trace_point[0], start_trace_point[1], 5, 0)
    trace_points_projected = wgs_depth_to_projected(
        np.stack((start_trace_point, end_trace_point), axis=0)
    )

    with pytest.raises(
        ValueError,
        match="Dip direction must be 0 for vertical faults.",
    ):
        Plane.from_projected_trace(trace_points_projected, 0, 1, 90, dip_dir_grid=20)


def test_missing_dip_dir():
    """Test that constructing a Plane without dip_dir or dip_dir_grid raises a ValueError."""
    trace_points = np.array([[0, 0], [1, 1]])
    with pytest.raises(
        ValueError, match="Must supply at least one of dip_dir or dip_dir_grid."
    ):
        Plane.from_projected_trace(trace_points, 0, 1, 45)


def test_both_dip_dir_provided():
    """Test that constructing a Plane with both dip_dir and dip_dir_grid raises a ValueError."""
    trace_points = np.array([[0, 0], [1, 1]])
    with pytest.raises(
        ValueError, match="Must supply at most one of dip_dir or dip_dir_grid."
    ):
        Plane.from_projected_trace(trace_points, 0, 1, 45, dip_dir=90, dip_dir_grid=90)


def test_fault_with_short_segments():
    """Check that a fault containing a less than 10m segment between two other segments does not raise an error."""
    trace_points_offset = np.array(
        [
            [0, 0],
            [100, 0],
            [2, 0],
            [300, 0],
        ]
    ).cumsum(axis=0)
    trace_points_projected = (
        wgs_depth_to_projected(np.array([-43.0, 172.0])) + trace_points_offset[:, ::-1]
    )
    planes = [
        Plane.from_projected_trace(
            trace_points_projected[i : i + 2], dip=90, dtop=0, dbottom=10, dip_dir=90
        )
        for i in range(len(trace_points_projected) - 1)
    ]
    with pytest.warns(UserWarning):
        _ = Fault(planes)


@pytest.mark.parametrize(
    "centroid, strike, dip, dip_dir, length, width, dtop, dbottom",
    [
        # Case where top and bottom depths are not consistent with dip and width
        (
            np.array([0, 0, 0]),
            45,
            30,
            None,
            10,
            5,
            1,
            2,
        ),
        # Case where top and bottom depths are not consistent with centroid depth
        (
            np.array([0, 0, 5]),
            45,
            30,
            None,
            10,
            5,
            1,
            10,
        ),
        # Case where neither top, bottom, nor centroid depth is given
        (
            np.array([0, 0]),
            45,
            30,
            None,
            10,
            5,
            None,
            None,
        ),
        # Case where centroid depth and dtop are inconsistent
        (
            np.array([0, 0, 5]),
            45,
            30,
            None,
            10,
            5,
            1,
            None,
        ),
        # Case where centroid depth and dbottom are inconsistent
        (
            np.array([0, 0, 5]),
            45,
            30,
            None,
            10,
            5,
            None,
            9,
        ),
    ],
)
def test_from_centroid_strike_dip_failure_cases(
    centroid: np.ndarray,
    strike: float,
    dip: float,
    dip_dir: float | None,
    length: float,
    width: float,
    dtop: float | None,
    dbottom: float | None,
):
    with pytest.raises(ValueError):
        Plane.from_centroid_strike_dip(
            centroid,
            dip,
            length,
            width,
            dtop=dtop,
            dbottom=dbottom,
            strike_grid=strike,
            dip_dir_grid=dip_dir,
        )


@pytest.mark.parametrize(
    "centroid, strike, dip, dip_dir, length, width, dtop, dbottom, expected_dtop, expected_dbottom",
    [
        # Case where both dtop and dbottom are None
        (np.array([0, 0, 5]), 45, 30, None, 10, 5, None, None, 5 - 5 / 4, 5 + 5 / 4),
        # Case where dtop is None and dbottom is provided
        (np.array([0, 0]), 45, 30, None, 10, 5, None, 10, 10 - 5 / 2, 10),
        # Case where dbottom is None and dtop is provided
        (np.array([0, 0]), 45, 30, None, 10, 5, 0, None, 0, 5 / 2),
    ],
)
def test_from_centroid_strike_dip_dtop_dbottom_derivation(
    centroid: np.ndarray,
    strike: float,
    dip: float,
    dip_dir: float | None,
    length: float,
    width: float,
    dtop: float | None,
    dbottom: float | None,
    expected_dtop: float,
    expected_dbottom: float,
):
    plane = Plane.from_centroid_strike_dip(
        centroid,
        dip,
        length,
        width,
        dtop=dtop,
        dbottom=dbottom,
        strike_grid=strike,
        dip_dir_grid=dip_dir,
    )
    assert np.isclose(plane.corners[0, -1], expected_dtop * 1000)
    assert np.isclose(plane.corners[-1, -1], expected_dbottom * 1000)


fault_plane = st.builds(
    Plane.from_centroid_strike_dip,
    centroid=st.builds(
        coordinate,
        lat=st.floats(-50, -31),
        lon=st.floats(160, 180),
        depth=st.floats(1, 10),
    ),
    length=st.floats(0.1, 1000),
    width=st.floats(0.1, 1000),
    strike_grid=st.floats(0, 179),
    dip_dir_grid=st.floats(5, 179),
    dip=st.floats(0.1, 90),
)


@given(
    plane=fault_plane,
    points=st.lists(
        st.builds(
            coordinate,
            lat=st.floats(-50, -31),
            lon=st.floats(160, 180),
            depth=st.floats(0, 100),
        ),
        min_size=1,
        max_size=5,
    ),
)
@settings(deadline=None)
def test_plane_rrup(plane: Plane, points: list[np.ndarray]):
    assume(plane.dip_dir >= plane.strike + 5)
    points_projected = wgs_depth_to_projected(np.array(points))

    def fault_coordinate_distance(
        fault_coordinates: np.ndarray, point_projected: np.ndarray
    ) -> np.ndarray:
        fault_point = wgs_depth_to_projected(
            plane.fault_coordinates_to_wgs_depth_coordinates(fault_coordinates)
        )
        return point_projected - fault_point

    optimized_res = np.array(
        [
            np.linalg.norm(
                sp.optimize.least_squares(
                    fault_coordinate_distance,
                    np.array([1 / 2, 1 / 2]),
                    bounds=([0] * 2, [1] * 2),
                    gtol=1e-5,
                    ftol=1e-5,
                    args=(point_projected,),
                ).fun
            )
            for point_projected in points_projected
        ]
    )
    np.testing.assert_allclose(
        plane.rrup_distance(projected_to_wgs_depth(points_projected)),
        optimized_res,
        rtol=1e-5,
        atol=1e-3,
    )


@given(
    plane=fault_plane,
    local_coordinates=nst.arrays(
        float,
        st.integers(1, 5).map(lambda n: (n, 2)),
        elements={"min_value": 0, "max_value": 1},
    ),
)
def test_plane_rrup_in_plane(plane: Plane, local_coordinates: np.ndarray):
    assume(plane.dip_dir >= plane.strike + 5)
    np.testing.assert_allclose(
        plane.rrup_distance(
            plane.fault_coordinates_to_wgs_depth_coordinates(local_coordinates)
        ),
        0,
        atol=1e-6,
    )


@given(
    plane=fault_plane,
    distance=st.floats(1, 1000),
)
@settings(deadline=None)
def test_plane_rjb(plane: Plane, distance: float):
    # if dip dir is too close to strike it will create a degenerate geometry that rjb distance isn't designed for anyway.
    assume(plane.dip_dir_grid >= plane.strike_grid + 1)
    assume(plane.dip != 90)
    buffer = shapely.buffer(plane.geometry, distance * 1000)
    points = projected_to_wgs_depth(np.array(buffer.exterior.coords))
    np.testing.assert_allclose(
        plane.rjb_distance(points),
        distance * 1000,
        atol=1e-4,
    )


def test_plane_rjb_single_point():
    plane = Plane.from_centroid_strike_dip(
        centroid=coordinate(-43.5, 172.5, 5),
        length=10,
        width=10,
        strike_grid=0,
        dip_dir_grid=90,
        dip=45,
    )
    distance = 10_000
    point = projected_to_wgs_depth(
        np.array(shapely.buffer(plane.geometry, distance).exterior.coords[0])
    )
    rjb = plane.rjb_distance(point)
    assert isinstance(rjb, float)
    assert np.isclose(rjb, distance, atol=1e-4)


@given(
    plane=fault_plane,
    local_coordinates=nst.arrays(
        float, (2,), elements={"min_value": 0, "max_value": 1}
    ),
)
@seed(1)
def test_plane_coordinate_inversion(plane: Plane, local_coordinates: np.ndarray):
    """Test the inversion of coordinate transformations for a Plane object."""
    assume(not np.isclose(plane.dip_dir, plane.strike))
    assert np.allclose(
        plane.wgs_depth_coordinates_to_fault_coordinates(
            plane.fault_coordinates_to_wgs_depth_coordinates(local_coordinates)
        ),
        local_coordinates,
        atol=1e-6,
    )


@given(
    plane=st.builds(
        Plane.from_centroid_strike_dip,
        centroid=st.builds(
            coordinate,
            lat=st.floats(-50, -31),
            lon=st.floats(160, 180),
            depth=st.floats(1, 10),
        ),
        length=st.floats(0.1, 1000),
        width=st.floats(0.1, 1000),
        strike_grid=st.floats(0, 179),
        dip=st.just(90),
    ),
    local_coordinates=nst.arrays(
        float, (2,), elements={"min_value": 0, "max_value": 1}
    ),
)
@seed(1)
def test_vertical_plane_coordinate_inversion(
    plane: Plane, local_coordinates: np.ndarray
):
    """Test the inversion of coordinate transformations for a Plane object."""
    assert np.allclose(
        plane.wgs_depth_coordinates_to_fault_coordinates(
            plane.fault_coordinates_to_wgs_depth_coordinates(local_coordinates)
        ),
        local_coordinates,
        atol=1e-6,
    )


def connected_fault(
    lengths: list[float], width: float, strike: float, start_coordinates: np.ndarray
) -> Fault:
    """Create a Fault object from connected planes."""
    strike_direction = np.array(
        [np.cos(np.radians(strike)), np.sin(np.radians(strike)), 0]
    )
    dip = 45  # Fixed dip for now
    dip_rotation = sp.spatial.transform.Rotation.from_rotvec(
        dip * strike_direction, degrees=True
    )
    dip_direction = np.array(
        [np.cos(np.radians(strike + 90)), np.sin(np.radians(strike + 90)), 0]
    )
    dip_direction = width * 1000 * dip_rotation.apply(dip_direction)
    # The directions above are in a right-handed (northing, easting, depth)
    # frame; plane bounds are (easting, northing, depth).
    strike_direction = strike_direction[[1, 0, 2]]
    dip_direction = dip_direction[[1, 0, 2]]
    start = np.append(wgs_depth_to_projected(start_coordinates), 0)
    cumulative_lengths = np.cumsum(np.array(lengths) * 1000)
    leading_edges = np.vstack(
        (start, start + np.outer(cumulative_lengths, strike_direction))
    )
    planes = [
        Plane(
            np.array(
                [
                    leading_edges[i],
                    leading_edges[i + 1],
                    leading_edges[i + 1] + dip_direction,
                    leading_edges[i] + dip_direction,
                ]
            )
        )
        for i in range(len(leading_edges) - 1)
    ]
    return Fault(planes)


@given(
    fault=st.builds(
        connected_fault,
        lengths=st.lists(st.floats(0.1, 100), min_size=1, max_size=5),
        width=st.floats(0.1, 100),
        strike=st.floats(0, 179),
        start_coordinates=st.builds(
            coordinate, lat=st.floats(-50, -31), lon=st.floats(160, 180)
        ),
    )
)
@settings(deadline=None)
def test_fault_reordering(fault: Fault):
    """Ensure that the plane order in faults is completely determined by the planes."""
    for order in itertools.permutations(range(len(fault.planes))):
        planes = [fault.planes[i] for i in order]
        fault_reorder = Fault(planes)
        assert np.allclose(fault_reorder.corners, fault.corners)


@given(
    fault=st.builds(
        connected_fault,
        lengths=st.lists(st.floats(0.1, 100), min_size=1, max_size=10),
        width=st.floats(0.1, 100),
        strike=st.floats(0, 179),
        start_coordinates=st.builds(
            coordinate, lat=st.floats(-50, -31), lon=st.floats(160, 180)
        ),
    ),
    distance=st.floats(1, 1000),
)
def test_fault_rjb(fault: Fault, distance: float):
    # if dip dir is too close to strike it will create a degenerate geometry that rjb distance isn't designed for anyway.
    buffer = shapely.buffer(fault.geometry, distance * 1000)
    points = projected_to_wgs_depth(np.array(buffer.exterior.coords))
    np.testing.assert_allclose(
        fault.rjb_distance(points),
        distance * 1000,
        atol=1e-4,
    )


@given(
    fault=st.builds(
        connected_fault,
        lengths=st.lists(st.floats(0.1, 100), min_size=1, max_size=10),
        width=st.floats(0.1, 100),
        strike=st.floats(0, 179),
        start_coordinates=st.builds(
            coordinate, lat=st.floats(-50, -31), lon=st.floats(160, 180)
        ),
    ),
    points=st.lists(
        st.builds(
            coordinate,
            lat=st.floats(-50, -31),
            lon=st.floats(160, 180),
            depth=st.floats(0, 100),
        ),
        min_size=1,
        max_size=5,
    ),
)
@settings(deadline=None)
def test_fault_rrup(fault: Fault, points: list[np.ndarray]):
    # The fault rrup should be equal to the smallest rrup among the planes in the fault,
    # computed independently for each point.
    points_array = np.array(points)
    fault_rrup = np.atleast_1d(fault.rrup_distance(points_array))
    plane_rrup = np.min(
        [np.atleast_1d(plane.rrup_distance(points_array)) for plane in fault.planes],
        axis=0,
    )
    np.testing.assert_allclose(plane_rrup, fault_rrup, atol=1e-3)


@given(
    fault=st.builds(
        connected_fault,
        lengths=st.lists(st.floats(0.1, 100), min_size=1, max_size=10),
        width=st.floats(0.1, 100),
        strike=st.floats(0, 179),
        start_coordinates=st.builds(
            coordinate, lat=st.floats(-50, -31), lon=st.floats(160, 180)
        ),
    )
)
def test_fault_construction(fault: Fault):
    """Test the construction of a Fault object from connected planes."""
    assert fault.width == fault.planes[0].width
    assert fault.dip_dir == fault.planes[0].dip_dir
    assert fault.dip_dir_grid == fault.planes[0].dip_dir_grid
    assert fault.dip == fault.planes[0].dip
    assert fault.corners.shape == (4 * len(fault.planes), 3)
    assert np.isclose(fault.area(), np.sum([plane.area for plane in fault.planes]))
    assert shapely.equals(
        fault.geometry, shapely.union_all([plane.geometry for plane in fault.planes])
    )
    assert fault.trace_geometry.equals(
        shapely.union_all([plane.trace_geometry for plane in fault.planes])
    )
    assert np.allclose(
        fault.wgs_depth_coordinates_to_fault_coordinates(fault.centroid),
        np.array([1 / 2, 1 / 2]),
    )


@given(
    fault=st.builds(
        connected_fault,
        lengths=st.lists(st.floats(0.1, 100), min_size=1, max_size=10),
        strike=st.just(0),
        width=st.floats(0.1, 10),
        start_coordinates=st.builds(
            coordinate, lat=st.floats(-50, -31), lon=st.floats(160, 180)
        ),
    ),
    other_fault=st.builds(
        connected_fault,
        lengths=st.lists(st.floats(0.1, 100), min_size=1, max_size=10),
        strike=st.just(0),
        width=st.floats(0.1, 10),
        start_coordinates=st.builds(
            coordinate, lat=st.floats(-50, -31), lon=st.floats(160, 180)
        ),
    ),
)
@settings(deadline=1000)
@seed(1)
def test_fault_closest_point_comparison(fault: Fault, other_fault: Fault):
    """Test the closest point comparison between two Fault objects."""
    pairwise_distance = sp.spatial.distance.cdist(fault.bounds, other_fault.bounds)
    assume(pairwise_distance.min() > 1)
    point_a, point_b = sources.closest_point_between_sources(fault, other_fault)
    x, y = np.meshgrid(np.linspace(0, 1, num=10), np.linspace(0, 1, num=10))
    local_coords = np.c_[x.ravel(), y.ravel()]
    points_on_a = np.array(
        [
            fault.fault_coordinates_to_wgs_depth_coordinates(coord)
            for coord in local_coords
        ]
    )
    points_on_b = np.array(
        [
            other_fault.fault_coordinates_to_wgs_depth_coordinates(coord)
            for coord in local_coords
        ]
    )
    min_distance = np.min(
        coordinates.distance_between_wgs_depth_coordinates(points_on_a, points_on_b)
    )
    assume(min_distance > 0)
    computed_distance = coordinates.distance_between_wgs_depth_coordinates(
        fault.fault_coordinates_to_wgs_depth_coordinates(point_a),
        other_fault.fault_coordinates_to_wgs_depth_coordinates(point_b),
    )
    assert computed_distance < min_distance or np.isclose(
        computed_distance, min_distance, atol=1e-1
    )


@pytest.mark.parametrize(
    "planes, expected_message",
    [
        # Inconsistent dip directions
        (
            [
                Plane.from_centroid_strike_dip(
                    np.array([-41.2865, 174.7762, 50]),
                    30,
                    4,
                    4,
                    strike_grid=0,
                    dip_dir_grid=30,
                ),
                Plane.from_centroid_strike_dip(
                    projected_to_wgs_depth(
                        wgs_depth_to_projected(np.array([-41.2865, 174.7762, 50]))
                        + np.array([0, 4000, 0], dtype=float)
                        + np.array([26.04670979, -15.3426846, 0.0])
                    ),
                    30,
                    4,
                    4,
                    strike_grid=0,
                    dip_dir_grid=31,
                ),
            ],
            "Fault must have a constant dip direction",
        ),
        # Inconsistent dip angles
        (
            [
                Plane.from_centroid_strike_dip(
                    np.array([-41.2865, 174.7762, 5000]),
                    30,
                    4,
                    4,
                    strike_grid=0,
                    dip_dir_grid=30,
                ),
                Plane.from_centroid_strike_dip(
                    np.array(
                        [-41.2865 + 0.036, 174.7862, 5000]
                    ),  # 1 degree of latitude is approximately 111 km
                    31,
                    4,
                    4,
                    strike_grid=0,
                    dip_dir_grid=30,
                ),
            ],
            "Fault must have a constant dip",
        ),
        # Inconsistent widths
        (
            [
                Plane.from_centroid_strike_dip(
                    np.array([-41.2865, 174.7762, 5000]),
                    30,
                    4,
                    4.01,
                    strike_grid=0,
                    dip_dir_grid=30,
                ),
                Plane.from_centroid_strike_dip(
                    np.array(
                        [-41.2865 + 0.036, 174.7862, 5000]
                    ),  # 1 degree of latitude is approximately 111 km
                    30,
                    4,
                    4,
                    strike_grid=0,
                    dip_dir_grid=30,
                ),
            ],
            "Fault must have constant width",
        ),
        # Not connected end-to-end
        (
            [
                Plane.from_centroid_strike_dip(
                    np.array([-41.2865, 174.7762, 5000]),
                    30,
                    4,
                    4,
                    strike_grid=0,
                    dip_dir_grid=30,
                ),
                Plane.from_centroid_strike_dip(
                    np.array(
                        [-41.2865 + 0.05, 174.7862, 5000]
                    ),  # 1 degree of latitude is approximately 111 km
                    30,
                    4,
                    4,
                    strike_grid=0,
                    dip_dir_grid=30,
                ),
            ],
            "Fault planes must be connected",
        ),
    ],
)
def test_fault_construction_failures(planes: list[Plane], expected_message: str):
    with pytest.raises(ValueError) as excinfo:
        Fault(planes=planes)
    assert expected_message in str(excinfo.value)


def test_fault_cyclic_planes_raises_value_error():
    """Planes whose strike edges form a cycle raise a ValueError (issue #151)."""
    origin = wgs_depth_to_projected(np.array([-43.5, 172.6]))
    trace = np.array([origin, origin + [0.0, 10000.0]])
    # Same trace, dipping in opposite directions: each plane's right edge
    # meets the other's left edge, so the connectivity graph is a 2-cycle.
    a = Plane.from_projected_trace(trace, 0, 10, 45, dip_dir_grid=90)
    b = Plane.from_projected_trace(trace, 0, 10, 45, dip_dir_grid=270)
    with pytest.raises(ValueError, match="Fault planes must be connected in a line"):
        Fault([a, b])


@pytest.mark.parametrize(
    ("fault_name"),
    [
        "Alpine: Caswell",
        "Alpine: Caswell - South George",
        "Alpine: George landward",
        "Alpine: George to Jacksons",
        "Alpine: Jacksons to Kaniere",
        "Alpine: Resolution - Charles",
        "Alpine: Resolution - Dagg",
        "Alpine: Resolution - Five Fingers",
        "Hope: Hanmer NW",
        "Hope: Hurunui",
        "Hope: Kakapo-2-Hamner",
        "Kakapo",
        "Kelly",
    ],
)
def test_load_fault(fault_name: str):
    with open(DATA_PATH / "alpine_faults.json") as f:
        fault_json = json.load(f)[fault_name]

    corners = np.array(
        [
            [corner["latitude"], corner["longitude"], corner["depth"]]
            for corner in fault_json["corners"]
        ]
    ).reshape((-1, 4, 3))
    dip = fault_json["dip"]
    dip_dir = fault_json["dip_dir"]
    fault = Fault(planes=[Plane.from_corners(c) for c in corners])
    assert fault.dip == pytest.approx(dip, abs=0.5)
    assert fault.dip_dir == pytest.approx(dip_dir, abs=1)


def generate_sheared_fault_with_lengths(
    lengths: np.ndarray,
    shears: np.ndarray,
    width: float,
    dip: float,
    strike: float,
    start_coordinates: np.ndarray,
) -> Fault:
    dip_rotvec = sp.spatial.transform.Rotation.from_rotvec(
        np.array([dip, 0, 0]), degrees=True
    )
    strike_rotvec = sp.spatial.transform.Rotation.from_rotvec(
        np.array([0, 0, strike]), degrees=True
    )
    trace_lengths = np.sqrt(lengths**2 - shears**2)
    trace = np.zeros((len(lengths) + 1, 3))
    trace[1:, 0] = np.cumsum(trace_lengths)

    bottom_trace = trace.copy()
    bottom_trace[:, 1] = width

    trace = dip_rotvec.apply(trace)
    bottom_trace = dip_rotvec.apply(bottom_trace)

    trace[1:, 1] += shears.cumsum()
    bottom_trace[1:, 1] += shears.cumsum()

    trace = strike_rotvec.apply(trace)
    bottom_trace = strike_rotvec.apply(bottom_trace)

    trace += start_coordinates
    bottom_trace += start_coordinates

    return Fault(
        [
            Plane(
                np.array(
                    [
                        trace[i],
                        trace[i + 1],
                        bottom_trace[i + 1],
                        bottom_trace[i],
                    ]
                )
            )
            for i in range(len(lengths))
        ]
    )


@st.composite
def fault(
    draw: st.DrawFn,
    min_segments: int = 1,
    max_segments: int = 10,
    min_length: float = 0.1,
    max_length: float = 100,
    max_dip: float = 90,
    max_width: float = 100,
) -> Fault:
    lengths = draw(
        st.lists(
            st.floats(min_length, max_length),
            min_size=min_segments,
            max_size=max_segments,
        )
    )
    shears = [draw(st.floats(0.95 * -length, 0.95 * length)) for length in lengths]
    width = draw(st.floats(0.1, max_width)) * 1000
    dip = draw(st.floats(1, max_dip))
    strike = draw(st.floats(0, 360))
    start_coordinates = wgs_depth_to_projected(
        draw(
            st.builds(
                coordinate,
                lat=st.floats(-47, -34),
                lon=st.floats(165, 178),
                depth=st.just(0),
            )
        )
    )
    return generate_sheared_fault_with_lengths(
        np.array(lengths) * 1000,
        np.array(shears) * 1000,
        width,
        dip,
        strike,
        start_coordinates,
    )


@given(fault(min_segments=2, max_segments=10, min_length=0.4, max_length=100))
def test_simplify_fault(fault: Fault):
    tolerance = 0.4
    simplified_fault = sources.simplify_fault(fault, tolerance)
    for plane in simplified_fault.planes:
        assert plane.length > tolerance or plane.length == pytest.approx(tolerance)

    consecutive_small_planes = False
    for plane, next_plane in itertools.pairwise(fault.planes):
        if plane.length < tolerance and next_plane.length < tolerance:
            consecutive_small_planes = True
            break

    if not consecutive_small_planes:
        assert len(simplified_fault.planes) == sum(
            1
            for plane in fault.planes
            if plane.length > tolerance or np.isclose(plane.length, tolerance)
        )

    # Check that the simplified fault is similar to the original fault
    assert simplified_fault.area() / fault.area() == pytest.approx(1, abs=0.2)


def test_simplify_fault_absorbs_into_smaller_deviation():
    """Regression test for #114.

    The short middle plane should be absorbed into whichever neighbour
    causes the smaller deviation from the original trace, not always
    into the right-hand neighbour. Here P1 is collinear with P0 and P2,
    so absorbing the short P1-P2 plane into its left neighbour (P0-P1)
    reproduces the original trace exactly, while absorbing into the
    right neighbour (P2-P3) discards the real corner at P2.
    """
    origin_projected = np.array([1570000.0, 5180000.0])
    trace_points_projected = origin_projected + np.array(
        [
            [0.0, 0.0],
            [0.0, 10000.0],
            [0.0, 10500.0],
            [1000.0, 20500.0],
        ]
    )
    fault = Fault(
        [
            Plane.from_projected_trace(
                trace_points_projected[i : i + 2].copy(), 0, 10, 90, dip_dir_grid=0
            )
            for i in range(3)
        ]
    )

    simplified_fault = sources.simplify_fault(fault, 1.0)

    assert len(simplified_fault.planes) == 2
    trace = np.vstack(
        [simplified_fault.planes[0].bounds[0]]
        + [plane.bounds[1] for plane in simplified_fault.planes]
    )
    np.testing.assert_allclose(trace[:, :2], trace_points_projected[[0, 2, 3]])


@given(
    st.lists(
        fault(min_segments=2, max_segments=10, min_length=0.4, max_length=100),
        min_size=2,
        max_size=10,
    ),
)
def test_sources_as_geojson(faults: list[Fault]):
    geojson = json.loads(sources.sources_as_geojson_features(faults))
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == len(faults)
    for feature in geojson["features"]:
        assert feature["type"] == "Feature"
        assert feature["geometry"]["type"] in {
            "Polygon",
            "MultiPolygon",
            "LineString",
            "MultiLineString",
        }


@given(
    fault=st.builds(
        connected_fault,
        lengths=st.lists(st.floats(0.1, 100), min_size=1, max_size=5),
        width=st.floats(0.1, 100),
        strike=st.floats(0, 179),
        start_coordinates=st.builds(
            coordinate, lat=st.floats(-50, -31), lon=st.floats(160, 180)
        ),
    )
)
def test_fault_from_trace(fault: Fault):
    trace = projected_to_wgs_depth(fault.trace[:, :2])

    # Remove duplicated points
    if len(fault.planes) > 1:
        trace = np.concatenate(
            (trace[0, None], trace[1:-1, :][::2], trace[-1, None]), axis=0
        )

    new_fault = Fault.from_trace_points(
        trace,
        min(fault.bounds[:, 2]) / 1000,
        max(fault.bounds[:, 2]) / 1000,
        fault.dip,
        dip_dir_grid=fault.dip_dir_grid,
    )

    assert pytest.approx(new_fault.dip, abs=1e-6) == fault.dip
    assert pytest.approx(new_fault.dip_dir, abs=1e-3) == fault.dip_dir
    assert np.allclose(new_fault.trace, fault.trace, atol=1e-3)
    assert np.allclose(new_fault.bounds, fault.bounds, atol=1e-3)


@pytest.mark.parametrize(
    "top_a, bottom_a, top_b, bottom_b, min_depth_km, expect_error, expected_dip_a, expected_dip_b",
    [
        (0, 10000, 0, 12000, 5, False, 0.5, 0.416666666667),
        (0, 10000, 0, 10000, 10, True, None, None),
        (0, 10000, 0, 10000, 15, True, None, None),
        (0, 100, 0, 100, 0.01, False, 0.1, 0.1),
    ],
)
def test_closest_points_beneath(
    top_a: float,
    bottom_a: float,
    top_b: float,
    bottom_b: float,
    min_depth_km: float,
    expect_error: bool,
    expected_dip_a: float,
    expected_dip_b: float,
):
    source_a = MagicMock()
    source_a.top_m = top_a
    source_a.bottom_m = bottom_a

    source_b = MagicMock()
    source_b.top_m = top_b
    source_b.bottom_m = bottom_b

    with patch("source_modelling.sources.closest_point_between_sources") as mock_cpbs:
        mock_cpbs.return_value = ("mock_a", "mock_b")

        if expect_error:
            with pytest.raises(ValueError):
                sources.closest_points_beneath(source_a, source_b, min_depth_km)
            return

        result = sources.closest_points_beneath(source_a, source_b, min_depth_km)

        assert result == ("mock_a", "mock_b")

        args = mock_cpbs.call_args[0]
        assert args[0] is source_a
        assert args[1] is source_b

        a_bounds, b_bounds = args[2], args[3]

        assert a_bounds.min_strike == 0
        assert a_bounds.max_strike == 1
        assert b_bounds.min_strike == 0
        assert b_bounds.max_strike == 1

        assert float(a_bounds.min_dip) == pytest.approx(expected_dip_a)
        assert a_bounds.max_dip == 1
        assert float(b_bounds.min_dip) == pytest.approx(expected_dip_b)
        assert b_bounds.max_dip == 1


def test_single_fault_rx_ry():
    # Deliberately testing the rx/ry calculations with a simple edge case
    # because the mathematics is tested rigorously in the test_rx_ry.py module
    trace = np.array([[-43.0, 172.0], [-43.1, 172.0], [-43.2, 172.0]])
    fault_a = Fault.from_trace_points(
        trace,
        dtop=0,
        dbottom=10,
        dip=90,
        dip_dir_grid=0.0,
    )
    rx, ry = fault_a.rx_ry_distance(np.array([-43.0, 172.0]))

    assert rx.ndim == 0
    assert rx.item() == pytest.approx(0)
    assert ry.item() == pytest.approx(0)

    rx1 = fault_a.rx_distance(np.array([-43.0, 172.0]))
    ry1 = fault_a.ry_distance(np.array([-43.0, 172.0]))
    assert rx == rx1
    assert ry == ry1


def test_plane_rx_ry():
    plane_a = Plane.from_centroid_strike_dip(
        np.array([-43.0, 172.0]),
        dip=90,
        length=1.0,
        width=1.0,
        dtop=0.0,
        dbottom=1.0,
        strike=0.0,
    )
    rx, ry = plane_a.rx_ry_distance(np.array([-43.0, 172.0]))

    assert rx.ndim == 0
    assert rx.item() == pytest.approx(0)
    # Point roughly half way down the trace
    assert ry.item() == pytest.approx(500.0)

    rx1 = plane_a.rx_distance(np.array([-43.0, 172.0]))
    ry1 = plane_a.ry_distance(np.array([-43.0, 172.0]))
    assert rx == rx1
    assert ry == ry1


def test_multi_fault_rx_ry():
    trace = np.array([[-43.0, 172.0], [-43.1, 172.0], [-43.2, 172.0]])
    fault_a = Fault.from_trace_points(
        trace,
        dtop=0,
        dbottom=10,
        dip=90,
        dip_dir_grid=0.0,
    )

    trace = np.array([[-44.0, 172.0], [-44.1, 172.0], [-44.2, 172.0]])
    fault_b = Fault.from_trace_points(
        trace,
        dtop=0,
        dbottom=10,
        dip=90,
        dip_dir_grid=0.0,
    )

    rx, ry = multi_fault_rx_ry_distance([fault_a, fault_b], np.array([-43.0, 172.0]))

    assert rx == pytest.approx(0.0)
    assert ry == pytest.approx(0.0)


def _vertical_plane() -> Plane:
    """Build a strictly vertical plane (dip == 90) from projected corners."""
    origin = wgs_depth_to_projected(np.array([-43.5, 172.6, 0.0]))
    along_strike = np.array([10000.0, 10000.0, 0.0])
    down_dip = np.array([0.0, 0.0, 10000.0])
    return Plane(
        np.array(
            [
                origin,
                origin + along_strike,
                origin + along_strike + down_dip,
                origin + down_dip,
            ]
        )
    )


def test_vertical_plane_with_depth_is_unaffected():
    """A vertical plane still inverts exactly when depth is supplied."""
    plane = _vertical_plane()
    assert plane.dip == 90.0
    assert np.allclose(
        plane.wgs_depth_coordinates_to_fault_coordinates(plane.centroid), [0.5, 0.5]
    )


def test_vertical_plane_without_depth_reports_the_real_cause():
    """A vertical plane queried without depth must say depth is required.

    Regression test: ``coordinate_length`` was forced to 3 whenever
    ``dip == 90``, regardless of the input's dimensionality, so a 2D query
    raised a broadcast error ("operands could not be broadcast together with
    shapes (2,) (3,)") which ``Fault`` then swallowed and reported as "not on
    fault" -- for a point that is on the fault.
    """
    plane = _vertical_plane()
    centroid_2d = plane.centroid[:2]

    with pytest.raises(ValueError, match="Depth is required"):
        plane.wgs_depth_coordinates_to_fault_coordinates(centroid_2d)

    # and the cause must survive Fault's per-plane loop rather than being
    # reported as a geometric miss
    with pytest.raises(ValueError, match="Depth is required"):
        Fault([plane]).wgs_depth_coordinates_to_fault_coordinates(centroid_2d)


def test_fault_still_reports_genuine_misses_as_not_on_fault():
    """Points genuinely off the fault must still raise "not on fault"."""
    fault = Fault([_vertical_plane()])
    with pytest.raises(ValueError, match="not on fault"):
        fault.wgs_depth_coordinates_to_fault_coordinates(np.array([-41.0, 174.0, 0.0]))


def _example_point() -> Point:
    return Point.from_lat_lon_depth(
        np.array([-43.5, 172.6, 5000.0]),
        length_m=1000.0,
        width_m=1000.0,
        strike=0.0,
        dip=45.0,
        dip_dir=90.0,
    )


def test_point_geojson_is_lon_lat():
    """The GeoJSON for a point gives (lon, lat), the GeoJSON axis order."""
    geometry = json.loads(_example_point().geojson)
    assert geometry["type"] == "Point"
    assert geometry["coordinates"] == pytest.approx([172.6, -43.5])


def test_point_coordinates_out_of_bounds():
    """Points far from the source point have no fault-local coordinates."""
    point = _example_point()
    # 400 m away is within the 500 m half-length, 5 km away is not.
    near = projected_to_wgs_depth(point.bounds + np.array([400.0, 0.0, 0.0]))
    far = projected_to_wgs_depth(point.bounds + np.array([5000.0, 0.0, 0.0]))
    assert np.allclose(point.wgs_depth_coordinates_to_fault_coordinates(near), 0.5)
    with pytest.raises(ValueError, match="out of bounds for point source"):
        point.wgs_depth_coordinates_to_fault_coordinates(far)


def test_plane_geojson_matches_corners():
    """The GeoJSON polygon for a plane traces its corners in (lon, lat) order."""
    plane = Plane.from_centroid_strike_dip(
        np.array([-43.5, 172.6, 5.0]),
        dip=45,
        length=10,
        width=5,
        strike_grid=0,
        dip_dir_grid=90,
    )
    geometry = json.loads(plane.geojson)
    assert geometry["type"] == "Polygon"
    ring = np.array(geometry["coordinates"][0])
    # A closed ring of the four corners.
    assert ring.shape == (5, 2)
    assert np.allclose(ring[0], ring[-1])
    assert np.allclose(ring[:-1], plane.corners[:, 1::-1])


def test_vertical_plane_geojson_is_trace():
    """A vertical plane's GeoJSON is its surface trace as a LineString."""
    plane = _vertical_plane()
    geometry = json.loads(plane.geojson)
    assert geometry["type"] == "LineString"
    assert np.allclose(np.array(geometry["coordinates"]), plane.corners[:2, 1::-1])


@pytest.mark.parametrize(
    "kwargs, expected_message",
    [
        (
            # dtop/dbottom agree with dip and width, but not with centroid depth.
            {
                "centroid": np.array([-43.5, 172.6, 10.0]),
                "dtop": 1.0,
                "dbottom": 1.0 + 4 * np.sin(np.radians(30)),
                "strike_grid": 0,
            },
            "not consistent with centroid depth",
        ),
        (
            {"centroid": np.array([-43.5, 172.6]), "dtop": 0.0},
            "exactly one of strike or grid strike",
        ),
        (
            {
                "centroid": np.array([-43.5, 172.6]),
                "dtop": 0.0,
                "strike": 0,
                "strike_grid": 0,
            },
            "exactly one of strike or grid strike",
        ),
        (
            {
                "centroid": np.array([-43.5, 172.6]),
                "dtop": 0.0,
                "strike_grid": 0,
                "dip_dir": 90,
                "dip_dir_grid": 90,
            },
            "at most one of dip direction or grid dip direction",
        ),
    ],
)
def test_from_centroid_strike_dip_argument_errors(kwargs: dict, expected_message: str):
    with pytest.raises(ValueError, match=expected_message):
        Plane.from_centroid_strike_dip(dip=30, length=4, width=4, **kwargs)


def test_from_centroid_strike_dip_wgs_dip_dir():
    """A WGS84 dip direction is honoured when building a plane."""
    plane = Plane.from_centroid_strike_dip(
        np.array([-43.5, 172.6, 5.0]),
        dip=45,
        length=10,
        width=5,
        strike=10,
        dip_dir=100,
    )
    # Bearings are converted at the centroid but read back at the top-left
    # corner, so they only agree approximately.
    assert plane.strike == pytest.approx(10, abs=0.1)
    assert plane.dip_dir == pytest.approx(100, abs=0.1)
    assert plane.dip == pytest.approx(45)
    assert np.allclose(plane.centroid, [-43.5, 172.6, 5000.0])


def test_fault_from_corners_and_depths():
    """Fault.from_corners rebuilds the fault (in strike order) from plane corners."""
    trace = projected_to_wgs_depth(
        wgs_depth_to_projected(np.array([-43.5, 172.6]))
        + np.array([[0.0, 0.0], [0.0, 5000.0], [0.0, 12000.0]])
    )
    fault = Fault.from_trace_points(trace, 1, 11, 60, dip_dir_grid=90)
    shuffled_corners = fault.corners.reshape((-1, 4, 3))[::-1]

    rebuilt = Fault.from_corners(shuffled_corners)

    assert len(rebuilt.planes) == 2
    assert np.allclose(rebuilt.bounds, fault.bounds, atol=1e-3)
    assert rebuilt.top_m == pytest.approx(1000)
    assert rebuilt.bottom_m == pytest.approx(11000)


def test_fault_rjb_single_point():
    fault = connected_fault([5, 10], 5, 30, np.array([-43.5, 172.6]))
    distance = 10_000
    point = projected_to_wgs_depth(
        np.array(shapely.buffer(fault.geometry, distance).exterior.coords[0])
    )
    rjb = fault.rjb_distance(point)
    assert isinstance(rjb, float)
    assert rjb == pytest.approx(distance, abs=1e-4)
    # A point inside the surface projection is at zero distance.
    assert fault.rjb_distance(fault.centroid) == pytest.approx(0, abs=1e-6)


def _straight_fault(
    lengths_m: list[float], dip_dir_grid: list[float] | None = None
) -> Fault:
    """Build a north-striking, 45 degree dipping fault with segments of the given lengths."""
    origin = wgs_depth_to_projected(np.array([-43.5, 172.6]))
    offsets = np.concatenate(([0.0], np.cumsum(lengths_m)))
    trace = origin + np.column_stack((np.zeros_like(offsets), offsets))
    dip_dir_grid = dip_dir_grid or [90.0] * len(lengths_m)
    return Fault(
        [
            Plane.from_projected_trace(trace[i : i + 2], 0, 10, 45, dip_dir_grid=dd)
            for i, dd in enumerate(dip_dir_grid)
        ]
    )


def test_simplify_fault_single_plane():
    fault = _straight_fault([100.0])
    simplified = sources.simplify_fault(fault, 1.0)
    assert len(simplified.planes) == 1
    assert np.allclose(simplified.bounds, fault.bounds)
    # The output does not alias the input planes.
    assert simplified.planes[0] is not fault.planes[0]


@pytest.mark.parametrize(
    "lengths_m, dip_dir_grid, expected_lengths_m",
    [
        # A short first segment is absorbed into its right neighbour.
        ([200.0, 5000.0, 5000.0], None, [5200.0, 5000.0]),
        # A short last segment is absorbed into its left neighbour.
        ([5000.0, 5000.0, 200.0], None, [5000.0, 5200.0]),
        # A short middle segment of a planar fault: both choices deviate
        # equally, so it is absorbed into its right neighbour.
        ([5000.0, 200.0, 5000.0], None, [5000.0, 5200.0]),
        # The choice depends only on the trace deviation, so a short middle
        # segment with a slightly different dip direction on a straight trace
        # is still absorbed into its right neighbour.
        ([5000.0, 200.0, 5000.0], [90.0, 90.5, 90.0], [5000.0, 5200.0]),
        # Absorption stops once no segment is below tolerance: the merged
        # 500 m segment is long enough, so it is not absorbed further.
        ([200.0, 300.0, 5000.0, 400.0], None, [500.0, 5000.0, 400.0]),
        # Two short segments in a row are absorbed one after the other.
        ([5000.0, 100.0, 100.0, 5000.0], None, [5000.0, 5200.0]),
    ],
)
def test_simplify_fault_absorbs_short_segments(
    lengths_m: list[float],
    dip_dir_grid: list[float] | None,
    expected_lengths_m: list[float],
):
    fault = _straight_fault(lengths_m, dip_dir_grid)
    simplified = sources.simplify_fault(fault, 0.35)

    assert simplified.lengths * 1000 == pytest.approx(expected_lengths_m, abs=1e-3)
    assert simplified.length == pytest.approx(fault.length)
    # The ends of the fault trace are preserved.
    assert np.allclose(simplified.bounds[0], fault.bounds[0])
    assert np.allclose(simplified.bounds[-3], fault.bounds[-3])
    # The input fault is untouched.
    assert len(fault.planes) == len(lengths_m)


def test_absorb_planes():
    left, right = _straight_fault([3000.0, 4000.0]).planes
    merged = sources.absorb_planes(left, right)
    assert np.allclose(
        merged.bounds,
        [left.bounds[0], right.bounds[1], right.bounds[2], left.bounds[3]],
    )
    assert merged.length == pytest.approx(7)
    assert merged.dip == pytest.approx(45)


def test_closest_point_between_sources_escapes_local_minimum():
    """A bent fault traps an optimiser started from the midpoints.

    Fault A zigzags between y = 0 and y = 30 km; fault B lies beyond A's
    first vertex. The closest approach is from B's far end, (-7, -5) km,
    to A's first vertex, (0, 0) km: sqrt(7**2 + 5**2) = 8.60 km. Started
    from the midpoints, the optimiser stopped at 41.9 km.
    """
    origin = wgs_depth_to_projected(np.array([-43.5, 172.0]))

    def vertical_fault(trace: list[tuple[float, float]]) -> Fault:
        depth = np.array([0.0, 0.0, 10e3])
        corners = [np.append(origin + np.array(point), 0.0) for point in trace]
        return Fault(
            [
                Plane(np.array([top, bottom, bottom + depth, top + depth]))
                for top, bottom in itertools.pairwise(corners)
            ]
        )

    fault_a = vertical_fault([(0, 0), (20e3, 30e3), (40e3, 0), (60e3, 30e3), (80e3, 0)])
    fault_b = vertical_fault([(-10e3, -10e3), (-7e3, -5e3)])
    point_a, point_b = sources.closest_point_between_sources(fault_a, fault_b)
    distance = np.linalg.norm(
        wgs_depth_to_projected(
            fault_a.fault_coordinates_to_wgs_depth_coordinates(point_a)
        )
        - wgs_depth_to_projected(
            fault_b.fault_coordinates_to_wgs_depth_coordinates(point_b)
        )
    )
    assert distance == pytest.approx(np.hypot(7e3, 5e3), rel=1e-3)


def test_closest_point_between_sources_does_not_stall_on_an_edge_seed():
    """The closest grid seed can lie on a fault edge, where the optimiser stalls.

    Cape Foulwind 1 and Hohonu: South (NZ NSHM 2022 rupture 114572) are
    14.49 km apart. Started only from the closest grid seed, on the end of
    Hohonu: South, the optimiser stopped at 15.44 km, beyond the 15 km jump
    limit, which disconnected 13 ruptures.
    """
    with open(DATA_PATH / "closest_point_faults.json") as f:
        fault_json = json.load(f)

    def load(name: str) -> Fault:
        corners = np.array(
            [
                [corner["latitude"], corner["longitude"], corner["depth"]]
                for corner in fault_json[name]["corners"]
            ]
        ).reshape((-1, 4, 3))
        return Fault(planes=[Plane.from_corners(c) for c in corners])

    fault_a, fault_b = load("Cape Foulwind 1"), load("Hohonu: South")
    point_a, point_b = sources.closest_point_between_sources(fault_a, fault_b)
    distance = np.linalg.norm(
        wgs_depth_to_projected(
            fault_a.fault_coordinates_to_wgs_depth_coordinates(point_a)
        )
        - wgs_depth_to_projected(
            fault_b.fault_coordinates_to_wgs_depth_coordinates(point_b)
        )
    )
    assert distance < 14.6e3


# Non-NZ projected CRSs: Santiago, Chile in UTM zone 19S and Los Angeles,
# USA in UTM zone 11N. NZTM would scale lengths there by ~1.5.
NON_NZ_CRS_CASES = [
    pytest.param(np.array([-33.45, -70.66, 10.0]), 32719, id="chile-utm19s"),
    pytest.param(np.array([34.05, -118.25, 10.0]), 32611, id="california-utm11n"),
]


@pytest.mark.parametrize("centroid, epsg", NON_NZ_CRS_CASES)
def test_plane_geometry_in_non_nz_crs(centroid: np.ndarray, epsg: int):
    """Length, width, strike and dip are correct in a local (non-NZTM) CRS."""
    crs = pyproj.CRS.from_epsg(epsg)
    plane = Plane.from_centroid_strike_dip(
        centroid, dip=30, length=20, width=10, strike=20, dip_dir=110, crs=crs
    )
    assert plane.crs == crs
    assert plane.length == pytest.approx(20)
    assert plane.width == pytest.approx(10)
    assert plane.dip == pytest.approx(30)
    assert plane.area == pytest.approx(200)
    assert plane.centroid == pytest.approx(centroid * np.array([1, 1, 1000]))

    # Compare against geodesics on the WGS84 ellipsoid, independent of
    # the projection. UTM scale error is below 0.1% near the zone centre.
    corners = plane.corners
    geod = pyproj.Geod(ellps="WGS84")
    strike_azimuth, _, top_edge = geod.inv(
        corners[0, 1], corners[0, 0], corners[1, 1], corners[1, 0]
    )
    dip_azimuth, _, surface_width = geod.inv(
        corners[0, 1], corners[0, 0], corners[-1, 1], corners[-1, 0]
    )
    assert top_edge / 1000 == pytest.approx(plane.length, rel=1e-3)
    assert surface_width / 1000 == pytest.approx(plane.projected_width, rel=1e-3)
    assert plane.strike == pytest.approx(strike_azimuth % 360, abs=0.01)
    assert plane.dip_dir == pytest.approx(dip_azimuth % 360, abs=0.01)
    # The requested bearings are honoured at the centroid, and read back at
    # the top-left corner, where the meridian convergence is slightly different.
    assert plane.strike == pytest.approx(20, abs=0.1)
    assert plane.dip_dir == pytest.approx(110, abs=0.1)


@pytest.mark.parametrize("centroid, epsg", NON_NZ_CRS_CASES)
def test_projected_trace_in_non_nz_crs(centroid: np.ndarray, epsg: int):
    """A grid-north trace dipping grid-east gives the expected grid bearings."""
    crs = pyproj.CRS.from_epsg(epsg)
    origin = wgs_depth_to_projected(centroid[:2], crs)
    trace = np.array([origin, origin + np.array([0.0, 12000.0])])
    plane = Plane.from_projected_trace(trace, 2, 12, 45, dip_dir_grid=90, crs=crs)

    assert plane.crs == crs
    assert plane.strike_grid == pytest.approx(0)
    assert plane.dip_dir_grid == pytest.approx(90)
    assert plane.dip == pytest.approx(45)
    assert plane.length == pytest.approx(12)
    assert plane.width == pytest.approx(10 * np.sqrt(2))
    # (easting, northing, depth): the bottom edge is 10 km east of the top.
    assert plane.bounds[-1] - plane.bounds[0] == pytest.approx([10000, 0, 10000])
    assert plane.corners[0, :2] == pytest.approx(centroid[:2])

    fault = Fault.from_trace_points(
        projected_to_wgs_depth(trace, crs), 2, 12, 45, dip_dir_grid=90, crs=crs
    )
    assert fault.crs == crs
    assert fault.bounds == pytest.approx(plane.bounds)


@pytest.mark.parametrize("centroid, epsg", NON_NZ_CRS_CASES)
def test_point_in_non_nz_crs(centroid: np.ndarray, epsg: int):
    crs = pyproj.CRS.from_epsg(epsg)
    point = Point.from_lat_lon_depth(
        centroid, crs=crs, length_m=100, width_m=100, strike=0, dip=90, dip_dir=0
    )
    assert point.crs == crs
    assert point.coordinates == pytest.approx(centroid)
    assert json.loads(point.geojson)["coordinates"] == pytest.approx(centroid[1::-1])
    offset = projected_to_wgs_depth(point.bounds + [3000.0, 4000.0, 0.0], crs)
    assert point.rrup_distance(offset) == pytest.approx(5000)
    assert point.rjb_distance(offset) == pytest.approx(5000)


@pytest.mark.parametrize(
    "lat, lon, epsg",
    [
        # Points near the west and east edges of each projection, in both
        # hemispheres. The meridian convergence there is 1.4 to 4.6 degrees
        # and changes sign across the central meridian and the equator.
        pytest.param(-45.0, 166.5, 2193, id="nztm-west"),
        pytest.param(-38.0, 178.3, 2193, id="nztm-east"),
        pytest.param(-33.45, -71.9, 32719, id="utm19s-west"),
        pytest.param(-33.45, -66.5, 32719, id="utm19s-east"),
        pytest.param(34.05, -119.8, 32611, id="utm11n-west"),
        pytest.param(34.05, -114.5, 32611, id="utm11n-east"),
    ],
)
def test_true_bearings_are_geodesic_azimuths(lat: float, lon: float, epsg: int):
    """Strike and dip direction are WGS84 azimuths far from the central meridian."""
    crs = pyproj.CRS.from_epsg(epsg)
    centroid = np.array([lat, lon, 1.0])
    # A 200 m plane, so the geodesic between two corners has the azimuth
    # of the edge at the corner.
    plane = Plane.from_centroid_strike_dip(
        centroid, dip=45, length=0.2, width=0.2, strike_grid=37, crs=crs
    )
    corners = plane.corners
    geod = pyproj.Geod(ellps="WGS84")
    strike_azimuth, _, _ = geod.inv(
        corners[0, 1], corners[0, 0], corners[1, 1], corners[1, 0]
    )
    dip_azimuth, _, _ = geod.inv(
        corners[0, 1], corners[0, 0], corners[-1, 1], corners[-1, 0]
    )
    assert abs(plane.strike - plane.strike_grid) > 1
    assert plane.strike == pytest.approx(strike_azimuth % 360, abs=1e-3)
    assert plane.dip_dir == pytest.approx(dip_azimuth % 360, abs=1e-3)

    from_true_bearings = Plane.from_centroid_strike_dip(
        centroid,
        dip=45,
        length=0.2,
        width=0.2,
        strike=plane.strike,
        dip_dir=plane.dip_dir,
        crs=crs,
    )
    # True bearings are read at the top-left corner and applied at the
    # centroid, 140 m away, where the convergence differs by ~0.001 degrees.
    assert from_true_bearings.strike_grid == pytest.approx(37, abs=1e-2)
    assert from_true_bearings.dip_dir_grid == pytest.approx(127, abs=1e-2)


def test_plane_geojson_in_non_nz_crs():
    crs = pyproj.CRS.from_epsg(32719)
    plane = Plane.from_centroid_strike_dip(
        np.array([-33.45, -70.66, 10.0]), 30, 20, 10, strike=20, crs=crs
    )
    ring = np.array(json.loads(plane.geojson)["coordinates"][0])
    assert ring[:-1] == pytest.approx(plane.corners[:, 1::-1])


@pytest.mark.parametrize("epsg", [4326, 4167])
def test_source_rejects_geographic_crs(epsg: int):
    crs = pyproj.CRS.from_epsg(epsg)
    with pytest.raises(ValueError, match="projected CRS"):
        Point(np.array([172.0, -43.0, 0.0]), 1, 1, 0, 90, 0, crs=crs)
    with pytest.raises(ValueError, match="projected CRS"):
        Plane.from_corners(_vertical_plane().corners, crs=crs)


def _utm_plane(offset_m: float = 0.0) -> Plane:
    crs = pyproj.CRS.from_epsg(32759)  # UTM zone 59S, covers Canterbury
    origin = wgs_depth_to_projected(np.array([-43.5, 172.6]), crs)
    trace = np.array([origin, origin + [0.0, 10000.0]]) + [offset_m, 0.0]
    return Plane.from_projected_trace(trace, 0, 10, 60, dip_dir_grid=90, crs=crs)


def _nztm_plane() -> Plane:
    origin = wgs_depth_to_projected(np.array([-43.5, 172.6]))
    trace = np.array([origin, origin + [0.0, 10000.0]]) + [20000.0, 0.0]
    return Plane.from_projected_trace(trace, 0, 10, 60, dip_dir_grid=90)


def test_mixed_crs_sources_are_rejected():
    utm, nztm = _utm_plane(), _nztm_plane()
    points = np.array([[-43.45, 172.7]])
    with pytest.raises(ValueError, match="same CRS"):
        Fault([utm, nztm])
    with pytest.raises(ValueError, match="same CRS"):
        sources.closest_point_between_sources(utm, nztm)
    with pytest.raises(ValueError, match="same CRS"):
        sources.closest_points_beneath(utm, nztm, 1.0)
    with pytest.raises(ValueError, match="same CRS"):
        multi_fault_rx_ry_distance([utm, nztm], points)
    with pytest.raises(ValueError, match="same CRS"):
        sources.ry0_distance([utm, nztm], points)
    with pytest.raises(ValueError, match="same CRS"):
        sources.absorb_planes(utm, nztm)


def test_same_crs_sources_are_accepted():
    a, b = _utm_plane(), _utm_plane(20000.0)
    point_a, point_b = sources.closest_point_between_sources(a, b)
    distance = np.linalg.norm(
        wgs_depth_to_projected(
            a.fault_coordinates_to_wgs_depth_coordinates(point_a), a.crs
        )
        - wgs_depth_to_projected(
            b.fault_coordinates_to_wgs_depth_coordinates(point_b), b.crs
        )
    )
    # Parallel planes dipping 60 degrees east, offset 20 km east.
    assert distance == pytest.approx(20000 * np.sin(np.radians(60)), rel=1e-3)
    assert sources.absorb_planes(a, b).crs == a.crs


def test_deprecated_plane_bearing_aliases():
    plane = _nztm_plane()
    with pytest.warns(DeprecationWarning, match="strike_grid"):
        assert plane.strike_nztm == plane.strike_grid
    with pytest.warns(DeprecationWarning, match="dip_dir_grid"):
        assert plane.dip_dir_nztm == plane.dip_dir_grid
    fault = Fault([plane])
    with pytest.warns(DeprecationWarning, match="dip_dir_grid"):
        assert fault.dip_dir_nztm == fault.dip_dir_grid


def test_deprecated_from_nztm_trace_keeps_northing_easting_order():
    origin = wgs_depth_to_projected(np.array([-43.5, 172.6]))
    trace = np.array([origin, origin + [3000.0, 10000.0]])
    expected = Plane.from_projected_trace(trace, 1, 11, 50, dip_dir_grid=100)
    with pytest.warns(DeprecationWarning, match="from_projected_trace"):
        plane = Plane.from_nztm_trace(
            trace_points_nztm=trace[:, ::-1],
            dtop=1,
            dbottom=11,
            dip=50,
            dip_dir_nztm=100,
        )
    assert plane.bounds == pytest.approx(expected.bounds)
    assert plane.crs == sources.DEFAULT_CRS

    expected = Plane.from_projected_trace(trace, 1, 11, 50, dip_dir=100)
    with pytest.warns(DeprecationWarning, match="from_projected_trace"):
        plane = Plane.from_nztm_trace(trace[:, ::-1], 1, 11, 50, dip_dir=100)
    assert plane.bounds == pytest.approx(expected.bounds)


def test_deprecated_from_centroid_strike_dip_keywords():
    centroid = np.array([-43.5, 172.6, 5.0])
    expected = Plane.from_centroid_strike_dip(
        centroid, 45, 10, 5, strike_grid=30, dip_dir_grid=100
    )
    with pytest.warns(DeprecationWarning) as record:
        plane = Plane.from_centroid_strike_dip(
            centroid, 45, 10, 5, strike_nztm=30, dip_dir_nztm=100
        )
    messages = {str(warning.message) for warning in record}
    assert messages == {
        "strike_nztm is deprecated, use strike_grid instead.",
        "dip_dir_nztm is deprecated, use dip_dir_grid instead.",
    }
    assert plane.bounds == pytest.approx(expected.bounds)

    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="strike_grid or strike_nztm"),
    ):
        Plane.from_centroid_strike_dip(
            centroid, 45, 10, 5, strike_grid=30, strike_nztm=30
        )
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="dip_dir_grid or dip_dir_nztm"),
    ):
        Plane.from_centroid_strike_dip(
            centroid, 45, 10, 5, strike_grid=30, dip_dir_grid=100, dip_dir_nztm=100
        )


def test_deprecated_from_trace_points_keyword():
    trace = np.array([[-43.5, 172.6], [-43.4, 172.65], [-43.3, 172.65]])
    expected = Fault.from_trace_points(trace, 0, 10, 60, dip_dir_grid=100)
    with pytest.warns(DeprecationWarning, match="dip_dir_grid"):
        fault = Fault.from_trace_points(trace, 0, 10, 60, dip_dir_nztm=100)
    assert fault.bounds == pytest.approx(expected.bounds)

    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="dip_dir_grid or dip_dir_nztm"),
    ):
        Fault.from_trace_points(trace, 0, 10, 60, dip_dir_grid=100, dip_dir_nztm=100)


def test_bounds_are_easting_northing_depth():
    """``bounds`` is (easting, northing, depth), checked against pyproj."""
    lat, lon, depth = -43.5, 172.6, 1000.0
    point = Point.from_lat_lon_depth(
        np.array([lat, lon, depth]), length_m=1, width_m=1, strike=0, dip=90, dip_dir=0
    )
    easting, northing = pyproj.Transformer.from_crs(
        4326, 2193, always_xy=True
    ).transform(lon, lat)
    assert point.bounds == pytest.approx([easting, northing, depth])


def test_patch_centres_match_qcore_patchgrid_in_default_crs():
    """In EPSG:2193 the patch grid is the one qcore.grid built in NZTM."""
    plane = Plane.from_centroid_strike_dip(
        np.array([-43.5, 172.6, 10.0]), 40, 12, 6, strike=37, dip_dir=127
    )
    centres = plane.patch_centres(12, 6)
    expected = grid.coordinate_patchgrid(
        plane.corners[0], plane.corners[1], plane.corners[-1], nx=12, ny=6
    )
    assert centres.shape == (6, 12, 3)
    np.testing.assert_allclose(centres, expected, atol=1e-9)


@pytest.mark.parametrize("centroid, epsg", NON_NZ_CRS_CASES)
def test_patch_centres_in_non_nz_crs(centroid: np.ndarray, epsg: int):
    crs = pyproj.CRS.from_epsg(epsg)
    plane = Plane.from_centroid_strike_dip(
        centroid, dip=30, length=8, width=4, strike=20, dip_dir=110, crs=crs
    )
    centres = plane.patch_centres(4, 2)
    assert centres.shape == (2, 4, 3)
    # Fault coordinates ((i + 1/2) / nx, (j + 1/2) / ny).
    for j in range(2):
        for i in range(4):
            np.testing.assert_allclose(
                plane.wgs_depth_coordinates_to_fault_coordinates(centres[j, i]),
                [(i + 0.5) / 4, (j + 0.5) / 2],
                atol=1e-6,
            )
    geod = pyproj.Geod(ellps="WGS84")
    _, _, spacing = geod.inv(
        centres[:, :-1, 1], centres[:, :-1, 0], centres[:, 1:, 1], centres[:, 1:, 0]
    )
    np.testing.assert_allclose(spacing, 2000, rtol=1e-3)


@pytest.mark.parametrize("nx, ny", [(0, 1), (1, 0), (-1, 3)])
def test_patch_centres_rejects_empty_grid(nx: int, ny: int):
    with pytest.raises(ValueError, match="nx and ny must be at least 1"):
        _nztm_plane().patch_centres(nx, ny)
