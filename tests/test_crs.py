from types import SimpleNamespace

import numpy as np
import pyproj
import pytest

from source_modelling import crs, sources

UTM_19S = pyproj.CRS.from_epsg(32719)
UTM_11N = pyproj.CRS.from_epsg(32611)


def test_default_crs_is_nztm_and_reexported():
    assert crs.DEFAULT_CRS == pyproj.CRS.from_epsg(2193)
    assert sources.DEFAULT_CRS is crs.DEFAULT_CRS


def test_transformers_are_cached_per_crs():
    first = crs.transformers(pyproj.CRS.from_epsg(32719))
    assert crs.transformers(pyproj.CRS.from_epsg(32719)) is first
    assert crs.transformers(crs.DEFAULT_CRS) is not first


@pytest.mark.parametrize("value", [2193, "EPSG:32719", UTM_11N])
def test_validate_crs_accepts_projected(value: pyproj.CRS | str | int):
    validated = crs.validate_crs(value)
    assert isinstance(validated, pyproj.CRS)
    assert validated == pyproj.CRS.from_user_input(value)


@pytest.mark.parametrize("epsg", [4326, 4167])
def test_validate_crs_rejects_geographic(epsg: int):
    with pytest.raises(ValueError, match="projected CRS"):
        crs.validate_crs(epsg)


def test_check_same_crs():
    a = SimpleNamespace(crs=UTM_19S)
    b = SimpleNamespace(crs=pyproj.CRS.from_epsg(32719))
    assert crs.check_same_crs(a, b) == UTM_19S
    with pytest.raises(ValueError, match="same CRS"):
        crs.check_same_crs(a, SimpleNamespace(crs=crs.DEFAULT_CRS))


@pytest.mark.parametrize(
    "lat_lon_depth, projected_crs",
    [
        (np.array([-43.532, 172.6366, 5000.0]), crs.DEFAULT_CRS),
        (np.array([-33.45, -70.66, 1000.0]), UTM_19S),
        (np.array([34.05, -118.25, 0.0]), UTM_11N),
    ],
)
def test_projected_axis_order_and_round_trip(
    lat_lon_depth: np.ndarray, projected_crs: pyproj.CRS
):
    projected = crs.wgs_depth_to_projected(lat_lon_depth, projected_crs)
    easting, northing = pyproj.Transformer.from_crs(
        4326, projected_crs, always_xy=True
    ).transform(lat_lon_depth[1], lat_lon_depth[0])
    # (easting, northing, depth), depth unchanged.
    assert projected == pytest.approx([easting, northing, lat_lon_depth[2]])
    assert crs.projected_to_wgs_depth(projected, projected_crs) == pytest.approx(
        lat_lon_depth
    )
    # 2D and (n, 3) inputs keep their shape.
    assert crs.wgs_depth_to_projected(
        lat_lon_depth[:2], projected_crs
    ) == pytest.approx(projected[:2])
    stacked = crs.wgs_depth_to_projected(
        np.array([lat_lon_depth, lat_lon_depth]), projected_crs
    )
    assert stacked.shape == (2, 3)


def test_invalid_coordinates_raise():
    with pytest.raises(ValueError, match="lon, lat"):
        crs.wgs_depth_to_projected(np.array([172.6, -43.5]))
    with pytest.raises(ValueError, match="northing, easting"):
        crs.projected_to_wgs_depth(np.array([np.inf, 5180040.6]))


@pytest.mark.parametrize(
    "direction, bearing",
    [
        ([0, 1], 0.0),
        ([1, 0], 90.0),
        ([0, -1], 180.0),
        ([-1, 0], 270.0),
        ([1, 1, 5], 45.0),
    ],
)
def test_grid_bearing(direction: list[float], bearing: float):
    assert crs.grid_bearing(direction) == pytest.approx(bearing)


def test_grid_convergence_sign():
    # Zero on the central meridian, and true = grid + convergence: east of
    # the central meridian grid north points west of true north in the
    # southern hemisphere and east of it in the northern hemisphere.
    assert crs.grid_convergence([-41.0, 173.0]) == pytest.approx(0, abs=1e-9)
    assert crs.grid_convergence([-41.0, 175.0]) < 0
    assert crs.grid_convergence([-41.0, 171.0]) > 0
    assert crs.grid_convergence([34.0, -116.0], UTM_11N) > 0


@pytest.mark.parametrize("projected_crs", [crs.DEFAULT_CRS, UTM_11N])
def test_grid_convergence_outside_crs_raises(projected_crs: pyproj.CRS):
    # On the equator more than 90 degrees from the central meridian a
    # transverse Mercator CRS still projects the point, but pyproj returns
    # an infinite convergence there.
    point = [0.0, -7.2]
    with pytest.raises(ValueError, match="no grid convergence"):
        crs.grid_convergence(point, projected_crs)
    with pytest.raises(ValueError, match="no grid convergence"):
        crs.true_to_grid_bearing(point, 290.0, projected_crs)
    with pytest.raises(ValueError, match="no grid convergence"):
        crs.grid_to_true_bearing(point, 290.0, projected_crs)


@pytest.mark.parametrize(
    "lat_lon, projected_crs",
    [
        (np.array([-41.0, 175.5]), crs.DEFAULT_CRS),
        (np.array([-33.45, -70.66]), UTM_19S),
        (np.array([34.05, -118.25]), UTM_11N),
    ],
)
@pytest.mark.parametrize("bearing", [0.0, 37.0, 135.0, 359.9])
def test_grid_true_bearing_round_trip_matches_geodesic(
    lat_lon: np.ndarray, projected_crs: pyproj.CRS, bearing: float
):
    true = crs.grid_to_true_bearing(lat_lon, bearing, projected_crs)
    grid = crs.true_to_grid_bearing(lat_lon, true, projected_crs)
    assert 0 <= true < 360 and 0 <= grid < 360
    assert (grid - bearing + 180) % 360 - 180 == pytest.approx(0, abs=1e-9)
    # A short step along the grid bearing has the geodesic azimuth ``true``.
    start = crs.wgs_depth_to_projected(lat_lon, projected_crs)
    step = 10.0 * np.array([np.sin(np.radians(bearing)), np.cos(np.radians(bearing))])
    end = crs.projected_to_wgs_depth(start + step, projected_crs)
    azimuth, _, _ = pyproj.Geod(ellps="WGS84").inv(
        lat_lon[1], lat_lon[0], end[1], end[0]
    )
    assert (azimuth - true + 180) % 360 - 180 == pytest.approx(0, abs=1e-5)
