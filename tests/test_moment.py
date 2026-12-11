import re
from unittest.mock import create_autospec, patch

import numpy as np
import pandas as pd
import pyproj
import pytest
import scipy as sp
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as nst

from source_modelling import moment
from source_modelling.crs import DEFAULT_CRS, wgs_depth_to_projected
from source_modelling.magnitude_scaling import Mw
from source_modelling.sources import Fault, Plane


@given(
    slip_function=nst.arrays(
        float,
        nst.array_shapes(min_dims=2, max_dims=2, min_side=2, max_side=20),
        elements=st.floats(0, 1000, allow_nan=False, allow_infinity=False),
    ),
    dt=st.floats(min_value=1e-6, max_value=1, allow_nan=False, allow_infinity=False),
)
def test_moment_rate_from_slip_properties(slip_function: np.ndarray, dt: float):
    """Ensure that the moment rate from slip has basic properties.

    The properties are:
    1. Moment rate is always non-negative,
    2. Moment rate returns the right number of time windows (i.e. == nt),
    3. Cumulative moment is approximately equal to mu * area * average total displacement.
    """
    patch_areas = np.ones((slip_function.shape[0],))
    nt = slip_function.shape[1]
    moment_rate = moment.moment_rate_over_time_from_slip(
        patch_areas, sp.sparse.csr_array(slip_function), dt, nt
    )
    assert (moment_rate["moment_rate"] >= 0).all()
    assert len(moment_rate) == nt
    avg_displacement = (
        np.mean(sp.integrate.trapezoid(slip_function, dx=dt, axis=1)) / 1e6
    )
    cumulative_moment = moment.moment_over_time_from_moment_rate(moment_rate)
    assert moment.MU * np.sum(patch_areas) * avg_displacement == pytest.approx(
        cumulative_moment["moment"].iloc[-1]
    )


def test_moment_to_magnitude():
    """Very simple sanity checks for moment to magnitude.

    Tests are simple because function is simple.
    """
    # From Darfield FSP Atzori et al. 2012
    assert moment.moment_to_magnitude(5.01e19) == pytest.approx(7.10, abs=5e-02)
    # From Fiordland FSP Hayes 2009
    assert moment.moment_to_magnitude(2.82e20) == pytest.approx(7.6, abs=5e-02)
    # Kaikoura FSP Hayes 2017
    assert moment.moment_to_magnitude(8.96e20) == pytest.approx(7.89, abs=5e-02)


def test_moment_to_magnitude_units():
    # Dusky sound earthquake, nominal magnitude ~ 8.0 but GCMT provides the moment in dyne-cm.
    # Should throw error because the magnitude is too large to be physically plausible.
    mom = 1.44e28
    with pytest.raises(ValueError, match="Magnitude for moment is unreasonably large"):
        moment.moment_to_magnitude(mom)


# The following test involves some patching to make it feasible to test properly.


@pytest.mark.parametrize(
    "dip_a, dip_b, strike_a, strike_b, distance, expected_connected",
    [
        (30, 32, 90, 92, 1.0, True),
        (30, 60, 90, 92, 1.0, False),
        (30, 32, 90, 150, 1.0, True),
        (30, 32, 90, 92, 3.0, False),
    ],
)
def test_find_connected_faults(
    dip_a: float,
    dip_b: float,
    strike_a: float,
    strike_b: float,
    distance: float,
    expected_connected: bool,
):
    with (
        patch(
            "source_modelling.rupture_propagation.distance_between",
            return_value=distance * 1000,
        ),
        patch(
            "source_modelling.sources.closest_points_beneath", return_value=("a", "b")
        ),
    ):
        # Create Plane mocks
        plane1 = create_autospec(Plane, instance=True)
        plane1.strike = strike_a
        plane1.length = 10

        plane2 = create_autospec(Plane, instance=True)
        plane2.strike = strike_b
        plane2.length = 10

        # Create Fault mocks
        fault1 = create_autospec(Fault, instance=True)
        fault1.dip = dip_a
        fault1.planes = [plane1]
        fault1.bottom_m = (
            10000.0  # closest points beneath is mocked out so it doesn't matter
        )

        fault2 = create_autospec(Fault, instance=True)
        fault2.dip = dip_b
        fault2.planes = [plane2]
        fault2.bottom_m = (
            10000.0  # closest points beneath is mocked out so it doesn't matter
        )

        faults = {"A": fault1, "B": fault2}

        ds = moment.find_connected_faults(
            faults,
        )
        assert ds.connected("A", "B") == expected_connected


def test_find_connected_faults_checks_each_pair_once():
    """Each unordered pair of faults should be measured at most once."""
    faults = {}
    for name in "ABC":
        fault = create_autospec(Fault, instance=True)
        fault.dip = 30.0
        fault.bottom_m = 10000.0
        faults[name] = fault

    with (
        patch(
            "source_modelling.rupture_propagation.distance_between",
            return_value=10_000.0,
        ),
        patch(
            "source_modelling.sources.closest_points_beneath", return_value=("a", "b")
        ) as closest_points_beneath,
    ):
        ds = moment.find_connected_faults(faults)

    assert closest_points_beneath.call_count == 3
    assert not any(ds.connected(a, b) for a, b in ["AB", "AC", "BC"])


@given(
    moment_rate=nst.arrays(
        float,
        st.integers(min_value=1, max_value=200),
        elements=st.floats(0, 1e20, allow_nan=False, allow_infinity=False),
    ),
    dt=st.floats(min_value=1e-3, max_value=1, allow_nan=False, allow_infinity=False),
)
def test_moment_over_time_from_moment_rate_is_cumulative_trapezoid(
    moment_rate: np.ndarray, dt: float
):
    """Cumulative moment equals the trapezoid integral of every prefix."""
    t = np.arange(len(moment_rate)) * dt
    moment_rate_df = pd.DataFrame({"t": t, "moment_rate": moment_rate}).set_index("t")
    cumulative_moment = moment.moment_over_time_from_moment_rate(moment_rate_df)
    expected = [
        sp.integrate.trapezoid(moment_rate[: i + 1], t[: i + 1]) for i in range(len(t))
    ]
    np.testing.assert_array_equal(cumulative_moment.index.values, t)
    np.testing.assert_allclose(
        cumulative_moment["moment"].to_numpy(), expected, rtol=1e-12, atol=1e-6
    )


def test_point_source_slip_top_depth():
    bad_vm = pd.DataFrame(
        {
            "depth_km": [1.0],
            "Vs": [1.0],
            "rho": [1.0],
        }
    )  # Other qualities not included because point source slip should not use them

    with pytest.raises(ValueError, match="Velocity model does not begin at 0km depth"):
        moment.point_source_slip(1.0, 1.0, bad_vm, 1.0)


def test_point_source_slip_simple():
    """Test point source slip calculation for arbitrary example"""
    simple_vm = pd.DataFrame(
        {
            "depth_km": [0.0],
            "Vs": [1.0],
            "rho": [1.0],
        }
    )  # Other qualities not included because point source slip should not use them

    slip = moment.point_source_slip(1e12, 1.0, simple_vm, 1.0)
    # 1e12 / (1e6 * 1e3 * 1e6) = 1e-3 m slip
    # 1e-3 * 1e2 = 1e-1 cm slip
    assert slip == pytest.approx(0.1)


def test_point_source_slip_middle():
    "Test point source slip calculation in the middle of layers"
    simple_vm = pd.DataFrame(
        {
            "depth_km": [0.0, 1.5],
            "Vs": [1.0, 0.0],
            "rho": [1.0, 0.0],
        }
    )  # Other qualities not included because point source slip should not use them

    # Same calculation as the example, because source depth is 1.0km it should
    # use the top layer (should crash if using the bottom).
    slip = moment.point_source_slip(1e12, 1.0, simple_vm, 1.0)
    assert slip == pytest.approx(0.1)


def test_point_source_slip_boundary():
    "Test point source slip calculation at boundary of layers"
    simple_vm = pd.DataFrame(
        {
            "depth_km": [0.0, 1.0],
            "Vs": [0.0, 1.0],
            "rho": [0.0, 1.0],
        }
    )  # Other qualities not included because point source slip should not use them

    # Same calculation as the example, because source depth is 1.0km it should
    # use the bottom layer not the top (should crash if using the top).
    slip = moment.point_source_slip(1e12, 1.0, simple_vm, 1.0)
    assert slip == pytest.approx(0.1)


def test_point_source_slip_bad_dataframe():
    """Test that point_source_slip crashes with a DataFrame missing required columns."""
    # Create a DataFrame missing the required columns
    bad_velocity_model_df = pd.DataFrame(
        {
            "bad_column1": [0.05, 2, 1038.9999],
            "bad_column2": [0.5, 1.64, 4.6],
            "bad_column3": [1.81, 2.28, 3.33],
        }
    )

    moment_newton_metre = moment.magnitude_to_moment(Mw(5.0), bold_m=False)

    # Should raise KeyError when trying to access missing columns
    with pytest.raises(KeyError):
        moment.point_source_slip(
            moment_newton_metre=moment_newton_metre,
            fault_area_km2=100.0,
            velocity_model_df=bad_velocity_model_df,
            source_depth_km=2.0,
        )


def test_velocity_model_layer_index():
    """Test depth-to-velocity-layer mapping.

    With layer top depths ``[0, 1, 2]`` km (three layers, the deepest unbounded), each
    query depth is assigned the deepest layer whose top does not exceed it:

    - an interior depth lands in its containing layer (``0.5 -> 0``, ``1.5 -> 1``);
    - a depth exactly on a layer boundary takes the deeper layer, i.e. the one whose top
      it is (``0.0 -> 0``, ``1.0 -> 1``, ``2.0 -> 2``);
    - a depth beyond the last layer top falls in the deepest, unbounded layer
      (``5.0 -> 2``);
    - a depth above the surface (necessarily negative, as the model starts at 0) is
      clamped to layer 0 rather than wrapping to the last layer (``-1.0 -> 0``);
    - a scalar input returns an ``np.intp`` and an array input returns an ``np.intp``
      array.
    """
    vm = pd.DataFrame({"depth_km": [0.0, 1.0, 2.0]})

    assert (
        moment.velocity_model_layer_index(vm, -1.0) == 0
    )  # above surface -> clamp to 0
    assert moment.velocity_model_layer_index(vm, 0.0) == 0
    assert moment.velocity_model_layer_index(vm, 0.5) == 0
    assert moment.velocity_model_layer_index(vm, 1.0) == 1  # boundary -> deeper layer
    assert moment.velocity_model_layer_index(vm, 1.5) == 1
    assert (
        moment.velocity_model_layer_index(vm, 5.0) == 2
    )  # below last top -> last layer

    array_result = moment.velocity_model_layer_index(
        vm, np.array([0.0, 1.0, 1.5, 2.0, 5.0])
    )
    np.testing.assert_array_equal(array_result, np.array([0, 1, 1, 2, 2]))

    # Lock the overload type contract: scalar input -> int, array input -> np.intp array.
    assert isinstance(moment.velocity_model_layer_index(vm, 0.5), int)
    assert array_result.dtype == np.intp


def test_velocity_model_must_start_at_zero():
    """A velocity model not beginning at 0 km depth raises."""
    bad_vm = pd.DataFrame({"depth_km": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Velocity model does not begin at 0km depth"):
        moment.velocity_model_layer_index(bad_vm, 1.0)


def test_magnitude_to_moment_reference_values():
    """Magnitude to moment matches Hanks and Kanamori (1979) in both conventions.

    Equation 4 (`Mw`) gives log10(M0) = 1.5 Mw + 9.1 and equation 7 (`BoldM`)
    gives log10(M0) = 1.5 M + 9.05, with M0 in Nm. The tolerance allows for
    the four decimal places of the coefficients, but is far tighter than the
    ~12% difference between the two conventions.
    """
    mw_moment = moment.magnitude_to_moment(moment.Mw(6.0), bold_m=False)
    bold_m_moment = moment.magnitude_to_moment(moment.BoldM(6.0), bold_m=True)

    assert mw_moment == pytest.approx(10**18.1, rel=1e-3)
    assert bold_m_moment == pytest.approx(10**18.05, rel=1e-3)
    # BoldM is the default convention.
    assert moment.magnitude_to_moment(moment.BoldM(6.0)) == bold_m_moment
    # The same magnitude is a larger moment under the Mw convention.
    assert mw_moment > bold_m_moment


@given(magnitude=st.floats(min_value=-2.0, max_value=9.5))
def test_magnitude_moment_round_trip(magnitude: float):
    """Converting magnitude to moment and back recovers the magnitude in each convention."""
    bold_m_moment = moment.magnitude_to_moment(moment.BoldM(magnitude), bold_m=True)
    assert moment.moment_to_magnitude(bold_m_moment, bold_m=True) == pytest.approx(
        magnitude
    )

    mw_moment = moment.magnitude_to_moment(moment.Mw(magnitude), bold_m=False)
    assert moment.moment_to_magnitude(mw_moment, bold_m=False) == pytest.approx(
        magnitude
    )


@given(moment_nm=st.floats(min_value=1e5, max_value=1e23))
def test_moment_to_magnitude_conventions_agree(moment_nm: float):
    """The Mw and BoldM magnitudes of a moment are related by the convention converters."""
    bold_m = moment.moment_to_magnitude(moment_nm, bold_m=True)
    mw = moment.moment_to_magnitude(moment_nm, bold_m=False)

    assert mw == pytest.approx(bold_m - (6.0667 - 6.0333))
    assert moment.boldm_to_mw(bold_m) == pytest.approx(mw)
    assert moment.mw_to_boldm(mw) == pytest.approx(bold_m)


def test_moment_to_magnitude_mw_units():
    """The Mw convention also rejects moments supplied in dyne-cm."""
    with pytest.raises(ValueError, match="Magnitude for moment is unreasonably large"):
        moment.moment_to_magnitude(1.44e28, bold_m=False)


def test_dyne_cm_to_newton_metre():
    """1 Nm is 1e7 dyne-cm, and converted moments give plausible magnitudes."""
    assert moment.dyne_cm_to_newton_metre(1e7) == pytest.approx(1.0)
    assert moment.dyne_cm_to_newton_metre(0.0) == 0.0
    assert moment.dyne_cm_to_newton_metre(2.5e7) == pytest.approx(2.5)

    # Dusky Sound earthquake: GCMT moment of 1.44e28 dyne-cm, nominally Mw ~ 8.0.
    dusky_sound_moment = moment.dyne_cm_to_newton_metre(1.44e28)
    assert dusky_sound_moment == pytest.approx(1.44e21)
    assert moment.moment_to_magnitude(dusky_sound_moment, bold_m=False) == (
        pytest.approx(8.0, abs=5e-2)
    )


def _mock_fault(dip: float, bottom_m: float) -> Fault:
    """Create a mock fault with the attributes used by `find_connected_faults`."""
    fault = create_autospec(Fault, instance=True)
    fault.dip = dip
    fault.bottom_m = bottom_m
    return fault


@pytest.mark.parametrize(
    "bottom_a_m, bottom_b_m, min_connected_depth, expected_min_depth",
    [
        # Both faults extend well below the minimum depth: use it unchanged.
        (20_000.0, 30_000.0, None, 5.0),
        (20_000.0, 30_000.0, 7.5, 7.5),
        # A fault shallower than the minimum depth caps it just above its bottom.
        (3_000.0, 30_000.0, None, 0.99 * 3.0),
        (30_000.0, 4_000.0, None, 0.99 * 4.0),
        (3_000.0, 4_000.0, 10.0, 0.99 * 3.0),
        (4_000.0, 3_000.0, 10.0, 0.99 * 3.0),
    ],
)
def test_find_connected_faults_measures_beneath_min_depth(
    bottom_a_m: float,
    bottom_b_m: float,
    min_connected_depth: float | None,
    expected_min_depth: float,
):
    """Closest points are found beneath min(min depth, 99% of each fault bottom in km).

    The faults themselves and the closest points found must be passed through to
    the distance calculation.
    """
    fault_a = _mock_fault(30.0, bottom_a_m)
    fault_b = _mock_fault(30.0, bottom_b_m)
    point_a = np.array([0.1, 0.2])
    point_b = np.array([0.3, 0.4])
    with (
        patch(
            "source_modelling.rupture_propagation.distance_between",
            return_value=1000.0,
        ) as distance_between,
        patch(
            "source_modelling.sources.closest_points_beneath",
            return_value=(point_a, point_b),
        ) as closest_points_beneath,
    ):
        if min_connected_depth is None:
            ds = moment.find_connected_faults({"A": fault_a, "B": fault_b})
        else:
            ds = moment.find_connected_faults(
                {"A": fault_a, "B": fault_b}, min_connected_depth=min_connected_depth
            )

    closest_points_beneath.assert_called_once()
    args, call_kwargs = closest_points_beneath.call_args
    assert not call_kwargs
    assert len(args) == 3
    assert args[0] is fault_a
    assert args[1] is fault_b
    assert args[2] == pytest.approx(expected_min_depth, rel=1e-12)

    distance_between.assert_called_once()
    args, call_kwargs = distance_between.call_args
    assert not call_kwargs
    assert len(args) == 4
    assert args[0] is fault_a
    assert args[1] is fault_b
    assert args[2] is point_a
    assert args[3] is point_b
    assert ds.connected("A", "B")


@pytest.mark.parametrize(
    "distance_km, dip_b, separation_distance, dip_delta, expected_connected",
    [
        # Default separation distance is 2 km (strict inequality).
        (1.99, 30.0, None, None, True),
        (2.0, 30.0, None, None, False),
        (2.5, 30.0, None, None, False),
        (2.5, 30.0, 3.0, None, True),
        # Default dip delta is 20 degrees (strict inequality).
        (1.0, 49.5, None, None, True),
        (1.0, 50.0, None, None, False),
        (1.0, 50.5, None, None, False),
        (1.0, 9.5, None, None, False),
        (1.0, 50.5, None, 21.0, True),
    ],
)
def test_find_connected_faults_default_thresholds(
    distance_km: float,
    dip_b: float,
    separation_distance: float | None,
    dip_delta: float | None,
    expected_connected: bool,
):
    """The default separation distance and dip delta thresholds are exclusive bounds."""
    faults: dict[str, Fault | Plane] = {
        "A": _mock_fault(30.0, 20_000.0),
        "B": _mock_fault(dip_b, 20_000.0),
    }
    with (
        patch(
            "source_modelling.rupture_propagation.distance_between",
            return_value=distance_km * 1000,
        ),
        patch(
            "source_modelling.sources.closest_points_beneath", return_value=("a", "b")
        ),
    ):
        if separation_distance is not None:
            ds = moment.find_connected_faults(
                faults, separation_distance=separation_distance
            )
        elif dip_delta is not None:
            ds = moment.find_connected_faults(faults, dip_delta=dip_delta)
        else:
            ds = moment.find_connected_faults(faults)
    assert ds.connected("A", "B") == expected_connected


def test_find_connected_faults_skips_connected_pairs_and_continues():
    """Already-connected pairs are skipped, but later pairs are still checked.

    A-B and A-C are close, so B and C are connected through A and the (B, C) pair
    is not measured. D is only close to C, a pair checked after (B, C).
    """
    faults: dict[str, Fault | Plane] = {
        name: _mock_fault(30.0, 20_000.0) for name in "ABCD"
    }
    names_by_id = {id(fault): name for name, fault in faults.items()}
    close_pairs = {frozenset("AB"), frozenset("AC"), frozenset("CD")}
    measured_pairs: list[frozenset[str]] = []

    def fake_distance(
        source_a: Fault | Plane, source_b: Fault | Plane, *_points: object
    ) -> float:
        pair = frozenset((names_by_id[id(source_a)], names_by_id[id(source_b)]))
        measured_pairs.append(pair)
        return 500.0 if pair in close_pairs else 50_000.0

    with (
        patch(
            "source_modelling.rupture_propagation.distance_between",
            side_effect=fake_distance,
        ),
        patch(
            "source_modelling.sources.closest_points_beneath", return_value=("a", "b")
        ),
    ):
        ds = moment.find_connected_faults(faults)

    assert measured_pairs == [
        frozenset(pair) for pair in ["AB", "AC", "AD", "BD", "CD"]
    ]
    assert ds.n_subsets == 1
    assert ds.connected("B", "D")


UNITS_ERROR_MESSAGE = (
    "Magnitude for moment is unreasonably large, did you provide moment in "
    "dyne-cm instead of Nm?"
)


def test_moment_to_magnitude_defaults_to_bold_m():
    """`bold_m` defaults to True, so the default uses equation 7 (log10 M0 = 1.5 M + 9.05)."""
    moment_nm = 10**18.05
    default = moment.moment_to_magnitude(moment_nm)
    assert default == moment.moment_to_magnitude(moment_nm, bold_m=True)
    assert default == pytest.approx(6.0, abs=1e-3)
    assert moment.moment_to_magnitude(moment_nm, bold_m=False) == pytest.approx(
        6.0 - (6.0667 - 6.0333), abs=1e-3
    )


def _moment_with_magnitude_exactly(magnitude: float, bold_m: bool) -> float:
    """Find a float moment whose magnitude (equation 7 or 4) is exactly `magnitude`.

    Starts from the analytic inverse and steps through neighbouring floats, since
    rounding may leave the round-trip a few ulps off.
    """
    coefficient = (
        moment.EQUATION_7_COEFFICIENT if bold_m else moment.EQUATION_4_COEFFICIENT
    )
    start = 10 ** ((magnitude + coefficient) * 3 / 2)
    for direction in (np.inf, -np.inf):
        candidate = start
        for _ in range(200):
            if 2 / 3 * np.log10(candidate) - coefficient == magnitude:
                return float(candidate)
            candidate = np.nextafter(candidate, direction)
    pytest.skip("No float moment maps exactly to the requested magnitude.")


@pytest.mark.parametrize("bold_m", [True, False])
def test_moment_to_magnitude_limit_is_exclusive(bold_m: bool):
    """A magnitude of exactly 10 is accepted; anything above it is rejected."""
    boundary_moment = _moment_with_magnitude_exactly(10.0, bold_m)
    assert moment.moment_to_magnitude(boundary_moment, bold_m=bold_m) == 10.0

    # Just above the boundary, the magnitude exceeds 10 and must be rejected.
    with pytest.raises(ValueError, match=f"^{re.escape(UNITS_ERROR_MESSAGE)}$"):
        moment.moment_to_magnitude(boundary_moment * (1 + 1e-9), bold_m=bold_m)


@pytest.mark.parametrize("bold_m", [True, False])
@pytest.mark.parametrize("magnitude", [10.01, 10.5, 10.99])
def test_moment_to_magnitude_rejects_magnitudes_above_ten(
    magnitude: float, bold_m: bool
):
    """Magnitudes between 10 and 11 are already implausible and raise."""
    if bold_m:
        moment_nm = moment.magnitude_to_moment(moment.BoldM(magnitude), bold_m=True)
    else:
        moment_nm = moment.magnitude_to_moment(moment.Mw(magnitude), bold_m=False)
    with pytest.raises(ValueError, match=f"^{re.escape(UNITS_ERROR_MESSAGE)}$"):
        moment.moment_to_magnitude(moment_nm, bold_m=bold_m)


def test_velocity_model_error_message_is_exact():
    """The velocity model depth error explains the likely top/bottom depth mix-up."""
    expected = (
        "Velocity model does not begin at 0km depth (are you using bottom depth "
        "instead of top depth)?"
    )
    bad_vm = pd.DataFrame({"depth_km": [0.5, 2.0]})
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        moment.velocity_model_layer_index(bad_vm, 1.0)


@pytest.mark.parametrize(
    "moment_nm, area_km2, vs, rho, expected_cm",
    [
        # slip = M0 / (A * rho * Vs^2), all in SI, then m -> cm.
        (1e12, 1.0, 1.0, 1.0, 0.1),
        (3.5e18, 120.0, 3.2, 2.7, 1e2 * 3.5e18 / (120e6 * 2.7e3 * 3.2e3**2)),
        (7.0e16, 2.5, 0.5, 1.9, 1e2 * 7.0e16 / (2.5e6 * 1.9e3 * 0.5e3**2)),
    ],
)
def test_point_source_slip_exact(
    moment_nm: float, area_km2: float, vs: float, rho: float, expected_cm: float
):
    """Point source slip uses exact SI unit conversions (km^2 -> 1e6 m^2, etc.)."""
    vm = pd.DataFrame({"depth_km": [0.0], "Vs": [vs], "rho": [rho]})
    slip = moment.point_source_slip(moment_nm, area_km2, vm, 5.0)
    assert slip == pytest.approx(expected_cm, rel=1e-12)


def _projected_plane(crs: pyproj.CRS, lat_lon: list[float], offset_m: float) -> Plane:
    """A 10 km plane striking grid north, dipping 60 east, offset east by offset_m."""
    origin = wgs_depth_to_projected(np.array(lat_lon), crs) + [offset_m, 0.0]
    trace = np.array([origin, origin + [0.0, 10000.0]])
    return Plane.from_projected_trace(trace, 0, 10, 60, dip_dir_grid=90, crs=crs)


@pytest.mark.parametrize("offset_km, connected", [(1.0, True), (8.0, False)])
def test_find_connected_faults_in_non_nz_crs(offset_km: float, connected: bool):
    """The separation distance (km) is measured in the faults' own CRS."""
    crs = pyproj.CRS.from_epsg(32719)  # UTM zone 19S, Santiago, Chile
    faults: dict[str, Fault | Plane] = {
        "A": _projected_plane(crs, [-33.45, -70.66], 0.0),
        "B": _projected_plane(crs, [-33.45, -70.66], offset_km * 1000),
    }
    ds = moment.find_connected_faults(faults)
    assert ds.connected("A", "B") == connected


def test_find_connected_faults_rejects_mixed_crs():
    faults: dict[str, Fault | Plane] = {
        "utm": _projected_plane(pyproj.CRS.from_epsg(32759), [-43.5, 172.6], 0.0),
        "nztm": _projected_plane(DEFAULT_CRS, [-43.5, 172.6], 1000.0),
    }
    with pytest.raises(ValueError, match="same CRS"):
        moment.find_connected_faults(faults)
