import copy
import dataclasses
import json
from pathlib import Path

import hypothesis.strategies as st
import numpy as np
import numpy.typing as npt
import pyproj
import pytest
import scipy as sp
import shapely
from hypothesis import given

from source_modelling import (
    active_faults,
    community_fault_model,
    focal_mechanism,
    regions,
    slab2,
)
from source_modelling.community_fault_model import NodalPlane
from source_modelling.focal_mechanism import TectonicType
from tests.fault_models import SANTIAGO, UTM_19S

# 2003 Fiordland earthquake (GeoNet 2103645), a Puysegur interface event.
CENTROID = np.array([-45.1929, 166.83, 22.0])
PLANE_1 = NodalPlane(strike=20, dip=35, rake=79)
PLANE_2 = NodalPlane(strike=213, dip=56, rake=98)
# Christchurch, outside the slab footprint.
CHRISTCHURCH = [-43.5, 172.6]


@pytest.fixture(scope="module")
def classifier() -> focal_mechanism.CMTClassifier:
    return focal_mechanism.CMTClassifier.load()


def test_nodal_plane_probability_is_antisymmetric(
    classifier: focal_mechanism.CMTClassifier,
):
    p = classifier.nodal_plane_1_probability(CENTROID, PLANE_1, PLANE_2)
    swapped = classifier.nodal_plane_1_probability(CENTROID, PLANE_2, PLANE_1)
    assert p + swapped == pytest.approx(1.0)
    assert classifier.most_likely_nodal_plane(CENTROID, PLANE_1, PLANE_2) == PLANE_1
    assert classifier.most_likely_nodal_plane(CENTROID, PLANE_2, PLANE_1) == PLANE_1


def test_explanation_is_a_mixture(classifier: focal_mechanism.CMTClassifier):
    explanation = classifier.explain_nodal_planes(CENTROID, PLANE_1, PLANE_2)
    weights = explanation.tectonic_type_probabilities
    assert list(weights) == list(TectonicType)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights == classifier.tectonic_type_probabilities(CENTROID, PLANE_1, PLANE_2)
    assert explanation.probability == pytest.approx(
        sum(weights[t] * explanation.expert_probabilities[t] for t in TectonicType)
    )
    assert explanation.probability == classifier.nodal_plane_1_probability(
        CENTROID, PLANE_1, PLANE_2
    )
    contributions = explanation.contributions
    assert list(contributions[TectonicType.CRUSTAL]) == (
        focal_mechanism.NODAL_PLANE_FEATURE_NAMES
    )
    assert list(contributions[TectonicType.INTERFACE]) == [
        focal_mechanism.SLAB_ANGLE_FEATURE_NAME
    ]
    assert contributions[TectonicType.SLAB] == {}
    # Each expert's terms sum to the logit of its probability.
    for tectonic_type, terms in contributions.items():
        p = explanation.expert_probabilities[tectonic_type]
        assert np.log(p / (1 - p)) == pytest.approx(sum(terms.values()), abs=1e-9)
    assert explanation.expert_probabilities[TectonicType.SLAB] == 0.5


def test_deeper_centroid_is_less_confident(
    classifier: focal_mechanism.CMTClassifier,
):
    depths = [0.0, 50.0, 200.0]
    temperature = focal_mechanism.depth_temperature(
        depths, classifier.temperature_scale, classifier.temperature_depth_rate
    )
    assert np.all(np.diff(temperature) < 0)
    untempered = copy.copy(classifier)
    untempered.temperature_scale, untempered.temperature_depth_rate = 1.0, 0.0
    for depth, expected in zip(depths, temperature):
        centroid = [*CHRISTCHURCH, depth]
        terms, raw = (
            model.explain_nodal_planes(centroid, PLANE_1, PLANE_2).contributions[
                TectonicType.CRUSTAL
            ]
            for model in (classifier, untempered)
        )
        assert sum(terms.values()) == pytest.approx(expected * sum(raw.values()))


def test_centroid_without_depth_warns(classifier: focal_mechanism.CMTClassifier):
    with pytest.warns(UserWarning, match="without depth"):
        classifier.most_likely_nodal_plane(CENTROID[:2], PLANE_1, PLANE_2)


def test_centroid_with_nan_depth_uses_default_depth(
    classifier: focal_mechanism.CMTClassifier,
):
    nan_centroid = [*CENTROID[:2], np.nan]
    default_centroid = [*CENTROID[:2], focal_mechanism.DEFAULT_CENTROID_DEPTH_KM]
    with pytest.warns(UserWarning, match="without depth"):
        probabilities = classifier.tectonic_type_probabilities(
            nan_centroid, PLANE_1, PLANE_2
        )
    assert probabilities == classifier.tectonic_type_probabilities(
        default_centroid, PLANE_1, PLANE_2
    )
    with pytest.warns(UserWarning, match="without depth"):
        tectonic_type = classifier.tectonic_type(nan_centroid, PLANE_1, PLANE_2)
    assert tectonic_type == classifier.tectonic_type(default_centroid, PLANE_1, PLANE_2)
    with pytest.warns(UserWarning, match="without depth"):
        plane = classifier.most_likely_nodal_plane(nan_centroid, PLANE_1, PLANE_2)
    assert plane == classifier.most_likely_nodal_plane(
        default_centroid, PLANE_1, PLANE_2
    )


@pytest.mark.parametrize(
    "centroid",
    [[np.nan, 166.83, 22.0], [-45.1929, np.inf, 22.0], [np.nan, 166.83]],
)
def test_centroid_with_non_finite_lat_lon_raises(
    classifier: focal_mechanism.CMTClassifier, centroid: list[float]
):
    with pytest.raises(ValueError, match="latitude and longitude must be finite"):
        classifier.tectonic_type(centroid, PLANE_1, PLANE_2)


@pytest.mark.parametrize(
    "plane_a, plane_b, expected",
    [
        (PLANE_1, PLANE_1, 0.0),
        (NodalPlane(0, 45, 90), NodalPlane(180, 45, 90), 0.0),  # Auxiliary plane
        (NodalPlane(0, 45, 90), NodalPlane(0, 45, -90), 90.0),  # Thrust vs normal
        (NodalPlane(0, 45, 90), NodalPlane(0, 45, 60), 30.0),  # Rake rotation
        (NodalPlane(0, 90, 0), NodalPlane(90, 90, 0), 90.0),  # Strike rotation
    ],
)
def test_kagan_angle(plane_a: NodalPlane, plane_b: NodalPlane, expected: float):
    assert focal_mechanism.kagan_angle(plane_a, plane_b) == pytest.approx(
        expected, abs=1e-4
    )
    assert focal_mechanism.kagan_angle(plane_b, plane_a) == pytest.approx(
        expected, abs=1e-4
    )


def test_kagan_angle_is_at_most_120():
    rng = np.random.default_rng(0)
    planes = [
        NodalPlane(strike, dip, rake)
        for strike, dip, rake in rng.uniform(
            [0, 0, -180], [360, 90, 180], size=(500, 3)
        ).tolist()
    ]
    angles = [
        focal_mechanism.kagan_angle(a, b) for a, b in zip(planes[::2], planes[1::2])
    ]
    assert 0.0 <= min(angles) and max(angles) <= 120.0


@pytest.mark.parametrize(
    "depth, slab_depth, kagan, moho_depth, expected",
    [
        # Outside the slab footprint.
        (10.0, float("nan"), None, np.inf, (1.0, 0.0, 0.0)),
        # On the interface, above the seismogenic limit.
        (20.0, 20.0, None, np.inf, (0.0, 1.0, 0.0)),
        (20.0, 20.0, 41.5, np.inf, (0.1875, 0.625, 0.1875)),
        (20.0, 20.0, 90.0, np.inf, (0.375, 0.25, 0.375)),
        # Halfway down the ramp below the seismogenic zone.
        (37.5, 30.0, None, np.inf, (0.15625, 0.5, 0.34375)),
        # Above and below the flex zone.
        (5.0, 30.0, None, np.inf, (1.0, 0.0, 0.0)),
        (60.0, 30.0, None, np.inf, (0.0, 0.0, 1.0)),
        # In the mantle wedge, between the Moho and the top of the flex zone.
        (10.0, 30.0, None, 5.0, (0.64, 0.2, 0.16)),
        # Below the seismogenic zone and below a Moho that is below the slab.
        (48.0, 40.0, None, np.inf, (0.3, 0.0, 0.7)),
        (48.0, 40.0, None, 45.0, (0.0, 0.0, 1.0)),
    ],
)
def test_tectonic_type_probabilities(
    depth: float,
    slab_depth: float,
    kagan: float | None,
    moho_depth: float,
    expected: tuple[float, float, float],
):
    probabilities = focal_mechanism.tectonic_type_probabilities(
        depth, slab_depth, 30.0, kagan, moho_depth
    )
    assert [
        probabilities[TectonicType.CRUSTAL],
        probabilities[TectonicType.INTERFACE],
        probabilities[TectonicType.SLAB],
    ] == pytest.approx(expected)


def test_moho_model():
    moho_model = focal_mechanism.MohoModel.load()
    wellington = moho_model.depth(-41.3, 174.8)
    assert 15 < wellington < 45
    assert moho_model.depth(-37.0, 179.5 - 360) == moho_model.depth(-37.0, 179.5)
    # The grid is global and continuous across the antimeridian.
    assert 5 < moho_model.depth(0.0, 0.0) < 75
    # At the antimeridian it is the mean of the cells on either side.
    assert moho_model.depth(-30.0, 180.0) == pytest.approx(
        (moho_model.depth(-30.0, 179.5) + moho_model.depth(-30.0, -179.5)) / 2
    )
    assert moho_model.depth(-30.0, -180.0) == moho_model.depth(-30.0, 180.0)
    for lon in np.linspace(-180.0, 180.0, 721):
        assert np.isfinite(moho_model.depth(-30.0, lon))


def test_tectonic_type(classifier: focal_mechanism.CMTClassifier):
    # The 2003 Fiordland earthquake ruptured the Puysegur interface, and the
    # result does not depend on the order of the planes.
    assert classifier.tectonic_type(CENTROID, PLANE_1, PLANE_2) == (
        TectonicType.INTERFACE
    )
    assert classifier.tectonic_type_probabilities(
        CENTROID, PLANE_1, PLANE_2
    ) == classifier.tectonic_type_probabilities(CENTROID, PLANE_2, PLANE_1)

    # Thrusting on the Hikurangi interface beneath Wellington.
    slab = classifier.slab_model.query(-41.3, 174.8, 20.0)
    on_interface = np.array([-41.3, 174.8, slab.depth])
    thrust = NodalPlane(slab.strike, slab.dip, 95.0)
    assert classifier.tectonic_type(on_interface, thrust) == TectonicType.INTERFACE
    # Strike-slip near the interface is crustal above it and intraslab below.
    strike_slip = NodalPlane(40.0, 85.0, 175.0)
    above = on_interface - [0, 0, 10.0]
    below = on_interface + [0, 0, 10.0]
    assert classifier.tectonic_type(above, strike_slip) == TectonicType.CRUSTAL
    assert classifier.tectonic_type(below, strike_slip) == TectonicType.SLAB
    # Without a mechanism, location alone decides.
    assert classifier.tectonic_type(on_interface) == TectonicType.INTERFACE
    # Outside the slab footprint (Christchurch).
    assert (
        classifier.tectonic_type([-43.5, 172.6, 10.0], thrust) == TectonicType.CRUSTAL
    )


@pytest.mark.parametrize(
    "a, b, period, expected",
    [
        (350.0, 10.0, 360.0, 20.0),
        (10.0, 350.0, 360.0, 20.0),
        (0.0, 180.0, 360.0, 180.0),
        (720.0, 0.0, 360.0, 0.0),
        (170.0, 10.0, 180.0, 20.0),
        (90.0, 270.0, 180.0, 0.0),
    ],
)
def test_angular_difference(a: float, b: float, period: float, expected: float):
    assert focal_mechanism._angular_difference(a, b, period) == pytest.approx(expected)


def test_angular_difference_default_period_is_360():
    assert focal_mechanism._angular_difference(350.0, 10.0) == pytest.approx(20.0)
    assert focal_mechanism._angular_difference(
        [0.0, 359.0, 180.0], 1.0
    ) == pytest.approx([1.0, 2.0, 179.0])


@pytest.mark.parametrize(
    "strike, dip, rake",
    [(30.0, 40.0, 60.0), (120.0, 70.0, -45.0), (250.0, 20.0, 135.0)],
)
def test_slip_vector_lies_in_plane_along_rake(strike: float, dip: float, rake: float):
    phi, delta, lam = np.radians([strike, dip, rake])
    along_strike = np.array([np.cos(phi), np.sin(phi), 0.0])
    up_dip = np.array(
        [np.sin(phi) * np.cos(delta), -np.cos(phi) * np.cos(delta), -np.sin(delta)]
    )
    slip = focal_mechanism._slip_vector(strike, dip, rake)
    assert slip == pytest.approx(np.cos(lam) * along_strike + np.sin(lam) * up_dip)
    assert np.linalg.norm(slip) == pytest.approx(1.0)
    assert slip @ focal_mechanism._plane_normal(strike, dip) == pytest.approx(
        0.0, abs=1e-12
    )


def test_kagan_angle_is_invariant_to_strike_rotation():
    # Rotating both mechanisms about the vertical leaves the Kagan angle unchanged.
    plane_a = NodalPlane(0.0, 40.0, 60.0)
    plane_b = NodalPlane(0.0, 40.0, 100.0)
    expected = focal_mechanism.kagan_angle(plane_a, plane_b)
    assert expected == pytest.approx(40.0, abs=1e-4)
    for rotation in [37.0, 123.0, 211.0]:
        rotated_a = NodalPlane(rotation, plane_a.dip, plane_a.rake)
        rotated_b = NodalPlane(rotation, plane_b.dip, plane_b.rake)
        assert focal_mechanism.kagan_angle(rotated_a, rotated_b) == pytest.approx(
            expected, abs=1e-4
        )


@pytest.mark.parametrize("centroid", [[-45.0], [-45.0, 166.0, 10.0, 1.0], []])
def test_centroid_with_wrong_size_raises(
    classifier: focal_mechanism.CMTClassifier, centroid: list[float]
):
    with pytest.raises(ValueError, match=r"\(lat, lon\) or \(lat, lon, depth_km\)"):
        classifier.tectonic_type(centroid, PLANE_1, PLANE_2)


def test_from_faults_rejects_mismatched_features(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        focal_mechanism,
        "NODAL_PLANE_FEATURE_NAMES",
        focal_mechanism.NODAL_PLANE_FEATURE_NAMES[::-1],
    )
    with pytest.raises(ValueError, match="does not match the features"):
        focal_mechanism.CMTClassifier.from_faults(
            [], regions.get_region().nodal_plane_model_path
        )


def test_moho_model_from_grid():
    lat = np.array([-42.0, -41.0])
    lon = np.array([170.0, 172.0, 174.0])
    depth = np.array([[20.0, 30.0, 40.0], [10.0, 20.0, 30.0]])
    moho_model = focal_mechanism.MohoModel(lat, lon, depth)

    # Grid nodes are reproduced and values in between are bilinear.
    assert moho_model.depth(-42.0, 170.0) == pytest.approx(20.0)
    assert moho_model.depth(-41.0, 174.0) == pytest.approx(30.0)
    assert moho_model.depth(-41.5, 171.0) == pytest.approx(20.0)
    assert moho_model.depth(-41.25, 173.0) == pytest.approx(27.5)
    # Longitudes in -180..180 are wrapped onto the 0..360 grid.
    assert moho_model.depth(-41.5, 173.0 - 360.0) == pytest.approx(30.0)
    # Outside the grid the Moho is infinitely deep rather than extrapolated.
    assert moho_model.depth(-43.0, 172.0) == np.inf
    assert moho_model.depth(-41.5, 175.0) == np.inf


def test_moho_model_from_signed_longitude_grid():
    # A grid in -180..180 longitudes in the western hemisphere.
    lat = np.array([-34.0, -33.0])
    lon = np.array([-72.0, -70.0, -68.0])
    depth = np.array([[30.0, 40.0, 50.0], [30.0, 40.0, 50.0]])
    moho_model = focal_mechanism.MohoModel(lat, lon, depth)

    assert moho_model.depth(-33.5, -71.0) == pytest.approx(35.0)
    # Longitudes in 0..360 are wrapped onto the -180..180 grid.
    assert moho_model.depth(-33.5, -71.0 + 360.0) == pytest.approx(35.0)
    assert moho_model.depth(-33.5, -66.0) == np.inf


def test_loaders_are_cached():
    assert focal_mechanism.MohoModel.load() is focal_mechanism.MohoModel.load()
    assert (
        focal_mechanism.CMTClassifier.load("nz") is focal_mechanism.CMTClassifier.load()
    )
    assert (
        focal_mechanism.CMTClassifier.load("NZ") is focal_mechanism.CMTClassifier.load()
    )
    classifier = focal_mechanism.CMTClassifier.load()
    assert classifier.slab_model is slab2.SlabModel.load()
    assert classifier.moho_model is focal_mechanism.MohoModel.load()
    with pytest.raises(KeyError, match="Unknown region"):
        focal_mechanism.CMTClassifier.load("xx")


def test_classifier_for_registered_region(chile_region: regions.Region):
    classifier = focal_mechanism.CMTClassifier.load("cl")
    assert classifier is focal_mechanism.CMTClassifier.load("cl")
    assert classifier.segments.crs == UTM_19S
    # The slab and Moho are global, so a region needs neither.
    slab = classifier.slab_model.query(*SANTIAGO, 20.0)
    assert slab.zone == "sam"
    assert slab.seismogenic_zone == slab2.SEISMOGENIC_ZONES["sam"]
    assert 60 < slab.depth < 100
    assert classifier.moho_model is not None
    assert 30 < classifier.moho_model.depth(*SANTIAGO) < 70

    # Distances are measured in UTM 19S: 5 km east of the north-striking
    # trace (NZTM would stretch this by about 1.5 here).
    lat, lon = SANTIAGO
    geod = pyproj.Geod(ellps="WGS84")
    mid_lon, mid_lat, _ = geod.fwd(lon, lat, 0.0, 5_000.0)
    east_lon, east_lat, _ = geod.fwd(mid_lon, mid_lat, 90.0, 5_000.0)
    misfits = classifier.segments.plane_misfits(
        east_lat, east_lon, 0.0, NodalPlane(0.0, 60.0, 160.0)
    )
    assert misfits[0] == pytest.approx(0.0, abs=0.01)
    assert np.expm1(misfits[4]) == pytest.approx(5.0, rel=2e-3)

    # The fault matches the north-striking plane, not the auxiliary plane.
    plane_1 = NodalPlane(0.0, 60.0, 160.0)
    plane_2 = NodalPlane(101.5, 72.6, 31.7)  # Auxiliary plane, rounded.
    centroid = [east_lat, east_lon, 5.0]
    assert classifier.most_likely_nodal_plane(centroid, plane_2, plane_1) == plane_1


def test_replaced_region_is_reloaded(chile_region: regions.Region):
    classifier = focal_mechanism.CMTClassifier.load("cl")
    replacement = regions.Region(
        key="cl", name="Chile", fault_model_file=chile_region.fault_model_file
    )
    regions.register_region(replacement, replace=True)
    assert focal_mechanism.CMTClassifier.load("cl") is not classifier


def test_fault_segment_index_rejects_mixed_crs(chile_region: regions.Region):
    chile = community_fault_model.get_community_fault_model("cl")
    nz = community_fault_model.get_community_fault_model()[:1]
    with pytest.raises(ValueError, match="same CRS"):
        focal_mechanism.FaultSegmentIndex(chile + nz)


def _active_fault(
    coords: list[tuple[float, float]], dip: float = 60.0, rake: float = 90.0
) -> active_faults.ActiveFault:
    return active_faults.ActiveFault(
        trace=shapely.LineString(coords),
        catalog_id="XX_1",
        name="",
        slip_type="Reverse",
        dip=dip,
        rake=rake,
        dip_direction=np.nan,
        dip_imputed=False,
        rake_imputed=False,
    )


KM_PER_DEGREE = focal_mechanism.EARTH_RADIUS_KM * np.pi / 180.0


@pytest.mark.parametrize(
    "coords, lat, lon, expected_degrees",
    [
        # Beside the middle of an equatorial segment.
        ([(0.0, 0.0), (1.0, 0.0)], 1.0, 0.5, 1.0),
        # Beyond its end.
        ([(0.0, 0.0), (1.0, 0.0)], 0.0, 2.0, 1.0),
        # On it.
        ([(0.0, 0.0), (1.0, 0.0)], 0.0, 0.25, 0.0),
        # A segment across the antimeridian, queried in either convention.
        ([(179.5, 0.0), (-179.5, 0.0)], 0.5, 180.0, 0.5),
        ([(179.5, 0.0), (-179.5, 0.0)], 0.5, -180.0, 0.5),
        # A meridian segment, beside it at 60 degrees north: the cross-track
        # distance from a meridian 1 degree of longitude away.
        (
            [(10.0, 59.0), (10.0, 61.0)],
            60.0,
            11.0,
            np.degrees(np.arcsin(np.cos(np.radians(60.0)) * np.sin(np.radians(1.0)))),
        ),
    ],
)
def test_great_circle_segment_distances(
    coords: list[tuple[float, float]],
    lat: float,
    lon: float,
    expected_degrees: float,
):
    index = focal_mechanism.FaultSegmentIndex([_active_fault(coords)])
    assert index.crs.is_geographic
    distance = index._distances(lat, lon, 1)[0]
    assert distance == pytest.approx(expected_degrees * KM_PER_DEGREE, abs=1e-6)


def test_geographic_prefilter_is_exact():
    index = focal_mechanism.FaultSegmentIndex(active_faults.load_active_faults())
    rng = np.random.default_rng(3)
    points = zip(
        rng.uniform(-60.0, 70.0, 50).tolist(), rng.uniform(-180.0, 180.0, 50).tolist()
    )
    for lat, lon in points:
        exact = focal_mechanism._great_circle_segment_distances(
            focal_mechanism._unit_vectors(np.array([[lon, lat]]))[0],
            index._start_unit,
            index._end_unit,
            index._normal,
            index._has_arc,
        )
        nearest = index._distances(lat, lon, focal_mechanism.FAULT_NEIGHBOURS)
        assert np.sort(nearest)[:8] == pytest.approx(np.sort(exact)[:8])
        within = index._distances(lat, lon, 1, focal_mechanism.MAX_DISTANCE_KM)
        close = exact < focal_mechanism.MAX_DISTANCE_KM
        assert within[close] == pytest.approx(exact[close])


def test_geographic_index_matches_projected():
    # The GAF-DB New Zealand faults, in longitude and latitude and in NZTM.
    geographic = [
        f for f in active_faults.load_active_faults() if f.catalog_id.startswith("NZ")
    ]
    to_nztm = pyproj.Transformer.from_crs("OGC:CRS84", 2193, always_xy=True)
    projected = [
        dataclasses.replace(
            fault,
            trace=shapely.transform(
                fault.trace, lambda c: np.column_stack(to_nztm.transform(*c.T))
            ),
            crs=community_fault_model.CFM_CRS,
        )
        for fault in geographic
    ]
    geographic_index = focal_mechanism.FaultSegmentIndex(geographic)
    projected_index = focal_mechanism.FaultSegmentIndex(projected)
    assert geographic_index.strike == pytest.approx(projected_index.strike, abs=1e-6)
    misfits = [
        index.plane_misfits(*CENTROID, PLANE_1)
        for index in (geographic_index, projected_index)
    ]
    # A sphere against the NZTM ellipsoid projection: within 1%.
    assert misfits[0] == pytest.approx(misfits[1], rel=0.01, abs=1e-3)


def test_unknown_dip_and_rake_say_nothing():
    index = focal_mechanism.FaultSegmentIndex(
        [_active_fault([(170.0, -42.0), (171.0, -42.0)], dip=np.nan, rake=np.nan)]
    )
    for plane in (PLANE_1, PLANE_2):
        misfits = index.plane_misfits(-42.1, 170.5, 5.0, plane)
        assert misfits[2] == misfits[3] == 0.0
    # Known neighbours alone set the misfit.
    index = focal_mechanism.FaultSegmentIndex(
        [
            _active_fault([(170.0, -42.0), (171.0, -42.0)], dip=np.nan, rake=np.nan),
            _active_fault([(170.0, -42.2), (171.0, -42.2)], dip=40.0, rake=90.0),
        ]
    )
    misfits = index.plane_misfits(-42.1, 170.5, 5.0, NodalPlane(90.0, 50.0, 80.0))
    assert misfits[2] == pytest.approx(10.0)
    assert misfits[3] == pytest.approx(10.0)


def test_global_classifier():
    classifier = focal_mechanism.CMTClassifier.load("global")
    assert classifier is focal_mechanism.CMTClassifier.load("global")
    assert classifier.segments.crs == active_faults.ACTIVE_FAULTS_CRS
    assert classifier.slab_model is slab2.SlabModel.load()
    assert not np.allclose(
        classifier.weights, focal_mechanism.CMTClassifier.load().weights
    )
    # The 1999 Chi-Chi earthquake ruptured the east-dipping Chelungpu thrust
    # (SRCMOD s1999CHICHI01MAxx); the other plane dips steeply south-east.
    centroid = [23.869, 120.84, 7.0]
    fault = NodalPlane(5.0, 30.0, 55.0)
    auxiliary = NodalPlane(225.8, 65.6, 109.5)
    assert classifier.most_likely_nodal_plane(centroid, auxiliary, fault) == fault
    with pytest.raises(ValueError, match="not a community fault model"):
        community_fault_model.get_community_fault_model("global")


nodal_planes = st.builds(
    NodalPlane,
    strike=st.floats(0.0, 360.0),
    dip=st.floats(0.0, 90.0),
    rake=st.floats(-180.0, 180.0),
)


@pytest.fixture(scope="module")
def global_classifier() -> focal_mechanism.CMTClassifier:
    return focal_mechanism.CMTClassifier.load("global")


def without_interface_expert(
    classifier: focal_mechanism.CMTClassifier,
) -> focal_mechanism.CMTClassifier:
    crustal_only = copy.copy(classifier)
    crustal_only.interface_expert = None
    return crustal_only


def expert_probability(
    classifier: focal_mechanism.CMTClassifier,
    tectonic_type: TectonicType,
    centroid: npt.ArrayLike,
    *planes: NodalPlane,
) -> float:
    return classifier.explain_nodal_planes(centroid, *planes).expert_probabilities[
        tectonic_type
    ]


# GCMT C202208080344A, on the central Chilean interface. The first plane is 18
# degrees from the slab and the second 80.
CHILE_CENTROID = [-32.77, -71.90, 22.4]
CHILE_SLAB_PLANE = NodalPlane(333.0, 32.0, 64.0)
CHILE_STEEP_PLANE = NodalPlane(183.0, 62.0, 105.0)


def test_interface_expert_decides_chilean_interface_event(
    global_classifier: focal_mechanism.CMTClassifier,
):
    planes = (CHILE_SLAB_PLANE, CHILE_STEEP_PLANE)
    assert global_classifier.tectonic_type_probabilities(CHILE_CENTROID, *planes)[
        TectonicType.INTERFACE
    ] == pytest.approx(1.0)
    # The mapped faults slightly prefer the plane that dips seaward, but they
    # are the crustal expert's, which has no weight here.
    assert (
        expert_probability(
            global_classifier, TectonicType.CRUSTAL, CHILE_CENTROID, *planes
        )
        < 0.5
    )
    for order in (planes, planes[::-1]):
        assert (
            global_classifier.most_likely_nodal_plane(CHILE_CENTROID, *order)
            == CHILE_SLAB_PLANE
        )
    assert global_classifier.nodal_plane_1_probability(CHILE_CENTROID, *planes) > 0.75


@pytest.mark.parametrize(
    "lat, lon, zone",
    [
        (-32.77, -71.90, "sam"),
        (38.3, 142.5, "kur"),
        (-1.0, 98.5, "sum"),
        (16.5, -99.5, "cam"),
        (57.0, -153.0, "alu"),
        (-39.5, 178.0, "ker"),
    ],
)
def test_slab_parallel_thrust_is_preferred(
    global_classifier: focal_mechanism.CMTClassifier, lat: float, lon: float, zone: str
):
    slab = global_classifier.slab_model.query(lat, lon, 20.0)
    assert slab.zone == zone
    thrust = NodalPlane(slab.strike, slab.dip, slab.seismogenic_zone.rake)
    normal = focal_mechanism._plane_normal(thrust.strike, thrust.dip)
    slip = focal_mechanism._slip_vector(*thrust)
    auxiliary = focal_mechanism._plane_from_normal_and_slip(slip, normal)
    centroid = [lat, lon, slab.depth]
    assert (
        global_classifier.most_likely_nodal_plane(centroid, auxiliary, thrust) == thrust
    )
    contribution = global_classifier.explain_nodal_planes(
        centroid, thrust, auxiliary
    ).contributions[TectonicType.INTERFACE][focal_mechanism.SLAB_ANGLE_FEATURE_NAME]
    # The planes are 0 and 90 degrees from the slab.
    assert global_classifier.interface_expert is not None
    assert contribution == pytest.approx(
        -90 * global_classifier.interface_expert.slab_angle_weight
    )


@pytest.mark.parametrize(
    "centroid",
    [
        CHILE_CENTROID,
        [-33.0, -60.0, 10.0],  # No slab
        [-32.77, -71.90, 2.0],  # Above the interface
        [-37.2564, 178.9894, 35.0],  # Hikurangi intraslab
    ],
)
@given(plane=nodal_planes)
def test_swapping_the_planes_flips_every_expert(
    global_classifier: focal_mechanism.CMTClassifier,
    centroid: list[float],
    plane: NodalPlane,
):
    planes = focal_mechanism.nodal_planes_from_tensor(
        focal_mechanism.moment_tensor(plane)
    )
    explanation = global_classifier.explain_nodal_planes(centroid, *planes)
    swapped = global_classifier.explain_nodal_planes(centroid, *planes[::-1])
    assert swapped.tectonic_type_probabilities == pytest.approx(
        explanation.tectonic_type_probabilities
    )
    for tectonic_type, terms in explanation.contributions.items():
        assert swapped.contributions[tectonic_type] == {
            name: -value for name, value in terms.items()
        }
    assert swapped.probability == pytest.approx(1 - explanation.probability)


@pytest.mark.parametrize(
    "centroid, planes",
    [
        # No slab: the Pampas, and Christchurch.
        ([-33.0, -60.0, 10.0], (CHILE_SLAB_PLANE, CHILE_STEEP_PLANE)),
        ([*CHRISTCHURCH, 10.0], (PLANE_1, PLANE_2)),
        # Upper plate crust more than `FLEX_ZONE_KM` above the slab (Santiago).
        ([*SANTIAGO, 10.0], (CHILE_SLAB_PLANE, CHILE_STEEP_PLANE)),
        # Below the seismogenic zone.
        ([-32.77, -71.90, 90.0], (CHILE_SLAB_PLANE, CHILE_STEEP_PLANE)),
    ],
)
def test_interface_expert_has_no_weight_away_from_the_interface(
    global_classifier: focal_mechanism.CMTClassifier,
    centroid: list[float],
    planes: tuple[NodalPlane, NodalPlane],
):
    explanation = global_classifier.explain_nodal_planes(centroid, *planes)
    assert explanation.tectonic_type_probabilities[TectonicType.INTERFACE] == 0.0
    assert explanation.probability == without_interface_expert(
        global_classifier
    ).nodal_plane_1_probability(centroid, *planes)


def test_slab_angle():
    slab = slab2.SlabQuery(
        20.0, 20.0, 0.0, seismogenic_zone=slab2.SeismogenicZone(40.0, 90.0)
    )
    assert focal_mechanism.slab_angle(slab, NodalPlane(0.0, 20.0, 90.0)) == (
        pytest.approx(0.0, abs=1e-6)
    )
    assert focal_mechanism.slab_angle(slab, NodalPlane(180.0, 70.0, 90.0)) == (
        pytest.approx(90.0)
    )
    # The rake does not matter, nor which side of the vertical a plane is on.
    assert focal_mechanism.slab_angle(slab, NodalPlane(0.0, 50.0, -30.0)) == (
        pytest.approx(30.0)
    )
    assert focal_mechanism.slab_angle(
        slab, NodalPlane(0.0, 89.999, 90.0)
    ) == pytest.approx(
        focal_mechanism.slab_angle(slab, NodalPlane(180.0, 89.999, -90.0)), abs=0.01
    )
    no_slab = slab2.SlabQuery(np.nan, np.nan, np.nan)
    assert np.isnan(focal_mechanism.slab_angle(no_slab, NodalPlane(0.0, 20.0, 90.0)))


def test_nz_model_has_the_global_interface_expert(
    classifier: focal_mechanism.CMTClassifier,
    global_classifier: focal_mechanism.CMTClassifier,
):
    assert classifier.interface_expert is not None
    assert classifier.interface_expert == global_classifier.interface_expert
    # The 2016 East Cape event 2016p661375: the faults favour the
    # steep plane, the slab the shallow one.
    centroid = [-36.9344, 179.1002, 17.0]
    steep, shallow = NodalPlane(35.0, 83.0, 96.0), NodalPlane(174.0, 9.0, 49.0)
    assert (
        expert_probability(classifier, TectonicType.CRUSTAL, centroid, steep, shallow)
        > 0.5
    )
    assert classifier.most_likely_nodal_plane(centroid, steep, shallow) == shallow
    # The crustal expert is the New Zealand model as it was before the slab
    # angle term.
    assert expert_probability(
        classifier, TectonicType.CRUSTAL, CENTROID, PLANE_1, PLANE_2
    ) == pytest.approx(0.8217308720976633, abs=1e-12)


def test_model_files_before_the_interface_expert(
    global_classifier: focal_mechanism.CMTClassifier, tmp_path: Path
):
    region = regions.get_region("global")
    model = json.loads(region.nodal_plane_model_path.read_text())
    interface_expert = model.pop("interface_expert")
    assert global_classifier.interface_expert == focal_mechanism.InterfaceExpert(
        **interface_expert
    )
    old_file = tmp_path / "nodal_plane_model.json"
    # With the slab angle term, its weight is the interface expert's.
    old_file.write_text(
        json.dumps(
            {
                **model,
                "slab_angle": {
                    "weight": interface_expert["slab_angle_weight"],
                    "match_width": 25.0,
                },
            }
        )
    )
    old = focal_mechanism.CMTClassifier.from_faults(region.load_faults(), old_file)
    assert old.interface_expert == global_classifier.interface_expert
    # Without it, the interface expert is a coin toss.
    old_file.write_text(json.dumps(model))
    old = focal_mechanism.CMTClassifier.from_faults(region.load_faults(), old_file)
    assert old.interface_expert is None
    planes = (CHILE_SLAB_PLANE, CHILE_STEEP_PLANE)
    explanation = old.explain_nodal_planes(CHILE_CENTROID, *planes)
    assert explanation.expert_probabilities[TectonicType.INTERFACE] == 0.5
    assert explanation.contributions[TectonicType.INTERFACE] == {}


def test_misfit_difference_is_the_difference_of_plane_misfits():
    index = focal_mechanism.CMTClassifier.load().segments
    lat, lon, depth = CENTROID
    np.testing.assert_array_equal(
        index.misfit_difference(lat, lon, depth, PLANE_1, PLANE_2),
        index.plane_misfits(lat, lon, depth, PLANE_1)
        - index.plane_misfits(lat, lon, depth, PLANE_2),
    )


def test_classifier_load_with_fallback(classifier: focal_mechanism.CMTClassifier):
    assert focal_mechanism.CMTClassifier.load("xx", fallback="nz") is classifier
    with pytest.raises(KeyError, match="Unknown region 'xx'"):
        focal_mechanism.CMTClassifier.load("xx")


def assert_planes_of(
    planes: tuple[NodalPlane, NodalPlane], plane: NodalPlane, tolerance: float
) -> None:
    for returned in planes:
        assert focal_mechanism.kagan_angle(returned, plane) == pytest.approx(
            0.0, abs=tolerance
        )
        assert 0.0 <= returned.strike < 360.0
        assert 0.0 <= returned.dip <= 90.0
        assert -180.0 <= returned.rake <= 180.0
    # The planes are each other's auxiliary plane: the normal of one is the
    # slip vector of the other, so the normals are orthogonal.
    normal_1, normal_2 = (
        focal_mechanism._plane_normal(returned.strike, returned.dip)
        for returned in planes
    )
    assert normal_1 @ normal_2 == pytest.approx(0.0, abs=1e-6)
    slip_1 = focal_mechanism._slip_vector(*planes[0])
    assert abs(slip_1 @ normal_2) == pytest.approx(1.0, abs=1e-6)


@given(plane=nodal_planes)
def test_nodal_planes_from_tensor_inverts_moment_tensor(plane: NodalPlane):
    planes = focal_mechanism.nodal_planes_from_tensor(
        focal_mechanism.moment_tensor(plane)
    )
    assert_planes_of(planes, plane, tolerance=1e-4)


@given(
    plane=nodal_planes,
    scale=st.floats(1e-3, 1e25),
    isotropic=st.floats(-0.5, 0.5),
)
def test_nodal_planes_from_tensor_ignore_scale_and_isotropic_part(
    plane: NodalPlane, scale: float, isotropic: float
):
    tensor = focal_mechanism.moment_tensor(plane)
    expected = focal_mechanism.nodal_planes_from_tensor(tensor)
    # Adding a multiple of the identity changes m_rr, m_tt and m_pp only.
    perturbed = scale * (tensor + isotropic * np.array([1, 1, 1, 0, 0, 0]))
    planes = focal_mechanism.nodal_planes_from_tensor(perturbed)
    for returned, plane_expected in zip(planes, expected):
        assert focal_mechanism.kagan_angle(returned, plane_expected) == pytest.approx(
            0.0, abs=1e-4
        )


@given(plane=nodal_planes)
def test_moment_tensor_is_a_unit_double_couple(plane: NodalPlane):
    tensor = focal_mechanism._rtp_to_ned(focal_mechanism.moment_tensor(plane))
    assert np.linalg.eigvalsh(tensor) == pytest.approx([-1.0, 0.0, 1.0], abs=1e-12)
    assert focal_mechanism._ned_to_rtp(tensor) == pytest.approx(
        focal_mechanism.moment_tensor(plane)
    )


@pytest.mark.parametrize(
    "plane, expected",
    [
        # Vertical strike-slip on a north-south plane: m_ne = 1, m_tp = -1.
        (NodalPlane(0.0, 90.0, 0.0), [0.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
        # 45 degree thrust striking north: compression east-west.
        (NodalPlane(0.0, 45.0, 90.0), [1.0, 0.0, -1.0, 0.0, 0.0, 0.0]),
    ],
)
def test_moment_tensor(plane: NodalPlane, expected: list[float]):
    assert focal_mechanism.moment_tensor(plane) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "tensor, published",
    [
        # USGS W-phase solution of the 2015 Illapel earthquake (us20003k7a),
        # published nodal planes 180/71/92 and 353/19/83.
        (
            [1.915e21, 3.5e19, -1.949e21, -3.6e19, -2.536e21, 1.19e20],
            (NodalPlane(180.0, 71.0, 92.0), NodalPlane(353.0, 19.0, 83.0)),
        ),
        # 2003 Fiordland earthquake (PLANE_1 and PLANE_2) from its double couple.
        (focal_mechanism.moment_tensor(PLANE_1) * 3.2e19, (PLANE_1, PLANE_2)),
    ],
)
def test_nodal_planes_from_published_tensor(
    tensor: list[float], published: tuple[NodalPlane, NodalPlane]
):
    planes = focal_mechanism.nodal_planes_from_tensor(tensor)
    for plane in published:
        assert_planes_of(planes, plane, tolerance=1.0)
    # The returned planes are the published pair, in some order.
    assert sorted(round(plane.strike) for plane in planes) == sorted(
        round(plane.strike) for plane in published
    )


def test_nodal_planes_from_tensor_rejects_wrong_shape():
    with pytest.raises(ValueError, match="six components"):
        focal_mechanism.nodal_planes_from_tensor(np.eye(3))


def crustal_terms_before(
    classifier: focal_mechanism.CMTClassifier,
    centroid: list[float],
    plane_1: NodalPlane,
    plane_2: NodalPlane,
) -> list[float]:
    """The fault terms as computed before the mixture of experts."""
    difference = classifier.segments.misfit_difference(*centroid, plane_1, plane_2)
    temperature = focal_mechanism.depth_temperature(
        centroid[2], classifier.temperature_scale, classifier.temperature_depth_rate
    )
    return (temperature * classifier.weights * difference).tolist()


@pytest.mark.parametrize("region", ["nz", "global"])
@pytest.mark.parametrize(
    "centroid", [[*CHRISTCHURCH, 10.0], [-33.0, -60.0, 10.0], [*CHRISTCHURCH, 80.0]]
)
@given(plane=nodal_planes)
def test_crustal_expert_alone_decides_without_a_slab(
    region: str, centroid: list[float], plane: NodalPlane
):
    classifier = focal_mechanism.CMTClassifier.load(region)
    planes = focal_mechanism.nodal_planes_from_tensor(
        focal_mechanism.moment_tensor(plane)
    )
    assert not classifier.slab_model.query(*centroid).present
    explanation = classifier.explain_nodal_planes(centroid, *planes)
    assert explanation.tectonic_type_probabilities == {
        TectonicType.CRUSTAL: 1.0,
        TectonicType.INTERFACE: 0.0,
        TectonicType.SLAB: 0.0,
    }
    terms = crustal_terms_before(classifier, centroid, *planes)
    assert list(explanation.contributions[TectonicType.CRUSTAL].values()) == terms
    # Bit for bit as before, when the slab angle term was 0 here.
    assert classifier.nodal_plane_1_probability(centroid, *planes) == float(
        sp.special.expit(np.sum([*terms, 0.0]))
    )


# GeoNet 2016p665425, Mw 5.0 at 14 km in the 2016 East Cape sequence, typed
# interface. The first plane is 89 degrees from the slab and the second 7.
EAST_CAPE_CENTROID = [-37.2564, 178.9894, 14.0]
EAST_CAPE_STEEP_PLANE = NodalPlane(12.0, 75.0, 92.0)
EAST_CAPE_SLAB_PLANE = NodalPlane(186.0, 15.0, 84.0)


def test_slab_parallel_plane_wins_on_the_interface(
    classifier: focal_mechanism.CMTClassifier,
):
    planes = (EAST_CAPE_STEEP_PLANE, EAST_CAPE_SLAB_PLANE)
    slab = classifier.slab_model.query(*EAST_CAPE_CENTROID)
    assert slab.present
    # In the flex zone, with a mechanism like interface thrust.
    assert abs(EAST_CAPE_CENTROID[2] - slab.depth) < focal_mechanism.FLEX_ZONE_KM
    explanation = classifier.explain_nodal_planes(EAST_CAPE_CENTROID, *planes)
    assert explanation.tectonic_type_probabilities[TectonicType.INTERFACE] == 1.0
    # The mapped faults favour the steep plane, but have no weight.
    assert explanation.expert_probabilities[TectonicType.CRUSTAL] > 0.5
    assert (
        explanation.probability
        == (explanation.expert_probabilities[TectonicType.INTERFACE])
    )
    assert explanation.probability < 0.1
    for order in (planes, planes[::-1]):
        assert (
            classifier.most_likely_nodal_plane(EAST_CAPE_CENTROID, *order)
            == EAST_CAPE_SLAB_PLANE
        )


def test_intraslab_event_is_a_coin_toss(classifier: focal_mechanism.CMTClassifier):
    # Below the Hikurangi interface off East Cape.
    centroid = [*EAST_CAPE_CENTROID[:2], 35.0]
    planes = (EAST_CAPE_STEEP_PLANE, EAST_CAPE_SLAB_PLANE)
    assert (
        classifier.tectonic_type_probabilities(centroid, *planes)[TectonicType.SLAB]
        == 1.0
    )
    for order in (planes, planes[::-1]):
        assert classifier.nodal_plane_1_probability(centroid, *order) == 0.5
        # The tie goes to the event's coin, whatever the order of the planes.
        assert classifier.most_likely_nodal_plane(
            centroid, *order
        ) == focal_mechanism.coin_toss_nodal_plane(centroid, *planes)


@given(
    lat=st.floats(-90.0, 90.0),
    lon=st.floats(-180.0, 180.0),
    plane_1=st.tuples(
        st.floats(0.0, 360.0), st.floats(0.0, 90.0), st.floats(-180.0, 180.0)
    ),
    plane_2=st.tuples(
        st.floats(0.0, 360.0), st.floats(0.0, 90.0), st.floats(-180.0, 180.0)
    ),
)
def test_coin_toss_ignores_plane_order_and_depth(
    lat: float,
    lon: float,
    plane_1: tuple[float, float, float],
    plane_2: tuple[float, float, float],
):
    planes = (NodalPlane(*plane_1), NodalPlane(*plane_2))
    pick = focal_mechanism.coin_toss_nodal_plane([lat, lon], *planes)
    assert pick in planes
    assert focal_mechanism.coin_toss_nodal_plane([lat, lon], *planes[::-1]) == pick
    assert focal_mechanism.coin_toss_nodal_plane([lat, lon, 35.0], *planes) == pick


def test_coin_toss_is_even_and_does_not_favour_the_steeper_plane():
    # A catalogue that lists the steeper plane first, as GeoNet's mostly does.
    rng = np.random.default_rng(0)
    events = 2000
    steeper = 0
    for lat, lon, strike, dip, rake in zip(
        rng.uniform(-47.0, -34.0, events).tolist(),
        rng.uniform(166.0, 179.0, events).tolist(),
        rng.uniform(0.0, 360.0, events).tolist(),
        rng.uniform(46.0, 89.0, events).tolist(),
        rng.uniform(-180.0, 180.0, events).tolist(),
    ):
        steep = NodalPlane(strike, dip, rake)
        shallow = NodalPlane((strike + 180.0) % 360.0, 90.0 - dip, rake)
        steeper += (
            focal_mechanism.coin_toss_nodal_plane([lat, lon], steep, shallow) == steep
        )
    # Three standard deviations of a fair coin over 2000 events is 67.
    assert abs(steeper - events / 2) < 67
