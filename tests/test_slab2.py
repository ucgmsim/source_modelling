import numpy as np
import pytest

from source_modelling import slab2


def test_slab_query():
    slab_model = slab2.SlabModel.load()
    # Hikurangi interface beneath Wellington, in either longitude convention.
    slab = slab_model.query(-41.3, 174.8, 20.0)
    assert slab.present
    assert 15 < slab.depth < 35
    assert slab_model.query(-41.3, 174.8 - 360, 20.0) == slab
    assert not slab_model.query(-43.5, 172.6, 20.0).present  # Christchurch


def test_seismogenic_zone():
    slab_model = slab2.SlabModel.load()
    hikurangi = slab_model.query(-41.3, 174.8, 20.0)
    assert hikurangi.zone == "ker"
    assert hikurangi.seismogenic_zone == slab2.SeismogenicZone(47.0, 93.0)
    puysegur = slab_model.query(-45.1929, 166.83, 20.0)  # 2003 Fiordland earthquake
    assert puysegur.zone == "puy"
    assert puysegur.seismogenic_zone == slab2.SeismogenicZone(30.0, 90.0)


def _synthetic_slab_grids() -> dict[str, slab2.SlabGrid]:
    lats = np.array([-42.0, -41.0])
    return {
        # A region in 0..360 longitudes whose strike wraps through north.
        "aaa": slab2.SlabGrid(
            lats,
            np.array([181.0, 182.0]),
            depth=np.array([[10.0, 20.0], [30.0, 40.0]]),
            dip=np.array([[10.0, 10.0], [30.0, 30.0]]),
            strike=np.array([[350.0, 10.0], [350.0, 10.0]]),
        ),
        # A region in -180..180 longitudes.
        "bbb": slab2.SlabGrid(
            lats,
            np.array([170.0, 171.0]),
            depth=np.full((2, 2), 50.0),
            dip=np.full((2, 2), 45.0),
            strike=np.full((2, 2), 90.0),
        ),
    }


def test_slab_model_from_grids():
    zone = slab2.SeismogenicZone(25.0, 80.0)
    slab_model = slab2.SlabModel(_synthetic_slab_grids(), {"aaa": zone})

    # Bilinear interpolation at the cell centre; strike averages through north.
    centre = slab_model.query(-41.5, 181.5, 20.0)
    assert centre.present
    assert centre.depth == pytest.approx(25.0)
    assert centre.dip == pytest.approx(20.0)
    assert min(centre.strike, 360.0 - centre.strike) == pytest.approx(0.0, abs=1e-9)
    assert centre.seismogenic_zone == zone
    # Corners reproduce the grid values, in either longitude convention.
    corner = slab_model.query(-42.0, 182.0, 20.0)
    assert (corner.depth, corner.dip, corner.strike) == pytest.approx(
        (20.0, 10.0, 10.0)
    )
    assert slab_model.query(-42.0, 182.0 - 360.0, 20.0) == corner

    # A region without a seismogenic zone takes the default.
    other = slab_model.query(-41.5, 170.5, 20.0)
    assert (other.depth, other.dip, other.strike) == pytest.approx((50.0, 45.0, 90.0))
    assert other.seismogenic_zone == slab2.DEFAULT_SEISMOGENIC_ZONE
    assert slab_model.query(-41.5, 170.5 + 360.0, 20.0) == other

    # Outside both regions.
    outside = slab_model.query(-30.0, 175.0, 20.0)
    assert not outside.present
    assert np.isnan(outside.dip) and np.isnan(outside.strike)


def test_slab_model_region_crossing_antimeridian():
    # A region in 0..360 longitudes whose second-to-last longitude is exactly
    # 180 and whose last longitude only just passes it: queries on either side
    # of the antimeridian, in either convention, fall inside the region.
    grids = {
        "aaa": slab2.SlabGrid(
            np.array([-42.0, -41.0]),
            np.array([179.0, 180.0, 180.5]),
            depth=np.array([[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]]),
            dip=np.full((2, 3), 15.0),
            strike=np.full((2, 3), 45.0),
        ),
    }
    slab_model = slab2.SlabModel(grids)

    east = slab_model.query(-41.5, -179.75, 20.0)  # 180.25 E
    assert east.present
    assert (east.depth, east.dip, east.strike) == pytest.approx((25.0, 15.0, 45.0))
    assert slab_model.query(-41.5, 180.25, 20.0) == east
    assert slab_model.query(-41.5, -180.0, 20.0).depth == pytest.approx(20.0)
    assert slab_model.query(-41.5, 179.5, 20.0).depth == pytest.approx(15.0)
    assert slab_model.query(-41.5, 179.5 - 360.0, 20.0).depth == pytest.approx(15.0)


def test_slab_model_region_in_signed_longitudes():
    # A global region given in -180..180 longitudes, ending exactly at 180,
    # must be queried in that convention.
    grids = {
        "aaa": slab2.SlabGrid(
            np.array([-42.0, -41.0]),
            np.array([-180.0, -10.0, 10.0, 180.0]),
            depth=np.array([[5.0, 10.0, 30.0, 40.0], [5.0, 10.0, 30.0, 40.0]]),
            dip=np.full((2, 4), 20.0),
            strike=np.full((2, 4), 270.0),
        ),
    }
    slab_model = slab2.SlabModel(grids)

    west = slab_model.query(-41.5, -5.0, 20.0)
    assert west.present
    assert (west.depth, west.dip, west.strike) == pytest.approx((15.0, 20.0, 270.0))
    assert slab_model.query(-41.5, 355.0, 20.0) == west
    assert slab_model.query(-41.5, 0.0, 20.0).depth == pytest.approx(20.0)
    assert slab_model.query(-41.5, -95.0, 20.0).depth == pytest.approx(7.5)
    assert not slab_model.query(-43.0, 0.0, 20.0).present


def test_packaged_zones():
    slab_model = slab2.SlabModel.load()
    assert slab_model is slab2.SlabModel.load()
    assert len(slab_model.zones) == 27
    assert set(slab2.SEISMOGENIC_ZONES) <= set(slab_model.zones)


@pytest.mark.parametrize(
    "lat, lon, zone",
    [
        (-33.5, -71.5, "sam"),  # Chile, in -180..180 longitudes.
        (38.3, 142.4, "kur"),  # Tohoku.
        (61.0, -147.5, "alu"),  # Alaska.
        (47.5, -124.0, "cas"),  # Cascadia.
        (-20.5, -174.0, "ker"),  # Tonga, north of the old New Zealand crop.
    ],
)
def test_query_around_the_world(lat: float, lon: float, zone: str):
    slab = slab2.SlabModel.load().query(lat, lon, 20.0)
    assert slab.present
    assert slab.zone == zone
    assert 0 <= slab.dip <= 90
    assert 0 <= slab.strike < 360
    assert slab2.SlabModel.load().query(lat, lon % 360.0, 20.0) == slab


def test_overlapping_zones_take_the_closest_depth():
    grids = {
        "aaa": slab2.SlabGrid(
            np.array([-42.0, -41.0]),
            np.array([170.0, 171.0]),
            depth=np.full((2, 2), 20.0),
            dip=np.full((2, 2), 10.0),
            strike=np.full((2, 2), 30.0),
        ),
        "bbb": slab2.SlabGrid(
            np.array([-42.0, -41.0]),
            np.array([170.0, 171.0]),
            depth=np.full((2, 2), 200.0),
            dip=np.full((2, 2), 60.0),
            strike=np.full((2, 2), 210.0),
        ),
    }
    slab_model = slab2.SlabModel(grids)
    assert slab_model.query(-41.5, 170.5, depth=30.0).zone == "aaa"
    assert slab_model.query(-41.5, 170.5, depth=150.0).zone == "bbb"
    assert not slab_model.query(-30.0, 170.5, depth=150.0).present


def test_packaged_overlap_uses_depth():
    # North of Sulawesi the Sulawesi slab is shallow and the Halmahera slab
    # (from the east) deep.
    slab_model = slab2.SlabModel.load()
    shallow = slab_model.query(2.0, 120.5, depth=15.0)
    deep = slab_model.query(2.0, 120.5, depth=600.0)
    assert shallow.zone == "sul"
    assert deep.zone == "hal"
    assert shallow.depth < 50
    assert deep.depth > 500


def test_quantised_grids_are_decoded():
    quantised = slab2.SlabGrid(
        np.array([-42.0, -41.0]),
        np.array([170.0, 171.0, 172.0]),
        depth=np.array([[200, 200, 200], [200, 200, slab2.FILL]], dtype=np.int16),
        dip=np.full((2, 3), 1500, dtype=np.int16),
        strike=np.full((2, 3), 9000, dtype=np.int16),
        depth_quantum=0.05,
        angle_quantum=0.01,
    )
    slab_model = slab2.SlabModel({"aaa": quantised})
    slab = slab_model.query(-41.5, 170.5, 20.0)
    assert (slab.depth, slab.dip, slab.strike) == pytest.approx((10.0, 15.0, 90.0))
    # The cell with a FILL corner is outside the slab.
    assert not slab_model.query(-41.5, 171.5, 20.0).present
