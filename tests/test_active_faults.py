from pathlib import Path

import numpy as np
import pytest
import shapely

from source_modelling import active_faults


@pytest.fixture(scope="module")
def faults() -> list[active_faults.ActiveFault]:
    return active_faults.load_active_faults()


def _initial_bearing(trace: shapely.LineString) -> float:
    (lon1, lat1), (lon2, lat2) = np.radians(np.array(trace.coords)[[0, -1]])
    y = np.sin(lon2 - lon1) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return float(np.degrees(np.arctan2(y, x)) % 360.0)


def test_packaged_faults(faults: list[active_faults.ActiveFault]):
    assert len(faults) == 13696
    assert all(fault.crs == active_faults.ACTIVE_FAULTS_CRS for fault in faults)
    assert active_faults.ACTIVE_FAULTS_CRS.is_geographic
    assert sum(f.catalog_id.startswith("NZ") for f in faults) == 635


def test_dips_and_rakes(faults: list[active_faults.ActiveFault]):
    dips = np.array([f.dip for f in faults])
    rakes = np.array([f.rake for f in faults])
    dip_imputed = np.array([f.dip_imputed for f in faults])
    known = np.isfinite(dips)
    assert np.all((dips[known] >= 0) & (dips[known] <= 90))
    assert np.all(np.isfinite(dips[~dip_imputed]))
    assert np.all(
        (rakes[np.isfinite(rakes)] >= -180) & (rakes[np.isfinite(rakes)] <= 180)
    )
    # Most faults get a dip and rake, recorded or from the slip type.
    assert known.mean() > 0.8
    assert np.isfinite(rakes).mean() > 0.85
    # Rakes agree with the slip type, whatever convention the source used.
    for fault in faults:
        if fault.slip_type == "Dextral":
            assert abs(abs(fault.rake) - 180.0) <= 60.0
        elif fault.slip_type == "Reverse":
            assert abs(fault.rake - 90.0) <= 60.0
        elif fault.slip_type == "Normal":
            assert abs(fault.rake + 90.0) <= 60.0
    transforms = [f for f in faults if f.slip_type.endswith("_Transform")]
    assert transforms and all(f.dip == 90.0 for f in transforms)


def test_traces_dip_to_the_right(faults: list[active_faults.ActiveFault]):
    oriented = [f for f in faults if f.dip_direction is not None]
    assert len(oriented) > 3000
    for fault in oriented:
        assert fault.dip_direction is not None
        misfit = (_initial_bearing(fault.trace) + 90.0 - fault.dip_direction) % 360.0
        assert min(misfit, 360.0 - misfit) <= 90.0 + 1e-6


def test_load_from_file(tmp_path: Path):
    path = tmp_path / "faults.npz"
    np.savez(
        path,
        lon=np.array([170.0, 171.0, -72.0, -71.5, -71.0], dtype=np.float32),
        lat=np.array([-42.0, -42.0, -33.0, -33.0, -33.5], dtype=np.float32),
        offsets=np.array([0, 2, 5]),
        dip=np.array([60.0, np.nan], dtype=np.float32),
        rake=np.array([180.0, np.nan], dtype=np.float32),
        dip_direction=np.array([180.0, np.nan], dtype=np.float32),
        dip_imputed=np.array([False, True]),
        rake_imputed=np.array([True, True]),
        slip_types=np.array(["Dextral", "Unknown"]),
        slip_type=np.array([0, 1], dtype=np.int8),
        catalog_id=np.array(["XX_1", "XX_2"]),
        name=np.array(["Alpha", ""]),
    )
    first, second = active_faults.load_active_faults(path)
    assert first.catalog_id == "XX_1" and first.name == "Alpha"
    assert first.slip_type == "Dextral"
    assert first.dip_direction == 180.0
    assert np.array(first.trace.coords).ravel() == pytest.approx([170, -42, 171, -42])
    assert second.dip_direction is None
    assert np.isnan(second.dip) and np.isnan(second.rake)
    assert len(second.trace.coords) == 3
