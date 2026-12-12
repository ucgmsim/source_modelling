from pathlib import Path

import pytest

from source_modelling import regions


@pytest.fixture(autouse=True)
def restore_regions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(regions, "REGIONS", dict(regions.REGIONS))


def test_nz_region_files_exist():
    region = regions.get_region()
    assert region is regions.get_region("nz") is regions.get_region("NZ")
    assert region.key == regions.DEFAULT_REGION == "nz"
    for path in (
        region.fault_model_path,
        region.nodal_plane_model_path,
        region.slab_path,
        region.moho_path,
    ):
        assert path is not None and path.is_file()
    assert set(region.seismogenic_zones) == {"ker", "puy"}
    assert regions.list_regions() == ["nz"]


def test_unknown_region():
    with pytest.raises(KeyError, match=r"Unknown region 'xx'. Available: \['nz'\]"):
        regions.get_region("xx")


def test_region_without_optional_files(tmp_path: Path):
    fault_model = tmp_path / "faults.geojson"
    fault_model.write_text("{}")
    region = regions.Region(key="xx", name="Somewhere", fault_model_file=fault_model)
    assert region.fault_model_path == fault_model
    assert region.slab_path is None
    assert region.moho_path is None
    assert region.seismogenic_zones == {}
    # Without its own fit a region uses the New Zealand nodal plane model.
    assert region.nodal_plane_model_path == regions.get_region().nodal_plane_model_path


def test_register_region(tmp_path: Path):
    fault_model = tmp_path / "faults.geojson"
    fault_model.write_text("{}")
    region = regions.Region(key="xx", name="Somewhere", fault_model_file=fault_model)
    regions.register_region(region)
    assert regions.get_region("xx") is region
    assert regions.list_regions() == ["nz", "xx"]

    with pytest.raises(ValueError, match="already exists"):
        regions.register_region(region)
    replacement = regions.Region(
        key="xx", name="Elsewhere", fault_model_file=fault_model
    )
    regions.register_region(replacement, replace=True)
    assert regions.get_region("xx") is replacement


@pytest.mark.parametrize("key", ["", "XX"])
def test_register_region_rejects_bad_key(tmp_path: Path, key: str):
    region = regions.Region(key=key, name="Somewhere", fault_model_file=tmp_path)
    with pytest.raises(ValueError, match="non-empty and lowercase"):
        regions.register_region(region)


def test_register_region_rejects_missing_file(tmp_path: Path):
    fault_model = tmp_path / "faults.geojson"
    fault_model.write_text("{}")
    region = regions.Region(
        key="xx",
        name="Somewhere",
        fault_model_file=fault_model,
        moho_file=tmp_path / "missing.npz",
    )
    with pytest.raises(FileNotFoundError, match="missing.npz"):
        regions.register_region(region)
    assert "xx" not in regions.list_regions()
