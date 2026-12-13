from pathlib import Path

import pytest

from source_modelling import regions

pytestmark = pytest.mark.usefixtures("isolated_regions")


@pytest.fixture
def fault_model(tmp_path: Path) -> Path:
    """A placeholder fault model file."""
    fault_model = tmp_path / "faults.geojson"
    fault_model.write_text("{}")
    return fault_model


def test_nz_region_files_exist():
    region = regions.get_region()
    assert region is regions.get_region("nz") is regions.get_region("NZ")
    assert region.key == regions.DEFAULT_REGION == "nz"
    assert region.fault_model_path.is_file()
    assert region.nodal_plane_model_path.is_file()
    assert regions.list_regions() == ["global", "nz"]


def test_global_region_files_exist():
    region = regions.get_region("global")
    assert region.fault_model_format == "gem"
    assert region.fault_model_path.is_file()
    assert region.nodal_plane_model_path.is_file()
    assert region.nodal_plane_model_path != regions.get_region().nodal_plane_model_path


def test_unknown_region():
    with pytest.raises(
        KeyError, match=r"Unknown region 'xx'. Available: \['global', 'nz'\]"
    ):
        regions.get_region("xx")


def test_region_defaults(fault_model: Path):
    region = regions.Region(key="xx", name="Somewhere", fault_model_file=fault_model)
    assert region.fault_model_path == fault_model
    assert region.fault_model_format == "cfm"
    # Without its own fit a region uses the New Zealand nodal plane model.
    assert region.nodal_plane_model_path == regions.get_region().nodal_plane_model_path


def test_register_region(fault_model: Path):
    region = regions.Region(key="xx", name="Somewhere", fault_model_file=fault_model)
    regions.register_region(region)
    assert regions.get_region("xx") is region
    assert regions.list_regions() == ["global", "nz", "xx"]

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


def test_register_region_rejects_missing_file(tmp_path: Path, fault_model: Path):
    region = regions.Region(
        key="xx",
        name="Somewhere",
        fault_model_file=fault_model,
        nodal_plane_model_file=tmp_path / "missing.json",
    )
    with pytest.raises(FileNotFoundError, match="missing.json"):
        regions.register_region(region)
    assert "xx" not in regions.list_regions()
