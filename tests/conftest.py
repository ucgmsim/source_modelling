from pathlib import Path

import pytest

from source_modelling import regions
from tests.fault_models import chile_properties, chile_trace, write_cfm


@pytest.fixture
def isolated_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo regions registered by the test."""
    monkeypatch.setattr(regions, "REGIONS", dict(regions.REGIONS))


@pytest.fixture
def chile_region(tmp_path: Path, isolated_regions: None) -> regions.Region:
    """A registered region with a UTM 19S fault model."""
    fault_model = tmp_path / "chile.geojson"
    write_cfm(
        fault_model,
        [(chile_trace(), chile_properties())],
        crs="urn:ogc:def:crs:EPSG::32719",
    )
    region = regions.Region(key="cl", name="Chile", fault_model_file=fault_model)
    regions.register_region(region)
    return region
