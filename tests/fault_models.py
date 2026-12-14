"""CFM-like fault model files for tests."""

import json
from pathlib import Path

import numpy as np
import pyproj


def cfm_properties(**overrides: object) -> dict[str, object]:
    properties: dict[str, object] = {
        "Name": "Test Fault",
        "Fault_stat": "A-US",
        "Domain_No": 18,
        "Dip_pref": 60,
        "Dip_min": 45.0,
        "Dip_max": 75.0,
        "Dip_dir": "SE",
        "Dom_sense": "dextral",
        "Sub_sense": "reverse",
        "Rake_pref": 160,
        "Rake_minus": 140,
        "Rake_plus": 180,
        "SR_pref": 1.5,
        "SR_min": 0.5,
        "SR_max": 2.5,
        "SRT_pref": "12",
        "SRT_gen": "1,000s yrs",
        "UpdDth_prf": 1.0,
        "UpdDth_min": 0.5,
        "UpdDth_max": 2.0,
        "Depth_Dfc": 14.5,
        "Method_Dfc": 3,
        "Depth_D90": 12.25,
        "Method_D90": 2.0,
        "QualCode": 2,
        "References": "Somebody et al. 2020",
        "Comments": "a comment",
    }
    properties.update(overrides)
    return properties


def write_cfm(
    path: Path,
    features: list[tuple[np.ndarray, dict[str, object]]],
    crs: str | None = "urn:ogc:def:crs:EPSG::2193",
) -> None:
    """Write (x, y) traces and properties as a CFM-like GeoJSON file.

    The traces are NZTM (easting, northing) by default. With ``crs=None`` the
    file has no ``crs`` member, which RFC 7946 reads as longitude and
    latitude.
    """
    feature_collection: dict[str, object] = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    # GeoJSON stores (x=easting, y=northing).
                    "coordinates": trace.tolist(),
                },
                "properties": properties,
            }
            for trace, properties in features
        ],
    }
    if crs is not None:
        feature_collection["crs"] = {"type": "name", "properties": {"name": crs}}
    path.write_text(json.dumps(feature_collection), encoding="utf-8")


SANTIAGO = (-33.45, -70.66)
UTM_19S = pyproj.CRS.from_epsg(32719)


def chile_trace(length: float = 10_000.0) -> np.ndarray:
    """A north-striking trace near Santiago in UTM 19S (easting, northing)."""
    lat, lon = SANTIAGO
    end_lon, end_lat, _ = pyproj.Geod(ellps="WGS84").fwd(lon, lat, 0.0, length)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", UTM_19S, always_xy=True)
    easting, northing = to_utm.transform([lon, end_lon], [lat, end_lat])
    return np.column_stack([easting, northing])


def chile_properties(**overrides: object) -> dict[str, object]:
    """CFM properties of a north-striking, east-dipping fault with no domain."""
    properties = cfm_properties(Dip_dir="E", **overrides)
    del properties["Domain_No"]
    return properties
