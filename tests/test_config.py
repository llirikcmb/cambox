from pathlib import Path

import pytest
from pydantic import ValidationError

from cambox import config

ROOT = Path(__file__).resolve().parents[1]


def test_stand_config_loads():
    site = config.load(str(ROOT / "configs" / "site.json"))
    assert [c.id for c in site.cameras] == ["yard", "parking", "entrance", "waiting"]
    assert site.processing_fps == 10


def test_duplicate_camera_ids_rejected():
    with pytest.raises(ValidationError, match="unique"):
        config.SiteConfig.model_validate(
            {
                "site_name": "x",
                "cameras": [
                    {"id": "a", "rtsp_url": "rtsp://h/a"},
                    {"id": "a", "rtsp_url": "rtsp://h/b"},
                ],
            }
        )


def test_save_keeps_points_on_one_line(tmp_path):
    site = config.SiteConfig.model_validate(
        {
            "site_name": "x",
            "cameras": [
                {
                    "id": "a",
                    "rtsp_url": "rtsp://h/a",
                    "zones": [{"name": "z", "polygon": [[0, 0], [10, 0], [10, 10]]}],
                    "lines": [{"name": "l", "a": [1, 2], "b": [3, 4]}],
                }
            ],
        }
    )
    out = tmp_path / "site.json"
    config.save(site, out)
    text = out.read_text()
    assert "[10, 10]" in text and "[1, 2]" in text
    assert config.load(out) == site


def test_save_merges_into_existing_file(tmp_path):
    out = tmp_path / "site.json"
    out.write_text(
        '{"site_name": "x", "processing_fps": 10, "cameras": [{"id": "a", "rtsp_url": "rtsp://h/a"}]}'
    )
    site = config.load(out)
    site.cameras[0].zones.append(
        config.Zone(name="z", polygon=[(0, 0), (1, 0), (1, 1)])
    )
    config.save(site, out)
    text = out.read_text()
    assert '"processing_fps": 10' in text  # untouched key kept as written
    assert '"lines"' not in text  # empty list not added
    assert config.load(out).cameras[0].zones[0].name == "z"


def test_duplicate_shape_names_rejected():
    with pytest.raises(ValidationError, match="unique"):
        config.Camera.model_validate(
            {
                "id": "a",
                "rtsp_url": "rtsp://h/a",
                "zones": [{"name": "x", "polygon": [[0, 0], [1, 0], [1, 1]]}],
                "lines": [{"name": "x", "a": [0, 0], "b": [1, 1]}],
            }
        )
