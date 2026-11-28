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
