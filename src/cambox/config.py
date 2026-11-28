from pydantic import BaseModel, Field, model_validator


class Point(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class Zone(BaseModel):
    name: str
    polygon: list[Point] = Field(min_length=3)
    classes: list[str] = ["person"]
    dwell_seconds: float = Field(default=60, gt=0)


class Camera(BaseModel):
    id: str
    rtsp_url: str
    zones: list[Zone] = []


class Telegram(BaseModel):
    chat_id: str
    bot_token_env: str = "TELEGRAM_BOT_TOKEN"


class SiteConfig(BaseModel):
    site_name: str
    cameras: list[Camera] = Field(min_length=1)
    telegram: Telegram
    offline_after_seconds: int = 60

    @model_validator(mode="after")
    def unique_camera_ids(self):
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("camera ids must be unique")
        return self


def load(path: str) -> SiteConfig:
    with open(path) as f:
        return SiteConfig.model_validate_json(f.read())
