"""Version 2 schemas for dynamically managed storage and parsing."""

from typing import Annotated, Literal

from pydantic import AnyHttpUrl, Field, model_validator

from app.schemas.dynamic_configuration import Change, SettingsRecord


Bucket = Annotated[str, Field(min_length=3, max_length=63, pattern=r"^[a-z0-9][a-z0-9-]*[a-z0-9]$")]


class MinioSettings(SettingsRecord):
    originals_bucket: Bucket | None = None
    artifacts_bucket: Bucket | None = None
    assets_bucket: Bucket | None = None
    timeout_seconds: float = Field(default=15, gt=0, le=120)

    @property
    def buckets(self):
        return self.originals_bucket, self.artifacts_bucket, self.assets_bucket

    @model_validator(mode="after")
    def validate_storage(self):
        named = [bucket for bucket in self.buckets if bucket is not None]
        if len(set(named)) != len(named) or "a-bucket" in named or (self.enabled and len(named) != 3):
            raise ValueError("Use three separate deployment-owned buckets")
        if self.endpoint.path != "/":
            raise ValueError("The S3 endpoint must be an origin")
        return self


class MilvusSettings(SettingsRecord):
    database: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{1,62}$")
    timeout_seconds: float = Field(default=15, gt=0, le=120)

    @model_validator(mode="after")
    def validate_storage(self):
        if (self.database or "").lower() == "default" or (self.enabled and not self.database) or self.endpoint.path != "/":
            raise ValueError("Use an explicit Milvus business database and origin")
        return self


class MineruSettings(SettingsRecord):
    backend: Literal["pipeline", "vlm-http-client"] = "pipeline"
    vlm_server_url: AnyHttpUrl | None = None
    timeout_seconds: float = Field(default=90, gt=0, le=300)
    poll_interval_seconds: float = Field(default=3, ge=0.25, le=60)
    task_timeout_seconds: float = Field(default=900, gt=0, le=18000)

    @model_validator(mode="after")
    def validate_parser(self):
        if (self.backend == "vlm-http-client") != (self.vlm_server_url is not None):
            raise ValueError("Only vlm-http-client requires a VLM server origin")
        if self.vlm_server_url is not None:
            server = self.safe_endpoint(self.vlm_server_url)
            if server.path != "/" or server.port == 0:
                raise ValueError("Use the VLM origin without /v1")
        if self.endpoint.path != "/" or self.poll_interval_seconds >= self.task_timeout_seconds:
            raise ValueError("Use the MinerU API origin and a poll interval below the task timeout")
        return self


INFRA_SCHEMAS = {"minio": MinioSettings, "milvus": MilvusSettings, "mineru": MineruSettings}
INFRA_SCHEMA_VERSION = 2


class InfrastructureDraft(Change):
    settings: dict
    proof: str | None = Field(default=None, max_length=200)
