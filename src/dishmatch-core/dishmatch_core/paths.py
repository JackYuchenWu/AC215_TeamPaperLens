import os
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("DATA_DIR", "/data"))


def data_version() -> str:
    return os.environ.get("DATA_VERSION", "v1")


def model_version() -> str:
    return os.environ.get("MODEL_VERSION", "v1")


def raw_dir(version: str | None = None) -> Path:
    return data_root() / "raw" / (version or data_version())


def processed_dir(version: str | None = None) -> Path:
    return data_root() / "processed" / (version or data_version())


def models_dir(version: str | None = None) -> Path:
    return data_root() / "models" / (version or model_version())
