"""GCS staging, Secret Manager and small model helpers: fake clients, CPU only, no network."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest
import torch

from finetune import config as cfgmod
from finetune import gcs, model, secrets


# --- fake GCS (shared with test_export.py) ---------------------------------------------------------

class FakeBlob:
    def __init__(self, store: dict, bucket: str, name: str) -> None:
        self.store, self.bucket, self.name = store, bucket, name

    @property
    def key(self) -> str:
        return f"gs://{self.bucket}/{self.name}"

    @property
    def size(self) -> int:
        return len(self.store[self.key])

    def exists(self) -> bool:
        return self.key in self.store

    def download_as_text(self) -> str:
        return self.store[self.key].decode()

    def download_to_filename(self, path: str) -> None:
        Path(path).write_bytes(self.store[self.key])

    def upload_from_filename(self, path: str, content_type: str | None = None) -> None:
        self.store[self.key] = Path(path).read_bytes()


class FakeClient:
    """gs://bucket/name -> bytes."""

    def __init__(self, store: dict | None = None) -> None:
        self.store = store if store is not None else {}

    def bucket(self, name: str):
        return types.SimpleNamespace(name=name, blob=lambda n: FakeBlob(self.store, name, n))

    def list_blobs(self, bucket: str, prefix: str = ""):
        names = [k[len(f"gs://{bucket}/"):] for k in sorted(self.store) if k.startswith(f"gs://{bucket}/")]
        return [FakeBlob(self.store, bucket, n) for n in names if n.startswith(prefix)]


# --- gcs.stage_dataset -----------------------------------------------------------------------------

@pytest.fixture()
def transfers(monkeypatch: pytest.MonkeyPatch) -> dict:
    from google.cloud.storage import transfer_manager

    rec: dict = {"calls": 0, "fail": False}

    def download(bucket, names, destination_directory, blob_name_prefix, max_workers, worker_type):
        rec["calls"] += 1
        rec["prefix"] = blob_name_prefix
        for n in names:
            p = Path(destination_directory) / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(bucket.blob(blob_name_prefix + n).store[f"gs://{bucket.name}/{blob_name_prefix}{n}"])
        return [RuntimeError("boom") if rec["fail"] else None for _ in names]

    monkeypatch.setattr(transfer_manager, "download_many_to_path", download)
    return rec


def test_stage_dataset(tmp_path: Path, transfers: dict) -> None:
    assert gcs.stage_dataset("/data/finetune/v1") == "/data/finetune/v1"              # local path: unchanged
    client = FakeClient({"gs://b/finetune/v1/manifest.json": b"{}", "gs://b/finetune/v1/shards/train-00000.tar": b"tar",
                         "gs://b/finetune/v1/shards/": b"", "gs://b/finetune/v2/manifest.json": b"{}"})
    dest = tmp_path / "staged"
    assert gcs.stage_dataset("gs://b/finetune/v1/", str(dest), client=client) == str(dest)
    assert (dest / "shards" / "train-00000.tar").read_bytes() == b"tar" and transfers["prefix"] == "finetune/v1/"
    gcs.stage_dataset("gs://b/finetune/v1", str(dest), client=client)                 # already staged: no download
    assert transfers["calls"] == 1

    with pytest.raises(FileNotFoundError):
        gcs.stage_dataset("gs://b/finetune/v9", str(tmp_path / "none"), client=client)
    transfers["fail"] = True
    with pytest.raises(RuntimeError, match="2 downloads failed"):
        gcs.stage_dataset("gs://b/finetune/v1", str(tmp_path / "again"), client=client)


# --- secrets.load_wandb_key ------------------------------------------------------------------------

@pytest.fixture()
def secret_manager(monkeypatch: pytest.MonkeyPatch) -> dict:
    import google.cloud

    rec: dict = {"value": b" key-123\n"}

    class Client:
        def access_secret_version(self, name: str):
            rec["name"] = name
            if isinstance(rec["value"], Exception):
                raise rec["value"]
            return types.SimpleNamespace(payload=types.SimpleNamespace(data=rec["value"]))

    mod = types.ModuleType("google.cloud.secretmanager")
    mod.SecretManagerServiceClient = Client
    monkeypatch.setitem(sys.modules, "google.cloud.secretmanager", mod)
    monkeypatch.setattr(google.cloud, "secretmanager", mod, raising=False)
    for k in ("WANDB_API_KEY", "WANDB_API_KEY_SECRET"):                  # set first so both are restored afterwards
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    return rec


def test_wandb_key_from_secret_manager(secret_manager: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    secrets.load_wandb_key()                                                         # nothing configured
    assert "WANDB_API_KEY" not in os.environ and "name" not in secret_manager
    name = "projects/p/secrets/wandb-api-key/versions/latest"
    monkeypatch.setenv("WANDB_API_KEY_SECRET", name)
    secrets.load_wandb_key()
    assert os.environ["WANDB_API_KEY"] == "key-123" and secret_manager["name"] == name

    secret_manager["value"] = b"other"
    secrets.load_wandb_key()                                                         # a key is already set: kept
    assert os.environ["WANDB_API_KEY"] == "key-123"


def test_wandb_key_failure_is_only_a_warning(secret_manager: dict, monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    import os

    monkeypatch.setenv("WANDB_API_KEY_SECRET", "projects/p/secrets/missing/versions/latest")
    secret_manager["value"] = PermissionError("denied")
    with caplog.at_level(logging.WARNING, logger="finetune"):
        secrets.load_wandb_key()
    assert "WANDB_API_KEY" not in os.environ and "denied" in caplog.text


# --- model / config helpers ------------------------------------------------------------------------

def test_pooled_handles_every_output_shape() -> None:
    t = torch.ones(2, 3)
    assert model.pooled(t) is t
    assert model.pooled((t, None)) is t
    assert model.pooled(types.SimpleNamespace(pooler_output=t)) is t


def test_pick_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert model.pick_dtype("bf16") == torch.float32                                # CPU: always fp32
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert model.pick_dtype("fp32") == torch.float32
    assert model.pick_dtype("auto") == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert model.pick_dtype("auto") == torch.float16 and model.pick_dtype("fp16") == torch.float16


def test_config_rejects_unknown_target_and_parses_flags() -> None:
    with pytest.raises(ValueError, match="lora_target"):
        cfgmod.TrainConfig(lora_target="all").finalize()
    cfg = cfgmod.parse_args(["--lora-target", "text", "--lora-r", "8", "--epochs", "0.5", "--grad-checkpointing", "no",
                             "--output-dir", "gs://b/runs/x", "--run-name", "r"])
    assert cfg.lora_r == 8 and cfg.epochs == 0.5 and cfg.grad_checkpointing is False
    assert cfg.output_dir == "/gcs/b/runs/x" and cfg.target_regex.startswith(r"text_model\.")
