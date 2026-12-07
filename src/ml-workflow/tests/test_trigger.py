"""Retraining and redeployment triggers (trigger.py) against an in-memory fake of Cloud Storage."""

from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path

import pytest

import trigger


class FakeBlob:
    def __init__(self, store: dict, name: str) -> None:
        self.store, self.name = store, name

    def exists(self) -> bool:
        return self.name in self.store

    def download_as_text(self) -> str:
        return self.store[self.name]

    def upload_from_string(self, data: str, content_type: str | None = None) -> None:
        self.store[self.name] = data


class FakeBucket:
    def __init__(self, store: dict) -> None:
        self.store = store

    def blob(self, name: str) -> FakeBlob:
        return FakeBlob(self.store, name)


class FakeIterator(list):
    """list_blobs(prefix, delimiter) result: blobs when iterated, then .prefixes (the 'folders')."""

    def __init__(self, blobs: list, prefixes: set) -> None:
        super().__init__(blobs)
        self.prefixes = prefixes


class FakeClient:
    def __init__(self, files: dict[str, str] | None = None) -> None:
        self.files = dict(files or {})

    def bucket(self, name: str) -> FakeBucket:
        return FakeBucket(self.files)

    def list_blobs(self, bucket: str, prefix: str = "", delimiter: str | None = None) -> FakeIterator:
        names = [n for n in self.files if n.startswith(prefix)]
        folders = {prefix + n[len(prefix):].split("/", 1)[0] + "/" for n in names if "/" in n[len(prefix):]}
        return FakeIterator([n for n in names if "/" not in n[len(prefix):]], folders)


def _raw(*versions: str, complete: tuple[str, ...] = ()) -> dict[str, str]:
    files = {f"raw/{v}/data.zip": "x" for v in versions}
    files.update({f"raw/{v}/_COMPLETE": "" for v in complete})
    return files


def test_version_ordering_is_numeric() -> None:
    assert sorted(["v10", "v2", "v1"], key=trigger.version_key) == ["v1", "v2", "v10"]
    assert trigger.version_key("latest") == -1


def test_only_complete_versions_count() -> None:
    client = FakeClient({**_raw("v1", "v2", "v3", "v10", complete=("v3", "v10")), "raw/notes/readme.txt": "x"})
    assert trigger.raw_versions(client, "b") == ["v1", "v3", "v10"]     # v2 is still uploading; v1 is the original


def test_no_new_data_without_state_file() -> None:
    r = trigger.check_new_data(FakeClient(_raw("v1")), "b")
    assert r == {"retrain": False, "raw_version": "v1", "reason": "no complete raw version newer than v1"}


def test_new_complete_version_triggers_retraining() -> None:
    client = FakeClient(_raw("v1", "v2", "v3", complete=("v2",)))
    r = trigger.check_new_data(client, "b")
    assert r["retrain"] is True and r["raw_version"] == "v2" and "raw/v2" in r["reason"]


def test_recorded_version_is_not_retrained_twice() -> None:
    client = FakeClient(_raw("v1", "v2", complete=("v2",)))
    state = trigger.record(client, "b", "v2", "full-1", "jobs/1", "abc")
    assert state["raw_version"] == "v2" and state["submitted_at"].endswith("Z")
    assert json.loads(client.files[trigger.STATE])["git_sha"] == "abc"
    assert trigger.check_new_data(client, "b")["retrain"] is False


def _service(model_dir: str | None) -> dict:
    env = [{"name": "MODEL_API_KEY", "valueFrom": {}}]
    if model_dir:
        env.append({"name": "SCORER_MODEL_DIR", "value": model_dir})
    return {"spec": {"template": {"spec": {"containers": [{"image": "scorer", "env": env}]}}}}


def test_deployed_model_id() -> None:
    assert trigger.deployed_model_id(_service("/gcs/models/scorer/all-vertex-v3-lora/")) == "all-vertex-v3-lora"
    assert trigger.deployed_model_id(_service(None)) is None
    assert trigger.deployed_model_id({}) is None


def test_promotion_redeploys_only_a_new_model() -> None:
    client = FakeClient({"models/scorer/latest.json": json.dumps({"model_id": "run2-lora-r16"})})
    same = trigger.check_promotion(client, "b", _service("/gcs/models/scorer/run2-lora-r16"))
    assert same["redeploy"] is False
    new = trigger.check_promotion(client, "b", _service("/gcs/models/scorer/run1-lora-r8"))
    assert new["redeploy"] is True and new["model_id"] == "run2-lora-r16" and new["deployed"] == "run1-lora-r8"
    nothing = trigger.check_promotion(FakeClient(), "b", _service(None))
    assert nothing["redeploy"] is False and nothing["model_id"] == ""


def test_main_writes_github_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    client = FakeClient(_raw("v1", "v2", complete=("v2",)))
    r = trigger.main(["new-data", "--bucket", "b"], client=client)
    assert r["retrain"] is True
    assert "retrain=true" in out.read_text() and "raw_version=v2" in out.read_text()
    assert json.loads(capsys.readouterr().out)["raw_version"] == "v2"

    trigger.main(["record", "--raw-version", "v2", "--run", "r", "--job", "j", "--git-sha", "s"], client=client)
    assert json.loads(client.files[trigger.STATE])["run"] == "r"

    client.files["models/scorer/latest.json"] = json.dumps({"model_id": "m2"})
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_service("/gcs/models/scorer/m1"))))
    assert trigger.main(["promotion"], client=client)["redeploy"] is True
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))                 # no scorer service yet
    assert trigger.main(["promotion"], client=client)["deployed"] == ""


def test_main_uses_cloud_storage_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import google.cloud

    fake = types.ModuleType("google.cloud.storage")
    fake.Client = lambda: FakeClient(_raw("v1"))
    monkeypatch.setitem(sys.modules, "google.cloud.storage", fake)
    monkeypatch.setattr(google.cloud, "storage", fake, raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert trigger.main(["new-data"])["retrain"] is False
