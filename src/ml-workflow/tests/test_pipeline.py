"""ML workflow tests: compile the Vertex AI pipeline and run its Python logic offline (no GCP, no Vertex)."""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import pytest

import pipeline
import run_pipeline

DATA_IMAGE = "registry.test/dishmatch/finetune-data:t1"
TRAIN_IMAGE = "registry.test/dishmatch/model-finetune:t1"


@pytest.fixture()
def pl(monkeypatch: pytest.MonkeyPatch):
    """pipeline.py re-imported with test images (it reads them from the environment at import time)."""
    monkeypatch.setenv("DATA_IMAGE", DATA_IMAGE)
    monkeypatch.setenv("TRAIN_IMAGE", TRAIN_IMAGE)
    monkeypatch.delenv("PIPELINE_GPU", raising=False)
    monkeypatch.delenv("PIPELINE_GPU_RETRIES", raising=False)
    yield importlib.reload(pipeline)
    monkeypatch.undo()
    importlib.reload(pipeline)


@pytest.fixture()
def spec(pl, tmp_path: Path) -> dict:
    from kfp import compiler

    out = tmp_path / "pipeline.json"
    compiler.Compiler().compile(pl.finetune_pipeline, str(out))
    return json.loads(out.read_text())


def _tasks(spec: dict) -> dict:
    """Every task in the pipeline (top level and inside the ParallelFor) by display name."""
    out = {}
    for t in spec["root"]["dag"]["tasks"].values():
        out[t["taskInfo"]["name"]] = t
    for name, comp in spec["components"].items():
        for t in comp.get("dag", {}).get("tasks", {}).values():
            out[t["taskInfo"]["name"]] = t
    return out


def _executor(spec: dict, task: dict) -> dict:
    comp = spec["components"][task["componentRef"]["name"]]
    return spec["deploymentSpec"]["executors"][comp["executorLabel"]]["container"]


# --- compiled pipeline -----------------------------------------------------------------------------

def test_pipeline_has_every_step(spec: dict) -> None:
    tasks = _tasks(spec)
    assert {"prepare-data", "baseline-zeroshot", "lora-rank-sweep", "lora-train", "select-best", "export-scorer"} <= set(tasks)
    assert spec["pipelineInfo"]["name"] == "dishmatch-siglip-finetune"
    # order: data -> baseline -> sweep -> select -> export
    assert "prepare-data" in tasks["baseline-zeroshot"]["dependentTasks"]
    assert set(tasks["lora-rank-sweep"]["dependentTasks"]) >= {"prepare-data"}
    assert tasks["select-best"]["dependentTasks"] and "select-best" in tasks["export-scorer"]["dependentTasks"]
    params = tasks["export-scorer"]["inputs"]["parameters"]
    assert params["source"]["taskOutputParameter"] == {"outputParameterKey": "best_uri", "producerTask": "select-best"}
    assert params["baseline"]["taskOutputParameter"]["outputParameterKey"] == "baseline_uri"


def test_gpu_steps_have_accelerator_and_retries(spec: dict) -> None:
    tasks = _tasks(spec)
    for name in ("baseline-zeroshot", "lora-train"):
        res = _executor(spec, tasks[name])["resources"]
        assert res["accelerator"]["resourceType"] == "NVIDIA_L4" and res["accelerator"]["resourceCount"] == "1"
        assert res["resourceCpuLimit"] == "8" and res["resourceMemoryLimit"] == "32G"
        assert tasks[name]["retryPolicy"] == {"backoffDuration": "600s", "backoffFactor": 1.0,
                                              "backoffMaxDuration": "600s", "maxRetryCount": 8}
    for name in ("prepare-data", "export-scorer", "select-best"):
        assert "accelerator" not in (_executor(spec, tasks[name]).get("resources") or {})
        assert "retryPolicy" not in tasks[name]


def test_lora_sweep_runs_one_rank_at_a_time(spec: dict) -> None:
    sweep = _tasks(spec)["lora-rank-sweep"]
    assert sweep["iteratorPolicy"]["parallelismLimit"] == 1
    assert sweep["parameterIterator"]["items"]["inputParameter"].endswith("lora_ranks")
    lora = _tasks(spec)["lora-train"]["inputs"]["parameters"]
    assert lora["lora_r"]["componentInputParameter"].endswith("loop-item")
    assert lora["name"]["runtimeValue"]["constant"] == "lora"
    base = _tasks(spec)["baseline-zeroshot"]["inputs"]["parameters"]
    assert base["lora_target"]["runtimeValue"]["constant"] == "none"


def test_pipeline_parameter_defaults(spec: dict) -> None:
    p = spec["root"]["inputDefinitions"]["parameters"]
    assert p["max_regression"]["defaultValue"] == 0.02
    assert p["lora_ranks"]["defaultValue"] == [4, 8, 16, 32]
    assert p["lora_target"]["defaultValue"] == "both" and p["epochs"]["defaultValue"] == 1.0
    assert {"raw_uri", "data_uri", "run", "run_root", "models_root", "summary_uri"} <= {
        k for k, v in p.items() if not v.get("isOptional")}


def test_images_come_from_the_environment(spec: dict) -> None:
    tasks = _tasks(spec)
    data = _executor(spec, tasks["prepare-data"])
    assert data["image"] == DATA_IMAGE and data["command"] == ["python", "-m", "finetune_data.cloud"]
    for name in ("baseline-zeroshot", "lora-train", "export-scorer"):
        assert _executor(spec, tasks[name])["image"] == TRAIN_IMAGE
    assert _executor(spec, tasks["export-scorer"])["command"] == ["python", "-m", "finetune.export"]
    assert "python -m finetune.train" in _executor(spec, tasks["baseline-zeroshot"])["command"][-1]
    assert _executor(spec, tasks["select-best"])["image"] == "python:3.12-slim"


# --- select_best -----------------------------------------------------------------------------------

class FakeBlob:
    def __init__(self, store: dict, key: str) -> None:
        self.store, self.key = store, key

    def download_as_text(self) -> str:
        return self.store[self.key]

    def upload_from_string(self, data: str, content_type: str | None = None) -> None:
        self.store[self.key] = data
        self.store["_content_type"] = content_type


class FakeBucket:
    def __init__(self, store: dict, name: str) -> None:
        self.store, self.name = store, name

    def blob(self, name: str) -> FakeBlob:
        return FakeBlob(self.store, f"gs://{self.name}/{name}")


def fake_storage(monkeypatch: pytest.MonkeyPatch, store: dict) -> None:
    """Make `from google.cloud import storage` return a client that serves `store` (uri -> text)."""
    import google.cloud

    mod = types.ModuleType("google.cloud.storage")
    mod.Client = lambda *a, **k: types.SimpleNamespace(bucket=lambda name: FakeBucket(store, name))
    monkeypatch.setitem(sys.modules, "google.cloud.storage", mod)
    monkeypatch.setattr(google.cloud, "storage", mod, raising=False)


class FakeMetrics:
    def __init__(self) -> None:
        self.logged: dict[str, float] = {}

    def log_metric(self, name: str, value: float) -> None:
        self.logged[name] = value


def _result(menu: float) -> dict:
    return {"top1": menu - 0.1, "menu_top1": menu}


def _run(store: dict, folder: str, rank: int, val: float, test: float, train_log=True) -> str:
    store[f"{folder}/metrics.json"] = json.dumps({
        "best_val_score": val, "best_step": 100 * rank,
        "test": {"cnfood241/en": _result(test), "bd33/en": _result(test), "ccap/en": _result(0.87)},
        "train_log": [{"images_per_s": 50.0 + rank}] if train_log else []})
    store[f"{folder}/model_card.json"] = json.dumps({
        "lora": {"r": rank}, "config": {"run_name": f"full-x-lora-r{rank}"}, "params": {"trainable": 1000 * rank}})
    return f"{folder}/metrics.json"


def test_select_best_picks_validation_not_test(monkeypatch: pytest.MonkeyPatch) -> None:
    root = "gs://bkt/finetune-runs/full-x/model"
    store = {f"{root}/baseline/metrics.json": json.dumps(
        {"test": {"cnfood241/en": _result(0.8912), "bd33/en": _result(0.94), "ccap/en": _result(0.87)}})}
    # r8 has the best validation score; r16 has the best TEST score and must not win
    uris = [_run(store, f"{root}/lora-r16", 16, val=0.90, test=0.99),
            _run(store, f"{root}/lora-r4", 4, val=0.91, test=0.95, train_log=False),
            _run(store, f"{root}/lora-r8", 8, val=0.93, test=0.96)]
    fake_storage(monkeypatch, store)
    metrics = FakeMetrics()

    out = pipeline.select_best.python_func(baseline_metrics=f"{root}/baseline/metrics.json", lora_metrics=uris,
                                           summary_uri="gs://bkt/finetune-runs/full-x/sweep_summary.json",
                                           metrics=metrics)

    assert out.best_rank == 8 and out.best_uri == f"{root}/lora-r8"
    assert out.baseline_uri == f"{root}/baseline"
    assert metrics.logged["best_rank"] == 8
    assert metrics.logged["zeroshot_cnfood241_en_menu_top1"] == 0.8912
    assert metrics.logged["r16_val_score"] == 0.9 and metrics.logged["r8_bd33_en_menu_top1"] == 0.96
    assert metrics.logged["r4_ccap_en_menu_top1"] == 0.87

    summary = json.loads(store["gs://bkt/finetune-runs/full-x/sweep_summary.json"])
    assert store["_content_type"] == "application/json"
    assert summary["best"] == "lora-r8" and summary["selected_on"] == "validation score"
    assert [r["rank"] for r in summary["runs"]] == [4, 8, 16]                   # sorted by rank
    r4, r8 = summary["runs"][0], summary["runs"][1]
    assert r4["images_per_s"] is None and r8["images_per_s"] == 58.0
    assert r8["model_id"] == "full-x-lora-r8" and r8["trainable_params"] == 8000 and r8["best_step"] == 800
    assert summary["baseline_test_menu_top1"]["cnfood241/en"] == 0.8912


# --- run_pipeline ----------------------------------------------------------------------------------

@pytest.fixture()
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Compile into tmp_path instead of the committed src/ml-workflow/pipeline.json."""
    monkeypatch.setattr(run_pipeline, "HERE", tmp_path)
    for k in ("GCP_TOKEN", "PIPELINE_SA", "GCS_BUCKET", "VERTEX_PROJECT", "GCP_PROJECT", "VERTEX_REGION"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def _main(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", *args])
    run_pipeline.main()


def test_compile_only(here: Path, pl, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    _main(monkeypatch, "--compile-only")
    spec = json.loads((here / "pipeline.json").read_text())
    assert spec["pipelineInfo"]["name"] == "dishmatch-siglip-finetune"
    assert DATA_IMAGE in capsys.readouterr().out


@pytest.fixture()
def vertex(monkeypatch: pytest.MonkeyPatch) -> dict:
    """A fake google.cloud.aiplatform that records init() and the submitted PipelineJob."""
    import google.cloud
    import google.oauth2.credentials

    rec: dict = {}

    class PipelineJob:
        def __init__(self, **kw) -> None:
            rec["job"] = kw
            self.resource_name = "projects/p/locations/r/pipelineJobs/j1"

        def submit(self, service_account=None) -> None:
            rec["service_account"] = service_account

        def _dashboard_uri(self) -> str:
            return "https://console.test/j1"

    mod = types.ModuleType("google.cloud.aiplatform")
    mod.init = lambda **kw: rec.setdefault("init", kw)
    mod.PipelineJob = PipelineJob
    monkeypatch.setitem(sys.modules, "google.cloud.aiplatform", mod)
    monkeypatch.setattr(google.cloud, "aiplatform", mod, raising=False)
    monkeypatch.setattr(google.oauth2.credentials, "Credentials", lambda token: ("creds", token))
    return rec


def test_submit_full_run(here: Path, pl, vertex: dict, monkeypatch: pytest.MonkeyPatch,
                         capsys: pytest.CaptureFixture) -> None:
    _main(monkeypatch, "--bucket", "bkt", "--project", "proj", "--ranks", "8,16", "--epochs", "2")
    job = vertex["job"]
    p = job["parameter_values"]
    run = p["run"]
    assert run.startswith("full-")
    assert p["raw_uri"] == "gs://bkt/raw/v1" and p["data_uri"] == "gs://bkt/finetune/v1"
    assert p["run_root"] == f"gs://bkt/finetune-runs/{run}/model" and p["models_root"] == "gs://bkt/models/scorer"
    assert p["summary_uri"] == f"gs://bkt/finetune-runs/{run}/sweep_summary.json"
    assert p["lora_ranks"] == [8, 16] and p["epochs"] == 2.0 and "max_steps" not in p
    assert job["enable_caching"] is True and job["template_path"] == str(here / "pipeline.json")
    assert job["pipeline_root"] == "gs://bkt/pipeline-root" and job["labels"] == {"app": "dishmatch", "run": run}
    assert vertex["init"] == {"project": "proj", "location": "us-central1", "staging_bucket": "gs://bkt/pipeline-staging",
                              "credentials": None}
    assert vertex["service_account"] is None
    printed = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert printed["job"].endswith("/j1") and printed["console"] == "https://console.test/j1"


def test_submit_smoke_with_token_and_no_cache(here: Path, pl, vertex: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_TOKEN", "tok-123")
    monkeypatch.setenv("PIPELINE_SA", "sa@proj.iam.gserviceaccount.com")
    monkeypatch.setenv("GCS_BUCKET", "envbkt")
    _main(monkeypatch, "--smoke", "--no-cache")
    job = vertex["job"]
    p = job["parameter_values"]
    assert p["run"].startswith("smoke-") and p["data_uri"] == "gs://envbkt/finetune/smoke"
    assert p["models_root"] == "gs://envbkt/models/scorer-smoke"
    assert p["lora_ranks"] == [4, 8] and p["limit_per_class"] == 20 and p["max_steps"] == 60
    assert p["eval_max_per_source"] == 200
    assert job["enable_caching"] is False
    assert vertex["init"]["credentials"] == ("creds", "tok-123")
    assert vertex["service_account"] == "sa@proj.iam.gserviceaccount.com"


def test_data_version_override(here: Path, pl, vertex: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _main(monkeypatch, "--smoke", "--data-version", "v2")
    assert vertex["job"]["parameter_values"]["data_uri"].endswith("/finetune/v2")


# --- promotion thresholds and new data versions ---------------------------------------------------

def test_export_step_receives_every_threshold(spec: dict) -> None:
    p = spec["root"]["inputDefinitions"]["parameters"]
    assert p["min_menu_top1"]["defaultValue"] == 0.95 and p["min_gain"]["defaultValue"] == 0.0
    params = _tasks(spec)["export-scorer"]["inputs"]["parameters"]
    for name in ("max_regression", "min_gain", "min_menu_top1"):
        assert params[name]["componentInputParameter"] == name
    args = spec["deploymentSpec"]["executors"]["exec-export-scorer"]["container"]["args"]
    assert "--min-menu-top1" in args and "--min-gain" in args and "--max-regression" in args


def test_thresholds_file_is_passed_to_the_pipeline(here: Path, pl, vertex: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = json.loads(run_pipeline.THRESHOLDS.read_text(encoding="utf-8"))
    assert 0.9 <= gate["min_menu_top1"] <= 1.0 and gate["max_regression"] >= 0     # sane committed values
    _main(monkeypatch, "--bucket", "bkt")
    p = vertex["job"]["parameter_values"]
    assert (p["min_menu_top1"], p["min_gain"], p["max_regression"]) == (
        gate["min_menu_top1"], gate["min_gain"], gate["max_regression"])

    custom = here / "strict.json"
    custom.write_text(json.dumps({"min_menu_top1": 0.99, "min_gain": 0.01, "max_regression": 0.0}))
    _main(monkeypatch, "--bucket", "bkt", "--thresholds", str(custom))
    p = vertex["job"]["parameter_values"]
    assert (p["min_menu_top1"], p["min_gain"], p["max_regression"]) == (0.99, 0.01, 0.0)


def test_new_raw_version_and_github_outputs(here: Path, pl, vertex: dict, monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path) -> None:
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    _main(monkeypatch, "--bucket", "bkt", "--raw-version", "v3")
    p = vertex["job"]["parameter_values"]
    assert p["raw_uri"] == "gs://bkt/raw/v3" and p["data_uri"] == "gs://bkt/finetune/v3"
    lines = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert lines["run"] == p["run"] and lines["job"].endswith("/j1")
