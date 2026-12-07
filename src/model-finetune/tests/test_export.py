"""Export tests: tiny random SigLIP, local folders instead of GCS, no downloads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from finetune import export, model as mdl
from finetune.config import TrainConfig
from test_finetune import tiny_siglip


class FakeProcessor:
    def save_pretrained(self, d):
        Path(d, "preprocessor_config.json").write_text("{}")


@pytest.fixture()
def no_processor(monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: FakeProcessor()))


def _test(cn: float, bd: float, cc: float) -> dict:
    mk = lambda v: {"top1": v - 0.1, "menu_top1": v}                    # noqa: E731
    return {"cnfood241/en": mk(cn), "bd33/en": mk(bd), "ccap/en": mk(cc), "cnfood241/zh": mk(cn)}


def test_gate() -> None:
    base = _test(0.89, 0.94, 0.87)
    assert export.passes(_test(0.98, 1.0, 0.87), base, None, 0.0, 0.02)[0]
    ok, why = export.passes(_test(0.85, 1.0, 0.87), base, None, 0.0, 0.02)
    assert not ok and "cnfood241/en" in why[0]
    assert not export.passes(_test(0.98, 1.0, 0.80), base, None, 0.0, 0.02)[0]          # MS2 photos regress
    latest = {"model_id": "old", "test": _test(0.99, 1.0, 0.87)}
    assert not export.passes(_test(0.98, 1.0, 0.87), base, latest, 0.0, 0.02)[0]        # worse than latest


def test_gate_absolute_floor() -> None:
    """thresholds.json min_menu_top1: beating zero-shot is not enough when both are weak."""
    weak_base = _test(0.80, 0.85, 0.87)
    assert export.passes(_test(0.90, 0.96, 0.87), weak_base, None, 0.0, 0.02)[0]          # no floor (default 0)
    ok, why = export.passes(_test(0.90, 0.96, 0.87), weak_base, None, 0.0, 0.02, min_menu_top1=0.95)
    assert not ok and why == ["cnfood241/en menu_top1 0.9000 is below the floor 0.9500"]
    assert export.passes(_test(0.96, 0.97, 0.87), weak_base, None, 0.0, 0.02, min_menu_top1=0.95)[0]


@pytest.fixture()
def bucket(tmp_path: Path) -> Path:
    """A local stand-in for gs://<bucket>: base model, baseline card, LoRA run folder."""
    root = tmp_path / "bucket"
    base_dir = root / "hf-base"
    base = tiny_siglip()
    base.save_pretrained(str(base_dir))

    run = root / "finetune-runs" / "r1" / "model" / "lora"
    lora = mdl.add_lora(tiny_siglip(), TrainConfig(lora_target="both").target_regex, 4, 8, 0.0)
    with torch.no_grad():
        for n, p in lora.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)                                       # a non-trivial adapter
    lora.save_pretrained(str(run / "adapter"))
    (run / "scale_bias.json").write_text(json.dumps({"logit_scale": 20.0, "log_logit_scale": 2.995732273553991,
                                                     "logit_bias": -3.5}))
    card = {"kind": "siglip-lora-adapter", "base_model": str(base_dir), "base_revision": "",
            "lora": {"target": "both", "r": 4}, "config": {"run_name": "r1-lora"},
            "data": {"fingerprint": "abc"}, "test": _test(0.98, 1.0, 0.87)}
    (run / "model_card.json").write_text(json.dumps(card))
    bl = root / "finetune-runs" / "r1" / "model" / "baseline"
    bl.mkdir(parents=True)
    (bl / "model_card.json").write_text(json.dumps({"kind": "siglip-zero-shot-eval", "test": _test(0.89, 0.94, 0.87)}))
    return root


def test_export_merges_and_writes_in_order(bucket: Path, no_processor, monkeypatch) -> None:
    order = []
    st = export.Store()
    real_upload = st.upload_file
    monkeypatch.setattr(st, "upload_file", lambda src, uri, ct=None: (order.append(Path(uri).name), real_upload(src, uri, ct)))
    src = str(bucket / "finetune-runs" / "r1" / "model" / "lora")
    models = str(bucket / "models" / "scorer")
    d = export.export(src, str(bucket / "finetune-runs" / "r1" / "model" / "baseline"), models, "job-1", store=st)

    assert d["exported"] and d["model_id"] == "r1-lora"
    out = Path(models) / "r1-lora"
    assert (out / "model.safetensors").exists() and (out / "config.json").exists()
    # model_card.json after every model file, latest.json last
    assert order[-2:] == ["model_card.json", "latest.json"] and "model.safetensors" in order[:-2]

    from transformers import AutoModel

    merged = AutoModel.from_pretrained(str(out))
    assert next(merged.parameters()).dtype == torch.float16
    assert not any("lora_" in n for n, _ in merged.named_parameters())
    assert merged.logit_scale.exp().item() == pytest.approx(20.0, rel=2e-3)
    assert merged.logit_bias.item() == pytest.approx(-3.5, rel=2e-3)
    base = AutoModel.from_pretrained(str(bucket / "hf-base"))
    k = "vision_model.encoder.layers.0.self_attn.q_proj.weight"
    assert not torch.allclose(merged.state_dict()[k].float(), base.state_dict()[k], atol=1e-3)   # adapter merged in

    card = json.loads((out / "model_card.json").read_text())
    assert card["kind"] == "siglip-merged" and card["export"]["scale_bias_in_weights"] and card["source"] == src
    latest = json.loads((Path(models) / "latest.json").read_text())
    assert latest["model_id"] == "r1-lora" and latest["pipeline_job"] == "job-1"
    assert set(latest["test"]["cnfood241/en"]) == {"top1", "menu_top1"} and latest["baseline_test"]

    # never overwrite a complete folder
    again = export.export(src, str(bucket / "finetune-runs" / "r1" / "model" / "baseline"), models, store=export.Store())
    assert not again["exported"]


def test_export_refuses_a_worse_model(bucket: Path, no_processor) -> None:
    models = bucket / "models" / "scorer"
    models.mkdir(parents=True)
    (models / "latest.json").write_text(json.dumps({"model_id": "better", "test": _test(0.995, 1.0, 0.87)}))
    d = export.export(str(bucket / "finetune-runs" / "r1" / "model" / "lora"),
                      str(bucket / "finetune-runs" / "r1" / "model" / "baseline"), str(models))
    assert not d["exported"] and "worse than latest.json" in d["reasons"][0]
    assert not (models / "r1-lora").exists()


def test_export_rejects_non_lora_folders_and_honours_dry_run(bucket: Path) -> None:
    runs = bucket / "finetune-runs" / "r1" / "model"
    with pytest.raises(ValueError, match="not a LoRA training folder"):
        export.export(str(runs / "baseline"), str(runs / "baseline"), str(bucket / "models" / "scorer"))
    d = export.export(str(runs / "lora"), str(runs / "baseline"), str(bucket / "models" / "scorer"), dry_run=True,
                      build_fn=lambda *a: pytest.fail("dry run must not build"))
    assert not d["exported"] and d["reasons"] == ["dry run"] and not (bucket / "models").exists()


def test_export_to_gcs_with_a_fake_client(bucket: Path, monkeypatch) -> None:
    """The gs:// code paths of Store, with build and verify stubbed out."""
    import google.cloud.storage

    from test_storage import FakeClient

    runs = bucket / "finetune-runs" / "r1" / "model"
    store = {}
    for p in (runs / "lora").rglob("*"):
        if p.is_file():
            store[f"gs://b/runs/lora/{p.relative_to(runs / 'lora').as_posix()}"] = p.read_bytes()
    store["gs://b/runs/lora/train_log.jsonl"] = b"not downloaded"
    store["gs://b/runs/baseline/model_card.json"] = (runs / "baseline" / "model_card.json").read_bytes()
    client = FakeClient(store)
    monkeypatch.setattr(google.cloud.storage, "Client", lambda *a, **k: client)

    seen = {}

    def fake_build(run_dir: Path, out_dir: Path, base_model: str, base_revision: str) -> dict:
        seen["files"] = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file())
        (out_dir / "model.safetensors").write_bytes(b"weights")
        return {"logit_scale": 20.0, "logit_bias": -3.5}

    d = export.export("gs://b/runs/lora/", "gs://b/runs/baseline", "gs://b/models/scorer", "job-2",
                      build_fn=fake_build, verify_fn=lambda out_dir, sb: None)
    assert d["exported"] and d["uri"] == "gs://b/models/scorer/r1-lora"
    assert "scale_bias.json" in seen["files"] and "train_log.jsonl" not in seen["files"]
    assert any(f.startswith("adapter/") for f in seen["files"])
    assert store["gs://b/models/scorer/r1-lora/model.safetensors"] == b"weights"
    assert json.loads(store["gs://b/models/scorer/latest.json"])["pipeline_job"] == "job-2"
    st = export.Store(client)
    assert st.exists("gs://b/models/scorer/r1-lora/model_card.json") and not st.exists("gs://b/models/scorer/x")
    assert st.read_text("gs://b/models/scorer/missing.json") is None


def test_verify_detects_a_wrong_scale(tmp_path: Path, no_processor) -> None:
    m = tiny_siglip()
    m.save_pretrained(str(tmp_path))
    scale, bias = float(m.logit_scale.exp()), float(m.logit_bias)
    export.verify(tmp_path, {"logit_scale": scale, "logit_bias": bias})
    with pytest.raises(RuntimeError, match="reloaded scale/bias"):
        export.verify(tmp_path, {"logit_scale": scale * 2, "logit_bias": bias})


@pytest.fixture()
def fake_hub(tmp_path: Path, monkeypatch) -> list:
    """hf_hub_download serves preprocessor_config.json and tokenizer.model; special_tokens_map.json is missing."""
    import huggingface_hub

    calls = []
    hub = tmp_path / "hub"
    hub.mkdir()

    def download(repo, name, revision=None):
        calls.append((repo, name, revision))
        if name == "special_tokens_map.json":
            raise FileNotFoundError(name)
        (hub / name).write_text(f"{repo}@{revision}:{name}")
        return str(hub / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return calls


def test_add_legacy_processor_files(tmp_path: Path, fake_hub: list) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "tokenizer.model").write_text("already here")
    assert export.add_legacy_processor_files(out, "org/siglip", "rev1") == ["preprocessor_config.json"]
    assert (out / "preprocessor_config.json").read_text() == "org/siglip@rev1:preprocessor_config.json"
    assert (out / "tokenizer.model").read_text() == "already here"                    # never overwritten
    assert [c[1] for c in fake_hub] == ["preprocessor_config.json", "special_tokens_map.json"]
    assert export.add_legacy_processor_files(out, str(tmp_path), "") == []              # local base model


def test_backfill_legacy(tmp_path: Path, fake_hub: list) -> None:
    target = tmp_path / "models" / "scorer" / "r1-lora"
    target.mkdir(parents=True)
    with pytest.raises(ValueError, match="not a complete export"):
        export.backfill_legacy(str(target))
    (target / "model_card.json").write_text(json.dumps({"base_model": "org/siglip", "base_revision": "rev1"}))
    (target / "preprocessor_config.json").write_text("exported")
    added = export.backfill_legacy(str(target) + "/")
    assert set(added) == {"preprocessor_config.json", "tokenizer.model"}
    assert (target / "preprocessor_config.json").read_text() == "exported"            # existing file kept
    assert (target / "tokenizer.model").read_text() == "org/siglip@rev1:tokenizer.model"


def test_main_cli(bucket: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    runs = bucket / "finetune-runs" / "r1" / "model"
    out = tmp_path / "kfp" / "decision"
    export.main(["--source", str(runs / "lora"), "--baseline", str(runs / "baseline"), "--models-root",
                 str(bucket / "models" / "scorer"), "--dry-run", "--decision-out", str(out)])
    assert json.loads(out.read_text())["reasons"] == ["dry run"]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["model_id"] == "r1-lora"

    monkeypatch.setattr(export, "backfill_legacy", lambda target: [target])
    export.main(["--backfill-legacy", "gs://b/models/scorer/x"])
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == {"backfilled": ["gs://b/models/scorer/x"]}
    with pytest.raises(SystemExit):
        export.main(["--source", "gs://b/x"])
