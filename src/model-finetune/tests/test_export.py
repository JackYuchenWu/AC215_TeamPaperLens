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
