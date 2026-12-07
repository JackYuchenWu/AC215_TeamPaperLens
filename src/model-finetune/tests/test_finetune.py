"""Trainer tests: tiny random SigLIP + fake processor, CPU only, no downloads."""

from __future__ import annotations

import io
import json
import random
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from finetune import config as cfgmod
from finetune import data, evaluate, loss, model, train


# --- fixtures ---------------------------------------------------------------------------------------

class FakeImageProcessor:
    size = {"height": 32, "width": 32}
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]

    def __call__(self, images, return_tensors="pt"):
        a = np.asarray(images.resize((32, 32)), dtype=np.float32) / 255.0
        t = (torch.from_numpy(a).permute(2, 0, 1) - 0.5) / 0.5
        return {"pixel_values": t[None]}


class FakeTokenizer:
    def __call__(self, texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"):
        ids = [[(ord(ch) % 97) + 1 for ch in t][:max_length] for t in texts]
        return {"input_ids": torch.tensor([r + [0] * (max_length - len(r)) for r in ids])}


class FakeProcessor:
    image_processor = FakeImageProcessor()
    tokenizer = FakeTokenizer()


def tiny_siglip():
    from transformers import SiglipConfig, SiglipModel

    cfg = SiglipConfig(
        text_config={"vocab_size": 100, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 2, "max_position_embeddings": 64},
        vision_config={"image_size": 32, "patch_size": 8, "hidden_size": 32, "intermediate_size": 64,
                       "num_hidden_layers": 2, "num_attention_heads": 2})
    torch.manual_seed(0)
    return SiglipModel(cfg)


def _jpg(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (48, 40), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def shard_dir(tmp_path: Path) -> Path:
    return make_shards(tmp_path)


def make_shards(tmp_path: Path) -> Path:
    d = tmp_path / "ft"
    (d / "shards").mkdir(parents=True)
    classes = [{"id": 0, "source": "bd33", "key": "Tea", "names_en": ["tea"], "names_zh": [], "note": ""},
               {"id": 1, "source": "bd33", "key": "Dal", "names_en": ["dal"], "names_zh": [], "note": ""},
               {"id": 2, "source": "cnfood241", "key": "000", "names_en": ["mapo tofu"], "names_zh": ["麻婆豆腐"], "note": ""},
               {"id": 3, "source": "cnfood241", "key": "001", "names_en": ["fried rice"], "names_zh": ["炒饭"], "note": ""},
               {"id": 4, "source": "cnfood241", "key": "002", "names_en": ["dumplings"], "names_zh": ["饺子"], "note": ""}]
    (d / "classes.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
    colors = {0: (200, 30, 30), 1: (30, 200, 30), 2: (30, 30, 200), 3: (200, 200, 30), 4: (30, 200, 200)}
    for split, n in (("train", 6), ("val", 2), ("test", 2)):
        with tarfile.open(d / "shards" / f"{split}-00000.tar", "w") as tar:
            for c in classes:
                for i in range(n):
                    key = f"{c['source']}_{c['id']}{i}"
                    for ext, payload in (("jpg", _jpg(colors[c["id"]])),
                                         ("json", json.dumps({"class_id": c["id"], "source": c["source"]}).encode())):
                        info = tarfile.TarInfo(f"{key}.{ext}")
                        info.size = len(payload)
                        tar.addfile(info, io.BytesIO(payload))
    (d / "manifest.json").write_text(json.dumps({"config_hash": "x", "files": {}, "ft_data_version": "test"}))
    return d


@pytest.fixture()
def fake_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(train, "load_base", lambda *a, **k: (tiny_siglip(), FakeProcessor()))
    # same numbers with or without a GPU in the container (compose reserves one for this service)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# --- unit tests -----------------------------------------------------------------------------------------

def test_config_paths_and_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIP_MODEL_DIR", "gs://bucket/runs/x/model/")
    c = cfgmod.parse_args(["--data-dir", "gs://bucket/finetune/v1", "--lora-target", "text", "--epochs", "0.5"])
    assert c.data_dir == "gs://bucket/finetune/v1" and c.output_dir == "/gcs/bucket/runs/x/model/"
    assert c.model_revision == cfgmod.PINNED_REVISIONS[cfgmod.DEFAULT_MODEL]
    assert c.epochs == 0.5 and c.run_name.startswith("lora-text-")
    assert c.target_regex.startswith("text_model") and "out_proj" in c.target_regex
    assert cfgmod.parse_args(["--lora-target", "none", "--train-scale-bias", "false"]).eval_only


def test_lora_targets_only_the_chosen_tower() -> None:
    import re

    names = [n for n, _ in tiny_siglip().named_modules()]
    for target, towers in (("both", {"vision", "text"}), ("text", {"text"}), ("vision", {"vision"})):
        rx = cfgmod.TrainConfig(lora_target=target).target_regex
        hit = [n for n in names if re.fullmatch(rx, n)]
        assert {n.split("_model.")[0] for n in hit} == towers
        assert all("head" not in n for n in hit)
        assert len(hit) == 4 * 2 * len(towers)               # 4 projections x 2 layers per tower
    wrapped = model.add_lora(tiny_siglip(), cfgmod.TrainConfig(lora_target="text").target_regex, 4, 8, 0.0)
    w = model.SiglipForTraining(wrapped)
    assert w.tower_trainable("text") and not w.tower_trainable("vision")


def test_sigmoid_loss_prefers_matching_pairs() -> None:
    labels = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])           # two photos of dish 0, one of dish 1
    txt = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=-1)
    good = txt[[0, 0, 1]]
    bad = txt[[1, 1, 0]]
    ls, b = torch.tensor(np.log(10.0)), torch.tensor(-5.0)
    assert loss.sigmoid_loss(good, txt, labels, ls, b) < loss.sigmoid_loss(bad, txt, labels, ls, b)


def test_ranking_metrics_and_ece() -> None:
    sim = np.array([[0.9, 0.1, 0.2], [0.1, 0.2, 0.8], [0.5, 0.6, 0.1]])
    r = evaluate.ranking_metrics(sim, np.array([0, 2, 0]), scale=10.0, bias=-5.0, menu_size=2)
    assert r["top1"] == pytest.approx(2 / 3) and r["top5"] == 1.0 and r["menu_size"] == 2
    assert 0 <= r["menu_ece"] <= 1 and r["p_match_pos"] > 0
    assert evaluate.ece(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0
    assert evaluate.ece(np.array([0.9, 0.9]), np.array([0.0, 0.0])) == pytest.approx(0.9)


def test_sampler_one_source_per_batch(shard_dir: Path) -> None:
    store = data.ShardStore(shard_dir, "train")
    s = data.ClassBalancedBatchSampler(store, classes_per_batch=2, images_per_class=3, steps=20,
                                       source_probs={"bd33": 0.5, "cnfood241": 0.5}, seed=1)
    batches = list(s)
    assert len(batches) == 20 and all(len(b) == 6 for b in batches)
    for b in batches:
        assert len({store.sources[i] for i in b}) == 1
        cids = [int(store.class_ids[i]) for i in b]
        assert all(cids.count(c) == 3 for c in set(cids))
    assert {store.sources[b[0]] for b in batches} == {"bd33", "cnfood241"}
    resumed = data.ClassBalancedBatchSampler(store, 2, 3, 20, {"bd33": 0.5, "cnfood241": 0.5}, seed=1, start_step=15)
    assert list(resumed) == batches[15:]


def test_collator_texts_and_labels(shard_dir: Path) -> None:
    classes = data.load_classes(shard_dir)
    coll = data.TrainCollator(classes, FakeTokenizer(), zh_prob=1.0, rng=random.Random(0))
    out = coll([(torch.zeros(3, 4, 4), 2), (torch.zeros(3, 4, 4), 3), (torch.zeros(3, 4, 4), 2)])
    # texts are sorted: 炒饭 (class 3) < 麻婆豆腐 (class 2)
    assert out["labels"].tolist() == [[0, 1], [1, 0], [0, 1]] and out["input_ids"].shape[0] == 2
    # two classes with the same text share one column instead of being each other's negatives
    same = [dict(classes[0]), dict(classes[1], names_en=["tea"])]
    shared = data.TrainCollator(same, FakeTokenizer(), zh_prob=0.0, rng=random.Random(0))
    out = shared([(torch.zeros(3, 4, 4), 0), (torch.zeros(3, 4, 4), 1)])
    assert out["labels"].tolist() == [[1.0], [1.0]]
    assert data.class_text(classes[2], random.Random(0), 1.0) == "a photo of 麻婆豆腐, a type of food."
    assert data.class_text(classes[2], random.Random(0), 0.0) == "a photo of mapo tofu, a type of food."


# --- end to end on CPU -------------------------------------------------------------------------------------

def test_eval_only_run(shard_dir: Path, tmp_path: Path, fake_base) -> None:
    out = tmp_path / "zs"
    train.main(["--data-dir", str(shard_dir), "--output-dir", str(out), "--lora-target", "none",
                "--num-workers", "0", "--wandb-mode", "disabled", "--menu-size", "2"])
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["test"]) == {"bd33/en", "cnfood241/en", "cnfood241/zh"}
    card = json.loads((out / "model_card.json").read_text())
    assert card["kind"] == "siglip-zero-shot-eval" and card["lora"] is None
    assert (out / "scale_bias.json").exists() and not (out / "adapter").exists()


def test_offline_wandb_log_is_kept_with_outputs(shard_dir: Path, tmp_path: Path, fake_base,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Vertex jobs without Secret Manager log offline; the log must land in the output folder."""
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb-local"))
    monkeypatch.setenv("WANDB_SILENT", "true")
    out = tmp_path / "offline"
    train.main(["--data-dir", str(shard_dir), "--output-dir", str(out), "--lora-target", "none",
                "--num-workers", "0", "--wandb-mode", "offline", "--menu-size", "2"])
    runs = list((out / "wandb").glob("offline-run-*"))
    assert len(runs) == 1 and any(runs[0].rglob("*.wandb"))


def test_lora_training_run_learns_and_saves_adapter(shard_dir: Path, tmp_path: Path, fake_base) -> None:
    out = tmp_path / "lora"
    args = ["--data-dir", str(shard_dir), "--output-dir", str(out), "--lora-target", "both", "--lora-r", "4",
            "--max-steps", "100", "--classes-per-batch", "2", "--images-per-class", "2", "--lr", "5e-3",
            "--eval-every", "50", "--checkpoint-every", "25", "--log-every", "25", "--num-workers", "0",
            "--wandb-mode", "disabled", "--menu-size", "2", "--grad-checkpointing", "false", "--bd-batch-prob", "0.4"]
    train.main(args)
    m = json.loads((out / "metrics.json").read_text())
    assert [h["step"] for h in m["val_history"]] == [0, 50, 100]
    # colours are perfectly separable and the run is seeded: validation must improve on zero-shot
    assert m["best_val_score"] > m["val_history"][0]["score"] and m["best_step"] > 0
    assert (out / "adapter" / "adapter_config.json").exists() and (out / "adapter" / "adapter_model.safetensors").exists()
    sb = json.loads((out / "scale_bias.json").read_text())
    assert set(sb) == {"logit_scale", "log_logit_scale", "logit_bias"}
    assert not (out / "checkpoint").exists() and not (out / "best").exists()
    card = json.loads((out / "model_card.json").read_text())
    assert card["lora"]["r"] == 4 and card["test"] and card["data"]["ft_data_version"] == "test"
    assert [r["step"] for r in m["train_log"]] == [25, 50, 75, 100]


def test_resume_from_checkpoint(shard_dir: Path, tmp_path: Path, fake_base) -> None:
    """A preempted Spot job restarts with the same output dir and continues from its checkpoint."""
    out = tmp_path / "resume"
    base = ["--data-dir", str(shard_dir), "--output-dir", str(out), "--lora-r", "4", "--classes-per-batch", "2",
            "--images-per-class", "2", "--eval-every", "10", "--log-every", "10", "--num-workers", "0",
            "--wandb-mode", "disabled", "--menu-size", "2", "--grad-checkpointing", "false"]
    train.main(base + ["--max-steps", "10", "--checkpoint-every", "10"])
    assert not (out / "checkpoint").exists()            # finished runs clean up
    # simulate a crash after step 10 of 20: leave a checkpoint behind, then rerun to completion
    import torch as _t

    from finetune import model as _m

    w = _m.SiglipForTraining(_m.add_lora(tiny_siglip(), cfgmod.TrainConfig().target_regex, 4, 32, 0.05))
    lora = [p for n, p in w.named_parameters() if p.requires_grad and n not in ("log_scale", "bias")]
    opt = _t.optim.AdamW([{"params": lora}, {"params": [w.log_scale, w.bias]}])      # same groups as train.py
    (out / "checkpoint").mkdir()
    sched = _t.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    _t.save({"trainable": _m.trainable_state(w), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "scaler": _t.amp.GradScaler("cuda", enabled=False).state_dict(), "step": 10,
             "best": {"score": 0.0, "step": 0}, "val_history": [{"step": 0, "score": 0.0, "results": {}}]},
            out / "checkpoint" / "state.pt")
    train.main(base + ["--max-steps", "20", "--checkpoint-every", "100"])
    m = json.loads((out / "metrics.json").read_text())
    assert [r["step"] for r in m["train_log"]] == [20]   # only steps 11..20 ran
    assert [h["step"] for h in m["val_history"]] == [0, 20]
