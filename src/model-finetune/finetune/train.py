"""Fine-tune SigLIP 2 with LoRA on dish photos, or evaluate it zero-shot (--lora-target none).

    python -m finetune.train --data-dir gs://<bucket>/finetune/v1 --lora-target both
    python -m finetune.train --data-dir /data/finetune/v1 --lora-target none        # baseline row

Writes to --output-dir ($AIP_MODEL_DIR on Vertex AI):
    adapter/              PEFT LoRA weights (best validation step)       [not for --lora-target none]
    scale_bias.json       learned logit scale and bias (the scorer's P(match) uses them)
    metrics.json          val history, test metrics of the best step, zero-shot val for reference
    model_card.json       base model + revision, data fingerprint, config, code version, W&B run
    checkpoint/           resumable state (deleted at the end of a successful run)
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from finetune import secrets
from finetune.config import TrainConfig, parse_args
from finetune.data import (ClassBalancedBatchSampler, ShardStore, TrainCollator, TrainImages, image_spec,
                           load_classes, worker_init)
from finetune.evaluate import evaluate, selection_score
from finetune.gcs import stage_dataset
from finetune.loss import sigmoid_loss
from finetune.model import (SiglipForTraining, add_lora, count_params, load_base, load_trainable_state, pick_dtype,
                            save_adapter, trainable_state)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), stream=sys.stdout,
                    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
log = logging.getLogger("finetune")
for _noisy in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub", "google"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


def flat(prefix: str, results: dict[str, dict[str, float]]) -> dict[str, float]:
    return {f"{prefix}/{k}/{m}": v for k, r in results.items() for m, v in r.items()}


def data_fingerprint(data_dir: Path) -> dict:
    p = data_dir / "manifest.json"
    if not p.exists():
        return {}
    m = json.loads(p.read_text())
    from dishmatch_core.versioning import content_fingerprint

    return {"fingerprint": content_fingerprint(m), "ft_data_version": m.get("ft_data_version"),
            "config_hash": m.get("config_hash"), "counts": m.get("counts"),
            "input_fingerprint": m.get("inputs", {}).get("input_fingerprint")}


def init_wandb(cfg: TrainConfig, extra: dict):
    try:
        import wandb
    except ImportError:
        return None
    mode = cfg.wandb_mode
    if mode == "online" and not os.environ.get("WANDB_API_KEY"):
        log.warning("WANDB_API_KEY not set: logging to W&B offline (sync later with `wandb sync`)")
        mode = "offline"
    run = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity or None, name=cfg.run_name, mode=mode,
                     config={**dataclasses.asdict(cfg), **extra},
                     tags=[t for t in cfg.tags.split(",") if t] + [cfg.lora_target],
                     job_type="eval" if cfg.eval_only else "train")
    return run


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    secrets.load_wandb_key()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and os.environ.get("CLOUD_ML_JOB_ID"):
        # a Vertex AI job always has a GPU: running on CPU would take days, so fail in seconds instead
        raise RuntimeError(f"no CUDA device visible (torch {torch.__version__}, CUDA {torch.version.cuda}); "
                           "check that the image's CUDA build matches the host driver")
    data_dir = Path(stage_dataset(cfg.data_dir))
    dtype = pick_dtype(cfg.precision)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    log.info("run %s on %s (%s); output %s", cfg.run_name, gpu, str(dtype).replace("torch.", ""), out)

    # data
    t0 = time.perf_counter()
    classes = load_classes(data_dir)
    val = ShardStore(data_dir, "val", per_source_limit=cfg.eval_max_per_source)
    test = ShardStore(data_dir, "test", per_source_limit=cfg.eval_max_per_source)
    train = None if cfg.eval_only else ShardStore(data_dir, "train", limit=cfg.limit_train)
    log.info("data loaded in %.0fs: train %s, val %d, test %d", time.perf_counter() - t0,
             len(train) if train else "-", len(val), len(test))
    fp = data_fingerprint(data_dir)

    # model
    base, processor = load_base(cfg.model_id, cfg.model_revision, dtype if device.type == "cuda" else torch.float32)
    if cfg.target_regex:
        base = add_lora(base, cfg.target_regex, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout)
    else:
        base.requires_grad_(False)
    wrapper = SiglipForTraining(base).to(device)
    wrapper.log_scale.requires_grad_(cfg.train_scale_bias and not cfg.eval_only)
    wrapper.bias.requires_grad_(cfg.train_scale_bias and not cfg.eval_only)
    params = count_params(wrapper)

    run = init_wandb(cfg, {"data": fp, "params": params, "gpu": gpu, "git_sha": os.environ.get("GIT_SHA", "unknown")})
    ev = lambda store, seed=0: evaluate(wrapper, store, classes, processor, device, dtype, cfg.menu_size,  # noqa: E731
                                        num_workers=min(cfg.num_workers, 2), seed=seed)

    metrics: dict = {"run_name": cfg.run_name, "val_history": []}
    if cfg.eval_only:
        t0 = time.perf_counter()
        metrics["val"] = ev(val)
        metrics["test"] = ev(test, seed=1)
        log.info("zero-shot evaluation in %.0fs", time.perf_counter() - t0)
        _log_results(metrics["test"], "test")
        if run:
            run.log({**flat("val", metrics["val"]), **flat("test", metrics["test"]),
                     "val/selection_score": selection_score(metrics["val"])})
        _finish(cfg, out, wrapper, metrics, fp, params, gpu, run, best_step=0)
        return

    # optimisation setup
    batch = cfg.classes_per_batch * cfg.images_per_class
    steps = cfg.max_steps or max(1, math.ceil(cfg.epochs * len(train) / batch))
    if cfg.grad_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_params = [p for n, p in wrapper.named_parameters() if p.requires_grad and n not in ("log_scale", "bias")]
    groups = [{"params": lora_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if cfg.train_scale_bias:
        groups.append({"params": [wrapper.log_scale, wrapper.bias], "lr": cfg.lr_scale_bias, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    warm = max(1, int(cfg.warmup_ratio * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    vision_trainable, text_trainable = wrapper.tower_trainable("vision"), wrapper.tower_trainable("text")

    # resume (Spot / preemption)
    start_step, best = 0, {"score": -1.0, "step": 0}
    ckpt_dir = out / "checkpoint"
    if (ckpt_dir / "state.pt").exists():
        state = torch.load(ckpt_dir / "state.pt", map_location="cpu", weights_only=False)
        load_trainable_state(wrapper, state["trainable"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start_step, best, metrics["val_history"] = state["step"], state["best"], state["val_history"]
        log.info("resumed from step %d", start_step)

    probs = {"bd33": cfg.bd_batch_prob, "cnfood241": 1.0 - cfg.bd_batch_prob}
    sampler = ClassBalancedBatchSampler(train, cfg.classes_per_batch, cfg.images_per_class, steps, probs, cfg.seed,
                                        start_step)
    loader = torch.utils.data.DataLoader(
        TrainImages(train, image_spec(processor)), batch_sampler=sampler, num_workers=cfg.num_workers,
        collate_fn=TrainCollator(classes, processor.tokenizer, cfg.zh_text_prob), worker_init_fn=worker_init,
        pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0, prefetch_factor=2 if cfg.num_workers else None)
    log.info("training %d steps (batch %d = %d classes x %d), %.2f epochs, warmup %d", steps, batch,
             cfg.classes_per_batch, cfg.images_per_class, steps * batch / len(train), warm)

    if start_step == 0:
        zs = ev(val)
        metrics["zero_shot_val"] = zs
        metrics["val_history"].append({"step": 0, "score": selection_score(zs), "results": zs})
        best = {"score": selection_score(zs), "step": 0}
        _log_results(zs, "val step 0 (zero-shot)")
        if run:
            run.log({**flat("val", zs), "val/selection_score": best["score"]}, step=0)

    def run_eval(step: int) -> None:
        nonlocal best
        res = ev(val)
        score = selection_score(res)
        metrics["val_history"].append({"step": step, "score": score, "results": res})
        if run:
            run.log({**flat("val", res), "val/selection_score": score}, step=step)
        log.info("step %d val selection score %.4f (best %.4f at %d)", step, score, best["score"], best["step"])
        if score > best["score"]:
            best = {"score": score, "step": step}
            save_adapter(wrapper, out / "best")
        wrapper.train()

    wrapper.train()
    t_last, seen, step = time.perf_counter(), 0, start_step
    for b in loader:
        px = b["pixel_values"].to(device, non_blocking=True)
        ids = b["input_ids"].to(device, non_blocking=True)
        labels = b["labels"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            if vision_trainable:
                img = wrapper.image_features(px)
            else:
                with torch.no_grad():
                    img = wrapper.image_features(px)
            if text_trainable:
                txt = wrapper.text_features(ids)
            else:
                with torch.no_grad():
                    txt = wrapper.text_features(ids)
        loss = sigmoid_loss(img, txt, labels, wrapper.log_scale, wrapper.bias)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        seen += px.shape[0]

        if step % cfg.log_every == 0 or step == steps:
            dt = time.perf_counter() - t_last
            rec = {"train/loss": float(loss.detach()), "train/grad_norm": float(gnorm), "train/lr": sched.get_last_lr()[0],
                   "train/logit_scale": float(wrapper.log_scale.detach().exp()), "train/logit_bias": float(wrapper.bias.detach()),
                   "train/images_per_s": seen / dt, "train/texts_per_batch": labels.shape[1]}
            if device.type == "cuda":
                rec["train/gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            metrics.setdefault("train_log", []).append({"step": step, **{k.split("/", 1)[1]: v for k, v in rec.items()}})
            log.info("step %d/%d loss %.4f lr %.2e scale %.1f bias %.2f %.0f img/s", step, steps, rec["train/loss"],
                     rec["train/lr"], rec["train/logit_scale"], rec["train/logit_bias"], rec["train/images_per_s"])
            if run:
                run.log(rec, step=step)
            t_last, seen = time.perf_counter(), 0
        if step % cfg.eval_every == 0 or step == steps:
            run_eval(step)
        if cfg.checkpoint_every and step % cfg.checkpoint_every == 0 and step < steps:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"trainable": trainable_state(wrapper), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "best": best,
                        "val_history": metrics["val_history"]}, ckpt_dir / "state.pt.tmp")
            os.replace(ckpt_dir / "state.pt.tmp", ckpt_dir / "state.pt")

    # final: reload the best adapter and evaluate it on test
    if best["step"] > 0 and (out / "best" / "adapter").exists():
        from safetensors.torch import load_file

        sd = load_file(str(out / "best" / "adapter" / "adapter_model.safetensors"))
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(wrapper.model, sd)
        sb = json.loads((out / "best" / "scale_bias.json").read_text())
        with torch.no_grad():
            wrapper.log_scale.fill_(sb["log_logit_scale"])
            wrapper.bias.fill_(sb["logit_bias"])
    metrics["best_step"] = best["step"]
    metrics["best_val_score"] = best["score"]
    metrics["test"] = ev(test, seed=1)
    _log_results(metrics["test"], f"test (best step {best['step']})")
    if run:
        run.log({**flat("test", metrics["test"]), "best_step": best["step"]}, step=step)
    _finish(cfg, out, wrapper, metrics, fp, params, gpu, run, best_step=best["step"])
    shutil.rmtree(ckpt_dir, ignore_errors=True)


def _log_results(results: dict, label: str) -> None:
    for k, r in results.items():
        log.info("%s %-14s n=%5d top1 %.3f top5 %.3f menu%d top1 %.3f mrr %.3f p_match %.2f/%.2f",
                 label, k, r["n"], r["top1"], r["top5"], r["menu_size"], r["menu_top1"], r["menu_mrr"],
                 r["p_match_pos"], r["p_match_neg"])


def _finish(cfg: TrainConfig, out: Path, wrapper, metrics: dict, fp: dict, params: dict, gpu: str, run,
            best_step: int) -> None:
    if not cfg.eval_only and (out / "best").exists():
        # the best validation step becomes the run's adapter
        for name in ("adapter", "scale_bias.json"):
            src, dst = out / "best" / name, out / name
            if not src.exists():
                continue
            if dst.is_dir():
                shutil.rmtree(dst)
            elif dst.exists():
                dst.unlink()
            shutil.move(str(src), str(dst))
        shutil.rmtree(out / "best", ignore_errors=True)
    else:
        # no step beat zero-shot (adapter = final weights), or eval-only (scale_bias.json only)
        save_adapter(wrapper, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    card = {
        "kind": "siglip-lora-adapter" if not cfg.eval_only else "siglip-zero-shot-eval",
        "base_model": cfg.model_id, "base_revision": cfg.model_revision,
        "lora": None if cfg.eval_only else {"target": cfg.lora_target, "regex": cfg.target_regex, "r": cfg.lora_r,
                                            "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout},
        "text_template": "a photo of {}, a type of food.",
        "best_step": best_step, "params": params, "gpu": gpu,
        "data": fp, "config": dataclasses.asdict(cfg),
        "code": {"git_sha": os.environ.get("GIT_SHA", "unknown")},
        "test": metrics.get("test"),
        "wandb": {"url": getattr(run, "url", None), "id": getattr(run, "id", None)} if run else None,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=1, ensure_ascii=False))
    if run:
        import wandb

        run.summary.update({"best_step": best_step, **flat("test", metrics.get("test") or {})})
        if not cfg.eval_only and (out / "adapter").exists():
            art = wandb.Artifact(f"siglip-lora-{cfg.lora_target}", type="model", metadata=card)
            art.add_dir(str(out / "adapter"), name="adapter")
            for f in ("scale_bias.json", "model_card.json", "metrics.json"):
                art.add_file(str(out / f))
            run.log_artifact(art)
        run_dir = Path(run.dir).parent                      # .../wandb/offline-run-<time>-<id>
        offline = run.settings.mode == "offline"
        run.finish()
        if offline and not str(run_dir).startswith(str(out)):
            # keep the offline log with the run's outputs (on Vertex: the bucket), for `wandb sync`
            shutil.copytree(run_dir, out / "wandb" / run_dir.name, dirs_exist_ok=True)
            log.info("W&B offline log copied to %s (upload: wandb sync %s)", out / "wandb" / run_dir.name, run_dir.name)
    log.info("done: %s", out)


if __name__ == "__main__":
    main()
