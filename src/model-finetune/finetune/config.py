"""Run configuration: every field is a command-line flag (the Vertex AI job passes them as args)."""

from __future__ import annotations

import argparse
import dataclasses
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

DEFAULT_MODEL = "google/siglip2-so400m-patch16-384"
# Same pinned revision as the scorer (src/model-server/docker-compose.yml), so the adapter is
# trained on exactly the weights it will be merged into.
PINNED_REVISIONS = {DEFAULT_MODEL: "dd658faac399427308559e2c3ac1e99cbe43845d"}

LORA_TARGETS = {
    # regex over module names of SiglipModel (full match); the MAP pooling head is never adapted
    "both": r"(vision_model|text_model)\.encoder\.layers\.\d+\.self_attn\.({mods})",
    "text": r"text_model\.encoder\.layers\.\d+\.self_attn\.({mods})",
    "vision": r"vision_model\.encoder\.layers\.\d+\.self_attn\.({mods})",
    "none": None,  # evaluation only (zero-shot baseline)
}


@dataclass
class TrainConfig:
    # data / io
    data_dir: str = "/data/finetune/v1"            # local path, /gcs/<bucket>/... or gs://<bucket>/...
    output_dir: str = ""                           # default: $AIP_MODEL_DIR (Vertex) or /data/finetune-runs/<run_name>
    run_name: str = ""
    # model
    model_id: str = DEFAULT_MODEL
    model_revision: str = ""                       # default: pinned revision for the default model
    lora_target: str = "both"                      # both | text | vision | none
    lora_modules: str = "q_proj,k_proj,v_proj,out_proj"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    train_scale_bias: bool = True                  # also learn SigLIP's logit scale and bias
    # optimisation
    epochs: float = 2.0
    max_steps: int = 0                             # >0 overrides epochs
    classes_per_batch: int = 32
    images_per_class: int = 2                      # batch = classes_per_batch * images_per_class
    bd_batch_prob: float = 0.15                    # share of batches drawn from BD-Food33
    zh_text_prob: float = 0.5                      # CNFOOD texts: Chinese name with this probability
    lr: float = 1e-4
    lr_scale_bias: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_checkpointing: bool = True
    precision: str = "auto"                        # auto | bf16 | fp16 | fp32
    num_workers: int = 6
    seed: int = 215
    # evaluation
    eval_every: int = 500
    menu_size: int = 10
    eval_max_per_source: int = 0                   # cap test/val images per source (smoke tests)
    limit_train: int = 0                           # cap train images (smoke tests)
    log_every: int = 20
    checkpoint_every: int = 500                    # resumable checkpoint (Spot preemption)
    # tracking
    wandb_project: str = field(default_factory=lambda: os.environ.get("WANDB_PROJECT", "dishmatch-siglip"))
    wandb_entity: str = field(default_factory=lambda: os.environ.get("WANDB_ENTITY", ""))
    wandb_mode: str = field(default_factory=lambda: os.environ.get("WANDB_MODE", "online"))
    tags: str = ""

    def finalize(self) -> "TrainConfig":
        if self.lora_target not in LORA_TARGETS:
            raise ValueError(f"lora_target must be one of {sorted(LORA_TARGETS)}")
        if not self.model_revision:
            self.model_revision = PINNED_REVISIONS.get(self.model_id, "")
        if not self.run_name:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            self.run_name = f"{'zeroshot' if self.lora_target == 'none' else 'lora-' + self.lora_target}-{stamp}"
        # data_dir may stay gs://...: train.py downloads it to local disk (finetune/gcs.py)
        if not self.output_dir:
            aip = os.environ.get("AIP_MODEL_DIR", "")
            self.output_dir = gcs_to_fuse(aip) if aip else f"/data/finetune-runs/{self.run_name}"
        self.output_dir = gcs_to_fuse(self.output_dir)
        return self

    @property
    def eval_only(self) -> bool:
        return self.lora_target == "none"

    @property
    def target_regex(self) -> str | None:
        pattern = LORA_TARGETS[self.lora_target]
        return pattern.format(mods="|".join(m.strip() for m in self.lora_modules.split(","))) if pattern else None


def gcs_to_fuse(path: str) -> str:
    """Vertex AI mounts every bucket the job can read under /gcs (Cloud Storage FUSE)."""
    return "/gcs/" + path[len("gs://"):] if path.startswith("gs://") else path


def _bool(v: str) -> bool:
    return v.lower() in ("1", "true", "yes", "y")


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    p = argparse.ArgumentParser(description=__doc__)
    for f in dataclasses.fields(TrainConfig):
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
        kind = {"bool": _bool, "int": int, "float": float}.get(str(f.type), str)
        p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=kind, default=default)
    return TrainConfig(**vars(p.parse_args(argv))).finalize()
