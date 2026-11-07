"""Load SigLIP 2, attach LoRA adapters, and save / load what the scorer needs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch import nn

log = logging.getLogger("finetune")

SCALE_BIAS_FILE = "scale_bias.json"


def pooled(out) -> torch.Tensor:
    """transformers 4 returns a tensor from get_*_features; transformers 5 returns an output object."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def pick_dtype(precision: str) -> torch.dtype:
    if precision == "fp32" or not torch.cuda.is_available():
        return torch.float32
    if precision == "bf16" or (precision == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16                                       # T4 and older


class SiglipForTraining(nn.Module):
    """The HF model plus fp32 copies of logit scale and bias (trained at their own learning rate)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.log_scale = nn.Parameter(model.logit_scale.detach().float().clone().reshape(()))
        self.bias = nn.Parameter(model.logit_bias.detach().float().clone().reshape(()))

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        f = pooled(self.model.get_image_features(pixel_values=pixel_values))
        return f / f.norm(dim=-1, keepdim=True)

    def text_features(self, input_ids: torch.Tensor) -> torch.Tensor:
        f = pooled(self.model.get_text_features(input_ids=input_ids))
        return f / f.norm(dim=-1, keepdim=True)

    def tower_trainable(self, tower: str) -> bool:
        return any(p.requires_grad for n, p in self.model.named_parameters() if f"{tower}_model." in n)


def load_base(model_id: str, revision: str, dtype: torch.dtype):
    from transformers import AutoModel, AutoProcessor

    rev = revision or None
    model = AutoModel.from_pretrained(model_id, revision=rev, dtype=dtype)
    processor = AutoProcessor.from_pretrained(model_id, revision=rev)
    return model, processor


def add_lora(model: nn.Module, target_regex: str, r: int, alpha: int, dropout: float) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_regex, bias="none")
    peft_model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in peft_model.parameters())
    log.info("LoRA r=%d alpha=%d on /%s/: %.2fM trainable of %.0fM (%.2f%%)", r, alpha, target_regex,
             n_train / 1e6, n_all / 1e6, 100 * n_train / n_all)
    return peft_model


def count_params(module: nn.Module) -> dict[str, int]:
    return {"trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
            "total": sum(p.numel() for p in module.parameters())}


def save_adapter(wrapper: SiglipForTraining, out_dir: Path) -> None:
    """adapter/ (PEFT format) + scale_bias.json: everything the scorer loads on top of the base model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(wrapper.model, "save_pretrained") and hasattr(wrapper.model, "peft_config"):
        wrapper.model.save_pretrained(str(out_dir / "adapter"))
    (out_dir / SCALE_BIAS_FILE).write_text(json.dumps({
        "logit_scale": float(wrapper.log_scale.detach().exp()),
        "log_logit_scale": float(wrapper.log_scale.detach()),
        "logit_bias": float(wrapper.bias.detach()),
    }, indent=2))


def trainable_state(wrapper: SiglipForTraining) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in wrapper.named_parameters() if p.requires_grad}


def load_trainable_state(wrapper: SiglipForTraining, state: dict[str, torch.Tensor]) -> None:
    params = dict(wrapper.named_parameters())
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))
