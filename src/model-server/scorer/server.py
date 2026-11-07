"""scorer: SigLIP 2 image-text matching on the GPU.

Generic by design: the caller sends one image and a list of final texts (already lower-cased and
templated by the app backend) and gets back, per text, the cosine similarity, the model's own
sigmoid match probability (``sigmoid(scale * cosine + bias)`` with the learned scale and bias)
and a softmax over the texts. Which texts to send (menu items, gate prompts) is the backend's
business, so the matching logic stays testable without a GPU.

    GET  /health
    POST /v1/score   {"image_b64": str, "texts": [str, ...]}
                     -> {"cosine": [...], "p_match": [...], "p_choice": [...], "scale": f, "bias": f, "timing_ms": int}
"""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("scorer")

MODEL_ID = os.environ.get("SCORER_MODEL", "google/siglip2-so400m-patch16-384")
REVISION = os.environ.get("SCORER_REVISION") or None
# Optional fine-tuned LoRA adapter (output folder of src/model-finetune: adapter/, scale_bias.json,
# model_card.json). Merged into the base weights at startup, so scoring costs exactly the same.
ADAPTER_DIR = os.environ.get("SCORER_ADAPTER") or None
API_KEY = os.environ.get("MODEL_API_KEY", "")
MAX_TEXTS = int(os.environ.get("SCORER_MAX_TEXTS", "256"))
TEXT_MAX_LENGTH = 64  # SigLIP's text context

_state: dict = {"model": None, "processor": None, "device": None, "scale": None, "bias": None, "adapter": None}
_lock = threading.Lock()


def _apply_adapter(model, adapter_dir: str) -> tuple[object, float | None, float | None, dict]:
    """Merge a LoRA adapter into ``model``; returns (model, scale, bias, info for /health)."""
    import json
    from pathlib import Path

    from peft import PeftModel

    root = Path(adapter_dir)
    card = json.loads((root / "model_card.json").read_text()) if (root / "model_card.json").exists() else {}
    if card.get("base_revision") and REVISION and card["base_revision"] != REVISION:
        raise RuntimeError(f"adapter was trained on revision {card['base_revision']}, scorer runs {REVISION}")
    model = PeftModel.from_pretrained(model, str(root / "adapter")).merge_and_unload()
    sb = json.loads((root / "scale_bias.json").read_text()) if (root / "scale_bias.json").exists() else {}
    info = {"dir": str(root), "run": card.get("config", {}).get("run_name"), "lora": card.get("lora"),
            "git_sha": card.get("code", {}).get("git_sha"), "data": card.get("data", {}).get("fingerprint"),
            "wandb": (card.get("wandb") or {}).get("url")}
    return model, sb.get("logit_scale"), sb.get("logit_bias"), info


def _load() -> None:
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, dtype=dtype)
    scale, bias = float(model.logit_scale.detach().exp()), float(model.logit_bias.detach())
    adapter = None
    if ADAPTER_DIR:
        model, a_scale, a_bias, adapter = _apply_adapter(model, ADAPTER_DIR)
        scale = a_scale if a_scale is not None else scale
        bias = a_bias if a_bias is not None else bias
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    _state.update(model=model, processor=processor, device=device, scale=scale, bias=bias, adapter=adapter)
    log.info("loaded %s (%s)%s on %s in %.1fs; scale=%.2f bias=%.2f", MODEL_ID, REVISION or "default",
             f" + adapter {adapter['run']}" if adapter else "", device, time.perf_counter() - t0, scale, bias)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    yield


app = FastAPI(title="scorer", version="0.1.0", lifespan=lifespan)


class ScoreRequest(BaseModel):
    image_b64: str
    texts: list[str] = Field(min_length=1)


class ScoreResponse(BaseModel):
    cosine: list[float]
    p_match: list[float]
    p_choice: list[float]
    scale: float
    bias: float
    timing_ms: int


def _auth(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        raise HTTPException(503, "MODEL_API_KEY is not configured on the server")
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(401, "invalid api key")


def _pooled(out):
    """transformers 4 returns a tensor from get_*_features; transformers 5 returns an output object."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _decode_image(b64: str) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        im.load()
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, f"image_b64 is not a valid image ({exc})") from exc
    return ImageOps.exif_transpose(im).convert("RGB")


@app.get("/health")
def health() -> dict:
    return {"model": MODEL_ID, "revision": REVISION, "device": _state["device"], "ready": _state["model"] is not None,
            "scale": _state["scale"], "bias": _state["bias"], "adapter": _state["adapter"]}


@app.post("/v1/score", response_model=ScoreResponse, dependencies=[Depends(_auth)])
def score(req: ScoreRequest) -> ScoreResponse:
    model, proc = _state["model"], _state["processor"]
    if model is None:
        raise HTTPException(503, "model not loaded")
    if len(req.texts) > MAX_TEXTS:
        raise HTTPException(400, f"at most {MAX_TEXTS} texts per call")
    im = _decode_image(req.image_b64)
    t0 = time.perf_counter()
    with _lock, torch.inference_mode():
        img_in = proc(images=im, return_tensors="pt").to(_state["device"])
        img = _pooled(model.get_image_features(**{k: (v.to(model.dtype) if v.is_floating_point() else v) for k, v in img_in.items()}))
        img = img / img.norm(dim=-1, keepdim=True)
        txt_in = proc(text=req.texts, padding="max_length", max_length=TEXT_MAX_LENGTH, truncation=True,
                      return_tensors="pt").to(_state["device"])
        txt = _pooled(model.get_text_features(**txt_in))
        txt = txt / txt.norm(dim=-1, keepdim=True)
        cos = (txt.float() @ img.float().T).squeeze(-1)
        logits = cos * _state["scale"] + _state["bias"]
        p_match = torch.sigmoid(logits)
        p_choice = torch.softmax(cos * _state["scale"], dim=0)
    return ScoreResponse(cosine=cos.tolist(), p_match=p_match.tolist(), p_choice=p_choice.tolist(),
                         scale=_state["scale"], bias=_state["bias"], timing_ms=int((time.perf_counter() - t0) * 1000))
