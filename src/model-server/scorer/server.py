"""scorer: SigLIP 2 image-text matching on the GPU.

Generic by design: the caller sends one image and a list of final texts (already lower-cased and
templated by the app backend) and gets back, per text, the cosine similarity, the model's own
sigmoid match probability (``sigmoid(scale * cosine + bias)`` with the learned scale and bias)
and a softmax over the texts. Which texts to send (menu items, gate prompts) is the backend's
business, so the matching logic stays testable without a GPU.

The model is one finished folder (STORAGE.md, ``models/scorer/<model_id>/``): the fine-tuned LoRA
already merged into the base weights, the trained scale and bias inside them, the processor next
to them, and ``model_card.json`` describing the run. Nothing is downloaded at startup. On Cloud Run
the folder is the bucket mounted as a volume; locally it is any directory.

    GET  /health
    POST /v1/score   {"image_b64": str, "texts": [str, ...]}
                     -> {"cosine": [...], "p_match": [...], "p_choice": [...], "scale": f, "bias": f, "timing_ms": int}
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import shutil
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("scorer")

# Folder with config.json, model.safetensors, the processor files and model_card.json.
MODEL_DIR = os.environ.get("SCORER_MODEL_DIR", "")
# Copy the folder to local disk before loading (default on). Loading straight from a Cloud Storage
# volume reads the weights page by page and takes many minutes; one sequential copy takes seconds.
LOCAL_COPY = os.environ.get("SCORER_LOCAL_COPY", "1") == "1"
LOCAL_DIR = os.environ.get("SCORER_LOCAL_DIR", "/tmp/scorer-model")
API_KEY = os.environ.get("MODEL_API_KEY", "")
MAX_TEXTS = int(os.environ.get("SCORER_MAX_TEXTS", "256"))
TEXT_MAX_LENGTH = 64  # SigLIP's text context
REQUIRED_FILES = ("config.json", "model.safetensors", "preprocessor_config.json", "model_card.json")

_state: dict = {"model": None, "processor": None, "device": None, "scale": None, "bias": None,
                "model_id": None, "card": {}, "load_s": None}
_lock = threading.Lock()


def _check_scale_bias(card: dict, scale: float, bias: float) -> None:
    """The export step writes the trained scale and bias into the weights and repeats them in the
    model card (STORAGE.md F13): refuse to serve weights that do not carry them."""
    exp = card.get("export") or {}
    want_scale, want_bias = exp.get("logit_scale"), exp.get("logit_bias")
    if want_scale is None or want_bias is None:
        log.warning("model_card.json has no export.logit_scale/logit_bias: scale and bias not verified")
        return
    if abs(scale - want_scale) > 0.01 * abs(want_scale) or abs(bias - want_bias) > 0.01 * abs(want_bias):
        raise RuntimeError(f"weights carry scale={scale:.3f} bias={bias:.3f} but model_card.json says "
                           f"scale={want_scale:.3f} bias={want_bias:.3f}: this folder was not exported correctly")


def _stage(root: Path) -> Path:
    """Copy the model folder to local disk with large sequential reads; model_card.json last, so a
    complete local copy can be told from an interrupted one."""
    if not LOCAL_COPY:
        return root
    dst = Path(LOCAL_DIR) / root.name
    if (dst / "model_card.json").exists():
        return dst
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted((f for f in root.iterdir() if f.is_file()), key=lambda f: (f.name == "model_card.json", f.name))
    t0, total = time.perf_counter(), 0
    for f in files:
        with open(f, "rb", buffering=0) as src, open(dst / f.name, "wb") as out:
            shutil.copyfileobj(src, out, length=64 * 1024 * 1024)
        total += f.stat().st_size
    log.info("copied %s (%.2f GB) to %s in %.1fs", root, total / 1e9, dst, time.perf_counter() - t0)
    return dst


def _load() -> None:
    from transformers import AutoModel, AutoProcessor

    root = Path(MODEL_DIR)
    if not MODEL_DIR:
        raise RuntimeError("SCORER_MODEL_DIR is not set")
    missing = [f for f in REQUIRED_FILES if not (root / f).exists()]
    if missing:
        raise RuntimeError(f"{root} is not a finished scorer folder, missing {missing}")
    local = _stage(root)
    card = json.loads((local / "model_card.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    log.info("loading %s on %s (%s)", local, device, dtype)
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(str(local), dtype=dtype, local_files_only=True).to(device).eval()
    processor = AutoProcessor.from_pretrained(str(local), local_files_only=True)
    scale, bias = float(model.logit_scale.detach().float().exp()), float(model.logit_bias.detach().float())
    _check_scale_bias(card, scale, bias)
    model_id = (card.get("config") or {}).get("run_name") or root.name
    load_s = round(time.perf_counter() - t0, 1)
    _state.update(model=model, processor=processor, device=device, scale=scale, bias=bias,
                  model_id=model_id, card=card, load_s=load_s)
    log.info("loaded %s from %s on %s in %.1fs; scale=%.2f bias=%.2f", model_id, root, device, load_s, scale, bias)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    yield


app = FastAPI(title="scorer", version="0.2.0", lifespan=lifespan)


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
    card = _state["card"]
    return {"ready": _state["model"] is not None, "model_id": _state["model_id"], "model_dir": MODEL_DIR,
            "base_model": card.get("base_model"), "base_revision": card.get("base_revision"),
            "lora": card.get("lora"), "source": card.get("source"), "data": (card.get("data") or {}).get("fingerprint"),
            "device": _state["device"], "scale": _state["scale"], "bias": _state["bias"], "load_s": _state["load_s"]}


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
        img_in = {k: (v.to(model.dtype) if v.is_floating_point() else v) for k, v in img_in.items()}
        img = _pooled(model.get_image_features(**img_in))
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
