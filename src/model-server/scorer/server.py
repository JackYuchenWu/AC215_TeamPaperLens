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
API_KEY = os.environ.get("MODEL_API_KEY", "")
MAX_TEXTS = int(os.environ.get("SCORER_MAX_TEXTS", "256"))
TEXT_MAX_LENGTH = 64  # SigLIP's text context

_state: dict = {"model": None, "processor": None, "device": None, "scale": None, "bias": None}
_lock = threading.Lock()


def _load() -> None:
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    _state.update(model=model, processor=processor, device=device,
                  scale=float(model.logit_scale.detach().exp()), bias=float(model.logit_bias.detach()))
    log.info("loaded %s (%s) on %s in %.1fs; scale=%.2f bias=%.2f", MODEL_ID, REVISION or "default", device,
             time.perf_counter() - t0, _state["scale"], _state["bias"])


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
            "scale": _state["scale"], "bias": _state["bias"]}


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
