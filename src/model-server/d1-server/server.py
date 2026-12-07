"""d1-server: a thin HTTP wrapper around the LiquidAI d1-2B decision model.

The server is deliberately generic. Callers send a state (text or JSON), a dict of named
questions in d1's own format and an optional image; they get d1's answers back unchanged.
Which questions to ask (gate, match, choice) is decided by the app backend, so it can be
unit-tested without a GPU.

    GET  /health            readiness + model id
    POST /v1/ask            {"state", "questions", "image_b64", "set_size"} -> {"answers", "usage", "timing_ms"}
"""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("d1-server")

MODEL_ID = os.environ.get("D1_MODEL", "LiquidAI/d1-2B")
REVISION = os.environ.get("D1_REVISION") or None
API_KEY = os.environ.get("MODEL_API_KEY", "")
# torch.compile needs a C compiler + Triton build at first call and recompiles when input shapes
# change; it is off by default and can be switched on for throughput experiments (D1_COMPILE=true).
COMPILE = os.environ.get("D1_COMPILE", "false").lower() == "true"

_state: dict[str, Any] = {"model": None, "device": None}
_lock = threading.Lock()


def _pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def _load_model():
    from transformers import AutoModel

    device, dtype = _pick_device()
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True, dtype=dtype).to(device).eval()
    if COMPILE and hasattr(model, "compile") and device == "cuda":
        try:
            model.compile()
            log.info("model.compile() enabled; the first request will be slow while kernels build")
        except Exception as exc:  # noqa: BLE001 - compile is an optimization only
            log.warning("model.compile() failed, continuing without it: %s", exc)
    log.info("loaded %s (%s) on %s in %.1fs (compile=%s)", MODEL_ID, REVISION or "default revision", device,
             time.perf_counter() - t0, COMPILE)
    _state["model"], _state["device"] = model, device


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(title="d1-server", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    state: Any = None
    questions: dict[str, dict[str, Any]]
    image_b64: str | None = None
    set_size: int = Field(16, ge=1, le=64)


class AskResponse(BaseModel):
    answers: dict[str, Any]
    usage: dict[str, Any] = {}
    timing_ms: int


def _auth(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        raise HTTPException(503, "MODEL_API_KEY is not configured on the server")
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(401, "invalid api key")


def _jsonable(x: Any) -> Any:
    """Convert numpy / torch scalars and arrays into plain Python for JSON."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, torch.Tensor):
        return _jsonable(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _decode_image(b64: str) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        im.load()
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, f"image_b64 is not a valid image ({exc})") from exc
    return ImageOps.exif_transpose(im).convert("RGB")


@app.get("/health")
def health() -> dict:
    return {"model": MODEL_ID, "revision": REVISION, "device": _state["device"], "ready": _state["model"] is not None}


@app.post("/v1/ask", response_model=AskResponse, dependencies=[Depends(_auth)])
def ask(req: AskRequest) -> AskResponse:
    model = _state["model"]
    if model is None:
        raise HTTPException(503, "model not loaded")
    if not req.questions:
        raise HTTPException(400, "questions must not be empty")
    media = [_decode_image(req.image_b64)] if req.image_b64 else None
    t0 = time.perf_counter()
    with _lock, torch.inference_mode():
        out = model.system_one(req.state, req.questions, media=media, set_size=req.set_size)
    out = _jsonable(out)
    answers = out.get("answers", out) if isinstance(out, dict) else out
    usage = out.get("usage", {}) if isinstance(out, dict) else {}
    return AskResponse(answers=answers, usage=usage, timing_ms=int((time.perf_counter() - t0) * 1000))
