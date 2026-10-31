"""api-service: FastAPI backend for the dish-to-menu matcher.

Endpoints
    GET  /health              liveness + which components are loaded
    GET  /api/version         data/model versions and lineage the API was built from
    POST /api/menu/parse      menu image -> OCR lines + extracted dish names
    POST /api/match           dish image + menu image -> ranked dish names (the proposal's flow)
    POST /api/match/text      dish image + comma-separated names -> ranked names (skips OCR)
    POST /api/similar         dish image -> nearest dataset dishes from ChromaDB (image->image)

The heavy components (CLIP, OCR, parser, Chroma) are created once at startup and kept on
``app.state`` so tests can inject fakes.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from dishmatch_core import paths
from dishmatch_core.logging_utils import setup_logging

log = setup_logging("api-service")


@dataclass
class Components:
    matcher: Any = None
    ocr: Any = None
    parser: Any = None
    chroma_collection: Any = None
    model_card: dict = field(default_factory=dict)
    prompt_template: str = "food"
    versions: dict = field(default_factory=dict)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def load_components() -> Components:
    """Build the real components from env + the model card written by model-training."""
    from dishmatch_core.clip_matcher import ClipMatcher
    from dishmatch_core.menu_parser import get_menu_parser
    from dishmatch_core.ocr import get_ocr_engine

    c = Components()
    models_dir = paths.models_dir()
    c.model_card = _read_json(models_dir / "model_card.json")
    if not c.model_card:
        log.warning("No model card at %s (pipeline not run?); using PRIMARY_CLIP_MODEL/PROMPT_TEMPLATE from env", models_dir)
    model_name = c.model_card.get("model") or os.environ.get("PRIMARY_CLIP_MODEL", "openai/clip-vit-base-patch32")
    # Order: explicit env > model card written by model-training > "menu" (best template for B/32 in MS2)
    c.prompt_template = os.environ.get("PROMPT_TEMPLATE") or c.model_card.get("prompt_template", "menu")
    c.matcher = ClipMatcher(model_name)
    c.ocr = get_ocr_engine()
    c.parser = get_menu_parser()
    c.versions = {
        "data_version": paths.data_version(),
        "model_version": paths.model_version(),
        "model": model_name,
        "prompt_template": c.prompt_template,
        "ocr_engine": getattr(c.ocr, "name", None),
        "menu_parser": getattr(c.parser, "name", None),
        "raw_manifest": {k: v for k, v in _read_json(paths.raw_dir() / "manifest.json").items()
                         if k in ("dataset", "archive_sha256", "n_images", "config_hash", "created_at")},
        "processed_manifest": {k: v for k, v in _read_json(paths.processed_dir() / "manifest.json").items()
                               if k in ("config_hash", "created_at", "ocr_engine_used", "n_menus", "upstream_fingerprint")},
        "model_card": {k: v for k, v in c.model_card.items() if k != "chroma"},
    }
    if os.environ.get("SKIP_CHROMA", "false").lower() != "true":
        try:
            from dishmatch_core.chroma_utils import collection_name, get_chroma_client

            client = get_chroma_client(retries=5, wait=2.0)
            c.chroma_collection = client.get_collection(collection_name(paths.data_version(), model_name))
            log.info("Chroma collection ready: %s (%d vectors)", c.chroma_collection.name, c.chroma_collection.count())
        except Exception as exc:  # noqa: BLE001
            log.warning("ChromaDB unavailable, /api/similar disabled: %s", exc)
    return c


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "components", None) is None:
        t0 = time.perf_counter()
        app.state.components = load_components()
        log.info("Components loaded in %.1fs", time.perf_counter() - t0)
    yield


def create_app(components: Components | None = None) -> FastAPI:
    app = FastAPI(title="Dish-to-Menu Matcher API", version="0.1.0", lifespan=lifespan)
    app.state.components = components
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins or ["*"], allow_methods=["*"], allow_headers=["*"])

    def comps() -> Components:
        c = app.state.components
        if c is None:
            raise HTTPException(503, "components not loaded yet")
        return c

    async def read_image(upload: UploadFile, what: str) -> Image.Image:
        data = await upload.read()
        if not data:
            raise HTTPException(400, f"{what}: empty file")
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(400, f"{what}: not a valid image ({exc})") from exc
        return ImageOps.exif_transpose(im).convert("RGB")

    def parse_menu(c: Components, menu_img: Image.Image) -> dict:
        t0 = time.perf_counter()
        lines = c.ocr.read(menu_img)
        t_ocr = time.perf_counter() - t0
        names = c.parser.extract([l.text for l in lines])
        return {"ocr_engine": getattr(c.ocr, "name", None), "menu_parser": getattr(c.parser, "name", None),
                "ocr_lines": [l.to_dict() for l in lines], "dish_names": names,
                "timings": {"ocr_s": round(t_ocr, 3), "parse_s": round(time.perf_counter() - t0 - t_ocr, 3)}}

    def rank(c: Components, dish_img: Image.Image, names: list[str], top_k: int) -> dict:
        t0 = time.perf_counter()
        ranking = c.matcher.rank(dish_img, names, c.prompt_template)
        return {"model": getattr(c.matcher, "model_name", None), "prompt_template": c.prompt_template,
                "ranking": [{"rank": i + 1, "name": r["name"], "score": round(r["score"], 4), "cosine": round(r["cosine"], 4)}
                            for i, r in enumerate(ranking[:top_k])],
                "timings": {"rank_s": round(time.perf_counter() - t0, 3)}}

    @app.get("/")
    def index():
        return {"service": "dish-to-menu matcher", "docs": "/docs", "health": "/health", "version": "/api/version"}

    @app.get("/health")
    def health():
        c = app.state.components
        return {"status": "ok" if c else "starting",
                "components": {"clip": bool(c and c.matcher), "ocr": bool(c and c.ocr), "parser": bool(c and c.parser),
                               "chroma": bool(c and c.chroma_collection)}}

    @app.get("/api/version")
    def version():
        return comps().versions

    @app.post("/api/menu/parse")
    async def menu_parse(menu_image: UploadFile = File(...)):
        c = comps()
        return parse_menu(c, await read_image(menu_image, "menu_image"))

    @app.post("/api/match")
    async def match(dish_image: UploadFile = File(...), menu_image: UploadFile = File(...), top_k: int = Form(5)):
        c = comps()
        dish = await read_image(dish_image, "dish_image")
        menu = await read_image(menu_image, "menu_image")
        parsed = parse_menu(c, menu)
        if not parsed["dish_names"]:
            raise HTTPException(422, "No dish names could be read from the menu image")
        ranked = rank(c, dish, parsed["dish_names"], top_k)
        return {"menu": parsed, **ranked, "timings": {**parsed["timings"], **ranked["timings"]}}

    @app.post("/api/match/text")
    async def match_text(dish_image: UploadFile = File(...), dish_names: str = Form(...), top_k: int = Form(5)):
        c = comps()
        names = [n.strip() for n in dish_names.replace("\n", ",").split(",") if n.strip()]
        if not names:
            raise HTTPException(400, "dish_names must contain at least one name")
        return rank(c, await read_image(dish_image, "dish_image"), names, top_k)

    @app.post("/api/similar")
    async def similar(dish_image: UploadFile = File(...), top_k: int = Form(5)):
        c = comps()
        if c.chroma_collection is None:
            raise HTTPException(503, "ChromaDB index not available")
        vec = c.matcher.embed_images([await read_image(dish_image, "dish_image")])[0].tolist()
        res = c.chroma_collection.query(query_embeddings=[vec], n_results=top_k, include=["metadatas", "distances"])
        return {"collection": c.chroma_collection.name,
                "results": [{"image_id": i, "dish_name": m.get("dish_name"), "caption": m.get("caption"),
                             "similarity": round(1.0 - d, 4)} for i, m, d in
                            zip(res["ids"][0], res["metadatas"][0], res["distances"][0])]}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level=logging.getLevelName(log.level).lower())
