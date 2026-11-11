"""api-service: FastAPI backend for the dish-to-menu matcher (v2).

    GET  /health            which stages are reachable
    GET  /api/version       mode, model ids, prompt version, thresholds, data/model versions
    POST /api/match         dish_image + menu_images[1..N] -> MatchResponse
    POST /api/menu/parse    menu_images -> parsed menus
    POST /api/match/text    dish_image + dish_names -> ranking (stage 2 only)

The backend holds no model weights: menu reading goes to vLLM, decisions go to d1-server.
``create_app(components)`` lets tests inject fake clients.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import pipeline
from api.config import Settings
from api.errors import PipelineError
from api.pipeline import Components
from dishmatch_core.logging_utils import setup_logging
from dishmatch_core.schemas import ErrorBody, HealthResponse, MatchResponse, MenuDoc

log = setup_logging("api-service")


def build_components(settings: Settings | None = None) -> Components:
    settings = settings or Settings()
    card = settings.apply_model_card()
    if settings.model_backend == "lite":
        raise RuntimeError("MODEL_BACKEND=lite is not built yet (milestone M4); use remote")
    from api.clients.d1 import D1Client
    from api.clients.scorer import ScorerClient
    from api.clients.vllm import VllmMenuReader

    reader = VllmMenuReader(settings.vllm_url, settings.model_api_key, settings.vllm_model,
                            timeout_s=settings.read_timeout_s, max_tokens=settings.menu_max_tokens)
    scorer = ScorerClient(settings.scorer_url, settings.model_api_key, timeout_s=settings.decide_timeout_s)
    decider = D1Client(settings.d1_url, settings.model_api_key, timeout_s=settings.decide_timeout_s) \
        if settings.decision_model == "d1" else None
    return Components(settings=settings, reader=reader, decider=decider, scorer=scorer, model_card=card)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "components", None) is None:
        app.state.components = build_components()
        log.info("components ready: mode=%s vlm=%s d1=%s", app.state.components.settings.model_backend,
                 app.state.components.settings.vllm_url, app.state.components.settings.d1_url)
    yield


def create_app(components: Components | None = None) -> FastAPI:
    app = FastAPI(title="Dish-to-Menu Matcher API", version="0.2.0", lifespan=lifespan)
    app.state.components = components
    app.state.health_cache = (0.0, None)
    settings = components.settings if components else Settings()
    app.add_middleware(CORSMiddleware, allow_origins=settings.origins(), allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def _request_log(request: Request, call_next):
        """One structured line per request (monitoring: status, latency, errors in Cloud Logging)."""
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            if request.url.path != "/health" or status >= 500:      # keep health probes out of the logs
                log.log(logging.WARNING if status >= 500 else logging.INFO,
                        "%s %s %d %.0fms", request.method, request.url.path, status, ms,
                        extra={"fields": {"event": "request", "method": request.method, "path": request.url.path,
                                          "status": status, "latency_ms": ms}})

    def _log_match(result, n_menus: int) -> None:
        """Per-match metrics for monitoring: stage timings, menu size, decision, confidence."""
        try:
            d = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            dec = d.get("decision") or {}
            log.info("match done", extra={"fields": {
                "event": "match", "menus": n_menus, "timings_ms": d.get("timings_ms"),
                "n_candidates": dec.get("n_candidates"), "abstained": dec.get("abstained"),
                "confidence_score": dec.get("confidence_score"), "confidence_level": dec.get("confidence_level")}})
        except Exception:  # noqa: BLE001 - logging must never break a response
            log.debug("could not log match metrics", exc_info=True)

    def comps() -> Components:
        c = app.state.components
        if c is None:
            raise PipelineError("components not loaded yet", {"status": 503})
        return c

    @app.exception_handler(PipelineError)
    async def _pipeline_error(_: Request, exc: PipelineError):
        status = exc.status_code if exc.status_code != 500 else int(exc.detail.get("status", 500))
        if status >= 500:
            log.warning("%s: %s %s", exc.__class__.__name__, exc.message, exc.detail)
        return JSONResponse(status_code=status, content=ErrorBody(error=exc.message, detail=exc.detail).model_dump())

    @app.get("/")
    def index():
        return {"service": "dish-to-menu matcher", "docs": "/docs", "health": "/health", "version": "/api/version"}

    @app.get("/health", response_model=HealthResponse)
    async def health():
        c = app.state.components
        if c is None:
            return HealthResponse(status="starting", mode="unknown", stages={})
        ts, cached = app.state.health_cache
        if cached is not None and time.monotonic() - ts < 10:
            return cached
        read_ok = await c.reader.healthy()
        if c.use_siglip:
            decide_ok = await c.scorer.healthy() if c.scorer else False
        elif c.use_qwen_judge:
            decide_ok = read_ok
        else:
            decide_ok = await c.decider.healthy() if c.decider else False
        stages = {"gate": decide_ok and c.settings.gate_enabled, "read": read_ok, "decide": decide_ok, "explain": read_ok}
        resp = HealthResponse(status="ok" if (read_ok and decide_ok) else "degraded", mode=c.settings.model_backend, stages=stages)
        app.state.health_cache = (time.monotonic(), resp)
        return resp

    @app.get("/api/version")
    def version():
        c = comps()
        s = c.settings
        return {**c.versions(), "thresholds": {"tau_none": s.tau_none, "tau_match": s.tau_match,
                                               "conf_high": s.conf_high, "conf_medium": s.conf_medium,
                                               "gate_menu_min": s.gate_menu_min, "gate_food_min": s.gate_food_min},
                "limits": {"top_k": s.top_k, "max_menu_images": s.max_menu_images},
                "model_card": {k: v for k, v in c.model_card.items() if k != "experiments"},
                "cache": {"menus": len(c.menu_cache), "hits": c.menu_cache.hits, "misses": c.menu_cache.misses}}

    @app.post("/api/match", response_model=MatchResponse, responses={400: {"model": ErrorBody}, 422: {"model": ErrorBody},
                                                                      503: {"model": ErrorBody}, 504: {"model": ErrorBody}})
    async def match(dish_image: UploadFile = File(...), menu_images: list[UploadFile] = File(...),
                    top_k: int | None = Form(None), explain: bool | None = Form(None)):
        c = comps()
        dish = await dish_image.read()
        menus = [await m.read() for m in menu_images]
        result = await pipeline.orchestrate(c, dish, menus, top_k, explain)
        _log_match(result, len(menus))
        return result

    @app.post("/api/menu/parse", response_model=dict[str, list[MenuDoc]])
    async def menu_parse(menu_images: list[UploadFile] = File(...)):
        c = comps()
        return {"menus": await pipeline.parse_only(c, [await m.read() for m in menu_images])}

    @app.post("/api/match/text", response_model=MatchResponse)
    async def match_text(dish_image: UploadFile = File(...), dish_names: str = Form(...), top_k: int | None = Form(None)):
        c = comps()
        names = [n.strip() for n in dish_names.replace("\n", ",").split(",") if n.strip()]
        return await pipeline.match_text(c, await dish_image.read(), names, top_k)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                log_level=logging.getLevelName(log.level).lower())
