"""api-service: FastAPI backend for the dish-to-menu matcher (v2).

    GET  /health            which stages are reachable
    GET  /api/version       mode, model ids, prompt version, thresholds, data/model versions
    POST /api/match         dish_image + menu_images[1..N] -> MatchResponse
    POST /api/menu/parse    menu_images -> parsed menus
    POST /api/match/text    dish_image + dish_names -> ranking (stage 2 only)

The backend holds no model weights: menu reading goes to vLLM (the reader), gate and decision to
the SigLIP scorer. On Cloud Run both are private services reached with an identity token
(api/clients/auth.py). Every response carries a request id (X-Request-Id header, ``request_id``
in the body) that also tags the structured log lines. ``create_app(components)`` lets tests
inject fake clients. The endpoints are listed at /docs.
"""

from __future__ import annotations

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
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
    if settings.model_backend != "remote":
        raise RuntimeError("MODEL_BACKEND must be remote: both models run as separate GPU services")
    from api.clients.auth import model_auth
    from api.clients.d1 import D1Client
    from api.clients.scorer import ScorerClient
    from api.clients.vllm import VllmMenuReader

    reader = VllmMenuReader(settings.vllm_url, settings.model_api_key, settings.vllm_model,
                            timeout_s=settings.read_timeout_s, max_tokens=settings.menu_max_tokens,
                            auth=model_auth(settings.model_auth, settings.vllm_url))
    scorer = ScorerClient(settings.scorer_url, settings.model_api_key, timeout_s=settings.decide_timeout_s,
                          auth=model_auth(settings.model_auth, settings.scorer_url))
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
    app = FastAPI(title="Dish-to-Menu Matcher API", version="0.3.0", lifespan=lifespan)
    app.state.components = components
    app.state.health_cache = (0.0, None)
    settings = components.settings if components else Settings()
    app.add_middleware(CORSMiddleware, allow_origins=settings.origins(), allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Request-Id"])

    def request_id(request: Request) -> str | None:
        return getattr(request.state, "request_id", None)

    @app.middleware("http")
    async def _request_log(request: Request, call_next):
        """One structured line per request (monitoring: status, latency, errors in Cloud Logging),
        tagged with the request id that the response carries as X-Request-Id and in its body."""
        rid = request.headers.get("x-request-id") or f"r_{secrets.token_hex(4)}"
        request.state.request_id = rid
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            response.headers["X-Request-Id"] = rid
            status = response.status_code
            return response
        finally:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            if request.url.path != "/health" or status >= 500:      # keep health probes out of the logs
                log.log(logging.WARNING if status >= 500 else logging.INFO,
                        "%s %s %d %.0fms", request.method, request.url.path, status, ms,
                        extra={"fields": {"event": "request", "request_id": rid, "method": request.method,
                                          "path": request.url.path, "status": status, "latency_ms": ms}})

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
    async def _pipeline_error(request: Request, exc: PipelineError):
        status = exc.status_code if exc.status_code != 500 else int(exc.detail.get("status", 500))
        if status >= 500:
            log.warning("%s: %s %s", exc.__class__.__name__, exc.message, exc.detail)
        body = ErrorBody(error=exc.message, detail=exc.detail, request_id=request_id(request))
        return JSONResponse(status_code=status, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        """Missing or malformed form fields: the same {"error", "detail"} body as every other error."""
        errors = [{"field": ".".join(str(p) for p in e.get("loc", ()) if p != "body") or "request",
                   "msg": e.get("msg", "invalid")}
                  for e in exc.errors()]
        first = errors[0] if errors else {"field": "request", "msg": "invalid request"}
        body = ErrorBody(error=f"{first['field']}: {first['msg']}", detail={"field": first["field"], "errors": errors},
                         request_id=request_id(request))
        return JSONResponse(status_code=400, content=body.model_dump())

    async def _status(client) -> str:
        """``ready`` | ``starting`` | ``down`` for a model client; fakes may only offer healthy()."""
        if client is None:
            return "down"
        if hasattr(client, "status"):
            return await client.status()
        return "ready" if await client.healthy() else "down"

    @app.get("/")
    def index():
        return {"service": "dish-to-menu matcher", "api": app.version, "docs": "/docs", "health": "/health",
                "version": "/api/version"}

    @app.get("/health", response_model=HealthResponse)
    async def health():
        c = app.state.components
        if c is None:
            return HealthResponse(status="starting", mode="unknown", stages={})
        ts, cached = app.state.health_cache
        if cached is not None and time.monotonic() - ts < 10:
            return cached
        # Asking the model services also wakes them when they are scaled to zero (Cloud Run): a
        # client that polls /health while "starting" is warming the models up for its first match.
        read_state = await _status(c.reader)
        if c.use_siglip:
            decide_state, decide_name = await _status(c.scorer), "scorer"
        elif c.use_qwen_judge:
            decide_state, decide_name = read_state, "reader"
        else:
            decide_state, decide_name = await _status(c.decider), "decider"
        read_ok, decide_ok = read_state == "ready", decide_state == "ready"
        stages = {"gate": decide_ok and c.settings.gate_enabled, "read": read_ok, "decide": decide_ok, "explain": read_ok}
        if read_ok and decide_ok:
            status = "ok"
        elif "starting" in (read_state, decide_state):
            status = "starting"
        else:
            status = "degraded"
        scorer_info = getattr(c.scorer, "info", None) or {}
        models = {"reader": {"ready": read_ok, "state": read_state, "model": c.settings.vllm_model}}
        if decide_name != "reader":
            models[decide_name] = {"ready": decide_ok, "state": decide_state,
                                   "model": scorer_info.get("model_id") or c.settings.scorer_model_name}
        resp = HealthResponse(status=status, mode=c.settings.model_backend, stages=stages, models=models)
        app.state.health_cache = (time.monotonic(), resp)
        return resp

    @app.get("/api/version")
    def version():
        c = comps()
        s = c.settings
        info = getattr(c.scorer, "info", None) or {}
        return {"api": app.version, **c.versions(),
                "models": {"reader": {"model": s.vllm_model},
                           "scorer": {"model_id": info.get("model_id"), "dir": info.get("model_dir"),
                                      "base_model": info.get("base_model") or s.scorer_model_name,
                                      "base_revision": info.get("base_revision"), "lora": info.get("lora"),
                                      "data_fingerprint": info.get("data"), "source": info.get("source")}},
                "thresholds": {"tau_none": s.tau_none, "tau_match": s.tau_match,
                               "conf_high": s.conf_high, "conf_medium": s.conf_medium,
                               "gate_menu_min": s.gate_menu_min, "gate_food_min": s.gate_food_min},
                "limits": {"top_k": s.top_k, "max_menu_images": s.max_menu_images},
                "model_card": {k: v for k, v in c.model_card.items() if k != "experiments"},
                "cache": {"menus": len(c.menu_cache), "hits": c.menu_cache.hits, "misses": c.menu_cache.misses}}

    @app.post("/api/match", response_model=MatchResponse,
              responses={400: {"model": ErrorBody}, 422: {"model": ErrorBody},
                         503: {"model": ErrorBody}, 504: {"model": ErrorBody}})
    async def match(request: Request, dish_image: UploadFile = File(...), menu_images: list[UploadFile] = File(...),
                    top_k: int | None = Form(None), explain: bool | None = Form(None)):
        c = comps()
        dish = await dish_image.read()
        menus = [await m.read() for m in menu_images]
        result = await pipeline.orchestrate(c, dish, menus, top_k, explain)
        result.request_id = request_id(request)
        _log_match(result, len(menus))
        return result

    @app.post("/api/menu/parse", response_model=dict[str, list[MenuDoc]])
    async def menu_parse(menu_images: list[UploadFile] = File(...)):
        c = comps()
        return {"menus": await pipeline.parse_only(c, [await m.read() for m in menu_images])}

    @app.post("/api/match/text", response_model=MatchResponse)
    async def match_text(request: Request, dish_image: UploadFile = File(...), dish_names: str = Form(...),
                         top_k: int | None = Form(None)):
        c = comps()
        names = [n.strip() for n in dish_names.replace("\n", ",").split(",") if n.strip()]
        result = await pipeline.match_text(c, await dish_image.read(), names, top_k)
        result.request_id = request_id(request)
        return result

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                log_level=logging.getLevelName(log.level).lower())
