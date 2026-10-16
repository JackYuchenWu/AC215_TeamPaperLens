"""PaperLens API -- implements docs/api_contract.md (api_communications.md).

Run locally from the repo root:
    uv run --project src/api-service --extra cu130 uvicorn paperlens_api.main:app --port 8000
Interactive docs: http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import secrets
import sys
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .backend import CHECKS, ServiceState
from .cards import details, pdf_source, search_page
from .config import ApiSettings
from .errors import ApiError, error_body, not_ready
from .pdf import fetch_pdf
from .search import run_search
from .store import SearchStore, decode_cursor

log = logging.getLogger("paperlens_api")

SEARCH_BODY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["query"],
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 20000,
                  "description": "DOI, exact/approximate title, or any text"},
        "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
    },
    "example": {"query": "10.48550/arxiv.2312.07559", "page_size": 20},
}


def _setup_logging(settings: ApiSettings) -> None:
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if settings.log_to_file:
        import os
        log_dir = Path(os.environ.get("PAPERLENS_LOG_DIR", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_dir / f"api_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)
    # the retrieval core logs model/index loading to its own logger
    logging.getLogger("paperlens_retrieval").setLevel(logging.INFO)
    for h in handlers:
        logging.getLogger("paperlens_retrieval").addHandler(h)


def create_app(settings: ApiSettings | None = None,
               load_backend: Callable[[ServiceState], None] | None = None,
               http_client: httpx.Client | None = None,
               clock: Callable[[], float] = time.time) -> FastAPI:
    """`load_backend(state)` fills state.backend; by default it loads the real indexes in a
    background thread so /health can answer (503, "loading") while models load."""
    settings = settings or ApiSettings()
    state = ServiceState()
    store = SearchStore(settings.search_ttl_seconds, settings.store_capacity, clock)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _setup_logging(settings)
        log.info("starting paperlens-api %s (ranking=%s, device=%s)", __version__, settings.ranking_method,
                 settings.device)
        if load_backend is not None:
            load_backend(state)
        else:
            threading.Thread(target=state.load_retrieval, args=(settings.device,), daemon=True,
                             name="load-retrieval").start()
        yield
        if app.state.http_client is not None and http_client is None:
            app.state.http_client.close()

    app = FastAPI(title="PaperLens API", version=__version__, lifespan=lifespan,
                  description="Related-paper search over the OpenAlex NLP corpus. Contract: docs/api_contract.md")
    app.state.paperlens = state
    app.state.store = store
    app.state.http_client = http_client or httpx.Client()
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"], expose_headers=["X-Request-ID", "Content-Disposition"])

    # ---------------------------------------------------------------- request id, timing, errors
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = f"req_{secrets.token_hex(8)}"
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 -- anything unhandled becomes the shared 500 shape
            log.exception("unhandled error on %s %s", request.method, request.url.path)
            response = _error(request, ApiError(500, "internal_error", "Something went wrong on the server."))
        response.headers["X-Request-ID"] = request.state.request_id
        log.info("%s %s %s -> %d (%.1f ms)", request.state.request_id, request.method, request.url.path,
                 response.status_code, 1000 * (time.perf_counter() - t0))
        return response

    def _error(request: Request, e: ApiError) -> JSONResponse:
        rid = getattr(request.state, "request_id", f"req_{secrets.token_hex(8)}")
        return JSONResponse(error_body(rid, e.code, e.message, e.field, e.retryable), status_code=e.status)

    @app.exception_handler(ApiError)
    async def api_error(request: Request, e: ApiError):
        return _error(request, e)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, e: StarletteHTTPException):
        if e.status_code == 404:
            return _error(request, ApiError(404, "route_not_found", "This endpoint does not exist."))
        if e.status_code == 405:
            return _error(request, ApiError(405, "method_not_allowed",
                                            f"{request.method} is not allowed on this endpoint."))
        return _error(request, ApiError(e.status_code, "http_error", str(e.detail)))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        field = str(first.get("loc", [None])[-1]) if first.get("loc") else None
        return _error(request, ApiError(422, "invalid_parameter", first.get("msg", "Invalid request."), field))

    def _backend():
        if not state.ready:
            raise not_ready(retryable=not state.failed)
        return state.backend

    # ---------------------------------------------------------------- endpoints
    @app.get("/health", tags=["health"])
    def health(request: Request):
        ready = state.ready
        b = state.backend
        body = {
            "request_id": request.state.request_id,
            "status": "ready" if ready else "not_ready",
            "service": "paperlens-api",
            "checks": {c: state.checks[c] for c in CHECKS},
            "dataset_version": b.dataset_version if b else None,
            "num_papers": b.num_papers if b else None,
        }
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.post("/api/v1/searches", status_code=201, tags=["search"],
              openapi_extra={"requestBody": {"required": True,
                                             "content": {"application/json": {"schema": SEARCH_BODY_SCHEMA}}}})
    async def create_search(request: Request):
        t0 = time.perf_counter()
        query, page_size = _parse_search_body(request, await _read_body(request))
        backend = _backend()
        s = await run_in_threadpool(run_search, backend, settings, query, page_size, store.clock())
        store.put(s)
        log.info("%s search %s kind=%s results=%d method=%s query=%r", request.state.request_id, s.search_id,
                 s.query_info["kind"], len(s.hits), s.ranking_method, query[:80])
        page = search_page(s, 0, backend.get, request.state.request_id, 1000 * (time.perf_counter() - t0), settings)
        return JSONResponse(page, status_code=201)

    @app.get("/api/v1/searches/{search_id}/results", tags=["search"])
    def more_results(search_id: str, request: Request):
        t0 = time.perf_counter()
        unknown = [k for k in request.query_params if k != "cursor"]
        if unknown:
            raise ApiError(422, "unknown_field", f"Unknown query parameter '{unknown[0]}'.", field=unknown[0])
        cursor = request.query_params.get("cursor")
        if not cursor:
            raise ApiError(422, "invalid_parameter", "cursor is required. Copy pagination.next_cursor.",
                           field="cursor")
        cursor_sid, offset = decode_cursor(cursor)
        if cursor_sid != search_id:
            raise ApiError(422, "cursor_search_mismatch", "This cursor belongs to a different search.",
                           field="cursor")
        backend = _backend()
        s = store.get(search_id)
        if offset >= len(s.hits):
            raise ApiError(422, "invalid_cursor", "cursor is past the end of the results.", field="cursor")
        return search_page(s, offset, backend.get, request.state.request_id, 1000 * (time.perf_counter() - t0),
                           settings)

    @app.get("/api/v1/papers/{paper_id}", tags=["papers"])
    def paper_details(paper_id: str, request: Request):
        backend = _backend()
        paper = backend.get(paper_id)
        if paper is None:
            raise ApiError(404, "paper_not_found", f"Paper {paper_id} is not in the PaperLens corpus.")
        return {"request_id": request.state.request_id, "paper": details(paper),
                "meta": {"dataset_version": backend.dataset_version}}

    @app.get("/api/v1/papers/{paper_id}/download", tags=["papers"],
             responses={200: {"content": {"application/pdf": {}}, "description": "PDF file"}})
    def download(paper_id: str, request: Request):
        backend = _backend()
        paper = backend.get(paper_id)
        if paper is None:
            raise ApiError(404, "paper_not_found", f"Paper {paper_id} is not in the PaperLens corpus.")
        url = pdf_source(paper)
        if url is None:
            raise ApiError(409, "pdf_unavailable", "No downloadable PDF is known for this paper.")
        data = fetch_pdf(app.state.http_client, url, settings.pdf_timeout_seconds, settings.pdf_max_bytes)
        log.info("%s download %s %d bytes from %s", request.state.request_id, paper_id, len(data), url)
        return Response(data, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{paper_id}.pdf"'})

    # ---------------------------------------------------------------- body parsing (exact error codes)
    async def _read_body(request: Request) -> bytes:
        ctype = request.headers.get("content-type", "")
        if ctype.split(";")[0].strip().lower() != "application/json":
            raise ApiError(415, "unsupported_media_type", "Send the request body as Content-Type: application/json.")
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > settings.max_body_bytes:
            raise ApiError(413, "request_too_large", "The request body is too large.")
        body = await request.body()
        if len(body) > settings.max_body_bytes:
            raise ApiError(413, "request_too_large", "The request body is too large.")
        return body

    def _parse_search_body(request: Request, body: bytes) -> tuple[str, int]:
        try:
            data = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            raise ApiError(400, "invalid_json", "The request body is not valid JSON.") from None
        if not isinstance(data, dict):
            raise ApiError(400, "invalid_json", "The request body must be a JSON object.")
        for key in data:
            if key not in ("query", "page_size"):
                raise ApiError(422, "unknown_field", f"Unknown field '{key}'. Allowed: query, page_size.", field=key)
        query = data.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ApiError(422, "invalid_query", "query must be a non-empty string.", field="query")
        if len(query) > settings.max_query_chars:
            raise ApiError(422, "query_too_long", f"query must be at most {settings.max_query_chars:,} characters.",
                           field="query")
        page_size = data.get("page_size", settings.default_page_size)
        if (not isinstance(page_size, int) or isinstance(page_size, bool)
                or not 1 <= page_size <= settings.max_page_size):
            raise ApiError(422, "invalid_page_size",
                           f"page_size must be an integer between 1 and {settings.max_page_size}.", field="page_size")
        return query, page_size

    return app


app = create_app()
