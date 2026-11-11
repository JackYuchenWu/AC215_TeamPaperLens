"""Service-to-service authentication for the model services on Cloud Run.

The scorer and the reader are private Cloud Run services: only a caller that presents a Google
identity token for the ``dishmatch-api`` service account gets through. Cloud Run reads that token
from the ``X-Serverless-Authorization`` header, which leaves ``Authorization`` free for the
``MODEL_API_KEY`` that both model servers check themselves.

Tokens come from the metadata server (on Cloud Run) or application default credentials (on a
laptop with ``gcloud auth application-default login``), last an hour, and are cached per audience.
With ``MODEL_AUTH=none`` (the default, Docker Compose) no token is sent.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from typing import Generator
from urllib.parse import urlsplit

import httpx

log = logging.getLogger("api.auth")
HEADER = "X-Serverless-Authorization"
REFRESH_MARGIN_S = 300


def audience_of(url: str) -> str:
    """The Cloud Run service URL that the token is minted for: scheme and host only."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _expiry(token: str) -> float:
    """``exp`` claim of a JWT, read without verification (Cloud Run verifies it)."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return float(json.loads(base64.urlsafe_b64decode(payload)).get("exp", 0))
    except (IndexError, ValueError, TypeError):
        return 0.0


class IdTokenAuth(httpx.Auth):
    """httpx auth flow that adds a fresh Google identity token for ``audience`` to every request."""

    requires_request_body = False

    def __init__(self, audience: str):
        self.audience = audience
        self._token: str | None = None
        self._exp = 0.0
        self._lock = threading.Lock()

    def token(self) -> str:
        with self._lock:
            if self._token is None or time.time() > self._exp - REFRESH_MARGIN_S:
                import google.auth.transport.requests
                import google.oauth2.id_token

                self._token = google.oauth2.id_token.fetch_id_token(google.auth.transport.requests.Request(), self.audience)
                self._exp = _expiry(self._token) or time.time() + 3000
                log.info("identity token for %s refreshed", self.audience)
            return self._token

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers[HEADER] = f"Bearer {self.token()}"
        yield request


def model_auth(mode: str, url: str) -> httpx.Auth | None:
    """``MODEL_AUTH=id-token`` -> an IdTokenAuth for the service at ``url``; anything else -> None."""
    if mode == "id-token":
        return IdTokenAuth(audience_of(url))
    return None
