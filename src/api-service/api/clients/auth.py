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
# Cloud Run (like any GCE-based runtime) mints identity tokens for the service's own account here
METADATA_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"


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

    def _fetch(self) -> str:
        """The metadata server first (Cloud Run, no extra libraries); application default
        credentials otherwise (a laptop after `gcloud auth application-default login`). Any failure
        becomes an httpx connection error, so the model client reports the service as unavailable."""
        try:
            r = httpx.get(METADATA_URL, params={"audience": self.audience, "format": "full"},
                          headers={"Metadata-Flavor": "Google"}, timeout=3.0)
            if r.status_code == 200 and r.text:
                return r.text
            detail = f"metadata server answered {r.status_code}"
        except httpx.HTTPError as exc:
            detail = f"no metadata server ({exc.__class__.__name__})"
        try:
            import google.auth.transport.requests
            import google.oauth2.id_token

            return google.oauth2.id_token.fetch_id_token(google.auth.transport.requests.Request(), self.audience)
        except Exception as exc:  # noqa: BLE001 - surfaces as "service unavailable", not a crash
            raise httpx.ConnectError(f"no identity token for {self.audience}: {detail}; {exc}") from exc

    def token(self) -> str:
        with self._lock:
            if self._token is None or time.time() > self._exp - REFRESH_MARGIN_S:
                self._token = self._fetch()
                self._exp = _expiry(self._token) or time.time() + 3000
                log.info("identity token for %s refreshed", self.audience)
            return self._token

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers[HEADER] = f"Bearer {self.token()}"
        yield request


def model_auth(mode: str, url: str) -> httpx.Auth | None:
    """``MODEL_AUTH=id-token`` -> an IdTokenAuth for the https service at ``url``; anything else
    (plain-http services, Docker Compose, a placeholder address) -> None."""
    if mode == "id-token" and url.startswith("https://"):
        return IdTokenAuth(audience_of(url))
    return None
