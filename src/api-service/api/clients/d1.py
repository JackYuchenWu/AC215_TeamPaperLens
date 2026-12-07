"""Decision client backed by d1-server (LiquidAI/d1-2B)."""

from __future__ import annotations

import base64
import logging
from typing import Any

import httpx

from api.errors import ModelTimeout, ModelUnavailable

log = logging.getLogger("api.d1")


class D1Client:
    name = "d1-server"

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 60.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(base_url=self.base_url, headers=self._headers, timeout=timeout_s,
                                         transport=transport)

    async def ask(self, state: Any, questions: dict[str, dict], jpeg: bytes | None, set_size: int = 16) -> dict[str, Any]:
        body = {"state": state, "questions": questions, "set_size": set_size,
                "image_b64": base64.b64encode(jpeg).decode("ascii") if jpeg else None}
        try:
            r = await self._client.post("/v1/ask", json=body)
        except httpx.TimeoutException as exc:
            raise ModelTimeout("decision model timed out", {"model": self.name}) from exc
        except httpx.HTTPError as exc:
            raise ModelUnavailable(f"decision model unavailable: {exc.__class__.__name__}", {"model": self.name}) from exc
        if r.status_code != 200:
            raise ModelUnavailable(f"decision model returned {r.status_code}", {"body": r.text[:300]})
        data = r.json()
        log.debug("d1 answered %d questions in %s ms", len(questions), data.get("timing_ms"))
        return data.get("answers", {})

    async def healthy(self) -> bool:
        try:
            r = await self._client.get("/health", timeout=3.0)
            return r.status_code == 200 and bool(r.json().get("ready"))
        except (httpx.HTTPError, ValueError):
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
