"""Client for the SigLIP scorer service (src/model-server/scorer)."""

from __future__ import annotations

import base64
import logging
from typing import Any

import httpx

from api.errors import ModelTimeout, ModelUnavailable

log = logging.getLogger("api.scorer")


class ScorerClient:
    name = "scorer"

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 30.0, auth: httpx.Auth | None = None):
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(base_url=self.base_url, headers=headers, timeout=timeout_s, auth=auth)
        self.info: dict[str, Any] = {}   # last /health body: model_id, base_model, scale, bias, ...

    async def score(self, jpeg: bytes, texts: list[str]) -> dict[str, Any]:
        """Returns {"cosine": [...], "p_match": [...], "p_choice": [...], "scale", "bias", "timing_ms"}."""
        body = {"image_b64": base64.b64encode(jpeg).decode("ascii"), "texts": texts}
        try:
            r = await self._client.post("/v1/score", json=body)
        except httpx.TimeoutException as exc:
            raise ModelTimeout("scorer timed out", {"model": self.name}) from exc
        except httpx.HTTPError as exc:
            raise ModelUnavailable(f"scorer unavailable: {exc.__class__.__name__}", {"model": self.name}) from exc
        if r.status_code != 200:
            raise ModelUnavailable(f"scorer returned {r.status_code}", {"body": r.text[:300]})
        data = r.json()
        log.debug("scorer: %d texts in %s ms", len(texts), data.get("timing_ms"))
        return data

    async def status(self, timeout_s: float = 3.0) -> str:
        """``ready`` | ``starting`` (no answer within the timeout: a cold start in progress) | ``down``."""
        try:
            r = await self._client.get("/health", timeout=timeout_s)
        except httpx.TimeoutException:
            return "starting"
        except httpx.HTTPError:
            return "down"
        if r.status_code != 200:
            return "down"
        try:
            body = r.json()
        except ValueError:
            return "down"
        if body.get("ready"):
            self.info = body
            return "ready"
        return "starting"

    async def healthy(self) -> bool:
        return await self.status() == "ready"

    async def aclose(self) -> None:
        await self._client.aclose()
