"""ChromaDB helpers: client with retry, deterministic collection names."""

from __future__ import annotations

import logging
import os
import re
import time

log = logging.getLogger(__name__)


def collection_name(data_version: str, model_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")
    return f"dish-images-{data_version}-{slug}"[:63]


def get_chroma_client(host: str | None = None, port: int | None = None, retries: int = 30, wait: float = 2.0):
    import chromadb

    host = host or os.environ.get("CHROMA_HOST", "chromadb")
    port = int(port or os.environ.get("CHROMA_PORT", "8000"))
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            client = chromadb.HttpClient(host=host, port=port)
            client.heartbeat()
            log.info("Connected to ChromaDB at %s:%s", host, port)
            return client
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log.info("ChromaDB not ready (%s/%s): %s", attempt, retries, exc)
            time.sleep(wait)
    raise RuntimeError(f"Could not reach ChromaDB at {host}:{port}: {last_exc}")
