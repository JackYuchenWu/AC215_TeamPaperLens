"""Fetch an open-access PDF from its source and hand it to the browser as a download.

Only URLs derived from our own dataset are fetched (never a URL taken from the request).
"""

from __future__ import annotations

import logging

import httpx

from .errors import ApiError

log = logging.getLogger("paperlens_api")

USER_AGENT = "PaperLens/0.1 (AC215 course project; https://github.com/JackYuchenWu/ac215-project)"


def fetch_pdf(client: httpx.Client, url: str, timeout: float, max_bytes: int) -> bytes:
    chunks, total = [], 0
    try:
        with client.stream("GET", url, timeout=timeout, follow_redirects=True,
                           headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*;q=0.5"}) as resp:
            if resp.status_code >= 400:
                log.warning("PDF source %s returned HTTP %d", url, resp.status_code)
                raise ApiError(502, "pdf_upstream_error",
                               f"The PDF source returned an error (HTTP {resp.status_code}). Try Read paper instead.",
                               retryable=resp.status_code >= 500 or resp.status_code == 429)
            for chunk in resp.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ApiError(502, "pdf_upstream_error", "The PDF is larger than the download limit.")
                chunks.append(chunk)
    except httpx.TimeoutException:
        log.warning("PDF source %s timed out", url)
        raise ApiError(504, "pdf_timeout", "The PDF source did not respond in time. Try again later.",
                       retryable=True) from None
    except httpx.HTTPError as exc:
        log.warning("PDF source %s failed: %s", url, exc)
        raise ApiError(502, "pdf_upstream_error", "The PDF source could not be reached. Try again later.",
                       retryable=True) from None

    data = b"".join(chunks)
    if b"%PDF" not in data[:1024]:  # e.g. a publisher login or cookie page instead of the file
        log.warning("PDF source %s did not return a PDF (%d bytes)", url, len(data))
        raise ApiError(502, "pdf_upstream_error",
                       "The source did not return a PDF (it may require a login). Try Read paper instead.")
    return data
