"""Typed errors raised by the pipeline and mapped to HTTP responses in main.py."""

from __future__ import annotations

from typing import Any


class PipelineError(Exception):
    status_code = 500

    def __init__(self, message: str, detail: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail or {}


class BadInput(PipelineError):
    status_code = 400


class GateRejected(PipelineError):
    status_code = 422


class NothingToMatch(PipelineError):
    status_code = 422


class ModelUnavailable(PipelineError):
    status_code = 503


class ModelTimeout(PipelineError):
    status_code = 504
