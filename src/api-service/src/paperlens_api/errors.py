"""The shared error format from the API contract.

    {"request_id": "...", "error": {"code", "message", "field", "retryable"}}
"""

from __future__ import annotations


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, field: str | None = None,
                 retryable: bool = False):
        super().__init__(message)
        self.status, self.code, self.message, self.field, self.retryable = status, code, message, field, retryable


def error_body(request_id: str, code: str, message: str, field: str | None = None,
               retryable: bool = False) -> dict:
    return {"request_id": request_id,
            "error": {"code": code, "message": message, "field": field, "retryable": retryable}}


def not_ready(retryable: bool = True) -> ApiError:
    return ApiError(503, "service_not_ready",
                    "The search service is still loading. Try again in a few seconds." if retryable
                    else "The search service failed to start. Check the API logs.",
                    retryable=retryable)
