"""Consistent error envelope for every failure the API can produce.

All handlers emit the same shape so clients get a uniform contract:

    {"error": {"code": "not_found", "message": "...", "detail": {...}}}
"""
from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger

log = get_logger("agentcore.errors")

# Map common status codes to stable machine-readable codes.
_CODE_BY_STATUS = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
}


def _safe_errors(errors: list[dict]) -> list[dict]:
    """Make Pydantic validation errors JSON-serializable.

    A custom validator raises ``ValueError``, which Pydantic v2 stashes as the
    raw exception object under ``ctx`` — not JSON-serializable — so stringify it.
    """
    safe = []
    for err in errors:
        err = dict(err)
        if "ctx" in err and isinstance(err["ctx"], dict):
            err["ctx"] = {k: str(v) for k, v in err["ctx"].items()}
        safe.append(err)
    return safe


def _envelope(status_code: int, message: str, detail: object = None) -> JSONResponse:
    code = _CODE_BY_STATUS.get(status_code, "error")
    body = {"error": {"code": code, "message": message}}
    if detail is not None:
        body["error"]["detail"] = detail
    return JSONResponse(status_code=status_code, content=body)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_exc_handler(_: Request, exc: StarletteHTTPException):
        return _envelope(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        return _envelope(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "Request validation failed",
            detail=_safe_errors(exc.errors()),
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        log.error("unhandled_exception", path=request.url.path, error=str(exc))
        return _envelope(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal server error",
        )
