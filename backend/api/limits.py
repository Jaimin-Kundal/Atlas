"""Reject oversized request bodies before they are read.

FastAPI parses a multipart upload completely (spooling it to disk) before the endpoint runs, so
the endpoint's own size check comes too late to stop a huge request from using bandwidth and disk.
This middleware rejects requests whose declared Content-Length exceeds the limit up front. Bodies
sent without a Content-Length (chunked) are still bounded by the endpoint check and, in
production, by Caddy's request_body limit (M8).
"""

from starlette.types import ASGIApp, Receive, Scope, Send

MULTIPART_OVERHEAD = 64 * 1024  # headers and form fields around the file itself


UPLOAD_ROUTE = ("POST", "/documents")


class MaxBodySizeMiddleware:
    """`max_bytes` applies to uploads (POST /documents); every other request gets the much
    smaller `max_other_bytes` (M5): JSON queries are tiny, so a huge body is never legitimate."""

    def __init__(self, app: ASGIApp, *, max_bytes: int, max_other_bytes: int | None = None) -> None:
        self.app = app
        self.max_upload_bytes = max_bytes + MULTIPART_OVERHEAD
        self.max_other_bytes = max_other_bytes or self.max_upload_bytes

    def _limit(self, scope: Scope) -> int:
        route = (scope.get("method"), scope.get("path", "").rstrip("/") or "/")
        return self.max_upload_bytes if route == UPLOAD_ROUTE else self.max_other_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            limit = self._limit(scope)
            for name, value in scope["headers"]:
                if name == b"content-length":
                    try:
                        too_big = int(value) > limit
                    except ValueError:
                        too_big = True
                    if too_big:
                        await send(
                            {
                                "type": "http.response.start",
                                "status": 413,
                                "headers": [(b"content-type", b"application/json")],
                            }
                        )
                        await send(
                            {
                                "type": "http.response.body",
                                "body": b'{"detail":"request too large"}',
                            }
                        )
                        return
        await self.app(scope, receive, send)
