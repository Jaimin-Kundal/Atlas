"""Reject oversized request bodies before they are read.

FastAPI parses a multipart upload completely (spooling it to disk) before the endpoint runs, so
the endpoint's own size check comes too late to stop a huge request from using bandwidth and disk.
This middleware rejects requests whose declared Content-Length exceeds the limit up front. Bodies
sent without a Content-Length (chunked) are still bounded by the endpoint check and, in
production, by Caddy's request_body limit (M8).
"""

from starlette.types import ASGIApp, Receive, Scope, Send

MULTIPART_OVERHEAD = 64 * 1024  # headers and form fields around the file itself


class MaxBodySizeMiddleware:
    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes + MULTIPART_OVERHEAD

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            for name, value in scope["headers"]:
                if name == b"content-length":
                    try:
                        too_big = int(value) > self.max_bytes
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
