"""API key check for everything except the web page and /health.

One shared key (API_KEY in .env), sent as "Authorization: Bearer <key>", the same way the
OpenAI API and most MCP clients send theirs. With an empty API_KEY the check is off.

It is a plain ASGI middleware (not FastAPI's BaseHTTPMiddleware) so that streamed answers
(NDJSON, server-sent events, MCP) pass through untouched.
"""

import json
import secrets

from .config import settings

# Open without a key: the page itself (it then asks for the key) and the health checks
# (Docker and Kubernetes probes call them and cannot send a key).
PUBLIC_PATHS = {"/", "/health", "/livez", "/readyz"}


class ApiKeyMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not settings.api_key or scope["path"] in PUBLIC_PATHS:
            return await self.app(scope, receive, send)

        headers = dict(scope["headers"])
        auth = headers.get(b"authorization", b"").decode("latin-1")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        # compare_digest takes the same time for every wrong key: no guessing it letter by letter
        if token and secrets.compare_digest(token.encode(), settings.api_key.encode()):
            return await self.app(scope, receive, send)

        body = json.dumps({"error": {"message": "Missing or wrong API key", "type": "invalid_request_error",
                                     "code": "invalid_api_key"}}).encode()
        await send({"type": "http.response.start", "status": 401, "headers": [
            (b"content-type", b"application/json"),
            (b"www-authenticate", b"Bearer"),
            (b"content-length", str(len(body)).encode()),
        ]})
        await send({"type": "http.response.body", "body": body})
