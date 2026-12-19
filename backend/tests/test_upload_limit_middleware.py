import anyio
import pytest
from starlette.types import Message, Receive, Scope, Send

from app.middleware.upload_limit import UploadRequestBodyLimitMiddleware


@pytest.mark.parametrize("content_length", [None, b"1", b"999"])
def test_body_limit_uses_received_bytes_not_content_length(
    content_length: bytes | None,
) -> None:
    request_headers = []
    if content_length is not None:
        request_headers.append((b"content-length", content_length))

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/invoices",
        "raw_path": b"/api/invoices",
        "query_string": b"",
        "headers": request_headers,
        "server": ("testserver", 80),
        "client": ("testclient", 1234),
    }
    request_messages = [
        {"type": "http.request", "body": b"1234", "more_body": True},
        {"type": "http.request", "body": b"5678", "more_body": False},
    ]
    response_messages: list[Message] = []

    async def receive() -> Message:
        return request_messages.pop(0)

    async def send(message: Message) -> None:
        response_messages.append(message)

    async def consume_body(
        _scope: Scope,
        limited_receive: Receive,
        downstream_send: Send,
    ) -> None:
        while True:
            message = await limited_receive()
            if not message.get("more_body", False):
                break
        await downstream_send(
            {"type": "http.response.start", "status": 204, "headers": []}
        )
        await downstream_send(
            {"type": "http.response.body", "body": b"", "more_body": False}
        )

    middleware = UploadRequestBodyLimitMiddleware(
        consume_body,
        max_request_size=lambda: 6,
    )
    anyio.run(middleware, scope, receive, send)

    assert response_messages[0]["status"] == 413


def test_body_limit_does_not_apply_to_health_or_invoice_list_paths() -> None:
    body = b"this request exceeds the upload body limit"
    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/health",
        "raw_path": b"/api/health",
        "query_string": b"",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 1234),
    }
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    response_messages: list[Message] = []

    async def receive() -> Message:
        return messages.pop(0)

    async def send(message: Message) -> None:
        response_messages.append(message)

    async def consume_body(
        _scope: Scope,
        downstream_receive: Receive,
        downstream_send: Send,
    ) -> None:
        await downstream_receive()
        await downstream_send(
            {"type": "http.response.start", "status": 204, "headers": []}
        )
        await downstream_send(
            {"type": "http.response.body", "body": b"", "more_body": False}
        )

    middleware = UploadRequestBodyLimitMiddleware(
        consume_body,
        max_request_size=lambda: 1,
    )
    anyio.run(middleware, scope, receive, send)

    assert response_messages[0]["status"] == 204
