from collections.abc import Callable

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class RequestBodyTooLarge(HTTPException):
    def __init__(self) -> None:
        super().__init__(
            status_code=413,
            detail="The upload request exceeds the configured size limit.",
        )


class UploadRequestBodyLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        max_request_size: Callable[[], int],
    ) -> None:
        self.app = app
        self.max_request_size = max_request_size

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in {"/api/invoices", "/api/invoices/"}
        ):
            await self.app(scope, receive, send)
            return

        received_bytes = 0
        max_request_size = self.max_request_size()

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > max_request_size:
                    raise RequestBodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except RequestBodyTooLarge:
            response = JSONResponse(
                status_code=413,
                content={"detail": "The upload request exceeds the configured size limit."},
            )
            await response(scope, receive, send)
