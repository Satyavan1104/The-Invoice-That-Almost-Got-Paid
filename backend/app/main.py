import logging
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from app.api.router import api_router
from app.core.config import settings
from app.db.init_db import initialize_database
from app.db.session import engine
from app.middleware.upload_limit import UploadRequestBodyLimitMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_app(
    database_engine: Engine = engine,
    application_settings=settings,
    database_initializer: Callable[[Engine], None] = initialize_database,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        application_settings.validate_upload_dir()
        database_initializer(database_engine)
        yield

    application = FastAPI(title="Invoice Intelligence API", lifespan=lifespan)
    application.state.session_factory = sessionmaker(
        bind=database_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    application.add_middleware(
        UploadRequestBodyLimitMiddleware,
        max_request_size=lambda: (
            application_settings.max_upload_size_bytes
            + application_settings.max_upload_request_overhead_bytes
        ),
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=application_settings.frontend_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["*"],
    )
    application.include_router(api_router, prefix="/api")

    @application.exception_handler(Exception)
    async def handle_unexpected_error(
        _: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("An unexpected application error occurred", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected error occurred."},
        )

    return application


app = create_app()
