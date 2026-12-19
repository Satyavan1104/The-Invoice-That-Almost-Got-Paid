from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from app.core.config import settings
from app.db.session import create_database_engine
from app.main import create_app
from app.services import document_extraction


@pytest.fixture
def invoice_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, Engine, Path], None, None]:
    database_path = tmp_path / "test-invoices.sqlite3"
    test_database_url = f"sqlite:///{database_path.as_posix()}"
    test_engine = create_database_engine(test_database_url)
    if not Path(test_engine.url.database).resolve().is_relative_to(tmp_path.resolve()):
        raise AssertionError("Invoice tests must use a temporary SQLite database.")

    storage_dir = tmp_path / "private-uploads"
    monkeypatch.setattr(settings, "upload_dir_setting", str(storage_dir))
    monkeypatch.setattr(settings, "max_upload_size_bytes", 15 * 1024 * 1024)
    monkeypatch.setattr(
        settings, "max_upload_request_overhead_bytes", 1024 * 1024
    )
    monkeypatch.setattr(
        document_extraction,
        "recognize_image",
        lambda _image: "Synthetic OCR text",
    )
    test_app = create_app(database_engine=test_engine)
    client = TestClient(test_app, raise_server_exceptions=False)
    try:
        with client:
            yield client, test_engine, storage_dir
    finally:
        test_engine.dispose()
        if storage_dir.exists():
            for stored_file in storage_dir.iterdir():
                stored_file.unlink()
            storage_dir.rmdir()
        database_path.unlink(missing_ok=True)
