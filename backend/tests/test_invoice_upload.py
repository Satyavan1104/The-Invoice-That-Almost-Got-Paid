from io import BytesIO
from decimal import Decimal
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError, StatementError
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, settings
from app.db.session import create_database_engine
from app.main import create_app
from app.models import AuditEvent, Invoice


def make_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def make_image(format_name: str) -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 4), color=(30, 80, 120)).save(output, format=format_name)
    return output.getvalue()


PDF_BYTES = make_pdf()
JPEG_BYTES = make_image("JPEG")
PNG_BYTES = make_image("PNG")


def stored_files(storage_dir: Path) -> list[Path]:
    return list(storage_dir.iterdir()) if storage_dir.exists() else []


@pytest.mark.parametrize(
    ("filename", "content", "content_type"),
    [
        ("synthetic.pdf", PDF_BYTES, "application/pdf"),
        ("synthetic.jpg", JPEG_BYTES, "image/jpeg"),
        ("synthetic.png", PNG_BYTES, "image/png"),
    ],
)
def test_upload_accepts_supported_file_signatures(
    invoice_api,
    filename: str,
    content: bytes,
    content_type: str,
) -> None:
    client, _, storage_dir = invoice_api

    response = client.post(
        "/api/invoices",
        files={"file": (filename, content, content_type)},
    )

    assert response.status_code == 201
    assert response.json()["original_filename"] == filename
    assert response.json()["processing_status"] == "text_extracted"
    assert len(stored_files(Path(storage_dir))) == 1


def test_upload_rejects_unsupported_extension(invoice_api) -> None:
    client, _, storage_dir = invoice_api

    response = client.post(
        "/api/invoices",
        files={"file": ("invoice.txt", b"not an invoice format", "text/plain")},
    )

    assert response.status_code == 400
    assert not stored_files(Path(storage_dir))


def test_upload_rejects_mismatched_signature(invoice_api) -> None:
    client, _, storage_dir = invoice_api

    response = client.post(
        "/api/invoices",
        files={"file": ("invoice.pdf", b"not a pdf file", "application/pdf")},
    )

    assert response.status_code == 400
    assert not stored_files(Path(storage_dir))


@pytest.mark.parametrize(
    ("filename", "content", "content_type"),
    [
        ("malformed.pdf", b"%PDF-1.7\nnot a real PDF\n%%EOF", "application/pdf"),
        ("truncated.pdf", PDF_BYTES[:32], "application/pdf"),
        ("malformed.jpg", b"\xff\xd8\xffnot a JPEG image", "image/jpeg"),
        ("truncated.png", PNG_BYTES[:12], "image/png"),
    ],
)
def test_upload_rejects_malformed_or_truncated_documents(
    invoice_api,
    filename: str,
    content: bytes,
    content_type: str,
) -> None:
    client, _, storage_dir = invoice_api

    response = client.post(
        "/api/invoices",
        files={"file": (filename, content, content_type)},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is malformed or unreadable."
    assert not stored_files(Path(storage_dir))


def test_upload_rejects_mismatched_mime_type(invoice_api) -> None:
    client, _, storage_dir = invoice_api

    response = client.post(
        "/api/invoices",
        files={"file": ("invoice.png", PNG_BYTES, "image/jpeg")},
    )

    assert response.status_code == 400
    assert not stored_files(Path(storage_dir))


def test_filename_path_segments_do_not_control_storage_location(invoice_api) -> None:
    client, _, storage_dir = invoice_api
    outside_path = Path(storage_dir).parent.parent / "outside.pdf"

    response = client.post(
        "/api/invoices",
        files={"file": ("..\\..\\outside.pdf", PDF_BYTES, "application/pdf")},
    )

    assert response.status_code == 201
    assert response.json()["original_filename"] == "..\\..\\outside.pdf"
    assert len(stored_files(Path(storage_dir))) == 1
    assert not outside_path.exists()


def test_upload_rejects_empty_file(invoice_api) -> None:
    client, _, storage_dir = invoice_api

    response = client.post(
        "/api/invoices",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400
    assert not stored_files(Path(storage_dir))


def test_upload_rejects_file_over_configured_limit(invoice_api, monkeypatch) -> None:
    client, _, storage_dir = invoice_api
    from app.core.config import settings

    monkeypatch.setattr(settings, "max_upload_size_bytes", 12)

    response = client.post(
        "/api/invoices",
        files={"file": ("large.pdf", PDF_BYTES, "application/pdf")},
    )

    assert response.status_code == 413, response.text
    assert not stored_files(Path(storage_dir))


def test_upload_request_limit_rejects_body_before_multipart_parsing(
    invoice_api,
    monkeypatch,
) -> None:
    client, _, storage_dir = invoice_api
    monkeypatch.setattr(settings, "max_upload_size_bytes", 64)
    monkeypatch.setattr(settings, "max_upload_request_overhead_bytes", 32)
    boundary = "test-boundary"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="large.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode() + b"%PDF-" + b"x" * 100 + f"\r\n--{boundary}--\r\n".encode()

    response = client.post(
        "/api/invoices",
        content=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )

    assert response.status_code == 413, response.text
    assert not stored_files(Path(storage_dir))


def test_upload_request_limit_does_not_affect_health_or_invoice_list(invoice_api) -> None:
    client, _, _ = invoice_api

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/invoices").status_code == 200


def test_duplicate_original_filenames_get_unique_storage_names(invoice_api) -> None:
    client, _, storage_dir = invoice_api
    file_data = ("same-name.pdf", PDF_BYTES, "application/pdf")

    first = client.post("/api/invoices", files={"file": file_data})
    second = client.post("/api/invoices", files={"file": file_data})

    assert first.status_code == second.status_code == 201
    assert first.json()["id"] != second.json()["id"]
    stored_paths = stored_files(Path(storage_dir))
    assert len(stored_paths) == 2
    assert stored_paths[0].name != stored_paths[1].name


def test_upload_persists_invoice_and_audit_event_without_private_path(invoice_api) -> None:
    client, test_engine, _ = invoice_api

    response = client.post(
        "/api/invoices",
        files={"file": ("council-invoice.pdf", PDF_BYTES, "application/pdf")},
    )
    body = response.json()

    assert response.status_code == 201
    assert "storage_path" not in body
    assert body["vendor_name"] is None
    assert body["invoice_number"] is None
    with Session(test_engine) as db:
        invoice = db.get(Invoice, body["id"])
        audit_event = db.scalar(
            select(AuditEvent).where(AuditEvent.invoice_id == body["id"])
        )

    assert invoice is not None
    assert invoice.file_size == len(PDF_BYTES)
    assert invoice.storage_path
    assert audit_event is not None
    assert audit_event.event_type == "invoice_uploaded"
    assert audit_event.created_at is not None
    assert audit_event.event_metadata == {
        "original_filename": "council-invoice.pdf",
        "file_type": "application/pdf",
        "file_size": len(PDF_BYTES),
    }


def test_financial_amounts_are_stored_as_exact_decimal_strings(invoice_api) -> None:
    client, test_engine, _ = invoice_api
    invoice_id = client.post(
        "/api/invoices",
        files={"file": ("decimal.pdf", PDF_BYTES, "application/pdf")},
    ).json()["id"]

    with Session(test_engine) as db:
        invoice = db.get(Invoice, invoice_id)
        assert invoice is not None
        invoice.grand_total = Decimal("125.40")
        db.commit()
        assert invoice.grand_total == Decimal("125.40")

    with test_engine.connect() as connection:
        stored_value, stored_type = connection.exec_driver_sql(
            "SELECT grand_total, typeof(grand_total) FROM invoices WHERE id = ?",
            (invoice_id,),
        ).one()

    assert stored_value == "125.40"
    assert stored_type == "text"


def test_financial_columns_reject_floats(invoice_api) -> None:
    client, test_engine, _ = invoice_api
    invoice_id = client.post(
        "/api/invoices",
        files={"file": ("float.pdf", PDF_BYTES, "application/pdf")},
    ).json()["id"]

    with Session(test_engine) as db:
        invoice = db.get(Invoice, invoice_id)
        assert invoice is not None
        invoice.grand_total = 125.40
        with pytest.raises(StatementError, match="must not be provided as floats"):
            db.flush()
        db.rollback()


def test_invoice_list_supports_pagination_and_status_filters(invoice_api) -> None:
    client, _, _ = invoice_api
    for filename in ("one.pdf", "two.pdf"):
        client.post(
            "/api/invoices",
            files={"file": (filename, PDF_BYTES, "application/pdf")},
        )

    response = client.get("/api/invoices", params={"limit": 1, "skip": 1})
    filtered = client.get(
        "/api/invoices", params={"processing_status": "text_extracted"}
    )
    filtered_review = client.get(
        "/api/invoices", params={"review_status": "not_reviewed"}
    )

    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert response.json()["limit"] == 1
    assert len(response.json()["items"]) == 1
    assert all("storage_path" not in item for item in response.json()["items"])
    assert filtered.json()["total"] == 2
    assert filtered_review.json()["total"] == 2


def test_get_invoice_returns_metadata_and_not_storage_path(invoice_api) -> None:
    client, _, _ = invoice_api
    uploaded = client.post(
        "/api/invoices",
        files={"file": ("retrieve.pdf", PDF_BYTES, "application/pdf")},
    ).json()

    response = client.get(f"/api/invoices/{uploaded['id']}")

    assert response.status_code == 200
    assert response.json()["id"] == uploaded["id"]
    assert "storage_path" not in response.json()


def test_unknown_invoice_returns_404(invoice_api) -> None:
    client, _, _ = invoice_api

    response = client.get("/api/invoices/unknown-id")

    assert response.status_code == 404
    assert response.json()["detail"] == "Invoice not found."


def test_database_failure_removes_saved_file(invoice_api, monkeypatch) -> None:
    client, test_engine, storage_dir = invoice_api

    def fail_commit(self) -> None:
        raise SQLAlchemyError("simulated database failure")

    monkeypatch.setattr(Session, "commit", fail_commit)
    response = client.post(
        "/api/invoices",
        files={"file": ("failed.pdf", PDF_BYTES, "application/pdf")},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Unable to save the uploaded invoice."
    assert not stored_files(Path(storage_dir))
    with Session(test_engine) as db:
        assert db.scalar(select(Invoice.id)) is None


def test_failure_after_commit_keeps_database_record_and_file(
    invoice_api,
    monkeypatch,
) -> None:
    client, test_engine, storage_dir = invoice_api
    original_commit = Session.commit
    fail_after_first_commit = True

    def commit_then_raise(session: Session) -> None:
        nonlocal fail_after_first_commit
        if not fail_after_first_commit:
            original_commit(session)
            return
        fail_after_first_commit = False
        original_commit(session)
        raise RuntimeError("simulated failure after the database commit")

    monkeypatch.setattr(Session, "commit", commit_then_raise)
    response = client.post(
        "/api/invoices",
        files={"file": ("committed.pdf", PDF_BYTES, "application/pdf")},
    )

    assert response.status_code == 201
    invoice_id = response.json()["id"]
    assert "storage_path" not in response.json()
    with Session(test_engine) as db:
        invoice = db.get(Invoice, invoice_id)
        audit_event = db.scalar(
            select(AuditEvent).where(AuditEvent.invoice_id == invoice_id)
        )
    assert invoice is not None
    assert audit_event is not None
    assert len(stored_files(Path(storage_dir))) == 1
    assert Path(invoice.storage_path).is_file()


def test_invoice_delete_is_restricted_to_preserve_audit_history(invoice_api) -> None:
    client, test_engine, _ = invoice_api
    response = client.post(
        "/api/invoices",
        files={"file": ("audit-retention.pdf", PDF_BYTES, "application/pdf")},
    )
    invoice_id = response.json()["id"]

    with Session(test_engine) as db:
        invoice = db.get(Invoice, invoice_id)
        audit_event = db.scalar(
            select(AuditEvent).where(AuditEvent.invoice_id == invoice_id)
        )
        assert invoice is not None
        assert audit_event is not None
        event_id = audit_event.id
        db.delete(invoice)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
        assert db.get(Invoice, invoice_id) is not None
        assert db.get(AuditEvent, event_id) is not None


@pytest.mark.parametrize("static_subdirectory", ["public", "dist", "src/assets"])
def test_startup_rejects_upload_directory_inside_frontend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    static_subdirectory: str,
) -> None:
    monkeypatch.setattr(
        settings,
        "upload_dir_setting",
        str(BACKEND_DIR.parent / "frontend" / static_subdirectory / "invoice-files"),
    )
    engine = create_database_engine(f"sqlite:///{(tmp_path / 'storage-test.sqlite3').as_posix()}")
    try:
        with pytest.raises(ValueError, match="outside the frontend directory"):
            with TestClient(create_app(database_engine=engine)):
                pass
    finally:
        engine.dispose()
        (tmp_path / "storage-test.sqlite3").unlink(missing_ok=True)


def test_startup_accepts_private_upload_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_dir = tmp_path / "private-upload-storage"
    monkeypatch.setattr(settings, "upload_dir_setting", str(storage_dir))
    database_path = tmp_path / "private-storage-test.sqlite3"
    engine = create_database_engine(f"sqlite:///{database_path.as_posix()}")
    try:
        with TestClient(create_app(database_engine=engine)):
            assert settings.validate_upload_dir() == storage_dir.resolve()
    finally:
        engine.dispose()
        database_path.unlink(missing_ok=True)
