from io import BytesIO
from pathlib import Path

import pymupdf as fitz
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import ExtractionRun, Invoice
from app.services import invoice_processing


def make_text_pdf() -> bytes:
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Synthetic invoice text for extraction test")
        return document.tobytes()


def test_upload_runs_and_persists_page_level_extraction(invoice_api) -> None:
    client, test_engine, storage_dir = invoice_api
    response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-text.pdf",
                BytesIO(make_text_pdf()),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["processing_status"] == "text_extracted"
    assert "storage_path" not in body
    assert "structured_result" not in body

    with Session(test_engine) as db:
        invoice = db.get(Invoice, body["id"])
        run = db.scalar(
            select(ExtractionRun).where(ExtractionRun.invoice_id == body["id"])
        )

    assert invoice is not None
    assert run is not None
    assert run.status == "completed"
    assert run.structured_result is not None
    assert run.structured_result["method"] == "pdf_text"
    assert run.structured_result["pages"] == [
        {
            "page_number": 1,
            "method": "pdf_text",
            "text": "Synthetic invoice text for extraction test\n",
        }
    ]
    assert run.extracted_text == "Synthetic invoice text for extraction test\n"
    assert Path(invoice.storage_path).is_file()
    assert len(list(Path(storage_dir).iterdir())) == 1


def test_missing_ocr_marks_invoice_failed_without_discarding_upload(
    invoice_api,
    monkeypatch,
) -> None:
    from app.services import document_extraction, ocr
    import pytesseract

    client, test_engine, storage_dir = invoice_api

    def missing_tesseract(_image) -> str:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(
        document_extraction, "recognize_image", ocr.recognize_image
    )
    monkeypatch.setattr(ocr.pytesseract, "image_to_string", missing_tesseract)
    response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-scan.pdf",
                make_blank_pdf(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["processing_status"] == "extraction_failed"
    with Session(test_engine) as db:
        invoice = db.get(Invoice, body["id"])
        run = db.scalar(
            select(ExtractionRun).where(ExtractionRun.invoice_id == body["id"])
        )
    assert invoice is not None
    assert run is not None
    assert run.status == "failed"
    assert "Tesseract is not installed" in (run.error_message or "")
    assert Path(invoice.storage_path).is_file()
    assert len(list(Path(storage_dir).iterdir())) == 1


def test_no_text_result_updates_processing_status(invoice_api, monkeypatch) -> None:
    from app.services import document_extraction

    client, test_engine, _ = invoice_api
    monkeypatch.setattr(document_extraction, "recognize_image", lambda _image: "")
    response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-blank.pdf",
                make_blank_pdf(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    assert response.json()["processing_status"] == "no_text_found"
    with Session(test_engine) as db:
        run = db.scalar(
            select(ExtractionRun).where(
                ExtractionRun.invoice_id == response.json()["id"]
            )
        )
    assert run is not None
    assert run.status == "no_text"
    assert run.error_message == "No text could be extracted from the document."


def test_retry_reuses_invoice_and_preserves_previous_attempts(invoice_api) -> None:
    client, test_engine, _ = invoice_api
    upload_response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-retry.pdf",
                make_text_pdf(),
                "application/pdf",
            )
        },
    )
    invoice_id = upload_response.json()["id"]

    retry_response = client.post(f"/api/invoices/{invoice_id}/extract")

    assert retry_response.status_code == 200
    assert retry_response.json() == {
        "invoice_id": invoice_id,
        "attempt_number": 2,
        "extraction_status": "completed",
        "processing_status": "text_extracted",
    }
    with Session(test_engine) as db:
        invoices = db.scalars(select(Invoice)).all()
        runs = db.scalars(
            select(ExtractionRun)
            .where(ExtractionRun.invoice_id == invoice_id)
            .order_by(ExtractionRun.started_at, ExtractionRun.id)
        ).all()

    assert len(invoices) == 1
    assert len(runs) == 2
    assert [run.structured_result["attempt_number"] for run in runs] == [1, 2]
    assert all(run.status == "completed" for run in runs)
    assert runs[0].structured_result["pages"][0]["text"] == (
        "Synthetic invoice text for extraction test\n"
    )
    assert "extracted_text" not in retry_response.json()
    assert "storage_path" not in retry_response.json()


def test_retry_returns_not_found_for_unknown_invoice(invoice_api) -> None:
    client, _, _ = invoice_api

    response = client.post("/api/invoices/unknown-id/extract")

    assert response.status_code == 404
    assert response.json()["detail"] == "Invoice not found."


def test_retry_history_query_failure_does_not_hide_existing_invoice(
    invoice_api,
    monkeypatch,
) -> None:
    client, test_engine, _ = invoice_api
    upload_response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-query-failure.pdf",
                make_text_pdf(),
                "application/pdf",
            )
        },
    )
    invoice_id = upload_response.json()["id"]
    original_scalars = Session.scalars

    def fail_history_query(*_args, **_kwargs):
        raise SQLAlchemyError("synthetic database detail")

    monkeypatch.setattr(Session, "scalars", fail_history_query)
    response = client.post(f"/api/invoices/{invoice_id}/extract")
    monkeypatch.setattr(Session, "scalars", original_scalars)

    assert response.status_code == 503
    assert "could not be started" in response.json()["detail"]
    assert "synthetic database detail" not in response.text
    with Session(test_engine) as db:
        invoices = db.scalars(select(Invoice)).all()
        runs = db.scalars(
            select(ExtractionRun).where(ExtractionRun.invoice_id == invoice_id)
        ).all()

    assert len(invoices) == 1
    assert len(runs) == 1
    assert invoices[0].processing_status == "text_extracted"


def test_retry_does_not_read_paths_outside_private_storage(
    invoice_api,
    monkeypatch,
    tmp_path: Path,
) -> None:
    client, test_engine, _ = invoice_api
    upload_response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-path-guard.pdf",
                make_text_pdf(),
                "application/pdf",
            )
        },
    )
    invoice_id = upload_response.json()["id"]
    outside_path = tmp_path / "outside" / "not-private.pdf"
    outside_path.parent.mkdir()
    outside_path.write_bytes(make_text_pdf())

    with Session(test_engine) as db:
        invoice = db.get(Invoice, invoice_id)
        assert invoice is not None
        invoice.storage_path = str(outside_path)
        db.commit()

    extraction_calls: list[Path] = []

    def track_extraction(path: Path, _file_type: str):
        extraction_calls.append(path)
        return None

    monkeypatch.setattr(
        invoice_processing, "extract_document_text", track_extraction
    )
    response = client.post(f"/api/invoices/{invoice_id}/extract")

    assert response.status_code == 200
    assert response.json()["extraction_status"] == "failed"
    assert extraction_calls == []


def test_unexpected_extraction_exception_is_recorded_without_details(
    invoice_api,
    monkeypatch,
) -> None:
    client, test_engine, _ = invoice_api
    upload_response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-unexpected-error.pdf",
                make_text_pdf(),
                "application/pdf",
            )
        },
    )
    invoice_id = upload_response.json()["id"]

    def raise_unexpected(_path: Path, _file_type: str):
        raise RuntimeError("sensitive synthetic exception detail")

    monkeypatch.setattr(
        invoice_processing, "extract_document_text", raise_unexpected
    )
    response = client.post(f"/api/invoices/{invoice_id}/extract")

    assert response.status_code == 200
    assert response.json()["extraction_status"] == "failed"
    assert "sensitive synthetic exception detail" not in response.text
    with Session(test_engine) as db:
        run = db.scalar(
            select(ExtractionRun)
            .where(ExtractionRun.invoice_id == invoice_id)
            .order_by(ExtractionRun.started_at.desc(), ExtractionRun.id.desc())
        )
    assert run is not None
    assert run.status == "failed"
    assert run.error_message == "An unexpected document extraction error occurred."


def test_result_commit_failure_records_persistence_failure_when_possible(
    invoice_api,
    monkeypatch,
) -> None:
    client, test_engine, _ = invoice_api
    upload_response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-persistence-recovery.pdf",
                make_text_pdf(),
                "application/pdf",
            )
        },
    )
    invoice_id = upload_response.json()["id"]
    original_commit = Session.commit
    commit_calls = 0

    def fail_result_commit(session: Session) -> None:
        nonlocal commit_calls
        commit_calls += 1
        if commit_calls == 2:
            raise SQLAlchemyError("synthetic database detail")
        original_commit(session)

    monkeypatch.setattr(Session, "commit", fail_result_commit)
    response = client.post(f"/api/invoices/{invoice_id}/extract")

    assert response.status_code == 200
    assert response.json()["attempt_number"] == 2
    assert response.json()["extraction_status"] == "persistence_failed"
    assert response.json()["processing_status"] == "extraction_failed"
    assert "synthetic database detail" not in response.text
    with Session(test_engine) as db:
        invoice = db.get(Invoice, invoice_id)
        runs = db.scalars(
            select(ExtractionRun)
            .where(ExtractionRun.invoice_id == invoice_id)
            .order_by(ExtractionRun.started_at, ExtractionRun.id)
        ).all()

    assert invoice is not None
    assert invoice.processing_status == "extraction_failed"
    assert len(runs) == 2
    assert runs[0].status == "completed"
    assert runs[1].status == "persistence_failed"
    assert runs[0].structured_result["pages"][0]["text"] == (
        "Synthetic invoice text for extraction test\n"
    )


def test_unavailable_persistence_does_not_claim_failure_was_recorded_and_retry_recovers(
    invoice_api,
    monkeypatch,
) -> None:
    client, test_engine, _ = invoice_api
    upload_response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-unavailable-database.pdf",
                make_text_pdf(),
                "application/pdf",
            )
        },
    )
    invoice_id = upload_response.json()["id"]
    original_commit = Session.commit
    commit_calls = 0

    def fail_result_and_recovery_commits(session: Session) -> None:
        nonlocal commit_calls
        commit_calls += 1
        if commit_calls in {2, 3}:
            raise SQLAlchemyError("synthetic database detail")
        original_commit(session)

    monkeypatch.setattr(Session, "commit", fail_result_and_recovery_commits)
    failed_response = client.post(f"/api/invoices/{invoice_id}/extract")

    assert failed_response.status_code == 503
    assert "No failure result is being claimed" in failed_response.json()["detail"]
    assert "synthetic database detail" not in failed_response.text
    with Session(test_engine) as db:
        invoice = db.get(Invoice, invoice_id)
        runs = db.scalars(
            select(ExtractionRun)
            .where(ExtractionRun.invoice_id == invoice_id)
            .order_by(ExtractionRun.started_at, ExtractionRun.id)
        ).all()
    assert invoice is not None
    assert invoice.processing_status == "processing"
    assert [run.status for run in runs] == ["completed", "processing"]

    monkeypatch.setattr(Session, "commit", original_commit)
    recovered_response = client.post(f"/api/invoices/{invoice_id}/extract")

    assert recovered_response.status_code == 200
    assert recovered_response.json()["attempt_number"] == 3
    assert recovered_response.json()["processing_status"] == "text_extracted"
    with Session(test_engine) as db:
        invoices = db.scalars(select(Invoice)).all()
        runs = db.scalars(
            select(ExtractionRun)
            .where(ExtractionRun.invoice_id == invoice_id)
            .order_by(ExtractionRun.started_at, ExtractionRun.id)
        ).all()

    assert len(invoices) == 1
    assert len(runs) == 3
    assert [run.structured_result["attempt_number"] for run in runs] == [1, 2, 3]
    assert [run.status for run in runs] == [
        "completed",
        "interrupted",
        "completed",
    ]
    assert runs[0].structured_result["pages"][0]["text"] == (
        "Synthetic invoice text for extraction test\n"
    )


def make_blank_pdf() -> bytes:
    with fitz.open() as document:
        document.new_page()
        return document.tobytes()
