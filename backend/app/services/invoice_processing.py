import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import ExtractionRun, Invoice
from app.services.document_extraction import (
    DocumentExtractionResult,
    ExtractionStatus,
    extract_document_text,
)

logger = logging.getLogger(__name__)

SUPPORTED_STORED_TYPES = {
    "application/pdf": {".pdf"},
    "image/jpeg": {".jpg", ".jpeg"},
    "image/png": {".png"},
}
PERSISTENCE_FAILURE = "Extraction results could not be saved."


@dataclass(frozen=True)
class ExtractionAttemptOutcome:
    invoice: Invoice
    attempt_number: int
    extraction_status: str


class ExtractionPersistenceError(Exception):
    def __init__(
        self,
        invoice_id: str,
        attempt_number: int | None,
    ) -> None:
        super().__init__("Extraction persistence could not be confirmed.")
        self.invoice_id = invoice_id
        self.attempt_number = attempt_number


def process_invoice_document(
    db: Session,
    invoice: Invoice,
) -> ExtractionAttemptOutcome:
    total_started_at = perf_counter()
    try:
        return _process_invoice_document(db, invoice)
    finally:
        logger.info(
            "document_processing_total duration_ms=%.2f file_type=%s",
            (perf_counter() - total_started_at) * 1000,
            invoice.file_type,
        )


def _process_invoice_document(
    db: Session,
    invoice: Invoice,
) -> ExtractionAttemptOutcome:
    started_at = datetime.now(timezone.utc)
    stored_path = _private_document_path(invoice)
    try:
        existing_runs = list(
            db.scalars(
                select(ExtractionRun)
                .where(ExtractionRun.invoice_id == invoice.id)
                .order_by(ExtractionRun.started_at, ExtractionRun.id)
            ).all()
        )
    except SQLAlchemyError:
        try:
            db.rollback()
        except SQLAlchemyError as rollback_error:
            logger.error(
                "Could not roll back extraction attempt for invoice %s (%s).",
                invoice.id,
                type(rollback_error).__name__,
            )
        raise ExtractionPersistenceError(invoice.id, None) from None
    attempt_number = len(existing_runs) + 1

    for previous_attempt, previous_run in enumerate(existing_runs, start=1):
        previous_result = dict(previous_run.structured_result or {})
        previous_result.setdefault("attempt_number", previous_attempt)
        if previous_run.status == "processing":
            previous_run.status = "interrupted"
            previous_run.error_message = "A later extraction attempt was started."
            previous_run.completed_at = started_at
            previous_result.update(
                {
                    "status": "interrupted",
                    "error": previous_run.error_message,
                }
            )
        previous_run.structured_result = previous_result

    invoice.processing_status = "processing"
    extraction_run = ExtractionRun(
        id=str(uuid4()),
        invoice_id=invoice.id,
        status="processing",
        structured_result={
            "attempt_number": attempt_number,
            "status": "processing",
            "method": None,
            "pages": [],
            "error": None,
        },
        started_at=started_at,
    )
    db.add(extraction_run)
    persistence_started_at = perf_counter()
    try:
        db.commit()
    except SQLAlchemyError:
        logger.warning(
            "document_attempt_start_persistence duration_ms=%.2f outcome=failed",
            (perf_counter() - persistence_started_at) * 1000,
        )
        try:
            db.rollback()
        except SQLAlchemyError as rollback_error:
            logger.error(
                "Could not roll back extraction attempt for invoice %s (%s).",
                invoice.id,
                type(rollback_error).__name__,
            )
        raise ExtractionPersistenceError(invoice.id, attempt_number) from None
    logger.info(
        "document_attempt_start_persistence duration_ms=%.2f",
        (perf_counter() - persistence_started_at) * 1000,
    )

    extraction_started_at = perf_counter()
    if stored_path is None:
        result = _failed_result("The stored invoice document is unavailable.")
    else:
        try:
            result = extract_document_text(stored_path, invoice.file_type)
        except Exception as exc:
            logger.error(
                "Unexpected extraction error for invoice %s (%s).",
                invoice.id,
                type(exc).__name__,
            )
            result = _failed_result("An unexpected document extraction error occurred.")
    logger.info(
        "document_processing_result duration_ms=%.2f status=%s file_type=%s",
        (perf_counter() - extraction_started_at) * 1000,
        result.status.value,
        invoice.file_type,
    )

    extraction_run.status = result.status.value
    extraction_run.extracted_text = "\n\f\n".join(
        page.text for page in result.pages
    )
    extraction_result = result.to_payload()
    extraction_result["attempt_number"] = attempt_number
    extraction_run.structured_result = extraction_result
    extraction_run.error_message = result.error
    extraction_run.completed_at = datetime.now(timezone.utc)
    invoice.processing_status = _processing_status(result)
    persistence_started_at = perf_counter()
    try:
        db.commit()
    except SQLAlchemyError:
        logger.warning(
            "document_result_persistence duration_ms=%.2f outcome=failed",
            (perf_counter() - persistence_started_at) * 1000,
        )
        recovered_outcome = _recover_failed_result_commit(
            db,
            invoice.id,
            extraction_run.id,
            attempt_number,
        )
        if recovered_outcome is None:
            raise ExtractionPersistenceError(
                invoice.id, attempt_number
            ) from None
        return recovered_outcome
    logger.info(
        "document_result_persistence duration_ms=%.2f status=%s",
        (perf_counter() - persistence_started_at) * 1000,
        extraction_run.status,
    )

    return ExtractionAttemptOutcome(
        invoice=invoice,
        attempt_number=attempt_number,
        extraction_status=extraction_run.status,
    )


def _private_document_path(invoice: Invoice) -> Path | None:
    allowed_extensions = SUPPORTED_STORED_TYPES.get(invoice.file_type)
    if allowed_extensions is None:
        return None

    try:
        private_storage = settings.validate_upload_dir()
        stored_path = Path(invoice.storage_path).resolve(strict=True)
        stored_path.relative_to(private_storage)
    except (OSError, RuntimeError, ValueError):
        return None

    if not stored_path.is_file() or stored_path.suffix.lower() not in allowed_extensions:
        return None
    return stored_path


def _recover_failed_result_commit(
    db: Session,
    invoice_id: str,
    extraction_run_id: str,
    attempt_number: int,
) -> ExtractionAttemptOutcome | None:
    try:
        db.rollback()
        db.expire_all()
        invoice = db.get(Invoice, invoice_id)
        extraction_run = db.get(ExtractionRun, extraction_run_id)
        if invoice is None or extraction_run is None:
            return None

        if extraction_run.status != "processing":
            return ExtractionAttemptOutcome(
                invoice=invoice,
                attempt_number=attempt_number,
                extraction_status=extraction_run.status,
            )

        completed_at = datetime.now(timezone.utc)
        extraction_run.status = "persistence_failed"
        extraction_run.error_message = PERSISTENCE_FAILURE
        extraction_run.completed_at = completed_at
        extraction_run.structured_result = {
            "attempt_number": attempt_number,
            "status": "persistence_failed",
            "method": None,
            "pages": [],
            "error": PERSISTENCE_FAILURE,
        }
        invoice.processing_status = "extraction_failed"
        db.commit()
        return ExtractionAttemptOutcome(
            invoice=invoice,
            attempt_number=attempt_number,
            extraction_status=extraction_run.status,
        )
    except SQLAlchemyError:
        db.rollback()
        return None


def _failed_result(message: str) -> DocumentExtractionResult:
    return DocumentExtractionResult(
        status=ExtractionStatus.FAILED,
        pages=(),
        method=None,
        error=message,
    )


def _processing_status(result: DocumentExtractionResult) -> str:
    if result.status is ExtractionStatus.COMPLETED:
        return "text_extracted"
    if result.status is ExtractionStatus.NO_TEXT:
        return "no_text_found"
    return "extraction_failed"
