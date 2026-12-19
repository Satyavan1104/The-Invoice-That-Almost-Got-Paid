import logging
import os
import warnings
from pathlib import Path
from time import perf_counter
from typing import BinaryIO
from uuid import uuid4

from PIL import Image
from pypdf import PdfReader
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.models import AuditEvent, Invoice

logger = logging.getLogger(__name__)

SUPPORTED_FILES = {
    ".pdf": ("application/pdf", b"%PDF-"),
    ".jpg": ("image/jpeg", b"\xff\xd8\xff"),
    ".jpeg": ("image/jpeg", b"\xff\xd8\xff"),
    ".png": ("image/png", b"\x89PNG\r\n\x1a\n"),
}
READ_CHUNK_SIZE = 64 * 1024


class UploadRejected(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class StorageOperationError(Exception):
    pass


class InvoicePersistenceError(Exception):
    pass


def _validate_document(path: Path, extension: str) -> None:
    try:
        if extension == ".pdf":
            reader = PdfReader(path, strict=True)
            if reader.is_encrypted or len(reader.pages) == 0:
                raise ValueError("PDF is encrypted or has no readable pages.")
            return

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
    except Exception as exc:
        logger.info("Rejected unreadable invoice document", exc_info=exc)
        raise UploadRejected(
            "The uploaded file is malformed or unreadable."
        ) from exc


def _extension_for(filename: str) -> str:
    normalized_filename = filename.replace("\\", "/")
    return Path(normalized_filename).suffix.lower()


def _store_file(
    source: BinaryIO,
    original_filename: str,
    content_type: str | None,
) -> tuple[Path, str, int]:
    if not original_filename:
        raise UploadRejected("A filename is required.")

    extension = _extension_for(original_filename)
    file_details = SUPPORTED_FILES.get(extension)
    if file_details is None:
        raise UploadRejected("Only PDF, JPG, and PNG files are supported.")

    expected_content_type, signature = file_details
    if (content_type or "").split(";", maxsplit=1)[0].strip().lower() != expected_content_type:
        raise UploadRejected("The file content type does not match its extension.")

    storage_dir = settings.upload_dir
    try:
        storage_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("Could not create private invoice storage")
        raise StorageOperationError from exc

    storage_name = f"{uuid4().hex}{extension}"
    temporary_path = storage_dir / f"{storage_name}.part"
    stored_path = storage_dir / storage_name
    total_size = 0

    try:
        with temporary_path.open("xb") as destination:
            first_chunk = source.read(READ_CHUNK_SIZE)
            if not first_chunk:
                raise UploadRejected("The uploaded file is empty.")
            if not first_chunk.startswith(signature):
                raise UploadRejected("The file contents do not match the declared format.")

            chunk = first_chunk
            while chunk:
                total_size += len(chunk)
                if total_size > settings.max_upload_size_bytes:
                    raise UploadRejected(
                        "The file exceeds the configured upload size limit.",
                        status_code=413,
                    )
                destination.write(chunk)
                chunk = source.read(READ_CHUNK_SIZE)

        _validate_document(temporary_path, extension)
        os.replace(temporary_path, stored_path)
    except UploadRejected:
        _remove_stored_file(temporary_path)
        raise
    except OSError as exc:
        _remove_stored_file(temporary_path)
        logger.exception("Could not store uploaded invoice")
        raise StorageOperationError from exc

    return stored_path, expected_content_type, total_size


def create_invoice_from_upload(
    db: Session,
    source: BinaryIO,
    original_filename: str,
    content_type: str | None,
) -> Invoice:
    storage_started_at = perf_counter()
    try:
        stored_path, file_type, file_size = _store_file(
            source, original_filename, content_type
        )
    finally:
        logger.info(
            "invoice_file_validation_storage duration_ms=%.2f",
            (perf_counter() - storage_started_at) * 1000,
        )
    invoice = Invoice(
        id=str(uuid4()),
        original_filename=original_filename,
        storage_path=str(stored_path),
        file_type=file_type,
        file_size=file_size,
        processing_status="uploaded",
        review_status="not_reviewed",
    )
    audit_event = AuditEvent(
        invoice=invoice,
        event_type="invoice_uploaded",
        event_metadata={
            "original_filename": original_filename,
            "file_type": file_type,
            "file_size": file_size,
        },
    )
    persistence_started_at = perf_counter()
    try:
        db.add_all([invoice, audit_event])
        db.flush()
        db.commit()
    except Exception as exc:
        try:
            db.rollback()
        except Exception:
            logger.exception("Could not roll back failed invoice persistence")

        persistence_state = _check_invoice_persisted(db, invoice.id)
        if persistence_state is False:
            _remove_stored_file(stored_path)
        elif persistence_state is None:
            logger.error(
                "Could not determine whether invoice %s was committed; retaining its file",
                invoice.id,
            )
        else:
            return invoice

        if isinstance(exc, SQLAlchemyError):
            raise InvoicePersistenceError from exc
        raise
    finally:
        logger.info(
            "invoice_record_persistence duration_ms=%.2f",
            (perf_counter() - persistence_started_at) * 1000,
        )

    return invoice


def _check_invoice_persisted(db: Session, invoice_id: str) -> bool | None:
    try:
        verification_session = sessionmaker(bind=db.get_bind())()
        try:
            return verification_session.get(Invoice, invoice_id) is not None
        finally:
            verification_session.close()
    except Exception:
        logger.exception("Could not verify invoice persistence after database error")
        return None


def _remove_stored_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove file after failed invoice persistence")
