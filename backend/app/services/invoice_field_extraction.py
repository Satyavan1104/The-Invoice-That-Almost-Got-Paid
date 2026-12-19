import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from typing import Callable, Sequence
from uuid import uuid4

from sqlalchemy import select, text, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import AIExtractionRun, ExtractionRun, Invoice
from app.schemas.invoice_extraction import (
    ExtractedField,
    ExtractedFieldStatus,
    ExtractedLineItem,
    InvoiceFieldExtraction,
)
from app.services.gemini_provider import (
    GeminiInvoiceProvider,
    GeminiProviderError,
    InvoiceExtractionProvider,
    SourcePage,
)

logger = logging.getLogger(__name__)

FIELD_LABEL_PATTERNS = {
    "invoice_number": r"\b(?:invoice\s*(?:number|no\.?|#)|inv\.?\s*(?:no\.?|#))",
    "invoice_date": r"\b(?:invoice\s+date|date\s+of\s+invoice|dated)\b",
    "due_date": r"\b(?:due\s+date|payment\s+due|payable\s+by|pay\s+by)\b",
    "currency": r"\b(?:currency|curr\.?)\b",
    "subtotal": r"\bsubtotal\b",
    "total_tax": r"\b(?:total\s+tax|tax|vat|gst)\b",
    "grand_total": (
        r"\b(?:grand\s+total|amount\s+due|balance\s+due|total\s+due|"
        r"invoice\s+total|total)(?!\s*(?:tax|vat|gst|subtotal))\b"
    ),
}


class InvoiceNotFoundError(Exception):
    pass


class SourceTextUnavailableError(Exception):
    pass


class AIExtractionPersistenceError(Exception):
    pass


class AIExtractionAttemptNotFoundError(Exception):
    pass


@dataclass(frozen=True)
class AIExtractionOutcome:
    invoice_id: str
    attempt: AIExtractionRun
    created: bool = True


def create_invoice_ai_extraction_attempt(
    db: Session,
    invoice_id: str,
    provider: InvoiceExtractionProvider | None = None,
) -> AIExtractionOutcome:
    started_at = perf_counter()
    persistence_started_at: float | None = None
    try:
        _begin_active_attempt_transaction(db)
        invoice = db.get(Invoice, invoice_id)
        if invoice is None:
            db.rollback()
            raise InvoiceNotFoundError

        active_attempt = db.scalar(
            select(AIExtractionRun)
            .where(
                AIExtractionRun.invoice_id == invoice_id,
                AIExtractionRun.status == "processing",
            )
            .order_by(AIExtractionRun.created_at.desc(), AIExtractionRun.id.desc())
            .limit(1)
        )
        if active_attempt is not None:
            db.commit()
            return AIExtractionOutcome(
                invoice_id=invoice_id,
                attempt=active_attempt,
                created=False,
            )

        source_run = db.scalar(
            select(ExtractionRun)
            .where(
                ExtractionRun.invoice_id == invoice_id,
                ExtractionRun.status == "completed",
            )
            .order_by(ExtractionRun.started_at.desc(), ExtractionRun.id.desc())
            .limit(1)
        )
        pages = _source_pages(source_run)
        if not pages:
            db.rollback()
            raise SourceTextUnavailableError

        active_provider = provider or GeminiInvoiceProvider()
        model_identifier = getattr(
            active_provider, "model_identifier", settings.gemini_model
        )
        attempt = AIExtractionRun(
            id=str(uuid4()),
            invoice_id=invoice_id,
            source_extraction_run_id=source_run.id,
            provider=getattr(active_provider, "provider_name", "gemini"),
            model_identifier=model_identifier,
            status="processing",
            created_at=datetime.now(timezone.utc),
        )
        db.add(attempt)
        persistence_started_at = perf_counter()
        db.commit()
        logger.info(
            "ai_attempt_start_persistence duration_ms=%.2f",
            (perf_counter() - persistence_started_at) * 1000,
        )
        return AIExtractionOutcome(invoice_id=invoice_id, attempt=attempt)
    except (InvoiceNotFoundError, SourceTextUnavailableError):
        raise
    except SQLAlchemyError:
        if persistence_started_at is not None:
            logger.warning(
                "ai_attempt_start_persistence duration_ms=%.2f outcome=failed category=database",
                (perf_counter() - persistence_started_at) * 1000,
            )
        _rollback_safely(db, invoice_id)
        logger.warning("ai_attempt_create outcome=failed category=database")
        raise AIExtractionPersistenceError from None
    finally:
        logger.info(
            "ai_attempt_create duration_ms=%.2f",
            (perf_counter() - started_at) * 1000,
        )


def process_invoice_ai_extraction_attempt(
    attempt_id: str,
    session_factory: Callable[[], Session],
    provider: InvoiceExtractionProvider | None = None,
) -> None:
    total_started_at = perf_counter()
    try:
        _process_ai_extraction_attempt(attempt_id, session_factory, provider)
    except SQLAlchemyError as exc:
        logger.error(
            "ai_attempt_worker outcome=failed category=database error_type=%s",
            type(exc).__name__,
        )
    finally:
        logger.info(
            "ai_attempt_worker_total duration_ms=%.2f",
            (perf_counter() - total_started_at) * 1000,
        )


def _process_ai_extraction_attempt(
    attempt_id: str,
    session_factory: Callable[[], Session],
    provider: InvoiceExtractionProvider | None,
) -> None:
    with session_factory() as db:
        attempt = db.get(AIExtractionRun, attempt_id)
        if attempt is None or attempt.status != "processing":
            return
        invoice_id = attempt.invoice_id
        pages = _source_pages(attempt.source_extraction_run)

    status = "failed"
    error_category: str | None = None
    provider_response: dict | None = None
    structured_result: dict | None = None
    model_identifier: str | None = None
    retry_count = 0
    provider_status_code: int | None = None
    if not pages:
        error_category = "source_text_unavailable"
    else:
        active_provider = provider or GeminiInvoiceProvider()
        try:
            provider_result = active_provider.extract(pages)
            validation_started_at = perf_counter()
            checked_result = _check_evidence(provider_result.result, pages)
            logger.info(
                "ai_evidence_validation duration_ms=%.2f uncertain_field_count=%d",
                (perf_counter() - validation_started_at) * 1000,
                _uncertain_field_count(checked_result),
            )
            model_identifier = provider_result.model_identifier
            provider_response = provider_result.result.model_dump(mode="json")
            structured_result = checked_result.model_dump(mode="json")
            retry_count = provider_result.retry_count
            provider_status_code = provider_result.provider_status_code
            status = "completed"
        except GeminiProviderError as exc:
            error_category = exc.category
            retry_count = exc.retry_count
            provider_status_code = exc.provider_status_code
        except Exception as exc:
            logger.warning(
                "AI extraction worker failed (error_type=%s).",
                type(exc).__name__,
            )
            error_category = "provider_failure"

    persistence_started_at = perf_counter()
    with session_factory() as db:
        attempt = db.get(AIExtractionRun, attempt_id)
        if attempt is None or attempt.status != "processing":
            return
        attempt.status = status
        attempt.error_category = error_category
        attempt.provider_retry_count = retry_count
        attempt.provider_status_code = provider_status_code
        if model_identifier is not None:
            attempt.model_identifier = model_identifier
        attempt.provider_response = provider_response
        attempt.structured_result = structured_result
        attempt.completed_at = datetime.now(timezone.utc)
        try:
            db.commit()
        except SQLAlchemyError as exc:
            _rollback_safely(db, invoice_id)
            _mark_attempt_persistence_failed(db, invoice_id, attempt_id)
            logger.error(
                "ai_attempt_result_persistence duration_ms=%.2f "
                "outcome=failed error_type=%s",
                (perf_counter() - persistence_started_at) * 1000,
                type(exc).__name__,
            )
        else:
            logger.info(
                "ai_attempt_result_persistence duration_ms=%.2f status=%s",
                (perf_counter() - persistence_started_at) * 1000,
                attempt.status,
            )


def _begin_active_attempt_transaction(db: Session) -> None:
    bind = db.get_bind()
    if bind.dialect.name == "sqlite" and not db.in_transaction():
        db.execute(text("BEGIN IMMEDIATE"))


def _uncertain_field_count(result: InvoiceFieldExtraction) -> int:
    fields = [
        result.vendor_name,
        result.invoice_number,
        result.invoice_date,
        result.due_date,
        result.currency,
        result.subtotal,
        result.total_tax,
        result.grand_total,
    ]
    for item in result.line_items:
        fields.extend(
            [
                item.description,
                item.quantity,
                item.unit_price,
                item.tax_amount,
                item.line_total,
            ]
        )
    return sum(field.status is ExtractedFieldStatus.UNCERTAIN for field in fields)


def get_invoice_ai_extractions(
    db: Session,
    invoice_id: str,
) -> list[AIExtractionRun]:
    if db.get(Invoice, invoice_id) is None:
        raise InvoiceNotFoundError
    try:
        return list(
            db.scalars(
                select(AIExtractionRun)
                .where(AIExtractionRun.invoice_id == invoice_id)
                .order_by(AIExtractionRun.created_at.desc(), AIExtractionRun.id.desc())
            ).all()
        )
    except SQLAlchemyError:
        _rollback_safely(db, invoice_id)
        raise AIExtractionPersistenceError from None


def get_invoice_ai_extraction_attempt(
    db: Session,
    invoice_id: str,
    attempt_id: str,
) -> AIExtractionRun:
    if db.get(Invoice, invoice_id) is None:
        raise InvoiceNotFoundError
    try:
        attempt = db.scalar(
            select(AIExtractionRun).where(
                AIExtractionRun.id == attempt_id,
                AIExtractionRun.invoice_id == invoice_id,
            )
        )
    except SQLAlchemyError:
        _rollback_safely(db, invoice_id)
        raise AIExtractionPersistenceError from None
    if attempt is None:
        raise AIExtractionAttemptNotFoundError
    return attempt


def recover_processing_attempt(db: Session, attempt_id: str) -> bool:
    try:
        result = db.execute(
            update(AIExtractionRun)
            .where(
                AIExtractionRun.id == attempt_id,
                AIExtractionRun.status == "processing",
            )
            .values(
                status="interrupted",
                error_category="interrupted",
                completed_at=datetime.now(timezone.utc),
            )
        )
        db.commit()
        return result.rowcount == 1
    except SQLAlchemyError:
        try:
            db.rollback()
        except SQLAlchemyError as rollback_error:
            logger.error(
                "Could not roll back AI extraction recovery (%s).",
                type(rollback_error).__name__,
            )
        raise AIExtractionPersistenceError from None


def _source_pages(source_run: ExtractionRun | None) -> tuple[SourcePage, ...]:
    if source_run is None or not source_run.structured_result:
        return ()
    raw_pages = source_run.structured_result.get("pages")
    if not isinstance(raw_pages, list):
        return ()

    pages: list[SourcePage] = []
    for raw_page in raw_pages:
        if not isinstance(raw_page, dict):
            continue
        page_number = raw_page.get("page_number")
        text = raw_page.get("text")
        if (
            isinstance(page_number, int)
            and page_number > 0
            and isinstance(text, str)
            and text.strip()
        ):
            pages.append(SourcePage(page_number=page_number, text=text))
    return tuple(pages)


def _check_evidence(
    result: InvoiceFieldExtraction,
    pages: Sequence[SourcePage],
) -> InvoiceFieldExtraction:
    page_text = {page.page_number: page.text for page in pages}

    def checked(
        field: ExtractedField,
        field_name: str,
        line_description: str | None = None,
    ) -> ExtractedField:
        if field.status is ExtractedFieldStatus.MISSING:
            return field.model_copy(
                update={
                    "source_page": None,
                    "supporting_text": None,
                }
            )
        if not field.has_nonblank_value:
            return _uncertain_field(
                field,
                "The extracted value is empty or whitespace-only.",
                clear_value=True,
            )

        cited_text = page_text.get(field.source_page)
        if (
            cited_text is None
            or not field.supporting_text
            or field.supporting_text not in cited_text
        ):
            reason = "The cited page or supporting quote could not be matched to the source."
        elif not _has_bounded_value(field_name, field.value or "", field.supporting_text):
            reason = "The value does not appear as a complete token in the cited quote."
        elif not _has_field_context(
            field_name,
            field.value or "",
            field.supporting_text,
            line_description,
        ):
            reason = "The quote does not clearly associate the value with this field or line item."
        else:
            reason = None

        if reason is None:
            return field
        if field.status is ExtractedFieldStatus.PRESENT:
            return _uncertain_field(field, reason)
        if field.source_page is not None or field.supporting_text is not None:
            return field.model_copy(
                update={
                    "source_page": None,
                    "supporting_text": None,
                    "uncertainty_reason": field.uncertainty_reason or reason,
                }
            )
        return field

    line_items = [
        ExtractedLineItem(
            description=checked(item.description, "description"),
            quantity=checked(
                item.quantity, "quantity", item.description.value
            ),
            unit_price=checked(
                item.unit_price, "unit_price", item.description.value
            ),
            tax_amount=checked(
                item.tax_amount, "tax_amount", item.description.value
            ),
            line_total=checked(
                item.line_total, "line_total", item.description.value
            ),
        )
        for item in result.line_items
    ]
    return InvoiceFieldExtraction(
        vendor_name=checked(result.vendor_name, "vendor_name"),
        invoice_number=checked(result.invoice_number, "invoice_number"),
        invoice_date=checked(result.invoice_date, "invoice_date"),
        due_date=checked(result.due_date, "due_date"),
        currency=checked(result.currency, "currency"),
        subtotal=checked(result.subtotal, "subtotal"),
        total_tax=checked(result.total_tax, "total_tax"),
        grand_total=checked(result.grand_total, "grand_total"),
        line_items=line_items,
    )


def _uncertain_field(
    field: ExtractedField,
    reason: str,
    clear_value: bool = False,
) -> ExtractedField:
    return field.model_copy(
        update={
            "value": None if clear_value else field.value,
            "status": ExtractedFieldStatus.UNCERTAIN,
            "source_page": None,
            "supporting_text": None,
            "uncertainty_reason": reason,
        }
    )


def _has_bounded_value(field_name: str, value: str, quote: str) -> bool:
    if field_name in {"subtotal", "total_tax", "grand_total", "quantity",
                      "unit_price", "tax_amount", "line_total"}:
        boundaries = r"[\w.,/-]"
    elif field_name in {"invoice_date", "due_date"}:
        boundaries = r"[\w./-]"
    elif field_name == "currency":
        boundaries = r"[\w-]"
    else:
        boundaries = r"\w"
    pattern = rf"(?<!{boundaries}){re.escape(value)}(?!{boundaries})"
    return re.search(pattern, quote, re.IGNORECASE) is not None


def _has_field_context(
    field_name: str,
    value: str,
    quote: str,
    line_description: str | None,
) -> bool:
    value_pattern = re.escape(value)
    if field_name in FIELD_LABEL_PATTERNS:
        label_pattern = FIELD_LABEL_PATTERNS[field_name]
        prefix_pattern = r"^[\s:=#()-]{0,12}"
        if field_name in {
            "subtotal",
            "total_tax",
            "grand_total",
        }:
            prefix_pattern += r"(?:[A-Z]{3}\s*)?"
        for line in quote.splitlines() or [quote]:
            for label in re.finditer(label_pattern, line, re.IGNORECASE):
                tail = line[label.end():]
                candidate = re.search(
                    rf"{prefix_pattern}{value_pattern}(?![\w.,/-])",
                    tail,
                    re.IGNORECASE,
                )
                if candidate is not None:
                    return True
        return False

    if field_name == "vendor_name":
        return True
    if field_name == "description":
        item_description_pattern = (
            rf"^\s*(?:\d+\s*[.)]?\s*)?{value_pattern}"
            rf"(?=\s*(?:[:|]|\d|$))"
        )
        return any(
            re.search(item_description_pattern, line, re.IGNORECASE)
            for line in quote.splitlines() or [quote]
        )

    if not line_description or not line_description.strip():
        return False
    for line in quote.splitlines() or [quote]:
        if not _has_bounded_value("description", line_description, line):
            continue
        if field_name == "description":
            return _has_bounded_value(field_name, value, line)
        if field_name == "quantity":
            association = rf"{value_pattern}(?![\w.,/-])\s*(?:x|×)"
        elif field_name == "unit_price":
            association = rf"(?:x|×)\s*{value_pattern}(?![\w.,/-])"
        elif field_name == "tax_amount":
            association = rf"\b(?:tax|vat|gst)\b[^\d]{{0,16}}{value_pattern}(?![\w.,/-])"
        else:
            association = (
                rf"(?:=|\b(?:line\s+total|amount)\b)[^\d]{{0,16}}"
                rf"{value_pattern}(?![\w.,/-])"
            )
        if re.search(association, line, re.IGNORECASE):
            return True
    return False


def _mark_attempt_persistence_failed(
    db: Session,
    invoice_id: str,
    attempt_id: str,
) -> None:
    try:
        attempt = db.get(AIExtractionRun, attempt_id)
        if attempt is None or attempt.status != "processing":
            return
        attempt.status = "persistence_failed"
        attempt.error_category = "persistence_failed"
        attempt.provider_response = None
        attempt.structured_result = None
        attempt.completed_at = datetime.now(timezone.utc)
        db.commit()
    except SQLAlchemyError as exc:
        _rollback_safely(db, invoice_id)
        logger.error(
            "Could not record terminal AI extraction status for invoice %s (%s).",
            invoice_id,
            type(exc).__name__,
        )


def _rollback_safely(db: Session, invoice_id: str) -> None:
    try:
        db.rollback()
    except SQLAlchemyError as exc:
        logger.error(
            "Could not roll back AI extraction for invoice %s (%s).",
            invoice_id,
            type(exc).__name__,
        )
