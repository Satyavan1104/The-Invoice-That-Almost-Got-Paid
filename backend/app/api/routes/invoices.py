import logging
from time import perf_counter

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.dependencies import get_db
from app.models import Invoice
from app.schemas.invoice import (
    ExtractionAttemptResponse,
    InvoiceListResponse,
    InvoiceResponse,
    UploadInfoResponse,
)
from app.schemas.invoice_extraction import (
    AIExtractionAttemptResponse,
    AIExtractionAttemptsResponse,
    AIExtractionCreatedResponse,
)
from app.services.invoice_upload import (
    InvoicePersistenceError,
    StorageOperationError,
    UploadRejected,
    create_invoice_from_upload,
)
from app.services.invoice_processing import (
    ExtractionPersistenceError,
    process_invoice_document,
)
from app.services.invoice_field_extraction import (
    AIExtractionPersistenceError,
    AIExtractionAttemptNotFoundError,
    InvoiceNotFoundError,
    SourceTextUnavailableError,
    create_invoice_ai_extraction_attempt,
    get_invoice_ai_extraction_attempt,
    get_invoice_ai_extractions,
    process_invoice_ai_extraction_attempt,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/invoices", tags=["invoices"])


def _ai_extraction_response(attempt) -> AIExtractionAttemptResponse:
    return AIExtractionAttemptResponse(
        id=attempt.id,
        provider=attempt.provider,
        model_identifier=attempt.model_identifier,
        status=attempt.status,
        error_category=attempt.error_category,
        provider_retry_count=attempt.provider_retry_count,
        provider_status_code=attempt.provider_status_code,
        created_at=attempt.created_at,
        completed_at=attempt.completed_at,
        result=attempt.structured_result,
    )


@router.get("/upload-info", response_model=UploadInfoResponse)
def get_upload_info() -> UploadInfoResponse:
    return UploadInfoResponse(
        max_upload_size_bytes=settings.max_upload_size_bytes,
        accepted_file_types=["PDF", "JPG", "PNG"],
    )


@router.post("", response_model=InvoiceResponse, status_code=201)
def upload_invoice(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> Invoice:
    total_started_at = perf_counter()
    safe_file_type = (
        file.content_type
        if file.content_type in {"application/pdf", "image/jpeg", "image/png"}
        else "unsupported"
    )
    try:
        invoice = create_invoice_from_upload(
            db=db,
            source=file.file,
            original_filename=file.filename or "",
            content_type=file.content_type,
        )
        outcome = process_invoice_document(db, invoice)
        return outcome.invoice
    except UploadRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except StorageOperationError as exc:
        raise HTTPException(
            status_code=500, detail="Unable to store the uploaded file."
        ) from exc
    except InvoicePersistenceError as exc:
        raise HTTPException(
            status_code=500, detail="Unable to save the uploaded invoice."
        ) from exc
    except ExtractionPersistenceError as exc:
        logger.warning(
            "Extraction attempt %s for invoice %s could not be confirmed as saved.",
            exc.attempt_number,
            exc.invoice_id,
        )
        attempt_description = (
            "extraction could not be started"
            if exc.attempt_number is None
            else f"extraction attempt {exc.attempt_number} could not be confirmed as saved"
        )
        raise HTTPException(
            status_code=503,
            detail=(
                f"Invoice {exc.invoice_id} was stored, but {attempt_description}. "
                "Retry using this invoice ID; do not upload another copy."
            ),
        ) from None
    finally:
        logger.info(
            "invoice_upload_request_total duration_ms=%.2f file_type=%s",
            (perf_counter() - total_started_at) * 1000,
            safe_file_type,
        )


@router.post(
    "/{invoice_id}/extract",
    response_model=ExtractionAttemptResponse,
)
def retry_invoice_extraction(
    invoice_id: str,
    db: Session = Depends(get_db),
) -> ExtractionAttemptResponse:
    invoice = db.get(Invoice, invoice_id)
    if invoice is None:
        raise HTTPException(status_code=404, detail="Invoice not found.")

    try:
        outcome = process_invoice_document(db, invoice)
    except ExtractionPersistenceError as exc:
        logger.warning(
            "Extraction attempt %s for invoice %s could not be confirmed as saved.",
            exc.attempt_number,
            invoice_id,
        )
        attempt_description = (
            "could not be started"
            if exc.attempt_number is None
            else f"{exc.attempt_number} could not be confirmed as saved"
        )
        raise HTTPException(
            status_code=503,
            detail=(
                f"Extraction {attempt_description}. No failure result is being "
                "claimed; retry using this invoice ID."
            ),
        ) from None

    return ExtractionAttemptResponse(
        invoice_id=invoice_id,
        attempt_number=outcome.attempt_number,
        extraction_status=outcome.extraction_status,
        processing_status=outcome.invoice.processing_status,
    )


@router.post(
    "/{invoice_id}/ai-extractions",
    response_model=AIExtractionCreatedResponse,
    status_code=202,
)
def create_invoice_ai_extraction(
    invoice_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    db: Session = Depends(get_db),
) -> AIExtractionCreatedResponse:
    try:
        outcome = create_invoice_ai_extraction_attempt(db, invoice_id)
    except InvoiceNotFoundError:
        raise HTTPException(status_code=404, detail="Invoice not found.") from None
    except SourceTextUnavailableError:
        raise HTTPException(
            status_code=409,
            detail="Completed document text extraction is required before AI extraction.",
        ) from None
    except AIExtractionPersistenceError:
        raise HTTPException(
            status_code=503,
            detail="The AI extraction attempt could not be saved.",
        ) from None

    if outcome.created:
        background_tasks.add_task(
            process_invoice_ai_extraction_attempt,
            outcome.attempt.id,
            request.app.state.session_factory,
        )

    response = _ai_extraction_response(outcome.attempt)
    return AIExtractionCreatedResponse(
        invoice_id=invoice_id,
        **response.model_dump(),
    )


@router.get(
    "/{invoice_id}/ai-extractions/{attempt_id}",
    response_model=AIExtractionAttemptResponse,
)
def get_invoice_ai_extraction(
    invoice_id: str,
    attempt_id: str,
    db: Session = Depends(get_db),
) -> AIExtractionAttemptResponse:
    try:
        attempt = get_invoice_ai_extraction_attempt(db, invoice_id, attempt_id)
    except (InvoiceNotFoundError, AIExtractionAttemptNotFoundError):
        raise HTTPException(
            status_code=404, detail="AI extraction attempt not found."
        ) from None
    except AIExtractionPersistenceError:
        raise HTTPException(
            status_code=503,
            detail="AI extraction status is temporarily unavailable.",
        ) from None
    return _ai_extraction_response(attempt)


@router.get(
    "/{invoice_id}/ai-extractions",
    response_model=AIExtractionAttemptsResponse,
)
def list_invoice_ai_extractions(
    invoice_id: str,
    db: Session = Depends(get_db),
) -> AIExtractionAttemptsResponse:
    try:
        attempts = get_invoice_ai_extractions(db, invoice_id)
    except InvoiceNotFoundError:
        raise HTTPException(status_code=404, detail="Invoice not found.") from None
    except AIExtractionPersistenceError:
        raise HTTPException(
            status_code=503,
            detail="AI extraction history is temporarily unavailable.",
        ) from None
    return AIExtractionAttemptsResponse(
        invoice_id=invoice_id,
        items=[_ai_extraction_response(attempt) for attempt in attempts],
    )


@router.get("", response_model=InvoiceListResponse)
def list_invoices(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    processing_status: str | None = None,
    review_status: str | None = None,
    db: Session = Depends(get_db),
) -> InvoiceListResponse:
    query = select(Invoice)
    count_query = select(func.count()).select_from(Invoice)
    if processing_status:
        query = query.where(Invoice.processing_status == processing_status)
        count_query = count_query.where(Invoice.processing_status == processing_status)
    if review_status:
        query = query.where(Invoice.review_status == review_status)
        count_query = count_query.where(Invoice.review_status == review_status)

    total = db.scalar(count_query) or 0
    invoices = db.scalars(
        query.order_by(Invoice.created_at.desc(), Invoice.id.desc())
        .offset(skip)
        .limit(limit)
    ).all()
    return InvoiceListResponse(items=invoices, total=total, skip=skip, limit=limit)


@router.get("/{invoice_id}", response_model=InvoiceResponse)
def get_invoice(
    invoice_id: str,
    db: Session = Depends(get_db),
) -> Invoice:
    invoice = db.get(Invoice, invoice_id)
    if invoice is None:
        raise HTTPException(status_code=404, detail="Invoice not found.")
    return invoice
