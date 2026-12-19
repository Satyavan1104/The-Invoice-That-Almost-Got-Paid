import logging
from dataclasses import dataclass
from enum import Enum
from io import BytesIO
from pathlib import Path
import warnings
from time import perf_counter

import pymupdf as fitz
from PIL import Image

from app.services.ocr import (
    OCRProcessingError,
    OCRUnavailableError,
    recognize_image,
)

logger = logging.getLogger(__name__)
OCR_RENDER_SCALE = 2


class ExtractionMethod(str, Enum):
    PDF_TEXT = "pdf_text"
    OCR = "ocr"


class ExtractionStatus(str, Enum):
    COMPLETED = "completed"
    NO_TEXT = "no_text"
    FAILED = "failed"


@dataclass(frozen=True)
class PageText:
    page_number: int
    method: ExtractionMethod
    text: str


@dataclass(frozen=True)
class DocumentExtractionResult:
    status: ExtractionStatus
    pages: tuple[PageText, ...]
    method: str | None
    error: str | None = None

    def to_payload(self) -> dict[str, object]:
        return {
            "method": self.method,
            "status": self.status.value,
            "pages": [
                {
                    "page_number": page.page_number,
                    "method": page.method.value,
                    "text": page.text,
                }
                for page in self.pages
            ],
            "error": self.error,
        }


def extract_document_text(
    document_path: Path,
    file_type: str,
) -> DocumentExtractionResult:
    started_at = perf_counter()
    try:
        result = _extract_document_text(document_path, file_type)
    except Exception as exc:
        logger.warning(
            "document_extraction duration_ms=%.2f file_type=%s outcome=failed error_type=%s",
            (perf_counter() - started_at) * 1000,
            file_type,
            type(exc).__name__,
        )
        raise
    logger.info(
        "document_extraction duration_ms=%.2f file_type=%s status=%s method=%s page_count=%d",
        (perf_counter() - started_at) * 1000,
        file_type,
        result.status.value,
        result.method or "none",
        len(result.pages),
    )
    return result


def _extract_document_text(
    document_path: Path,
    file_type: str,
) -> DocumentExtractionResult:
    if not document_path.is_file():
        return _failure("The stored document is unavailable.")

    try:
        if document_path.stat().st_size == 0:
            return _failure("The document is empty.")
        if file_type == "application/pdf":
            return _extract_pdf(document_path)
        if file_type in {"image/jpeg", "image/png"}:
            return _extract_image(document_path)
        return _failure("The document type is not supported for text extraction.")
    except (
        OSError,
        RuntimeError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        logger.info("Document text extraction failed (%s).", type(exc).__name__)
        return _failure("The document is unreadable.")


def _extract_pdf(document_path: Path) -> DocumentExtractionResult:
    with fitz.open(str(document_path)) as document:
        if document.needs_pass:
            return _failure("The PDF is encrypted and cannot be read.")
        if document.page_count == 0:
            return _failure("The PDF has no readable pages.")

        pages: list[PageText] = []
        for page_index in range(document.page_count):
            page_number = page_index + 1
            page = document.load_page(page_index)
            text_started_at = perf_counter()
            embedded_text = page.get_text("text")
            logger.info(
                "pdf_text_page duration_ms=%.2f page_number=%d has_text=%s",
                (perf_counter() - text_started_at) * 1000,
                page_number,
                bool(embedded_text.strip()),
            )
            if embedded_text.strip():
                pages.append(
                    PageText(page_number, ExtractionMethod.PDF_TEXT, embedded_text)
                )
                continue

            pages.append(PageText(page_number, ExtractionMethod.OCR, ""))
            try:
                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(OCR_RENDER_SCALE, OCR_RENDER_SCALE),
                    alpha=False,
                )
                with Image.open(BytesIO(pixmap.tobytes("png"))) as image:
                    image.load()
                    text = _recognize_page(image, page_number, "application/pdf")
                pages[-1] = PageText(
                    page_number,
                    ExtractionMethod.OCR,
                    text,
                )
            except (OCRUnavailableError, OCRProcessingError) as exc:
                return _failure(str(exc), pages)

    return _result_from_pages(pages)


def _extract_image(document_path: Path) -> DocumentExtractionResult:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(document_path) as image:
            image.load()
            try:
                text = _recognize_page(image, 1, "image")
            except (OCRUnavailableError, OCRProcessingError) as exc:
                return _failure(str(exc), [PageText(1, ExtractionMethod.OCR, "")])
    return _result_from_pages([PageText(1, ExtractionMethod.OCR, text)])


def _recognize_page(
    image: Image.Image,
    page_number: int,
    source_type: str,
) -> str:
    started_at = perf_counter()
    try:
        text = recognize_image(image)
    except (OCRUnavailableError, OCRProcessingError) as exc:
        logger.info(
            "ocr_page duration_ms=%.2f page_number=%d source_type=%s outcome=%s",
            (perf_counter() - started_at) * 1000,
            page_number,
            source_type,
            type(exc).__name__,
        )
        raise
    except Exception as exc:
        logger.info(
            "ocr_page duration_ms=%.2f page_number=%d source_type=%s outcome=error error_type=%s",
            (perf_counter() - started_at) * 1000,
            page_number,
            source_type,
            type(exc).__name__,
        )
        raise
    logger.info(
        "ocr_page duration_ms=%.2f page_number=%d source_type=%s outcome=%s",
        (perf_counter() - started_at) * 1000,
        page_number,
        source_type,
        "text" if text.strip() else "no_text",
    )
    return text


def _result_from_pages(pages: list[PageText]) -> DocumentExtractionResult:
    methods = {page.method for page in pages}
    if not any(page.text.strip() for page in pages):
        return DocumentExtractionResult(
            status=ExtractionStatus.NO_TEXT,
            pages=tuple(pages),
            method=_method_name(methods),
            error="No text could be extracted from the document.",
        )

    return DocumentExtractionResult(
        status=ExtractionStatus.COMPLETED,
        pages=tuple(pages),
        method=_method_name(methods),
    )


def _method_name(methods: set[ExtractionMethod]) -> str | None:
    if not methods:
        return None
    if len(methods) == 1:
        return next(iter(methods)).value
    return "mixed"


def _failure(
    message: str,
    pages: list[PageText] | None = None,
) -> DocumentExtractionResult:
    methods = {page.method for page in pages or []}
    return DocumentExtractionResult(
        status=ExtractionStatus.FAILED,
        pages=tuple(pages or []),
        method=_method_name(methods),
        error=message,
    )
