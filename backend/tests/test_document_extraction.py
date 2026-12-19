from io import BytesIO
from pathlib import Path

import pymupdf as fitz
from PIL import Image
import pytest
import pytesseract

from app.services import document_extraction, ocr
from app.services.document_extraction import (
    ExtractionStatus,
    extract_document_text,
)
from app.services.ocr import OCRProcessingError, OCRUnavailableError


def make_text_pdf(path: Path, page_texts: list[str]) -> None:
    with fitz.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        document.save(path)


def make_image_bytes(format_name: str) -> bytes:
    output = BytesIO()
    Image.new("RGB", (16, 16), color=(40, 90, 130)).save(
        output, format=format_name
    )
    return output.getvalue()


def make_scanned_pdf(path: Path, page_count: int = 1) -> None:
    image_bytes = make_image_bytes("PNG")
    with fitz.open() as document:
        for _ in range(page_count):
            page = document.new_page(width=100, height=100)
            page.insert_image(page.rect, stream=image_bytes)
        document.save(path)


def make_mixed_pdf(path: Path) -> None:
    image_bytes = make_image_bytes("PNG")
    with fitz.open() as document:
        text_page = document.new_page()
        text_page.insert_text((72, 72), "Synthetic embedded page")
        scanned_page = document.new_page(width=100, height=100)
        scanned_page.insert_image(scanned_page.rect, stream=image_bytes)
        document.save(path)


def test_extracts_text_from_pdf_page(tmp_path: Path) -> None:
    path = tmp_path / "synthetic-text.pdf"
    make_text_pdf(path, ["Synthetic page one text"])
    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.COMPLETED
    assert result.method == "pdf_text"
    assert result.pages[0].page_number == 1
    assert result.pages[0].text.strip() == "Synthetic page one text"


def test_extracts_multiple_pdf_pages_with_one_based_page_numbers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-multi-page.pdf"
    make_text_pdf(path, ["Synthetic first page", "Synthetic second page"])
    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.COMPLETED
    assert [page.page_number for page in result.pages] == [1, 2]
    assert [page.text.strip() for page in result.pages] == [
        "Synthetic first page",
        "Synthetic second page",
    ]


def test_ocr_is_skipped_for_pdf_pages_with_embedded_text(monkeypatch, tmp_path) -> None:
    path = tmp_path / "embedded.pdf"
    make_text_pdf(path, ["Synthetic embedded text"])

    def unexpected_ocr(_image: Image.Image) -> str:
        raise AssertionError("OCR should not run when embedded text is usable.")

    monkeypatch.setattr(document_extraction, "recognize_image", unexpected_ocr)
    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.COMPLETED
    assert result.method == "pdf_text"


def test_ocr_processes_each_scanned_pdf_page(monkeypatch, tmp_path) -> None:
    path = tmp_path / "synthetic-scanned.pdf"
    make_scanned_pdf(path, page_count=2)
    recognized = iter(["Synthetic OCR page one", "Synthetic OCR page two"])
    calls: list[tuple[int, int]] = []

    def mock_ocr(image: Image.Image) -> str:
        calls.append(image.size)
        return next(recognized)

    monkeypatch.setattr(document_extraction, "recognize_image", mock_ocr)
    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.COMPLETED
    assert result.method == "ocr"
    assert [page.page_number for page in result.pages] == [1, 2]
    assert [page.text for page in result.pages] == [
        "Synthetic OCR page one",
        "Synthetic OCR page two",
    ]
    assert len(calls) == 2


def test_mixed_pdf_uses_embedded_text_and_ocr_only_for_scanned_pages(
    monkeypatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-mixed.pdf"
    make_mixed_pdf(path)
    calls: list[tuple[int, int]] = []

    def mock_ocr(image: Image.Image) -> str:
        calls.append(image.size)
        return "Synthetic scanned page"

    monkeypatch.setattr(document_extraction, "recognize_image", mock_ocr)
    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.COMPLETED
    assert result.method == "mixed"
    assert [page.page_number for page in result.pages] == [1, 2]
    assert [page.method.value for page in result.pages] == ["pdf_text", "ocr"]
    assert result.pages[0].text.strip() == "Synthetic embedded page"
    assert result.pages[1].text == "Synthetic scanned page"
    assert len(calls) == 1


def test_later_pdf_page_ocr_failure_preserves_earlier_page_evidence(
    monkeypatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-failing-pages.pdf"
    make_scanned_pdf(path, page_count=3)
    calls = 0

    def fail_on_second_page(_image: Image.Image) -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OCRProcessingError("Synthetic OCR failure")
        return "Synthetic first page text"

    monkeypatch.setattr(
        document_extraction, "recognize_image", fail_on_second_page
    )
    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.FAILED
    assert result.error == "Synthetic OCR failure"
    assert [page.page_number for page in result.pages] == [1, 2]
    assert result.pages[0].text == "Synthetic first page text"
    assert result.pages[1].text == ""
    assert calls == 2


def test_rendered_pdf_image_closes_when_ocr_raises(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "synthetic-rendered-page.pdf"
    make_scanned_pdf(path)
    images: list[Image.Image] = []

    def fail_ocr(image: Image.Image) -> str:
        images.append(image)
        raise OCRProcessingError("Synthetic OCR failure")

    monkeypatch.setattr(document_extraction, "recognize_image", fail_ocr)
    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.FAILED
    assert len(images) == 1
    assert images[0].fp is None


@pytest.mark.parametrize(
    ("extension", "format_name", "file_type"),
    [
        (".jpg", "JPEG", "image/jpeg"),
        (".png", "PNG", "image/png"),
    ],
)
def test_ocr_extracts_jpg_and_png(
    extension: str,
    format_name: str,
    file_type: str,
    monkeypatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / f"synthetic{extension}"
    path.write_bytes(make_image_bytes(format_name))
    monkeypatch.setattr(
        document_extraction, "recognize_image", lambda _image: "Synthetic image OCR"
    )

    result = extract_document_text(path, file_type)

    assert result.status is ExtractionStatus.COMPLETED
    assert result.method == "ocr"
    assert result.pages[0].page_number == 1
    assert result.pages[0].text == "Synthetic image OCR"


def test_empty_pdf_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")

    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.FAILED
    assert result.error == "The document is empty."


def test_valid_blank_pdf_reports_no_text(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    make_text_pdf(path, [""])
    monkeypatch.setattr(document_extraction, "recognize_image", lambda _image: "")

    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.NO_TEXT
    assert result.method == "ocr"
    assert result.error == "No text could be extracted from the document."


def test_corrupt_pdf_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"%PDF-1.7\nsynthetic corrupt data")

    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.FAILED
    assert result.error == "The document is unreadable."


def test_unreadable_image_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic corrupt image")

    result = extract_document_text(path, "image/png")

    assert result.status is ExtractionStatus.FAILED
    assert result.error == "The document is unreadable."


def test_encrypted_pdf_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "encrypted.pdf"
    with fitz.open() as document:
        document.new_page()
        document.save(
            path,
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="synthetic-owner",
            user_pw="synthetic-user",
        )

    result = extract_document_text(path, "application/pdf")

    assert result.status is ExtractionStatus.FAILED
    assert result.error == "The PDF is encrypted and cannot be read."


def test_missing_tesseract_is_reported(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "synthetic.png"
    path.write_bytes(make_image_bytes("PNG"))

    def missing_tesseract(_image: Image.Image) -> str:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(ocr.pytesseract, "image_to_string", missing_tesseract)
    result = extract_document_text(path, "image/png")

    assert result.status is ExtractionStatus.FAILED
    assert "Tesseract is not installed" in (result.error or "")


def test_ocr_failure_is_not_reported_as_success(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "synthetic.jpg"
    path.write_bytes(make_image_bytes("JPEG"))

    def failed_ocr(_image: Image.Image) -> str:
        raise pytesseract.TesseractError(1, "synthetic OCR failure")

    monkeypatch.setattr(ocr.pytesseract, "image_to_string", failed_ocr)
    result = extract_document_text(path, "image/jpeg")

    assert result.status is ExtractionStatus.FAILED
    assert result.error == "Tesseract could not process the document image."


def test_unsupported_document_type_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.txt"
    path.write_text("Synthetic unsupported document", encoding="utf-8")

    result = extract_document_text(path, "text/plain")

    assert result.status is ExtractionStatus.FAILED
    assert result.error == "The document type is not supported for text extraction."


def test_ocr_adapter_translates_missing_executable(monkeypatch) -> None:
    def missing_tesseract(_image: Image.Image) -> str:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(ocr.pytesseract, "image_to_string", missing_tesseract)
    with pytest.raises(OCRUnavailableError, match="Tesseract is not installed"):
        ocr.recognize_image(Image.new("RGB", (2, 2)))


def test_ocr_adapter_translates_engine_failure(monkeypatch) -> None:
    def failed_ocr(_image: Image.Image) -> str:
        raise pytesseract.TesseractError(1, "synthetic OCR failure")

    monkeypatch.setattr(ocr.pytesseract, "image_to_string", failed_ocr)
    with pytest.raises(OCRProcessingError, match="could not process"):
        ocr.recognize_image(Image.new("RGB", (2, 2)))
