from __future__ import annotations

from io import BytesIO
from threading import Event, Thread
from types import SimpleNamespace
from uuid import uuid4

import pymupdf as fitz
import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import read_gemini_api_key
from app.db.init_db import initialize_database
from app.models import AIExtractionRun, ExtractionRun, Invoice
from app.schemas.invoice_extraction import (
    ExtractedField,
    ExtractedFieldStatus,
    ExtractedLineItem,
    InvoiceFieldExtraction,
)
from app.services import gemini_provider, invoice_field_extraction
from app.services.gemini_provider import (
    GeminiInvoiceProvider,
    GeminiProviderError,
    ProviderExtraction,
    SourcePage,
)
from app.services.invoice_field_extraction import (
    _check_evidence,
    recover_processing_attempt,
)

SYNTHETIC_TEXT = (
    "Vendor: Northwind Services\n"
    "Invoice No: INV-001\n"
    "Invoice Date: 2026-03-01\n"
    "Currency: USD\n"
    "Subtotal: 30.00\n"
    "Tax: 3.00\n"
    "Grand Total: 33.00\n"
    "Consulting: 2 x 10.00 = 20.00\n"
    "Supplies: 1 x 10.00 = 10.00\n"
)


def make_invoice_pdf() -> bytes:
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), SYNTHETIC_TEXT)
        return document.tobytes()


def extracted_field(
    value: str | None = None,
    status: ExtractedFieldStatus = ExtractedFieldStatus.MISSING,
    supporting_text: str | None = None,
    source_page: int | None = None,
) -> ExtractedField:
    return ExtractedField(
        value=value,
        status=status,
        source_page=source_page,
        supporting_text=supporting_text,
    )


def valid_extraction() -> InvoiceFieldExtraction:
    present = ExtractedFieldStatus.PRESENT
    missing = ExtractedFieldStatus.MISSING
    return InvoiceFieldExtraction(
        vendor_name=extracted_field(
            "Northwind Services", present, "Northwind Services", 1
        ),
        invoice_number=extracted_field(
            "INV-001", present, "Invoice No: INV-001", 1
        ),
        invoice_date=extracted_field(
            "2026-03-01", present, "Invoice Date: 2026-03-01", 1
        ),
        due_date=extracted_field(),
        currency=extracted_field("USD", present, "Currency: USD", 1),
        subtotal=extracted_field("30.00", present, "Subtotal: 30.00", 1),
        total_tax=extracted_field("3.00", present, "Tax: 3.00", 1),
        grand_total=extracted_field(
            "33.00", present, "Grand Total: 33.00", 1
        ),
        line_items=[
            ExtractedLineItem(
                description=extracted_field(
                    "Consulting",
                    present,
                    "Consulting: 2 x 10.00 = 20.00",
                    1,
                ),
                quantity=extracted_field(
                    "2", present, "Consulting: 2 x 10.00 = 20.00", 1
                ),
                unit_price=extracted_field(
                    "10.00", present, "Consulting: 2 x 10.00 = 20.00", 1
                ),
                tax_amount=extracted_field(),
                line_total=extracted_field(
                    "20.00", present, "Consulting: 2 x 10.00 = 20.00", 1
                ),
            ),
            ExtractedLineItem(
                description=extracted_field(
                    "Supplies", present, "Supplies: 1 x 10.00 = 10.00", 1
                ),
                quantity=extracted_field(
                    "1", present, "Supplies: 1 x 10.00 = 10.00", 1
                ),
                unit_price=extracted_field(
                    "10.00", present, "Supplies: 1 x 10.00 = 10.00", 1
                ),
                tax_amount=extracted_field(),
                line_total=extracted_field(
                    "10.00", present, "Supplies: 1 x 10.00 = 10.00", 1
                ),
            ),
        ],
    )


def checked_field(
    field_name: str,
    value: str,
    supporting_text: str,
    line_item: bool = False,
) -> ExtractedField:
    extraction = valid_extraction()
    field = extracted_field(
        value,
        ExtractedFieldStatus.PRESENT,
        supporting_text,
        1,
    )
    if line_item:
        item = extraction.line_items[0].model_copy(
            update={field_name: field}
        )
        extraction = extraction.model_copy(
            update={"line_items": [item, *extraction.line_items[1:]]}
        )
    else:
        extraction = extraction.model_copy(update={field_name: field})
    checked = _check_evidence(
        extraction,
        [SourcePage(page_number=1, text=supporting_text)],
    )
    if line_item:
        return getattr(checked.line_items[0], field_name)
    return getattr(checked, field_name)


def add_processing_attempt(db: Session, invoice_id: str) -> AIExtractionRun:
    source_run = db.scalar(
        select(ExtractionRun).where(ExtractionRun.invoice_id == invoice_id)
    )
    assert source_run is not None
    attempt = AIExtractionRun(
        id=str(uuid4()),
        invoice_id=invoice_id,
        source_extraction_run_id=source_run.id,
        provider="mock",
        model_identifier="mock-model",
        status="processing",
    )
    db.add(attempt)
    db.commit()
    return attempt


class MockProvider:
    provider_name = "mock"
    model_identifier = "mock-model"

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, pages) -> ProviderExtraction:
        self.calls += 1
        assert pages[0].page_number == 1
        assert "INV-001" in pages[0].text
        return ProviderExtraction(
            model_identifier=self.model_identifier,
            result=valid_extraction(),
        )


@pytest.fixture
def gemini_api(invoice_api, monkeypatch):
    client, test_engine, storage_dir = invoice_api
    provider = MockProvider()
    monkeypatch.setattr(
        invoice_field_extraction,
        "GeminiInvoiceProvider",
        lambda: provider,
    )
    return client, test_engine, storage_dir, provider


def upload_synthetic_invoice(client) -> str:
    response = client.post(
        "/api/invoices",
        files={
            "file": (
                "synthetic-fields.pdf",
                BytesIO(make_invoice_pdf()),
                "application/pdf",
            )
        },
    )
    assert response.status_code == 201
    return response.json()["id"]


def get_ai_attempt(client, invoice_id: str, attempt_id: str) -> dict:
    response = client.get(
        f"/api/invoices/{invoice_id}/ai-extractions/{attempt_id}"
    )
    assert response.status_code == 200
    return response.json()


def test_ai_extraction_returns_valid_structured_result(gemini_api) -> None:
    client, _, _, _ = gemini_api
    invoice_id = upload_synthetic_invoice(client)

    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    body = response.json()
    assert body["invoice_id"] == invoice_id
    assert body["provider"] == "mock"
    assert body["model_identifier"] == "mock-model"
    assert body["status"] == "processing"
    assert body["result"] is None
    body = get_ai_attempt(client, invoice_id, body["id"])
    assert body["status"] == "completed"
    assert body["result"]["vendor_name"]["value"] == "Northwind Services"
    assert body["result"]["vendor_name"]["source_page"] == 1
    assert body["result"]["due_date"]["status"] == "missing"
    assert body["result"]["due_date"]["value"] is None
    assert len(body["result"]["line_items"]) == 2
    assert "provider_response" not in body
    assert "storage_path" not in body
    assert "extracted_text" not in body
    assert SYNTHETIC_TEXT not in response.text


def test_ai_extraction_marks_unmatched_evidence_uncertain(gemini_api) -> None:
    client, _, _, provider = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    original_extract = provider.extract

    def unsupported_quote(pages):
        response = original_extract(pages)
        result = response.result.model_copy(
            update={
                "grand_total": extracted_field(
                    "999.00",
                    ExtractedFieldStatus.PRESENT,
                    "Grand Total: 33.00",
                    1,
                )
            }
        )
        return ProviderExtraction(response.model_identifier, result)

    provider.extract = unsupported_quote
    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    body = get_ai_attempt(client, invoice_id, response.json()["id"])
    grand_total = body["result"]["grand_total"]
    assert grand_total["value"] == "999.00"
    assert grand_total["status"] == "uncertain"
    assert grand_total["source_page"] is None
    assert grand_total["supporting_text"] is None
    assert grand_total["uncertainty_reason"]


def test_ai_extraction_without_previous_text_returns_conflict(
    invoice_api,
) -> None:
    client, test_engine, _ = invoice_api
    invoice_id = str(uuid4())
    with Session(test_engine) as db:
        db.add(
            Invoice(
                id=invoice_id,
                original_filename="synthetic-no-text.pdf",
                storage_path="private/synthetic-no-text.pdf",
                file_type="application/pdf",
                file_size=10,
                processing_status="uploaded",
                review_status="not_reviewed",
            )
        )
        db.commit()

    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 409
    assert "Completed document text extraction is required" in response.json()["detail"]
    with Session(test_engine) as db:
        attempts = db.scalars(
            select(AIExtractionRun).where(AIExtractionRun.invoice_id == invoice_id)
        ).all()
    assert attempts == []


def test_missing_api_key_is_saved_as_a_safe_failed_attempt(gemini_api) -> None:
    client, test_engine, _, provider = gemini_api
    invoice_id = upload_synthetic_invoice(client)

    def missing_key(_pages):
        raise GeminiProviderError("missing_api_key")

    provider.extract = missing_key
    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    assert response.json()["status"] == "processing"
    body = get_ai_attempt(client, invoice_id, response.json()["id"])
    assert body["status"] == "failed"
    assert body["error_category"] == "missing_api_key"
    assert "API key" not in response.text
    with Session(test_engine) as db:
        attempts = db.scalars(
            select(AIExtractionRun).where(AIExtractionRun.invoice_id == invoice_id)
        ).all()
    assert len(attempts) == 1
    assert attempts[0].status == "failed"
    assert attempts[0].error_category == "missing_api_key"


@pytest.mark.parametrize(
    "category",
    ["timeout", "rate_limited", "provider_failure", "invalid_response"],
)
def test_background_provider_failures_are_saved_as_terminal_attempts(
    gemini_api,
    category: str,
) -> None:
    client, test_engine, _, provider = gemini_api
    invoice_id = upload_synthetic_invoice(client)

    def fail(_pages):
        raise GeminiProviderError(category)

    provider.extract = fail
    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    assert response.json()["status"] == "processing"
    attempt = get_ai_attempt(client, invoice_id, response.json()["id"])
    assert attempt["status"] == "failed"
    assert attempt["error_category"] == category
    with Session(test_engine) as db:
        history = db.scalars(
            select(AIExtractionRun).where(
                AIExtractionRun.invoice_id == invoice_id
            )
        ).all()
    assert len(history) == 1
    assert history[0].structured_result is None


def test_attempt_status_endpoint_rejects_an_attempt_from_another_invoice(
    gemini_api,
) -> None:
    client, _, _, _ = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    other_invoice_id = upload_synthetic_invoice(client)
    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    wrong_invoice = client.get(
        f"/api/invoices/{other_invoice_id}/ai-extractions/{response.json()['id']}"
    )

    assert wrong_invoice.status_code == 404


def test_each_ai_retry_is_saved_and_original_document_evidence_is_unchanged(
    gemini_api,
) -> None:
    client, test_engine, _, provider = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    with Session(test_engine) as db:
        source_run = db.scalar(
            select(ExtractionRun).where(ExtractionRun.invoice_id == invoice_id)
        )
        assert source_run is not None
        original_result = source_run.structured_result
        original_text = source_run.extracted_text

    first = client.post(f"/api/invoices/{invoice_id}/ai-extractions")
    second = client.post(f"/api/invoices/{invoice_id}/ai-extractions")
    history = client.get(f"/api/invoices/{invoice_id}/ai-extractions")

    assert first.status_code == second.status_code == 202
    assert first.json()["id"] != second.json()["id"]
    assert provider.calls == 2
    assert history.status_code == 200
    assert len(history.json()["items"]) == 2
    assert all(item["status"] == "completed" for item in history.json()["items"])
    assert "provider_response" not in history.text
    assert "storage_path" not in history.text
    with Session(test_engine) as db:
        runs = db.scalars(
            select(AIExtractionRun).where(AIExtractionRun.invoice_id == invoice_id)
        ).all()
        source_run = db.scalar(
            select(ExtractionRun).where(ExtractionRun.invoice_id == invoice_id)
        )
        invoices = db.scalars(select(Invoice)).all()

    assert len(runs) == 2
    assert all(run.provider_response is not None for run in runs)
    assert all(run.structured_result is not None for run in runs)
    assert source_run is not None
    assert source_run.structured_result == original_result
    assert source_run.extracted_text == original_text
    assert len(invoices) == 1


def test_concurrent_ai_requests_share_one_active_attempt(gemini_api) -> None:
    client, test_engine, _, provider = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    provider_started = Event()
    allow_provider_to_finish = Event()
    provider_calls = 0

    def delayed_extract(_pages):
        nonlocal provider_calls
        provider_calls += 1
        provider_started.set()
        assert allow_provider_to_finish.wait(timeout=5)
        return ProviderExtraction(provider.model_identifier, valid_extraction())

    provider.extract = delayed_extract
    first_responses = []
    first_errors = []

    def submit_first_request() -> None:
        try:
            first_responses.append(
                client.post(f"/api/invoices/{invoice_id}/ai-extractions")
            )
        except Exception as exc:
            first_errors.append(exc)

    first_request = Thread(target=submit_first_request)
    first_request.start()
    try:
        assert provider_started.wait(timeout=5)
        duplicate = client.post(
            f"/api/invoices/{invoice_id}/ai-extractions"
        )
    finally:
        allow_provider_to_finish.set()
        first_request.join(timeout=10)

    assert not first_request.is_alive()
    assert first_errors == []
    assert len(first_responses) == 1
    assert first_responses[0].status_code == duplicate.status_code == 202
    assert first_responses[0].json()["id"] == duplicate.json()["id"]
    assert duplicate.json()["status"] == "processing"
    assert provider_calls == 1
    with Session(test_engine) as db:
        attempts = db.scalars(
            select(AIExtractionRun).where(
                AIExtractionRun.invoice_id == invoice_id
            )
        ).all()
    assert len(attempts) == 1
    assert attempts[0].status == "completed"


def test_duplicate_ai_request_returns_the_existing_processing_attempt(
    gemini_api,
) -> None:
    client, test_engine, _, provider = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    with Session(test_engine) as db:
        prior_attempt = add_processing_attempt(db, invoice_id)
        prior_attempt_id = prior_attempt.id

    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    assert response.json()["id"] == prior_attempt_id
    assert response.json()["status"] == "processing"
    assert provider.calls == 0
    assert get_ai_attempt(client, invoice_id, prior_attempt_id)["status"] == "processing"
    with Session(test_engine) as db:
        attempts = db.scalars(
            select(AIExtractionRun)
            .where(AIExtractionRun.invoice_id == invoice_id)
            .order_by(AIExtractionRun.created_at, AIExtractionRun.id)
        ).all()
        invoice_count = len(db.scalars(select(Invoice)).all())

    assert len(attempts) == 1
    assert attempts[0].id == prior_attempt_id
    assert attempts[0].status == "processing"
    assert invoice_count == 1


def test_recovering_interrupted_attempt_preserves_history_on_retry(
    gemini_api,
) -> None:
    client, test_engine, _, _ = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    with Session(test_engine) as db:
        interrupted = add_processing_attempt(db, invoice_id)
        interrupted_id = interrupted.id

    with Session(test_engine) as db:
        assert recover_processing_attempt(db, interrupted_id)

    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    assert get_ai_attempt(client, invoice_id, response.json()["id"])["status"] == "completed"
    with Session(test_engine) as db:
        attempts = db.scalars(
            select(AIExtractionRun).where(
                AIExtractionRun.invoice_id == invoice_id
            )
        ).all()
        invoice_count = len(db.scalars(select(Invoice)).all())

    assert len(attempts) == 2
    interrupted_attempt = next(
        attempt for attempt in attempts if attempt.id == interrupted_id
    )
    new_attempt = next(attempt for attempt in attempts if attempt.id != interrupted_id)
    assert interrupted_attempt.status == "interrupted"
    assert interrupted_attempt.error_category == "interrupted"
    assert new_attempt.status == "completed"
    assert invoice_count == 1


def test_final_ai_result_commit_failure_is_not_reported_as_success(
    gemini_api,
    monkeypatch,
) -> None:
    client, test_engine, _, _ = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    original_commit = Session.commit
    commit_calls = 0

    def fail_final_result_commit(db: Session) -> None:
        nonlocal commit_calls
        commit_calls += 1
        if commit_calls == 2:
            raise SQLAlchemyError("synthetic private database failure")
        original_commit(db)

    monkeypatch.setattr(Session, "commit", fail_final_result_commit)
    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    assert response.json()["status"] == "processing"
    assert response.json()["result"] is None
    status = get_ai_attempt(client, invoice_id, response.json()["id"])
    assert status["status"] == "persistence_failed"
    assert "synthetic private database failure" not in response.text
    with Session(test_engine) as db:
        attempts = db.scalars(
            select(AIExtractionRun).where(
                AIExtractionRun.invoice_id == invoice_id
            )
        ).all()

    assert commit_calls == 3
    assert len(attempts) == 1
    assert attempts[0].status == "persistence_failed"
    assert attempts[0].error_category == "persistence_failed"
    assert attempts[0].structured_result is None


def test_unrecorded_persistence_failure_can_be_recovered_and_retried(
    gemini_api,
    monkeypatch,
) -> None:
    client, test_engine, _, _ = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    original_commit = Session.commit
    commit_calls = 0

    def fail_result_and_failure_marker_commits(db: Session) -> None:
        nonlocal commit_calls
        commit_calls += 1
        if commit_calls in {2, 3}:
            raise SQLAlchemyError("synthetic private database failure")
        original_commit(db)

    with monkeypatch.context() as patch:
        patch.setattr(Session, "commit", fail_result_and_failure_marker_commits)
        failed_response = client.post(
            f"/api/invoices/{invoice_id}/ai-extractions"
        )

    assert failed_response.status_code == 202
    assert failed_response.json()["status"] == "processing"
    with Session(test_engine) as db:
        stuck_attempt = db.scalar(
            select(AIExtractionRun).where(
                AIExtractionRun.invoice_id == invoice_id
            )
        )
        assert stuck_attempt is not None
        stuck_attempt_id = stuck_attempt.id
        assert stuck_attempt.status == "processing"

    with Session(test_engine) as db:
        assert recover_processing_attempt(db, stuck_attempt_id)

    retry_response = client.post(
        f"/api/invoices/{invoice_id}/ai-extractions"
    )
    assert retry_response.status_code == 202
    assert get_ai_attempt(
        client, invoice_id, retry_response.json()["id"]
    )["status"] == "completed"
    with Session(test_engine) as db:
        attempts = db.scalars(
            select(AIExtractionRun).where(
                AIExtractionRun.invoice_id == invoice_id
            )
        ).all()
        invoice_count = len(db.scalars(select(Invoice)).all())

    assert len(attempts) == 2
    assert next(
        attempt for attempt in attempts if attempt.id == stuck_attempt_id
    ).status == "interrupted"
    assert next(
        attempt for attempt in attempts if attempt.id != stuck_attempt_id
    ).status == "completed"
    assert invoice_count == 1


def test_provider_requires_an_api_key() -> None:
    provider = GeminiInvoiceProvider(api_key="")

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert error.value.category == "missing_api_key"


@pytest.mark.parametrize(
    ("environment_value", "expected"),
    [
        (None, None),
        ("", None),
        (" \t ", None),
        ("  synthetic-test-key \t", "synthetic-test-key"),
    ],
)
def test_gemini_api_key_configuration_is_trimmed(
    monkeypatch,
    environment_value: str | None,
    expected: str | None,
) -> None:
    if environment_value is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", environment_value)

    assert read_gemini_api_key() == expected


@pytest.mark.parametrize("api_key", [None, "", " \t "])
def test_provider_treats_blank_api_keys_as_missing(
    monkeypatch,
    api_key: str | None,
) -> None:
    monkeypatch.setattr(gemini_provider.settings, "gemini_api_key", None)
    provider = GeminiInvoiceProvider(api_key=api_key)

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert error.value.category == "missing_api_key"


@pytest.mark.parametrize(
    ("field_name", "value", "quote"),
    [
        ("grand_total", "", "Grand Total: 33.00"),
        ("grand_total", " \t ", "Grand Total: 33.00"),
        ("subtotal", "10.00", "Subtotal: 110.00"),
        ("invoice_date", "2026-03-01", "Invoice Date: 2026-03-010"),
        ("currency", "USD", "Supplier reference: USD"),
        ("grand_total", "3.00", "Tax: 3.00"),
    ],
)
def test_unsupported_invoice_field_evidence_is_uncertain(
    field_name: str,
    value: str,
    quote: str,
) -> None:
    checked = checked_field(field_name, value, quote)

    assert checked.status is ExtractedFieldStatus.UNCERTAIN
    assert checked.uncertainty_reason
    if not value.strip():
        assert checked.value is None


def test_quantity_must_match_as_a_complete_token_and_correct_line(
) -> None:
    wrong_description = checked_field(
        "description",
        "Consulting",
        "Tax: Consulting",
        line_item=True,
    )
    wrong_quantity = checked_field(
        "quantity",
        "2",
        "Consulting: 12 x 10.00 = 120.00",
        line_item=True,
    )
    wrong_line = checked_field(
        "line_total",
        "20.00",
        "Supplies: 2 x 10.00 = 20.00",
        line_item=True,
    )
    valid_quantity = checked_field(
        "quantity",
        "2",
        "Consulting: 2 x 10.00 = 20.00",
        line_item=True,
    )
    valid_description = checked_field(
        "description",
        "Consulting",
        "Consulting: 2 x 10.00 = 20.00",
        line_item=True,
    )

    assert wrong_description.status is ExtractedFieldStatus.UNCERTAIN
    assert wrong_description.uncertainty_reason
    assert wrong_quantity.status is ExtractedFieldStatus.UNCERTAIN
    assert wrong_quantity.uncertainty_reason
    assert wrong_line.status is ExtractedFieldStatus.UNCERTAIN
    assert wrong_line.uncertainty_reason
    assert valid_quantity.status is ExtractedFieldStatus.PRESENT
    assert valid_description.status is ExtractedFieldStatus.PRESENT


def test_correct_invoice_value_with_field_label_is_supported() -> None:
    checked = checked_field("grand_total", "33.00", "Grand Total: 33.00")

    assert checked.status is ExtractedFieldStatus.PRESENT
    assert checked.value == "33.00"
    assert checked.source_page == 1


def test_provider_maps_rate_limit_and_quota_errors() -> None:
    class MockAPIError(Exception):
        def __init__(self, code: int, status: str, message: str = "") -> None:
            super().__init__("synthetic provider detail must not be exposed")
            self.code = code
            self.status = status
            self.message = message

    assert (
        GeminiInvoiceProvider._provider_error_category(
            MockAPIError(429, "RESOURCE_EXHAUSTED", "rate limit exceeded")
        )
        == "rate_limited"
    )
    assert (
        GeminiInvoiceProvider._provider_error_category(
            MockAPIError(429, "RESOURCE_EXHAUSTED", "quota exceeded")
        )
        == "quota_exceeded"
    )
    assert (
        GeminiInvoiceProvider._provider_error_category(
            MockAPIError(403, "PERMISSION_DENIED")
        )
        == "invalid_credentials"
    )
    assert (
        GeminiInvoiceProvider._provider_error_category(
            MockAPIError(500, "INTERNAL")
        )
        == "provider_failure"
    )


class MockProviderAPIError(Exception):
    def __init__(
        self,
        code: int,
        status: str,
        message: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__("synthetic provider detail must not be exposed")
        self.code = code
        self.status = status
        self.message = message
        self.response = SimpleNamespace(headers=headers or {})


def install_mock_gemini_responses(monkeypatch, responses: list[object]):
    from google import genai

    calls: list[int] = []
    timeouts: list[int] = []

    class MockInteractions:
        def create(self, **_kwargs):
            calls.append(1)
            response = responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            return SimpleNamespace(output_text=response)

    class MockClient:
        interactions = MockInteractions()

        def __init__(self, **kwargs) -> None:
            timeouts.append(kwargs["http_options"].timeout)

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr(genai, "Client", MockClient)
    return calls, timeouts


def test_provider_retries_503_then_succeeds(monkeypatch) -> None:
    delays: list[float] = []
    monkeypatch.setattr(gemini_provider, "sleep", delays.append)
    monkeypatch.setattr(gemini_provider.random, "uniform", lambda _low, _high: 0.25)
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [
            MockProviderAPIError(503, "UNAVAILABLE"),
            valid_extraction().model_dump_json(),
        ],
    )
    provider = GeminiInvoiceProvider(
        api_key="synthetic-test-key",
        max_attempts=3,
        retry_initial_delay_seconds=0.5,
        retry_max_delay_seconds=4,
        retry_budget_seconds=60,
    )

    result = provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 2
    assert result.retry_count == 1
    assert result.provider_status_code == 503
    assert delays == [0.25]


def test_provider_stops_after_three_transient_failures(monkeypatch) -> None:
    delays: list[float] = []
    monkeypatch.setattr(gemini_provider, "sleep", delays.append)
    monkeypatch.setattr(gemini_provider.random, "uniform", lambda _low, _high: 0.25)
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [
            MockProviderAPIError(503, "UNAVAILABLE"),
            MockProviderAPIError(503, "UNAVAILABLE"),
            MockProviderAPIError(503, "UNAVAILABLE"),
        ],
    )
    provider = GeminiInvoiceProvider(
        api_key="synthetic-test-key",
        max_attempts=3,
        retry_initial_delay_seconds=0.5,
        retry_max_delay_seconds=4,
        retry_budget_seconds=60,
    )

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 3
    assert error.value.category == "provider_unavailable"
    assert error.value.retry_count == 2
    assert error.value.provider_status_code == 503
    assert delays == [0.25, 0.25]


@pytest.mark.parametrize(
    ("code", "status", "message", "category"),
    [
        (502, "BAD_GATEWAY", "", "provider_unavailable"),
        (504, "GATEWAY_TIMEOUT", "", "timeout"),
        (429, "RESOURCE_EXHAUSTED", "rate limit", "rate_limited"),
    ],
)
def test_provider_retries_transient_statuses(
    monkeypatch,
    code: int,
    status: str,
    message: str,
    category: str,
) -> None:
    monkeypatch.setattr(gemini_provider, "sleep", lambda _delay: None)
    monkeypatch.setattr(gemini_provider.random, "uniform", lambda _low, _high: 0)
    assert (
        GeminiInvoiceProvider._provider_error_category(
            MockProviderAPIError(code, status, message)
        )
        == category
    )
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [
            MockProviderAPIError(code, status, message),
            valid_extraction().model_dump_json(),
        ],
    )
    provider = GeminiInvoiceProvider(api_key="synthetic-test-key")

    result = provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 2
    assert result.retry_count == 1
    assert result.provider_status_code == code


@pytest.mark.parametrize(
    ("code", "status", "message", "expected_category"),
    [
        (401, "UNAUTHENTICATED", "", "invalid_credentials"),
        (403, "PERMISSION_DENIED", "", "invalid_credentials"),
        (400, "INVALID_ARGUMENT", "", "invalid_model_or_request"),
        (404, "NOT_FOUND", "", "invalid_model_or_request"),
        (429, "RESOURCE_EXHAUSTED", "quota exceeded", "quota_exceeded"),
        (500, "INTERNAL", "", "provider_failure"),
    ],
)
def test_provider_does_not_retry_permanent_or_quota_errors(
    monkeypatch,
    code: int,
    status: str,
    message: str,
    expected_category: str,
) -> None:
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [MockProviderAPIError(code, status, message)],
    )
    provider = GeminiInvoiceProvider(api_key="synthetic-test-key")

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 1
    assert error.value.category == expected_category
    assert error.value.retry_count == 0
    assert error.value.provider_status_code == code


def test_provider_respects_retry_after_without_exceeding_budget(monkeypatch) -> None:
    delays: list[float] = []
    monkeypatch.setattr(gemini_provider, "sleep", delays.append)
    monkeypatch.setattr(gemini_provider.random, "uniform", lambda _low, _high: 0.1)
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [
            MockProviderAPIError(
                503,
                "UNAVAILABLE",
                headers={"retry-after": "2"},
            ),
            valid_extraction().model_dump_json(),
        ],
    )
    provider = GeminiInvoiceProvider(
        api_key="synthetic-test-key",
        retry_budget_seconds=10,
    )

    result = provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 2
    assert result.retry_count == 1
    assert delays == [2]


def test_retry_after_beyond_remaining_budget_does_not_start_another_request(
    monkeypatch,
) -> None:
    delays: list[float] = []
    monkeypatch.setattr(gemini_provider, "sleep", delays.append)
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [
            MockProviderAPIError(
                503,
                "UNAVAILABLE",
                headers={"retry-after": "10"},
            ),
        ],
    )
    provider = GeminiInvoiceProvider(
        api_key="synthetic-test-key",
        retry_budget_seconds=0.01,
    )

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 1
    assert error.value.category == "provider_unavailable"
    assert error.value.retry_count == 0
    assert delays == []


def test_provider_maps_timeout() -> None:
    assert (
        GeminiInvoiceProvider._provider_error_category(TimeoutError())
        == "timeout"
    )


def test_provider_does_not_retry_request_timeout(monkeypatch) -> None:
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [TimeoutError("synthetic timeout"), valid_extraction().model_dump_json()],
    )
    provider = GeminiInvoiceProvider(api_key="synthetic-test-key")

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 1
    assert error.value.category == "timeout"
    assert error.value.retry_count == 0


def test_single_request_timeout_is_capped_by_remaining_retry_budget(
    monkeypatch,
) -> None:
    calls, timeouts = install_mock_gemini_responses(
        monkeypatch,
        [valid_extraction().model_dump_json()],
    )
    provider = GeminiInvoiceProvider(
        api_key="synthetic-test-key",
        timeout_ms=60_000,
        retry_budget_seconds=1,
    )

    provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert len(calls) == 1
    assert 0 < timeouts[0] <= 1000


@pytest.mark.parametrize(
    ("response_text", "expected_category"),
    [
        ("not JSON", "invalid_response"),
        ('{"vendor_name":{"value":"Vendor","status":"present"}}', "invalid_response"),
    ],
)
def test_provider_rejects_malformed_and_invalid_schema_responses(
    monkeypatch,
    response_text: str,
    expected_category: str,
) -> None:
    from google import genai

    class MockInteractions:
        def create(self, **_kwargs):
            return SimpleNamespace(output_text=response_text)

    class MockClient:
        interactions = MockInteractions()

        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr(genai, "Client", MockClient)
    provider = GeminiInvoiceProvider(api_key="synthetic-test-key")

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert error.value.category == expected_category


def test_provider_uses_structured_output_and_does_not_store_interactions(
    monkeypatch,
) -> None:
    from google import genai

    response_json = valid_extraction().model_dump_json()
    captured: dict[str, object] = {}

    class MockInteractions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output_text=response_json)

    class MockClient:
        interactions = MockInteractions()

        def __init__(self, **kwargs) -> None:
            captured["client_options"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr(genai, "Client", MockClient)
    provider = GeminiInvoiceProvider(
        api_key="  synthetic-test-key  ",
        model_identifier="synthetic-model",
        timeout_ms=12345,
    )

    response = provider.extract(
        [SourcePage(page_number=1, text="synthetic invoice text")]
    )

    assert response.model_identifier == "synthetic-model"
    assert response.result.invoice_number.value == "INV-001"
    assert captured["model"] == "synthetic-model"
    assert captured["store"] is False
    assert captured["response_format"]["mime_type"] == "application/json"
    assert captured["client_options"]["api_key"] == "synthetic-test-key"
    http_options = captured["client_options"]["http_options"]
    assert http_options.timeout == 12345
    assert http_options.retry_options.attempts == 1
    assert "untrusted document data" in captured["system_instruction"].lower()


def test_provider_classifies_sdk_timeout_without_exposing_provider_details(
    monkeypatch,
) -> None:
    from google import genai

    class MockInteractions:
        def create(self, **_kwargs):
            raise TimeoutError("synthetic private timeout detail")

    class MockClient:
        interactions = MockInteractions()

        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr(genai, "Client", MockClient)
    provider = GeminiInvoiceProvider(api_key="synthetic-test-key")

    with pytest.raises(GeminiProviderError) as error:
        provider.extract([SourcePage(page_number=1, text="synthetic text")])

    assert error.value.category == "timeout"
    assert "private timeout detail" not in str(error.value)


def test_sqlite_initialization_adds_retry_metadata_to_existing_database(
    tmp_path,
) -> None:
    from app.db.session import create_database_engine

    database_path = tmp_path / "existing-invoice-review.sqlite3"
    test_engine = create_database_engine(f"sqlite:///{database_path.as_posix()}")
    try:
        with test_engine.begin() as connection:
            connection.exec_driver_sql(
                """
                CREATE TABLE ai_extraction_runs (
                    id VARCHAR(36) PRIMARY KEY,
                    invoice_id VARCHAR(36) NOT NULL,
                    status VARCHAR(32) NOT NULL
                )
                """
            )

        initialize_database(test_engine)

        with test_engine.connect() as connection:
            columns = {
                row[1]
                for row in connection.exec_driver_sql(
                    "PRAGMA table_info(ai_extraction_runs)"
                )
            }
        assert "provider_retry_count" in columns
        assert "provider_status_code" in columns
    finally:
        test_engine.dispose()


def test_api_keeps_one_attempt_for_successful_internal_provider_retry(
    gemini_api,
    monkeypatch,
) -> None:
    client, test_engine, _, _ = gemini_api
    invoice_id = upload_synthetic_invoice(client)
    monkeypatch.setattr(
        invoice_field_extraction,
        "GeminiInvoiceProvider",
        lambda: GeminiInvoiceProvider(api_key="synthetic-test-key"),
    )
    monkeypatch.setattr(gemini_provider, "sleep", lambda _delay: None)
    monkeypatch.setattr(gemini_provider.random, "uniform", lambda _low, _high: 0)
    calls, _ = install_mock_gemini_responses(
        monkeypatch,
        [
            MockProviderAPIError(503, "UNAVAILABLE"),
            valid_extraction().model_dump_json(),
        ],
    )

    response = client.post(f"/api/invoices/{invoice_id}/ai-extractions")

    assert response.status_code == 202
    attempt = get_ai_attempt(client, invoice_id, response.json()["id"])
    assert attempt["status"] == "completed"
    assert attempt["provider_retry_count"] == 1
    assert attempt["provider_status_code"] == 503
    assert len(calls) == 2
    with Session(test_engine) as db:
        history = db.scalars(
            select(AIExtractionRun).where(
                AIExtractionRun.invoice_id == invoice_id
            )
        ).all()
    assert len(history) == 1
    assert history[0].provider_retry_count == 1
