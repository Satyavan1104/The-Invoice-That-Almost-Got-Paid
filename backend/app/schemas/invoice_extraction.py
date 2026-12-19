from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractedFieldStatus(StrEnum):
    PRESENT = "present"
    MISSING = "missing"
    UNCERTAIN = "uncertain"


class ExtractedField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str | None = Field(
        description=(
            "The value exactly as written in the document, without normalization, "
            "or null."
        )
    )
    status: ExtractedFieldStatus = Field(
        description="Whether the value is present, missing, or uncertain."
    )
    source_page: int | None = Field(
        default=None,
        ge=1,
        description="One-based source page number, when identifiable.",
    )
    supporting_text: str | None = Field(
        default=None,
        description="Short exact quote from the source page, when available.",
    )
    uncertainty_reason: str | None = Field(
        default=None,
        description="Brief reason when the value is uncertain.",
    )

    @model_validator(mode="after")
    def validate_value_status(self) -> "ExtractedField":
        if self.status is ExtractedFieldStatus.MISSING and self.value is not None:
            raise ValueError("A missing field must have a null value.")
        if self.status is ExtractedFieldStatus.PRESENT and self.value is None:
            raise ValueError("A present field must have a value.")
        return self

    @property
    def has_nonblank_value(self) -> bool:
        return self.value is not None and bool(self.value.strip())


class ExtractedLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: ExtractedField
    quantity: ExtractedField
    unit_price: ExtractedField
    tax_amount: ExtractedField
    line_total: ExtractedField


class InvoiceFieldExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vendor_name: ExtractedField
    invoice_number: ExtractedField
    invoice_date: ExtractedField
    due_date: ExtractedField
    currency: ExtractedField
    subtotal: ExtractedField
    total_tax: ExtractedField
    grand_total: ExtractedField
    line_items: list[ExtractedLineItem]


class AIExtractionAttemptResponse(BaseModel):
    id: str
    provider: str
    model_identifier: str
    status: str
    error_category: str | None
    provider_retry_count: int = 0
    provider_status_code: int | None = None
    created_at: datetime
    completed_at: datetime | None
    result: InvoiceFieldExtraction | None


class AIExtractionAttemptsResponse(BaseModel):
    invoice_id: str
    items: list[AIExtractionAttemptResponse]


class AIExtractionCreatedResponse(AIExtractionAttemptResponse):
    invoice_id: str
