from datetime import datetime

from pydantic import BaseModel, ConfigDict


class InvoiceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    file_type: str
    file_size: int
    processing_status: str
    review_status: str
    vendor_name: str | None
    invoice_number: str | None
    currency: str | None
    created_at: datetime
    updated_at: datetime


class InvoiceListResponse(BaseModel):
    items: list[InvoiceResponse]
    total: int
    skip: int
    limit: int


class UploadInfoResponse(BaseModel):
    max_upload_size_bytes: int
    accepted_file_types: list[str]


class ExtractionAttemptResponse(BaseModel):
    invoice_id: str
    attempt_number: int
    extraction_status: str
    processing_status: str
