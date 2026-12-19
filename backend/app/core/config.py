import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")


def read_gemini_api_key() -> str | None:
    value = os.getenv("GEMINI_API_KEY")
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


class Settings:
    database_url = os.getenv("DATABASE_URL", "sqlite:///./invoice_review.db")
    gemini_api_key = read_gemini_api_key()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-helium")
    gemini_timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "60000"))
    gemini_max_input_characters = int(
        os.getenv("GEMINI_MAX_INPUT_CHARACTERS", "100000")
    )
    gemini_retry_max_attempts = int(
        os.getenv("GEMINI_RETRY_MAX_ATTEMPTS", "3")
    )
    gemini_retry_initial_delay_seconds = float(
        os.getenv("GEMINI_RETRY_INITIAL_DELAY_SECONDS", "0.5")
    )
    gemini_retry_max_delay_seconds = float(
        os.getenv("GEMINI_RETRY_MAX_DELAY_SECONDS", "4")
    )
    gemini_retry_budget_seconds = float(
        os.getenv("GEMINI_RETRY_BUDGET_SECONDS", "60")
    )
    max_upload_size_bytes = int(
        os.getenv("MAX_UPLOAD_SIZE_BYTES", str(15 * 1024 * 1024))
    )
    max_upload_request_overhead_bytes = int(
        os.getenv("MAX_UPLOAD_REQUEST_OVERHEAD_BYTES", str(1024 * 1024))
    )
    upload_dir_setting = os.getenv("UPLOAD_DIR", "data/uploads")

    @property
    def upload_dir(self) -> Path:
        path = Path(self.upload_dir_setting)
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return path.resolve()

    def validate_upload_dir(self) -> Path:
        upload_dir = self.upload_dir
        frontend_dir = (BACKEND_DIR.parent / "frontend").resolve()
        try:
            upload_dir.relative_to(frontend_dir)
        except ValueError:
            return upload_dir
        raise ValueError("UPLOAD_DIR must be outside the frontend directory.")

    frontend_origins = [
        origin.strip()
        for origin in os.getenv(
            "FRONTEND_ORIGINS",
            "http://127.0.0.1:5173,http://localhost:5173",
        ).split(",")
        if origin.strip()
    ]


settings = Settings()
if settings.max_upload_size_bytes <= 0:
    raise ValueError("MAX_UPLOAD_SIZE_BYTES must be greater than zero.")
if settings.max_upload_request_overhead_bytes < 0:
    raise ValueError("MAX_UPLOAD_REQUEST_OVERHEAD_BYTES cannot be negative.")
if settings.gemini_timeout_ms <= 0:
    raise ValueError("GEMINI_TIMEOUT_MS must be greater than zero.")
if settings.gemini_max_input_characters <= 0:
    raise ValueError("GEMINI_MAX_INPUT_CHARACTERS must be greater than zero.")
if settings.gemini_retry_max_attempts < 1:
    raise ValueError("GEMINI_RETRY_MAX_ATTEMPTS must be at least one.")
if settings.gemini_retry_initial_delay_seconds < 0:
    raise ValueError("GEMINI_RETRY_INITIAL_DELAY_SECONDS cannot be negative.")
if settings.gemini_retry_max_delay_seconds < 0:
    raise ValueError("GEMINI_RETRY_MAX_DELAY_SECONDS cannot be negative.")
if settings.gemini_retry_max_delay_seconds < settings.gemini_retry_initial_delay_seconds:
    raise ValueError(
        "GEMINI_RETRY_MAX_DELAY_SECONDS cannot be less than the initial delay."
    )
if settings.gemini_retry_budget_seconds <= 0:
    raise ValueError("GEMINI_RETRY_BUDGET_SECONDS must be greater than zero.")
