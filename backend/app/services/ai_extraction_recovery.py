import argparse

from app.db.session import SessionLocal
from app.services.invoice_field_extraction import (
    AIExtractionPersistenceError,
    recover_processing_attempt,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mark a known interrupted AI extraction attempt as interrupted."
    )
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument(
        "--confirm-no-active-ai-request",
        action="store_true",
        help="Confirm the backend is stopped and no extraction request is active.",
    )
    arguments = parser.parse_args()
    if not arguments.confirm_no_active_ai_request:
        parser.error(
            "Stop the backend and confirm no AI extraction request is active before recovery."
        )

    try:
        with SessionLocal() as db:
            recovered = recover_processing_attempt(db, arguments.attempt_id)
    except AIExtractionPersistenceError:
        parser.exit(1, "Could not persist the recovery status.\n")

    if not recovered:
        parser.exit(1, "No processing attempt with that ID was found.\n")
    print("The AI extraction attempt was marked interrupted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
