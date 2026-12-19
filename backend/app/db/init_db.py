from sqlalchemy.engine import Engine

from app.db.base import Base
from app.db.session import engine
from app.models import (
    AIExtractionRun,
    AuditEvent,
    ExtractionRun,
    FieldEvidence,
    Invoice,
    LineItem,
    ValidationRun,
)


def initialize_database(database_engine: Engine = engine) -> None:
    Base.metadata.create_all(bind=database_engine)
    if database_engine.dialect.name == "sqlite":
        with database_engine.begin() as connection:
            ai_attempt_columns = {
                row[1]
                for row in connection.exec_driver_sql(
                    "PRAGMA table_info(ai_extraction_runs)"
                )
            }
            if "provider_retry_count" not in ai_attempt_columns:
                connection.exec_driver_sql(
                    """
                    ALTER TABLE ai_extraction_runs
                    ADD COLUMN provider_retry_count INTEGER NOT NULL DEFAULT 0
                    """
                )
            if "provider_status_code" not in ai_attempt_columns:
                connection.exec_driver_sql(
                    """
                    ALTER TABLE ai_extraction_runs
                    ADD COLUMN provider_status_code INTEGER
                    """
                )
            connection.exec_driver_sql(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                uq_ai_extraction_runs_active_invoice
                ON ai_extraction_runs (invoice_id)
                WHERE status = 'processing'
                """
            )
            connection.exec_driver_sql(
                """
                CREATE TRIGGER IF NOT EXISTS preserve_invoice_audit_history
                BEFORE DELETE ON invoices
                WHEN EXISTS (
                    SELECT 1 FROM audit_events
                    WHERE audit_events.invoice_id = OLD.id
                )
                BEGIN
                    SELECT RAISE(ABORT, 'invoice audit history must be retained');
                END
                """
            )


if __name__ == "__main__":
    initialize_database()
    print("Database initialized.")
