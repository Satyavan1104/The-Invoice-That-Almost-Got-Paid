from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import Engine

from app.db.session import create_database_engine
from app.main import create_app


def test_health_endpoint_returns_ok(tmp_path: Path) -> None:
    database_path = tmp_path / "health-test.sqlite3"
    database_url = f"sqlite:///{database_path.as_posix()}"
    engine: Engine = create_database_engine(database_url)
    if not Path(engine.url.database).resolve().is_relative_to(tmp_path.resolve()):
        raise AssertionError("Health test must use a temporary SQLite database.")

    try:
        with TestClient(create_app(database_engine=engine)) as client:
            response = client.get("/api/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
    finally:
        engine.dispose()
        database_path.unlink(missing_ok=True)
