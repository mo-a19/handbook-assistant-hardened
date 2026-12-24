import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from demo import model_server

ADMIN = {"Authorization": "Bearer admin-password-for-tests"}
READER = {"Authorization": "Bearer reader-password-for-tests"}
HANDBOOK = (Path(__file__).parents[1] / "examples/employee-handbook.md").read_bytes()


@pytest.fixture(scope="session")
def model_url() -> Iterator[str]:
    """The stand-in AI service on a real port, so the real client is used."""
    sock = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(model_server.app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def settings(model_url: str, tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        model_base_url=model_url,
        model_api_key="the-secret-key",
        admin_password="admin-password-for-tests",
        reader_password="reader-password-for-tests",
        database=tmp_path / "test.db",
        max_file_bytes=20_000,
        questions_per_minute=5,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))
