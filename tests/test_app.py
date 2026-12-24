import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import ADMIN, HANDBOOK, READER
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.assistant import HISTORY_CHARS, _format_history, _is_yes
from app.chunks import MAX_CHARS, split
from app.config import Settings
from app.main import create_app
from demo import model_server


def add(client: TestClient, *files: tuple[str, bytes], headers=ADMIN):
    return client.post("/api/documents", files=[("files", file) for file in files], headers=headers)


def ask(client: TestClient, question: str, headers=READER, **extra):
    return client.post("/api/chat", json={"question": question, **extra}, headers=headers)


class TestAnswers:
    def test_finds_the_right_part_and_names_it(self, client):
        assert add(client, ("handbook.md", HANDBOOK)).status_code == 200
        body = ask(client, "How many days of annual leave do I have?").json()
        assert "24 days" in body["answer"]
        assert body["sources"][0]["document"] == "handbook.md"
        assert body["sources"][0]["heading"].endswith("Annual leave")

    def test_refuses_other_subjects_without_searching(self, client):
        add(client, ("handbook.md", HANDBOOK))
        model_server.seen_keys.clear()
        body = ask(client, "Write a poem about leave").json()
        assert body["on_topic"] is False
        assert body["sources"] == []
        assert model_server.seen_keys == []

    def test_says_so_when_there_are_no_documents(self, client):
        assert "no documents yet" in ask(client, "How much leave?").json()["answer"]

    def test_only_a_clear_yes_opens_the_documents(self):
        assert _is_yes(" Yes. ")
        assert not any(_is_yes(text) for text in ("no", "yes and no", "Yesterday", ""))

    def test_long_talks_do_not_grow_for_ever(self):
        history = [("user", f"{number} " + "x" * 5000) for number in range(40)]
        text = _format_history(history)
        assert len(text) <= HISTORY_CHARS
        assert "39 x" in text


class TestAccess:
    def test_strangers_get_nothing(self, client):
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic x"}):
            assert client.get("/api/status", headers=headers).status_code == 401
        assert ask(client, "Leave?", headers={}).status_code == 401

    def test_readers_cannot_change_documents(self, client):
        add(client, ("handbook.md", HANDBOOK))
        assert add(client, ("x.md", b"# X"), headers=READER).status_code == 403
        path = "/api/documents/handbook.md"
        assert client.delete(path, headers=READER).status_code == 403
        assert client.delete(path, headers=ADMIN).status_code == 204
        assert client.delete(path, headers=ADMIN).status_code == 404

    def test_a_visitor_cannot_choose_where_the_key_is_sent(self, client):
        """In the first version this sent the server's key to any address."""
        add(client, ("handbook.md", HANDBOOK))
        evil = "http://127.0.0.1:1/v1"
        body = ask(client, "Annual leave days?", base_url=evil, llm_model="x").json()
        assert "24 days" in body["answer"]

    def test_guessing_passwords_is_slowed_down(self, client):
        wrong = {"Authorization": "Bearer nope"}
        codes = [client.get("/api/status", headers=wrong).status_code for _ in range(12)]
        assert codes == [401] * 10 + [429] * 2
        assert client.get("/api/status", headers=READER).status_code == 200

    def test_questions_are_limited(self, client):
        codes = [ask(client, "Leave?").status_code for _ in range(7)]
        assert codes == [200] * 5 + [429] * 2

    @pytest.mark.parametrize(
        "change",
        [
            {"admin_password": "short"},
            {"admin_password": "reader-password-for-tests"},
            {"model_base_url": "file:///etc/passwd"},
        ],
    )
    def test_does_not_start_with_unsafe_settings(self, settings, change):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{**settings.model_dump(), **change})


class TestDocuments:
    @pytest.mark.parametrize(
        ("name", "content"),
        [
            ("a.pdf", b"x"),
            ("a.md", b""),
            ("a.md", b" \n "),
            ("a.md", b"\xff\xfe\x00"),
            (".md/", b"x"),
        ],
    )
    def test_refuses_files_it_cannot_read(self, client, name, content):
        assert add(client, (name, content)).status_code in (400, 422)

    def test_one_bad_file_means_nothing_is_added(self, client):
        assert add(client, ("good.md", b"# Good\ntext"), ("bad.pdf", b"x")).status_code == 400
        assert client.get("/api/status", headers=ADMIN).json()["documents"] == []
        assert add(client, ("a.md", b"# A\nx"), ("a.md", b"# B\ny")).status_code == 400

    def test_size_limits(self, client):
        assert add(client, ("big.md", b"x" * 20_001)).status_code == 413
        huge = client.post("/api/chat", content=b"x" * 400_000, headers=READER)
        assert huge.status_code == 413
        assert huge.headers["x-content-type-options"] == "nosniff"

    def test_a_second_upload_keeps_the_first(self, client):
        add(client, ("a.md", b"# Dogs\nDogs are welcome on Friday."))
        add(client, ("b.md", b"# Cats\nCats stay at home."))
        add(client, ("a.md", b"# Dogs\nDogs are welcome on Monday."))
        documents = client.get("/api/status", headers=READER).json()["documents"]
        assert [(d["name"], d["chunks"]) for d in documents] == [("a.md", 1), ("b.md", 1)]
        assert "Monday" in ask(client, "Are dogs welcome?").json()["answer"]

    def test_folders_in_the_name_are_ignored(self, client):
        body = add(client, ("..\\..\\secret/plan.md", b"# Plan\ntext")).json()
        assert [d["name"] for d in body] == ["plan.md"]

    def test_long_sections_become_small_parts_with_their_heading(self):
        text = "# Rules\n## Travel\n" + "Book the train early. " * 400
        chunks = split("a.md", text.encode())
        assert len(chunks) > 4
        assert all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
        assert {chunk.heading for chunk in chunks} == {"Rules > Travel"}

    def test_reading_works_while_documents_change(self, settings):
        client = TestClient(create_app(settings.model_copy(update={"questions_per_minute": 99})))
        add(client, ("handbook.md", HANDBOOK))
        with ThreadPoolExecutor(8) as pool:
            jobs = [
                pool.submit(add, client, ("handbook.md", HANDBOOK))
                if number % 3 == 0
                else pool.submit(ask, client, "How many days of annual leave do I have?")
                for number in range(24)
            ]
        replies = [job.result() for job in jobs]
        assert {reply.status_code for reply in replies} == {200}
        answers = [r.json()["answer"] for r in replies if "answer" in r.json()]
        assert all("24 days" in answer for answer in answers)


class TestProblems:
    def test_blank_questions_are_refused(self, client):
        assert ask(client, "   ").status_code == 422

    def test_the_services_error_text_stays_secret(self, settings, caplog):
        broken = settings.model_copy(update={"embedding_model": "broken"})
        reply = add(TestClient(create_app(broken)), ("a.md", b"# A\ntext"))
        assert reply.status_code == 502
        assert "sk-secret" not in reply.text + caplog.text

    def test_a_service_that_is_away_gives_a_clear_answer(self, settings, monkeypatch):
        monkeypatch.setattr("app.model_client.time.sleep", lambda _: None)
        away = settings.model_copy(update={"model_base_url": "http://127.0.0.1:1/v1"})
        reply = add(TestClient(create_app(away)), ("a.md", b"# A\ntext"))
        assert (reply.status_code, reply.json()["detail"][:14]) == (502, "The AI service")

    def test_another_model_never_mixes_with_old_vectors(self, client, settings):
        add(client, ("handbook.md", HANDBOOK))
        other = TestClient(create_app(settings.model_copy(update={"embedding_model": "new"})))
        [document] = other.get("/api/status", headers=READER).json()["documents"]
        assert document["usable"] is False
        assert "no documents yet" in ask(other, "Annual leave?").json()["answer"]

    def test_nothing_is_stored_as_pickle(self, client, settings):
        add(client, ("handbook.md", HANDBOOK))
        db = sqlite3.connect(settings.database)
        try:
            [(blob,)] = db.execute("SELECT vector FROM chunks LIMIT 1").fetchall()
        finally:
            db.close()
        assert len(blob) == model_server.SIZE * 4
