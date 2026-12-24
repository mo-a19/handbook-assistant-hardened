"""The web app. Start it with: uvicorn --factory app.main:create_app"""

from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from app.assistant import Assistant
from app.chunks import DocumentError, clean_name, split
from app.config import Settings
from app.model_client import ModelError
from app.security import Guard, Limiter, Role, role_of
from app.store import DocumentInfo, Store

STATIC = Path(__file__).parent / "static"

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Content = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: Content


class ChatRequest(BaseModel):
    question: Question
    history: list[Turn] = Field(default_factory=list, max_length=40)


class Source(BaseModel):
    document: str
    heading: str
    preview: str


class ChatResponse(BaseModel):
    answer: str
    on_topic: bool
    sources: list[Source]


class Status(BaseModel):
    role: Role
    documents: list[DocumentInfo]


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()  # type: ignore[call-arg]  # Values come from the environment.
    store = Store(config.database)
    assistant = Assistant(config, store)
    questions = Limiter(config.questions_per_minute)
    wrong_passwords = Limiter(10)

    app = FastAPI(title="Handbook assistant", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(Guard, max_bytes=config.max_files * config.max_file_bytes + 100_000)

    def signed_in(request: Request, authorization: Annotated[str | None, Header()] = None) -> Role:
        role = role_of(authorization, config)
        if role:
            return role
        address = request.client.host if request.client else "unknown"
        if not wrong_passwords.allow(address):
            raise HTTPException(429, "Too many wrong passwords. Wait a minute.")
        raise HTTPException(401, "The password is wrong.", {"WWW-Authenticate": "Bearer"})

    SignedIn = Annotated[Role, Depends(signed_in)]

    def admin(role: SignedIn) -> None:
        if role != "admin":
            raise HTTPException(403, "Only an administrator can change documents.")

    ai_failed = HTTPException(502, "The AI service did not answer. Please try again.")

    @app.get("/health")
    def health() -> dict[str, str]:
        store.documents(config.embedding_model)
        return {"status": "ok"}

    @app.get("/api/status")
    def status(role: SignedIn) -> Status:
        return Status(role=role, documents=store.documents(config.embedding_model))

    @app.post("/api/documents", dependencies=[Depends(admin)])
    def add_documents(files: Annotated[list[UploadFile], File()]) -> list[DocumentInfo]:
        if len(files) > config.max_files:
            raise HTTPException(400, f"Add at most {config.max_files} files at once.")
        ready = {}
        try:
            # Check every file before the first one is sent to the AI service.
            for file in files:
                name = clean_name(file.filename)
                content = file.file.read(config.max_file_bytes + 1)
                if len(content) > config.max_file_bytes:
                    raise HTTPException(413, f"{name} is too large.")
                if name in ready:
                    raise DocumentError(f"{name} is there twice.")
                ready[name] = split(name, content)
            for name, chunks in ready.items():
                assistant.add(name, chunks)
        except DocumentError as error:
            raise HTTPException(400, str(error)) from error
        except ModelError as error:
            raise ai_failed from error
        return store.documents(config.embedding_model)

    @app.delete("/api/documents/{name}", status_code=204, dependencies=[Depends(admin)])
    def delete_document(name: str) -> None:
        if not store.delete(name):
            raise HTTPException(404, "This document does not exist.")

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request, role: SignedIn) -> ChatResponse:
        address = request.client.host if request.client else "unknown"
        if not questions.allow(f"{role}:{address}"):
            raise HTTPException(429, "Too many questions. Wait a minute.")
        try:
            answer = assistant.answer(
                body.question, [(turn.role, turn.content) for turn in body.history]
            )
        except ModelError as error:
            raise ai_failed from error
        return ChatResponse(
            answer=answer.text,
            on_topic=answer.on_topic,
            sources=[
                Source(document=s.document, heading=s.heading, preview=s.text[:200])
                for s in answer.sources
            ],
        )

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
