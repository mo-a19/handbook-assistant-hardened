"""Documents and their vectors in one SQLite file.

The old version kept them in a pickle file. Opening a pickle file runs any code in it.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.chunks import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    name TEXT PRIMARY KEY, model TEXT NOT NULL,
    added_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE TABLE IF NOT EXISTS chunks (
    document TEXT NOT NULL REFERENCES documents(name) ON DELETE CASCADE,
    position INTEGER NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL,
    vector BLOB NOT NULL, PRIMARY KEY (document, position)
);
"""


@dataclass(frozen=True)
class Found:
    document: str
    heading: str
    text: str


@dataclass(frozen=True)
class DocumentInfo:
    name: str
    chunks: int
    added_at: str
    usable: bool


class Store:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:  # All or nothing: a reader never sees half a document.
                yield db
        finally:
            db.close()

    def save(self, name: str, model: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Adds a document, or replaces the one with the same name."""
        rows = [
            (name, position, chunk.heading, chunk.text, _unit(vector).tobytes())
            for position, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        with self._open() as db:
            db.execute("DELETE FROM documents WHERE name = ?", (name,))
            db.execute("INSERT INTO documents (name, model) VALUES (?, ?)", (name, model))
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)", rows)

    def delete(self, name: str) -> bool:
        with self._open() as db:
            return db.execute("DELETE FROM documents WHERE name = ?", (name,)).rowcount > 0

    def documents(self, model: str) -> list[DocumentInfo]:
        with self._open() as db:
            rows = db.execute(
                "SELECT name, count(position), added_at, model = ? FROM documents "
                "LEFT JOIN chunks ON document = name GROUP BY name ORDER BY name",
                (model,),
            ).fetchall()
        return [DocumentInfo(name, count, added, bool(ok)) for name, count, added, ok in rows]

    def search(self, model: str, vector: list[float], limit: int) -> list[Found]:
        """The pieces closest in meaning. Vectors of another model cannot be compared."""
        with self._open() as db:
            rows = db.execute(
                "SELECT document, heading, text, vector FROM chunks "
                "JOIN documents ON name = document WHERE model = ? ORDER BY document, position",
                (model,),
            ).fetchall()
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(row[3], dtype=np.float32) for row in rows])
        scores = matrix @ _unit(vector)
        best = np.argsort(-scores, kind="stable")[:limit]
        return [Found(*rows[index][:3]) for index in best]


def _unit(vector: list[float]) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    array = np.asarray(vector, dtype=np.float32)
    length = float(np.linalg.norm(array))
    return array / length if length else array
