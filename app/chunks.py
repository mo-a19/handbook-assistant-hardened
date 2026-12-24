"""Turns Markdown and text files into pieces that are small enough to search."""

from dataclasses import dataclass
from pathlib import PurePath

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

MAX_CHARS = 1500
SUFFIXES = (".md", ".markdown", ".txt")

_by_heading = MarkdownHeaderTextSplitter(
    [("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
)
_by_size = RecursiveCharacterTextSplitter(chunk_size=MAX_CHARS, chunk_overlap=150)


class DocumentError(ValueError):
    """The file cannot be used. The text may be shown to the visitor."""


@dataclass(frozen=True)
class Chunk:
    heading: str
    text: str


def clean_name(filename: str | None) -> str:
    """The bare file name, without any folders the browser or a program sent along."""
    name = PurePath((filename or "").replace("\\", "/")).name.strip()
    if not name or name.startswith(".") or len(name) > 200 or not name.isprintable():
        raise DocumentError("Give the file a normal name.")
    if not name.lower().endswith(SUFFIXES):
        raise DocumentError(f"{name}: use a file that ends with {', '.join(SUFFIXES)}.")
    return name


def split(name: str, content: bytes) -> list[Chunk]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentError(f"{name}: save the file as UTF-8 text.") from error
    chunks = []
    for section in _by_heading.split_text(text):
        heading = " > ".join(str(value) for value in section.metadata.values())
        # A long section becomes several pieces. Each one keeps its heading, so the
        # model still knows what it is about.
        for piece in _by_size.split_text(section.page_content):
            if piece.strip():
                chunks.append(Chunk(heading or name, piece.strip()))
    if not chunks:
        raise DocumentError(f"{name}: there is no text in this file.")
    return chunks
