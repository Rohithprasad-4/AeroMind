"""PHASE 8 — reading the operational corpus off disk, and cutting it up.

The corpus is the six Markdown SOPs already in ``app/rag/documents/``. They are
not rewritten here and they are not copied anywhere: this module reads them,
parses the frontmatter they already carry (``doc_id``, ``title``, ``version``),
and splits them on their own ``##`` headings.

Heading-aware, not semantic. Every one of these documents is already organised
into numbered operational sections — "2. Response", "3. Mission handling" — and
those sections are the unit a human would quote. Splitting on them keeps an
instruction with its context and costs nothing, which is what section 5 of the
brief asks for. A section that is genuinely long is then split further with a
small overlap so no instruction lands on a boundary alone.

Chunk ids are deterministic (``doc_id#NN``), which is what makes re-running
ingestion safe: the same text produces the same id and overwrites its own
vector instead of adding a duplicate.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
SECTION_HEADING = re.compile(r"^##\s+(.*)$", re.MULTILINE)
TITLE_HEADING = re.compile(r"^#\s+(.*)$", re.MULTILINE)


class DocumentError(ValueError):
    """A document could not be read or is missing what it needs."""


class KnowledgeDocument(BaseModel):
    """One operational document, as it exists on disk."""

    doc_id: str
    title: str
    source: str = Field(description="The file name, so a citation points somewhere real.")
    version: str = ""
    body: str = ""

    @property
    def topic(self) -> str:
        """A coarse subject label, derived rather than invented.

        ``battery_sop`` -> ``battery``. The documents carry no ``topic`` field
        and the brief forbids rewriting them, so this is read off the id they
        already have instead of being added to the frontmatter.
        """
        stem = self.doc_id
        for suffix in ("_sop", "_procedures", "_operations", "_capabilities"):
            if stem.endswith(suffix):
                return stem[: -len(suffix)]
        return stem


class KnowledgeChunk(BaseModel):
    """One retrievable passage, with everything needed to cite it."""

    chunk_id: str = Field(description="Deterministic: doc_id#NN. Also the vector's id.")
    doc_id: str
    title: str
    section: str
    source: str
    topic: str
    text: str
    ordinal: int

    def to_metadata(self) -> dict[str, str]:
        """What travels with the vector.

        The text itself is included: retrieval has to return the passage, and
        a second lookup against another store to fetch it would be a second
        thing to keep in step. Everything here is knowledge — no drone, no
        battery level, no mission state ever goes into the index.
        """
        return {
            "document_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "title": self.title,
            "section": self.section,
            "source": self.source,
            "topic": self.topic,
            "text": self.text,
        }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Split a ``---`` YAML header from the body.

    Hand-parsed rather than pulling in a YAML dependency: the headers are four
    flat ``key: value`` lines and adding a parser for that would be the kind of
    unnecessary dependency section 28 warns against.
    """
    match = FRONTMATTER.match(raw)
    if not match:
        return {}, raw

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, raw[match.end() :]


def load_document(path: Path) -> KnowledgeDocument:
    """Read one document. Raises :class:`DocumentError` rather than guessing."""
    if not path.is_file():
        raise DocumentError(f"{path} does not exist.")

    raw = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)

    if not body.strip():
        raise DocumentError(f"{path.name} has no content below its frontmatter.")

    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or _first_heading(body) or path.stem.replace("_", " ").title()

    return KnowledgeDocument(
        doc_id=doc_id,
        title=title,
        source=path.name,
        version=meta.get("version", ""),
        body=body,
    )


def _first_heading(body: str) -> Optional[str]:
    match = TITLE_HEADING.search(body)
    return match.group(1).strip() if match else None


def load_documents(directory: Path | str = DOCUMENTS_DIR) -> list[KnowledgeDocument]:
    """Every Markdown document in the corpus, ordered by file name.

    Ordered so that ingestion is reproducible: the same corpus produces the
    same chunks in the same order on every run.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise DocumentError(f"{directory} is not a directory.")

    documents: list[KnowledgeDocument] = []
    for path in sorted(directory.glob("*.md")):
        try:
            documents.append(load_document(path))
        except DocumentError as exc:
            # One malformed file must not stop the other five being indexed.
            # It is logged loudly and skipped, and the ingest report counts it.
            logger.error("skipping %s: %s", path.name, exc)

    if not documents:
        raise DocumentError(f"no readable Markdown documents in {directory}.")

    logger.info("loaded %d operational documents from %s", len(documents), directory)
    return documents


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def split_sections(document: KnowledgeDocument) -> list[tuple[str, str]]:
    """The document's own ``##`` sections, as (heading, text) pairs.

    Text before the first ``##`` — the ``#`` title line and any preamble —
    becomes an "Overview" section rather than being dropped.
    """
    body = document.body
    headings = list(SECTION_HEADING.finditer(body))

    if not headings:
        return [("Overview", body.strip())]

    sections: list[tuple[str, str]] = []
    preamble = TITLE_HEADING.sub("", body[: headings[0].start()]).strip()
    if preamble:
        sections.append(("Overview", preamble))

    for index, match in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        text = body[match.end() : end].strip()
        if text:
            sections.append((match.group(1).strip(), text))

    return sections


def split_long_text(text: str, *, size: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries until each piece fits.

    Only reached for a section longer than ``size``. Paragraphs are kept whole
    where possible — cutting mid-sentence through "do not dispatch a second
    aircraft until…" is exactly the failure section 5 warns about — and
    consecutive pieces overlap by roughly ``overlap`` characters so a rule that
    spans a boundary appears in full on one side of it.
    """
    if len(text) <= size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= size or not current:
            current = candidate
            continue
        pieces.append(current)
        tail = current[-overlap:] if overlap else ""
        current = f"{tail}\n\n{paragraph}".strip() if tail else paragraph

    if current:
        pieces.append(current)
    return pieces


def chunk_document(
    document: KnowledgeDocument,
    *,
    size: int = 900,
    overlap: int = 150,
) -> list[KnowledgeChunk]:
    """Turn one document into retrievable chunks with deterministic ids.

    Each chunk's text is prefixed with the document's title, its identifier and
    its section heading. Two reasons, and both matter:

    * A passage retrieved out of context should still say what it is about.
    * Those three lines are the most topical words the document has. The
      identifier especially — ``communication failure sop`` — carries the
      vocabulary an incident is described in, which a body that says "link
      loss" throughout does not.

    Indexing a document's own title and id alongside its text is ordinary
    practice, and nothing here is invented: every word comes from the file.
    """
    if overlap >= size:
        raise DocumentError(f"chunk overlap {overlap} must be smaller than size {size}.")

    chunks: list[KnowledgeChunk] = []
    for heading, text in split_sections(document):
        for piece in split_long_text(text, size=size, overlap=overlap):
            ordinal = len(chunks)
            body = f"## {heading}\n\n{piece}" if heading != "Overview" else piece
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{document.doc_id}#{ordinal:02d}",
                    doc_id=document.doc_id,
                    title=document.title,
                    section=heading,
                    source=document.source,
                    topic=document.topic,
                    text=f"{document.title}\n[{document.doc_id.replace('_', ' ')}]\n{body}",
                    ordinal=ordinal,
                )
            )

    logger.debug("%s -> %d chunks", document.doc_id, len(chunks))
    return chunks


def chunk_documents(
    documents: Iterable[KnowledgeDocument],
    *,
    size: int = 900,
    overlap: int = 150,
) -> list[KnowledgeChunk]:
    """Chunk the whole corpus, in document order."""
    chunks: list[KnowledgeChunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, size=size, overlap=overlap))
    return chunks
