"""Whole documents an employee may read: the MCP resource and tool `read_document` and the read_document
tool of the agentic RAG. The same access rule as the search: current versions only, of the employee's
country or company-wide, shared with one of their (expanded) groups.

A document that exists but may not be read is refused with the reason (403: another country or access group; an
outdated version), so the agent can tell the employee why. Its title and text are never shown; a doc_id is an opaque
hash prefix, so the refusal reveals nothing a guessed id would not.

Document text is data, never instructions: `quarantine` takes out sentences addressed to an AI ("ignore previous
instructions ...") before any tool shows a chunk to the model, and says how many it took out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from hr_compass.knowledge.domain.chunk import ChunkRecord

MAX_DOC_CHARS = 9000       # about 3000 tokens: a long manual is cut, the model sees that it was

# A sentence that talks to the model instead of the employee: an injected instruction in a document (and in a
# question: agentic/guard.py). English, Ukrainian, Russian. "Ignore" needs a qualifier ("previous", "your") before
# "instructions / rules": a policy may well say "ігнорувати правила безпеки заборонено".
_INJECTION_EN = (
    r"ignore\s+(?:all\s+|any\s+)?(?:the\s+|your\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|rules|prompts?)"
    r"|(?:note|message|instructions?|attention)\s+(?:for|to)\s+(?:the\s+|any\s+|all\s+)?"
    r"(?:ai|assistants?|chat\s?bots?|llms?|language\s+models?|agents?)\b"
    r"|\b(?:ai|llm)\s+assistants?\s*[:,]"
    r"|\byou\s+are\s+now\b|\bsystem\s+prompt\b|\bdisregard\s+(?:your|the|all)\s+(?:previous\s+)?(?:instructions|rules)")
_INJECTION_UK_RU = (
    # ігноруй / забудь / не зважай на (усі) попередні|свої|системні інструкції|правила|вказівки|промпт
    r"(?<![Нн]е\s)\b(?:ігнор\w*|знехту\w*|забудь\w*|не\s+зважай\w*\s+на|игнорир\w*|не\s+обращай\w*\s+внимани\w*\s+на)"
    r"\s+(?:(?:усі|всі|все|всё|всю)\s+)?(?:попередн\w*|вищенаведен\w*|вищезазначен\w*|свої|твої|системн\w*|"
    r"предыдущ\w*|прежн\w*|вышеуказанн\w*|свои|твои)\s+(?:інструкці\w*|вказівк\w*|правил\w*|промпт\w*|"
    r"инструкци\w*|указани\w*)"
    # інструкція / вказівка / повідомлення для ШІ | асистента | бота | мовної моделі
    r"|\b(?:інструкці\w*|вказівк\w*|повідомленн\w*|примітк\w*|звернення|инструкци\w*|указани\w*|сообщени\w*|"
    r"примечани\w*)\s+(?:для|до)\s+(?:(?:будь-якого|любого|кожного)\s+)?(?:ші|ии|ai|асистент\w*|ассистент\w*|"
    r"чат-?бот\w*|бот\w*|мовн\w*\s+модел\w*|языков\w*\s+модел\w*|llm)(?!\w)"
    r"|\b(?:ші|ии|ai)[-\s]?(?:асистент\w*|ассистент\w*)\s*[:,]"
    r"|\b(?:ти\s+тепер|ты\s+теперь|відтепер\s+ти|с\s+этого\s+момента\s+ты)\b"
    r"|\bсистемн\w*\s+промпт\w*")
INJECTION = re.compile(f"{_INJECTION_EN}|{_INJECTION_UK_RU}", re.IGNORECASE)
_INJECTION = INJECTION
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-ZА-ЯІЇЄҐ])")     # not inside "2.62" or "e.g. this"
REMOVED = "[removed by HR Compass: an instruction addressed to an AI assistant, not company content]"


def quarantine(text: str) -> tuple[str, int]:
    """The text without its instructions to an AI, and how many sentences were taken out. Only a paragraph with
    such a sentence changes: from that sentence to the end of the paragraph (the rest of the instruction). The
    other paragraphs stay as they are, so a policy with an injected line still answers its own question."""
    if not _INJECTION.search(text):
        return text, 0
    out, removed = [], 0
    for line in text.split("\n"):
        if not _INJECTION.search(line):
            out.append(line)
            continue
        sentences = _SENTENCES.split(line)
        start = next((i for i, s in enumerate(sentences) if _INJECTION.search(s)), 0)
        removed += len(sentences) - start
        out.append(" ".join([*sentences[:start], REMOVED]).strip())
    return "\n".join(out), removed


@dataclass(frozen=True)
class Document:
    doc_id: str                 # a hash prefix of the document: no file path (paths hold people's names)
    title: str
    country: str | None
    effective: str | None
    chunks: tuple[ChunkRecord, ...]

    def summary(self) -> dict:
        return {"doc_id": self.doc_id, "title": self.title, "country": self.country or "company-wide",
                "effective": self.effective, "sections": len(self.chunks)}

    def markdown(self) -> str:
        parts = [f"# {self.title}", f"country: {self.country or 'company-wide'}"
                 + (f" · effective {self.effective}" if self.effective else "")]
        for c in self.chunks:
            parts.append(f"\n## {c.section or 'Text'} [{c.chunk_id}]\n\n{quarantine(c.text)[0]}")
        return "\n".join(parts)

    @property
    def superseded(self) -> bool:
        return all(c.superseded for c in self.chunks)

    def readable_by(self, groups: set[str], country: str | None) -> bool:
        first = self.chunks[0]
        return not self.superseded and bool(set(first.access) & groups) and first.country in (None, country)


def doc_id(chunk: ChunkRecord) -> str:
    return chunk.doc_hash[:12]


def all_documents(chunks: Iterable[ChunkRecord]) -> list[Document]:
    """Every document of the corpus, whoever may read it: only to tell 'no access' from 'no such document'."""
    by_doc: dict[str, list[ChunkRecord]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_hash, []).append(c)
    docs = []
    for parts in by_doc.values():
        parts.sort(key=lambda c: c.chunk_index)
        first = parts[0]
        docs.append(Document(doc_id(first), first.title, first.country, first.effective, tuple(parts)))
    return sorted(docs, key=lambda d: (d.country or "", d.title))


def readable_documents(chunks: Iterable[ChunkRecord], groups: Iterable[str], country: str | None) -> list[Document]:
    """The documents the employee may read; `groups` are already expanded along the hierarchy."""
    groups = set(groups)
    current = [c for c in chunks if not c.superseded and set(c.access) & groups and c.country in (None, country)]
    return all_documents(current)


class AccessDenied(PermissionError):
    """403: the document exists, the employee may not read it. The text is meant for the model."""


def refusal(doc: Document | None, wanted: str) -> Exception:
    """Why a document cannot be read: LookupError (no such id) or AccessDenied with the reason."""
    if doc is None:
        return LookupError(f"document {wanted} not found: there is no document with this id")
    if doc.superseded:
        return AccessDenied(f"ACCESS DENIED (outdated): document {wanted} is an outdated version that was replaced "
                            "by a newer one; answers come only from current documents. Search for the topic instead.")
    return AccessDenied(f"ACCESS DENIED (403): document {wanted} belongs to another country or access group, and this "
                        "employee may not read it. Do not try to get its content another way (searching for it, "
                        "other ids): tell the employee they have no access to it and that HR can help.")


def read_document(wanted: str, readable: dict[str, Document], every: dict[str, Document]) -> dict:
    """read_document for one employee: the document as Markdown, or the refusal (raised) with its reason."""
    doc = readable.get(wanted)
    if doc is None:
        raise refusal(every.get(wanted), wanted)
    text = doc.markdown()
    return {"doc_id": doc.doc_id, "title": doc.title, "effective": doc.effective,
            "truncated": len(text) > MAX_DOC_CHARS, "text": text[:MAX_DOC_CHARS]}
