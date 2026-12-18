"""Heading-aware Markdown and plain-text chunker for zero-index swarm onboarding."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class TextChunk:
    """Immutable document fragment extracted from a source document."""

    chunk_id: str
    doc_id: str
    content: str
    body: str
    heading_path: str
    index: int


class MarkdownChunker:
    """Splits Markdown/text into context-preserving chunks with heading breadcrumbs."""

    def __init__(self, max_chars: int = 500, overlap_chars: int = 60) -> None:
        if max_chars < 64:
            raise ValueError("max_chars must be >= 64")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_document(self, doc_id: str, text: str) -> List[TextChunk]:
        lines = text.replace("\r\n", "\n").split("\n")
        heading_stack: List[tuple[int, str]] = []
        sections: List[tuple[str, str]] = []
        buf: List[str] = []

        def current_breadcrumb() -> str:
            return " > ".join(title for _, title in heading_stack)

        def flush_section() -> None:
            raw_body = "\n".join(buf).strip()
            buf.clear()
            if raw_body:
                sections.append((current_breadcrumb(), raw_body))

        for line in lines:
            m = _HEADING_RE.match(line)
            if m:
                flush_section()
                level = len(m.group(1))
                title = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            else:
                buf.append(line)
        flush_section()

        # Handle heading-only stub documents (e.g., empty placeholder pages)
        if not sections and heading_stack:
            sections.append((current_breadcrumb(), ""))

        chunks: List[TextChunk] = []
        chunk_idx = 0
        for breadcrumb, section_body in sections:
            pieces = self._split_body(section_body) if section_body else [""]
            for piece in pieces:
                prefix = f"[{breadcrumb}]\n" if breadcrumb else ""
                full_content = f"{prefix}{piece}".strip()
                if not full_content:
                    continue
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}::c{chunk_idx}",
                        doc_id=doc_id,
                        content=full_content,
                        body=piece.strip(),
                        heading_path=breadcrumb,
                        index=chunk_idx,
                    )
                )
                chunk_idx += 1

        return chunks

    def _split_body(self, body: str) -> List[str]:
        if len(body) <= self.max_chars:
            return [body]

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        pieces: List[str] = []
        current = ""

        for para in paragraphs:
            candidate = f"{current}\n\n{para}" if current else para
            if len(candidate) <= self.max_chars:
                current = candidate
                continue

            if current:
                pieces.append(current)
                current = ""

            if len(para) <= self.max_chars:
                current = para
            else:
                step = self.max_chars - self.overlap_chars
                for start in range(0, len(para), step):
                    window = para[start : start + self.max_chars].strip()
                    if window:
                        pieces.append(window)
                    if start + self.max_chars >= len(para):
                        break

        if current:
            pieces.append(current)
        return pieces
