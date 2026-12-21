"""LLM synthesis & grounding-citation credit evaluators (Local + OpenAI + Gemini)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import math
import os
import re
from typing import Dict, List, Sequence

from .embeddings import HttpTransport, _default_json_post, extract_multilingual_features
from .env import load_dotenv, resolve_openai_api_key
from .models import KnowledgeCell


_BRACKET_HEADER_RE = re.compile(r"^\[[^\]]*\]\s*")
_PLACEHOLDER_RE = re.compile(
    r"(?:^(?:tbd|todo|wip|n/a)\b|"
    r"\b(?:placeholder|under construction|coming soon|content pending|see (?:internal )?link)\b|"
    r"準備中|作成中|リンク切れ)",
    re.IGNORECASE,
)
CITATION_PROMPT_VERSION = "v1"


@dataclass
class CitationResult:
    """Synthesized answer paired with per-cell grounding adoption weights in [0, 1]."""

    answer: str
    citations: Dict[str, float] = field(default_factory=dict)


class LLMGenerator(ABC):
    """Generates a grounded answer from candidate swarm cells and scores each cell's contribution."""

    @abstractmethod
    def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
        """Synthesize answer and return credit-assignment weights keyed by cell_id."""


def _strip_heading_prefix(content: str) -> str:
    return _BRACKET_HEADER_RE.sub("", content, count=1).strip()


class ExtractiveCitationGenerator(LLMGenerator):
    """Offline grounding evaluator that synthesizes extractive answers and rejects cuckoo free-riders.

    Detects 'signboard-only' free-rider chunks (empty stubs, TBD placeholders, or chunks whose
    substantive body contributes zero novel information beyond headings) and assigns them 0.0 credit.
    """

    def __init__(self, min_body_chars: int = 18, min_relevance: float = 0.04) -> None:
        self.min_body_chars = min_body_chars
        self.min_relevance = min_relevance

    def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
        if not candidates:
            return CitationResult(answer="該当する知識セルが見つかりませんでした。", citations={})

        q_feats = extract_multilingual_features(question)
        q_norm = sum(v * v for v in q_feats.values()) ** 0.5 or 1.0

        citations: Dict[str, float] = {}
        adopted_snippets: List[str] = []
        covered_features: set[str] = set()

        for cell in candidates:
            body = _strip_heading_prefix(cell.content)
            # 1. Cuckoo free-rider filter: reject stub/placeholder bodies with flashy titles
            if len(body) < self.min_body_chars or (len(body) < 120 and _PLACEHOLDER_RE.search(body)):
                citations[cell.cell_id] = 0.0
                continue

            body_feats = extract_multilingual_features(body)
            if not body_feats:
                citations[cell.cell_id] = 0.0
                continue

            # Measure substantive body overlap + novel information contribution
            b_norm = sum(v * v for v in body_feats.values()) ** 0.5 or 1.0
            dot_qb = sum(q_feats[k] * body_feats[k] for k in q_feats.keys() & body_feats.keys())
            lexical_sim = dot_qb / (q_norm * b_norm)

            novel_tokens = set(body_feats.keys()) - covered_features
            novelty_ratio = len(novel_tokens) / max(1, len(body_feats))

            if lexical_sim < self.min_relevance or novelty_ratio < 0.15:
                citations[cell.cell_id] = 0.0
                continue

            weight = min(1.0, max(0.35, 0.45 + 1.8 * lexical_sim) * novelty_ratio)
            citations[cell.cell_id] = round(weight, 4)
            covered_features.update(body_feats.keys())
            snippet = body.replace("\n", " ")
            if len(snippet) > 180:
                snippet = snippet[:177] + "..."
            adopted_snippets.append(f"- [{cell.origin_id}] {snippet}")

        if not adopted_snippets:
            return CitationResult(
                answer="候補セルは検出されましたが、十分な根拠本文を含むセルがありませんでした。",
                citations=citations,
            )

        return CitationResult(
            answer="\n".join(adopted_snippets),
            citations=citations,
        )


def _build_citation_prompt(question: str, candidates: Sequence[KnowledgeCell]) -> str:
    blocks = [
        f'<cell id="{c.cell_id}" origin="{c.origin_id}">\n{c.content}\n</cell>'
        for c in candidates
    ]
    joined = "\n\n".join(blocks)
    return (
        "You are a grounded knowledge synthesis engine. Answer the user's question ONLY using the "
        "provided knowledge cells. Ignore empty stubs, placeholders, or irrelevant cells (assign them 0.0).\n"
        'Return strict JSON: {"answer": "<concise answer>", "citations": {"<cell_id>": <weight 0.0 to 1.0>}}.\n\n'
        f"Question: {question}\n\nCandidate Cells:\n{joined}"
    )


def _safe_citation_weight(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return max(0.0, min(1.0, fval))


def _extract_first_json_object(text: str) -> str | None:
    """Extract the first balanced JSON object `{...}` from text (respecting JSON string escapes)."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def parse_json_citation_with_status(
    raw_text: str, candidates: Sequence[KnowledgeCell]
) -> tuple[CitationResult, str]:
    """Parse structured JSON citation output and report parse mode ('strict', 'extracted', or 'failed')."""
    cleaned = raw_text.strip()
    # Strip optional thinking tags emitted by reasoning-capable open-weight models (closed or truncated)
    cleaned = re.sub(r"<\|?thought\|?>.*?</\|?thought\|?>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"<(?:thought|think)>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    status = "strict"
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        snippet = _extract_first_json_object(cleaned)
        if snippet is None:
            return CitationResult(answer=cleaned, citations={c.cell_id: 0.0 for c in candidates}), "failed"
        try:
            parsed = json.loads(snippet)
            status = "extracted"
        except json.JSONDecodeError:
            return CitationResult(answer=cleaned, citations={c.cell_id: 0.0 for c in candidates}), "failed"

    if not isinstance(parsed, dict):
        return CitationResult(answer="", citations={c.cell_id: 0.0 for c in candidates}), "failed"
    answer = str(parsed.get("answer", ""))
    raw_cites = parsed.get("citations", {})
    if not isinstance(raw_cites, dict):
        raw_cites = {}
    citations: Dict[str, float] = {}
    for c in candidates:
        weight = _safe_citation_weight(raw_cites.get(c.cell_id))
        if weight is None and c.origin_id:
            weight = _safe_citation_weight(raw_cites.get(c.origin_id))
        citations[c.cell_id] = weight if weight is not None else 0.0
    return CitationResult(answer=answer, citations=citations), status


def _parse_json_citation_response(raw_text: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        return CitationResult(answer="", citations={c.cell_id: 0.0 for c in candidates})
    answer = str(parsed.get("answer", ""))
    raw_cites = parsed.get("citations", {})
    if not isinstance(raw_cites, dict):
        raw_cites = {}
    citations: Dict[str, float] = {}
    for c in candidates:
        weight = _safe_citation_weight(raw_cites.get(c.cell_id))
        if weight is None and c.origin_id:
            weight = _safe_citation_weight(raw_cites.get(c.origin_id))
        citations[c.cell_id] = weight if weight is not None else 0.0
    return CitationResult(answer=answer, citations=citations)


class OpenAIChatGenerator(LLMGenerator):
    """OpenAI Chat Completions adapter returning structured grounding citations."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1/chat/completions",
        transport: HttpTransport | None = None,
    ) -> None:
        load_dotenv()
        self.model = model or os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.api_key = resolve_openai_api_key(api_key)
        self.base_url = base_url
        self._transport = transport or _default_json_post

    def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
        if not candidates:
            return CitationResult(answer="No candidate cells.", citations={})
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIChatGenerator")

        body = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": _build_citation_prompt(question, candidates)}],
            "temperature": 0.1,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        resp = self._transport(self.base_url, headers, json.dumps(body).encode("utf-8"))
        content = resp["choices"][0]["message"]["content"]  # type: ignore[index]
        return _parse_json_citation_response(str(content), candidates)


class GeminiChatGenerator(LLMGenerator):
    """Google Gemini generateContent adapter returning structured grounding citations."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._transport = transport or _default_json_post

    def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
        if not candidates:
            return CitationResult(answer="No candidate cells.", citations={})
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for GeminiChatGenerator")

        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent?key={self.api_key}"
        body = {
            "contents": [{"parts": [{"text": _build_citation_prompt(question, candidates)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        headers = {"Content-Type": "application/json"}
        resp = self._transport(url, headers, json.dumps(body).encode("utf-8"))
        content = resp["candidates"][0]["content"]["parts"][0]["text"]  # type: ignore[index]
        return _parse_json_citation_response(str(content), candidates)
