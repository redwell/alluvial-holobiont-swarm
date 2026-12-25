"""Public retrieval dataset loaders (BEIR/SciFact & Japanese JQaRA) with atomic disk caching."""

from __future__ import annotations

from dataclasses import dataclass, field
import html
import json
import os
from pathlib import Path
import tempfile
import urllib.parse
import urllib.request
import zipfile
from typing import Dict, List, Sequence

import numpy as np


_BEIR_SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
_HF_JQARA_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_HF_HOTPOTQA_DATASET = "hotpotqa/hotpot_qa"
_HF_LONGMEMEVAL_S_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
)


@dataclass
class RetrievalDataset:
    """Standardized retrieval benchmark container (corpus, queries, graded qrels, optional per-query pools)."""

    name: str
    language: str
    corpus: Dict[str, str]
    queries: Dict[str, str]
    qrels: Dict[str, Dict[str, int]]
    candidate_pools: Dict[str, List[str]] = field(default_factory=dict)
    question_types: Dict[str, str] = field(default_factory=dict)
    answers: Dict[str, str] = field(default_factory=dict)


def _download_file_atomic(url: str, dest_path: Path, timeout: float = 45.0) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest_path.parent, prefix=f".{dest_path.name}_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            tmp_path.write_bytes(resp.read())
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_beir_scifact(
    cache_dir: str | Path = ".ahs_cache/datasets",
    *,
    split: str = "test",
    max_queries: int | None = None,
    max_docs: int | None = None,
    seed: int = 2026,
) -> RetrievalDataset:
    """Download (once) and load BEIR/SciFact (`train` or `test` split).

    Defaults to the full corpus (5,183 docs) and full split queries (300 test / 809 train)
    to avoid hard-negative dilution bias from aggressive distractor subsampling.
    """
    base = Path(cache_dir)
    scifact_dir = base / "scifact"
    corpus_path = scifact_dir / "corpus.jsonl"
    queries_path = scifact_dir / "queries.jsonl"
    qrels_path = scifact_dir / "qrels" / f"{split}.tsv"

    if not (corpus_path.exists() and queries_path.exists() and qrels_path.exists()):
        zip_path = base / "scifact.zip"
        if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
            _download_file_atomic(_BEIR_SCIFACT_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base)

    all_corpus: Dict[str, str] = {}
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        title = str(row.get("title", "")).strip()
        text = str(row.get("text", "")).strip()
        all_corpus[str(row["_id"])] = f"{title}\n{text}".strip()

    all_queries: Dict[str, str] = {}
    for line in queries_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        all_queries[str(row["_id"])] = str(row["text"]).strip()

    all_qrels: Dict[str, Dict[str, int]] = {}
    for line in qrels_path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        qid, doc_id, score = parts[0], parts[1], int(parts[2])
        if score > 0 and qid in all_queries and doc_id in all_corpus:
            all_qrels.setdefault(qid, {})[doc_id] = score

    rng = np.random.default_rng(seed)
    qids = sorted(all_qrels.keys())
    if max_queries is not None and len(qids) > max_queries:
        chosen = rng.choice(len(qids), size=max_queries, replace=False)
        qids = [qids[int(i)] for i in sorted(chosen)]

    selected_queries = {qid: all_queries[qid] for qid in qids}
    selected_qrels = {qid: all_qrels[qid] for qid in qids}

    required_doc_ids = sorted({did for rels in selected_qrels.values() for did in rels})
    if max_docs is None or len(all_corpus) <= max_docs:
        selected_corpus = all_corpus
    else:
        selected_ids = set(required_doc_ids)
        remaining = [did for did in sorted(all_corpus.keys()) if did not in selected_ids]
        need = max(0, max_docs - len(selected_ids))
        if need > 0 and remaining:
            pick = rng.choice(len(remaining), size=min(need, len(remaining)), replace=False)
            for idx in pick:
                selected_ids.add(remaining[int(idx)])
        selected_corpus = {did: all_corpus[did] for did in sorted(selected_ids)}

    return RetrievalDataset(
        name=f"BEIR/SciFact-{split} ({len(selected_queries)}q/{len(selected_corpus)}d)",
        language="en",
        corpus=selected_corpus,
        queries=selected_queries,
        qrels=selected_qrels,
    )


def load_jqara(
    cache_dir: str | Path = ".ahs_cache/datasets",
    *,
    split: str = "test",
    max_queries: int = 50,
    max_rows_cap: int = 12000,
) -> RetrievalDataset:
    """Download (once) and load Japanese JQaRA by complete query units (`dev` or `test`).

    Guarantees that partially fetched trailing queries (whose candidate block was truncated)
    are strictly discarded so qrels and per-query candidate pools remain 100% complete.
    """
    base = Path(cache_dir)
    base.mkdir(parents=True, exist_ok=True)
    cache_file = base / f"jqara_{split}_q{max_queries}.jsonl"

    rows: List[Dict[str, object]] = []
    reached_eof = False

    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        # Cache file only stores complete query groups
        reached_eof = True
    else:
        page_size = 100
        offset = 0
        seen_qids: List[str] = []
        seen_set: set[str] = set()

        while offset < max_rows_cap:
            params = urllib.parse.urlencode(
                {
                    "dataset": "hotchpotch/JQaRA",
                    "config": "default",
                    "split": split,
                    "offset": offset,
                    "length": page_size,
                }
            )
            url = f"{_HF_JQARA_ROWS_URL}?{params}"
            with urllib.request.urlopen(url, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            batch_rows = payload.get("rows", [])
            if not batch_rows:
                reached_eof = True
                break
            for item in batch_rows:
                r = item["row"]
                qid = str(r["q_id"])
                if qid not in seen_set:
                    seen_set.add(qid)
                    seen_qids.append(qid)
                rows.append(r)

            offset += len(batch_rows)
            if len(batch_rows) < page_size:
                reached_eof = True
                break
            # Stop once we have seen at least (max_queries + 1) distinct qids so the first `max_queries` are 100% complete
            if len(seen_qids) > max_queries:
                break

        # Retain only complete queries (strictly exclude the potentially truncated trailing q_id unless EOF)
        complete_qids = seen_qids[:max_queries] if (reached_eof or len(seen_qids) > max_queries) else seen_qids[:-1]
        complete_set = set(complete_qids)
        rows = [r for r in rows if str(r["q_id"]) in complete_set]

        fd, tmp_name = tempfile.mkstemp(dir=base, prefix=f".{cache_file.name}_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_path, cache_file)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return _parse_jqara_rows(rows, split=split, max_queries=max_queries, is_complete=True)


def _parse_jqara_rows(
    rows: List[Dict[str, object]],
    *,
    split: str,
    max_queries: int,
    is_complete: bool = True,
) -> RetrievalDataset:
    """Parse JQaRA rows into RetrievalDataset, dropping any truncated trailing query unless `is_complete`."""
    grouped: Dict[str, List[Dict[str, object]]] = {}
    q_order: List[str] = []
    for r in rows:
        qid = str(r["q_id"])
        if qid not in grouped:
            q_order.append(qid)
            grouped[qid] = []
        grouped[qid].append(r)

    if not is_complete and len(q_order) > 1:
        # Drop last group if stream ended mid-query
        q_order = q_order[:-1]

    corpus: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = {}
    candidate_pools: Dict[str, List[str]] = {}

    for qid in q_order:
        if len(queries) >= max_queries:
            break
        q_rows = grouped[qid]
        pos_rels: Dict[str, int] = {}
        pool: List[str] = []
        pool_seen: set[str] = set()
        q_text = ""

        for r in q_rows:
            pid = str(r["passage_row_id"])
            title = str(r.get("title", "")).strip()
            text = str(r.get("text", "")).strip()
            if not q_text:
                q_text = str(r.get("question", "")).strip()
            label = int(r.get("label", 0))  # type: ignore[arg-type]

            if pid not in corpus:
                corpus[pid] = f"{title}\n{text}".strip()
            if pid not in pool_seen:
                pool_seen.add(pid)
                pool.append(pid)
            if label > 0:
                pos_rels[pid] = label

        if pos_rels:
            queries[qid] = q_text
            qrels[qid] = pos_rels
            candidate_pools[qid] = pool

    return RetrievalDataset(
        name=f"JQaRA-{split} ({len(queries)}q/{len(corpus)}d)",
        language="ja",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        candidate_pools=candidate_pools,
    )


def _count_valid_hotpotqa_row(r: Dict[str, object]) -> bool:
    q_text = str(r.get("question", "")).strip()
    if not q_text:
        return False
    ctx = r.get("context", {})
    titles = list(ctx.get("title", [])) if isinstance(ctx, dict) else []  # type: ignore[union-attr]
    sent_lists = list(ctx.get("sentences", [])) if isinstance(ctx, dict) else []  # type: ignore[union-attr]
    sf = r.get("supporting_facts", {})
    sf_titles = {html.unescape(str(t)).strip() for t in (sf.get("title", []) if isinstance(sf, dict) else [])}  # type: ignore[union-attr]
    matched: set[str] = set()
    for t_raw, sents in zip(titles, sent_lists):
        title = html.unescape(str(t_raw)).strip()
        body = " ".join(html.unescape(str(s)).strip() for s in sents if str(s).strip()).strip()
        if title and body and title in sf_titles:
            matched.add(title)
    return len(matched) >= 2


def _parse_hotpotqa_rows(rows: List[Dict[str, object]], *, split: str, max_queries: int) -> RetrievalDataset:
    """Parse HotpotQA distractor rows into RetrievalDataset with 2 supporting facts & 10-doc pools."""
    corpus: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = {}
    candidate_pools: Dict[str, List[str]] = {}
    question_types: Dict[str, str] = {}
    answers: Dict[str, str] = {}

    for r in rows:
        if len(queries) >= max_queries:
            break
        qid = str(r["id"])
        q_text = html.unescape(str(r["question"])).strip()
        ans = html.unescape(str(r.get("answer", ""))).strip()
        q_type = str(r.get("type", "unknown")).strip()

        ctx = r.get("context", {})
        titles = list(ctx.get("title", [])) if isinstance(ctx, dict) else []  # type: ignore[union-attr]
        sent_lists = list(ctx.get("sentences", [])) if isinstance(ctx, dict) else []  # type: ignore[union-attr]

        sf = r.get("supporting_facts", {})
        sf_titles = {html.unescape(str(t)).strip() for t in (sf.get("title", []) if isinstance(sf, dict) else [])}  # type: ignore[union-attr]

        pool: List[str] = []
        pool_seen: set[str] = set()
        pos_rels: Dict[str, int] = {}

        for title_raw, sents in zip(titles, sent_lists):
            title = html.unescape(str(title_raw)).strip()
            if not title:
                continue
            body = " ".join(html.unescape(str(s)).strip() for s in sents if str(s).strip()).strip()
            if not body:
                continue
            doc_id = title
            if doc_id not in corpus:
                corpus[doc_id] = f"[{title}]\n{body}"
            if doc_id not in pool_seen:
                pool_seen.add(doc_id)
                pool.append(doc_id)
            if title in sf_titles:
                pos_rels[doc_id] = 1

        # Keep genuine multi-hop questions with >= 2 supporting fact passages present in context
        if len(pos_rels) >= 2 and q_text:
            queries[qid] = q_text
            qrels[qid] = pos_rels
            candidate_pools[qid] = pool
            question_types[qid] = q_type
            answers[qid] = ans

    return RetrievalDataset(
        name=f"HotpotQA-{split} ({len(queries)}q/{len(corpus)}d)",
        language="en",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        candidate_pools=candidate_pools,
        question_types=question_types,
        answers=answers,
    )


def load_hotpotqa(
    cache_dir: str | Path = ".ahs_cache/datasets",
    *,
    split: str = "validation",
    max_queries: int = 100,
    config: str = "distractor",
    max_raw_cap: int = 2000,
) -> RetrievalDataset:
    """Download (once) and load HotpotQA distractor split until `max_queries` valid multi-hop rows are gathered."""
    base = Path(cache_dir)
    base.mkdir(parents=True, exist_ok=True)
    cache_file = base / f"hotpotqa_{config}_{split}_q{max_queries}.jsonl"

    rows: List[Dict[str, object]] = []
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        page_size = 50
        offset = 0
        valid_count = 0
        while valid_count < max_queries and offset < max_raw_cap:
            length = min(page_size, max_raw_cap - offset)
            params = urllib.parse.urlencode(
                {
                    "dataset": _HF_HOTPOTQA_DATASET,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": length,
                }
            )
            url = f"{_HF_JQARA_ROWS_URL}?{params}"
            with urllib.request.urlopen(url, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            batch_rows = payload.get("rows", [])
            if not batch_rows:
                break
            for item in batch_rows:
                r = item["row"]
                rows.append(r)
                if _count_valid_hotpotqa_row(r):
                    valid_count += 1
                    if valid_count >= max_queries:
                        break
            offset += len(batch_rows)
            if len(batch_rows) < length:
                break

        fd, tmp_name = tempfile.mkstemp(dir=base, prefix=f".{cache_file.name}_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_path, cache_file)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return _parse_hotpotqa_rows(rows, split=split, max_queries=max_queries)


@dataclass
class LongMemEvalSession:
    """Single chronological dialogue session in a LongMemEval user history."""

    session_id: str
    date: str
    day_offset: int
    text: str


@dataclass
class LongMemEvalInstance:
    """Standardized LongMemEval evaluation instance (xiaowu0162/longmemeval-cleaned)."""

    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str
    sessions: List[LongMemEvalSession]
    answer_session_ids: List[str]


def _parse_lme_date_days(date_str: str) -> int:
    """Parse YYYY/MM/DD or YYYY-MM-DD (with optional weekday/time suffix) to ordinal day."""
    import datetime as _dt
    import re as _re

    m = _re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", date_str or "")
    if not m:
        return 0
    try:
        return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).toordinal()
    except ValueError:
        return 0


def parse_longmemeval_records(
    raw_records: List[Dict[str, object]],
    *,
    question_types: Sequence[str] | None = None,
    max_per_type: int | None = None,
    exclude_abstention: bool = True,
    max_session_chars: int = 3200,
) -> List[LongMemEvalInstance]:
    """Parse LongMemEval JSON array into structured chronological instances."""
    allowed = set(question_types) if question_types is not None else None
    counts_by_type: Dict[str, int] = {}
    instances: List[LongMemEvalInstance] = []

    for rec in raw_records:
        qid = str(rec.get("question_id", "")).strip()
        if not qid:
            continue
        if exclude_abstention and qid.endswith("_abs"):
            continue
        qtype = str(rec.get("question_type", "unknown")).strip()
        if allowed is not None and qtype not in allowed:
            continue
        if max_per_type is not None and counts_by_type.get(qtype, 0) >= max_per_type:
            continue

        question = str(rec.get("question", "")).strip()
        answer = str(rec.get("answer", "")).strip()
        q_date = str(rec.get("question_date", "")).strip()
        ans_sids = [str(s).strip() for s in (rec.get("answer_session_ids") or []) if str(s).strip()]  # type: ignore[union-attr]
        raw_sids = list(rec.get("haystack_session_ids") or [])  # type: ignore[arg-type]
        raw_dates = list(rec.get("haystack_dates") or [])  # type: ignore[arg-type]
        raw_sessions = list(rec.get("haystack_sessions") or [])  # type: ignore[arg-type]

        if not (question and answer and ans_sids and raw_sessions):
            continue

        ordinals = [_parse_lme_date_days(str(d)) for d in raw_dates]
        valid_ords = [o for o in ordinals if o > 0]
        min_ord = min(valid_ords) if valid_ords else 0

        sessions: List[LongMemEvalSession] = []
        seen_sids: Dict[str, int] = {}
        ans_sid_set = set(ans_sids)
        resolved_ans_sids: List[str] = list(ans_sids)
        for idx, turns in enumerate(raw_sessions):
            raw_sid = str(raw_sids[idx]).strip() if idx < len(raw_sids) else f"sess_{idx}"
            occ = seen_sids.get(raw_sid, 0)
            seen_sids[raw_sid] = occ + 1
            sid = raw_sid if occ == 0 else f"{raw_sid}__dup{occ}"
            if occ > 0 and raw_sid in ans_sid_set and isinstance(turns, list):
                if any(isinstance(t, dict) and bool(t.get("has_answer")) for t in turns):
                    resolved_ans_sids.append(sid)
            d_str = str(raw_dates[idx]).strip() if idx < len(raw_dates) else ""
            ord_d = ordinals[idx] if idx < len(ordinals) else 0
            day_off = (ord_d - min_ord) if (ord_d > 0 and min_ord > 0) else idx
            lines: List[str] = [f"[Session {sid} | Date: {d_str}]"]
            if isinstance(turns, list):
                for t in turns:
                    if isinstance(t, dict):
                        role = str(t.get("role", "user")).strip()
                        content = str(t.get("content", "")).strip()
                        if content:
                            lines.append(f"{role}: {content}")
            joined = "\n".join(lines)
            if len(joined) > max_session_chars:
                joined = joined[: max_session_chars - 3] + "..."
            sessions.append(
                LongMemEvalSession(session_id=sid, date=d_str, day_offset=max(0, day_off), text=joined)
            )

        # Ensure chronological order (stable sort by day_offset)
        sessions.sort(key=lambda s: s.day_offset)
        counts_by_type[qtype] = counts_by_type.get(qtype, 0) + 1
        instances.append(
            LongMemEvalInstance(
                question_id=qid,
                question_type=qtype,
                question=question,
                answer=answer,
                question_date=q_date,
                sessions=sessions,
                answer_session_ids=resolved_ans_sids,
            )
        )
    return instances


def load_longmemeval(
    cache_dir: str | Path = ".ahs_cache/datasets",
    *,
    question_types: Sequence[str] | None = ("knowledge-update", "multi-session"),
    max_per_type: int | None = None,
    exclude_abstention: bool = True,
    max_session_chars: int = 3200,
) -> List[LongMemEvalInstance]:
    """Download (once) and load official `longmemeval_s_cleaned.json` from HuggingFace."""
    base = Path(cache_dir)
    base.mkdir(parents=True, exist_ok=True)
    cache_file = base / "longmemeval_s_cleaned.json"
    if not cache_file.exists():
        _download_file_atomic(_HF_LONGMEMEVAL_S_URL, cache_file, timeout=180.0)
    raw = json.loads(cache_file.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array in {cache_file}, got {type(raw).__name__}")
    return parse_longmemeval_records(
        raw,
        question_types=question_types,
        max_per_type=max_per_type,
        exclude_abstention=exclude_abstention,
        max_session_chars=max_session_chars,
    )

