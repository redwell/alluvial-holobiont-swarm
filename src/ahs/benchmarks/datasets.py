"""Public retrieval dataset loaders (BEIR/SciFact & Japanese JQaRA) with local disk caching."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile
from typing import Dict, List

import numpy as np


_BEIR_SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
_HF_JQARA_ROWS_URL = "https://datasets-server.huggingface.co/rows"


@dataclass
class RetrievalDataset:
    """Standardized retrieval benchmark container (corpus, queries, graded qrels)."""

    name: str
    language: str
    corpus: Dict[str, str]
    queries: Dict[str, str]
    qrels: Dict[str, Dict[str, int]]


def load_beir_scifact(
    cache_dir: str | Path = ".ahs_cache/datasets",
    *,
    max_queries: int | None = 100,
    max_docs: int | None = 1000,
    seed: int = 2026,
) -> RetrievalDataset:
    """Download (once) and load BEIR/SciFact test split, optionally subsampled deterministically."""
    base = Path(cache_dir)
    scifact_dir = base / "scifact"
    corpus_path = scifact_dir / "corpus.jsonl"
    queries_path = scifact_dir / "queries.jsonl"
    qrels_path = scifact_dir / "qrels" / "test.tsv"

    if not (corpus_path.exists() and queries_path.exists() and qrels_path.exists()):
        base.mkdir(parents=True, exist_ok=True)
        zip_path = base / "scifact.zip"
        if not zip_path.exists():
            urllib.request.urlretrieve(_BEIR_SCIFACT_URL, zip_path)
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

    # Always include every positive relevant document for selected queries, then fill with distractors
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
        name=f"BEIR/SciFact ({len(selected_queries)}q/{len(selected_corpus)}d)",
        language="en",
        corpus=selected_corpus,
        queries=selected_queries,
        qrels=selected_qrels,
    )


def load_jqara(
    cache_dir: str | Path = ".ahs_cache/datasets",
    *,
    split: str = "test",
    max_rows: int = 1200,
    max_queries: int | None = None,
) -> RetrievalDataset:
    """Download (once) and load Japanese JQaRA retrieval benchmark from Hugging Face datasets-server."""
    base = Path(cache_dir)
    base.mkdir(parents=True, exist_ok=True)
    cache_file = base / f"jqara_{split}_{max_rows}.jsonl"

    rows: List[Dict[str, object]] = []
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        page_size = 100
        offset = 0
        while offset < max_rows:
            length = min(page_size, max_rows - offset)
            params = urllib.parse.urlencode(
                {
                    "dataset": "hotchpotch/JQaRA",
                    "config": "default",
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
                rows.append(item["row"])
            if len(batch_rows) < length:
                break
            offset += len(batch_rows)

        cache_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    # Group by q_id and keep only complete queries that have at least one relevant passage
    corpus: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = {}
    q_order: List[str] = []

    for r in rows:
        qid = str(r["q_id"])
        pid = str(r["passage_row_id"])
        title = str(r.get("title", "")).strip()
        text = str(r.get("text", "")).strip()
        question = str(r.get("question", "")).strip()
        label = int(r.get("label", 0))  # type: ignore[arg-type]

        if qid not in queries:
            if max_queries is not None and len(q_order) >= max_queries:
                continue
            q_order.append(qid)
            queries[qid] = question

        if pid not in corpus:
            corpus[pid] = f"{title}\n{text}".strip()
        if label > 0:
            qrels.setdefault(qid, {})[pid] = label

    # Drop any trailing partially-fetched query without positive qrels
    valid_qids = [qid for qid in q_order if qid in qrels and qrels[qid]]
    queries = {qid: queries[qid] for qid in valid_qids}
    qrels = {qid: qrels[qid] for qid in valid_qids}

    return RetrievalDataset(
        name=f"JQaRA-{split} ({len(queries)}q/{len(corpus)}d)",
        language="ja",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
    )
