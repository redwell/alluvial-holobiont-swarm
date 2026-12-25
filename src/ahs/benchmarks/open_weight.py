"""Lazy-loaded open-weight GPU adapters (Cross-Encoder Rerankers & Chat LLMs for Colab/local GPU).

All torch/transformers imports are strictly deferred inside class initialization so the core
`ahs` library remains pure-NumPy with zero heavy runtime dependencies.
"""

from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Sequence

import numpy as np

from ..embeddings import Embedder
from ..llm import (
    CitationResult,
    LLMGenerator,
    _build_citation_prompt,
    _extract_first_json_object,
    parse_json_citation_with_status,
)
from ..models import KnowledgeCell, normalize
from .baselines import CrossEncoderReranker


# Official prompt prefixes for open-weight retrieval embedding models
KNOWN_EMBEDDER_PREFIXES: Dict[str, tuple[str, str]] = {
    "cl-nagoya/ruri-v3-310m": ("検索クエリ: ", "検索文書: "),
    "Qwen/Qwen3-Embedding-4B": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
    "Qwen/Qwen3-Embedding-0.6B": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
    "Qwen/Qwen3-Embedding-8B": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
}


def _cuda_device_index(torch_mod: object, device: str) -> int:
    """Resolve explicit CUDA device index (e.g., 'cuda:1' -> 1, 'cuda' -> 0)."""
    dev_cls = getattr(torch_mod, "device", None)
    if callable(dev_cls):
        try:
            idx = getattr(dev_cls(device), "index", None)
            if idx is not None:
                return int(idx)
        except Exception:
            pass
    if ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            pass
    return 0


def _preferred_cuda_dtype(torch_mod: object, device: str) -> object:
    """Use native BF16 on Ampere+ (SM >= 8.0: A100/L4/H100) and hardware Tensor-Core FP16 on Turing (T4)."""
    if not device.startswith("cuda"):
        return torch_mod.float32  # type: ignore[attr-defined]
    dev_idx = _cuda_device_index(torch_mod, device)
    major, _ = torch_mod.cuda.get_device_capability(dev_idx)  # type: ignore[attr-defined]
    if major >= 8 and torch_mod.cuda.is_bf16_supported():  # type: ignore[attr-defined]
        return torch_mod.bfloat16  # type: ignore[attr-defined]
    return torch_mod.float16  # type: ignore[attr-defined]


class HuggingFaceEmbedder(Embedder):
    """GPU-accelerated open-weight text embedder (e.g., Qwen/Qwen3-Embedding-4B, cl-nagoya/ruri-v3-310m).

    Uses `sentence_transformers.SentenceTransformer` when available so repository-defined pooling
    (`1_Pooling/config.json`) is honored automatically, falling back to explicit Transformers
    mean/last-token pooling otherwise. Supports official asymmetric query/document prefixes.
    """

    def __init__(
        self,
        model: str,
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 1024,
        query_prefix: str | None = None,
        doc_prefix: str | None = None,
        pooling: str | None = None,
    ) -> None:
        import torch

        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(64, int(max_length))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dev_idx = _cuda_device_index(torch, device)
        self.device_name = (
            torch.cuda.get_device_name(dev_idx) if device.startswith("cuda") and torch.cuda.is_available() else device
        )

        default_qp, default_dp = KNOWN_EMBEDDER_PREFIXES.get(model, ("", ""))
        self.query_prefix = default_qp if query_prefix is None else query_prefix
        self.doc_prefix = default_dp if doc_prefix is None else doc_prefix
        self._torch = torch
        self._st_model = None
        self._hf_model = None
        self._tokenizer = None
        self._pooling = pooling or ("last_token" if "qwen3-embedding" in model.lower() else "mean")

        dtype = _preferred_cuda_dtype(torch, device)

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            SentenceTransformer = None  # type: ignore[assignment]

        if SentenceTransformer is not None:
            try:
                self._st_model = SentenceTransformer(
                    model,
                    device=device,
                    model_kwargs={"dtype": dtype} if device.startswith("cuda") else {},
                )
            except TypeError:
                self._st_model = SentenceTransformer(
                    model,
                    device=device,
                    model_kwargs={"torch_dtype": dtype} if device.startswith("cuda") else {},
                )
            self._st_model.max_seq_length = self.max_length
            dim_fn = getattr(self._st_model, "get_embedding_dimension", None) or getattr(
                self._st_model, "get_sentence_embedding_dimension"
            )
            self._dim = int(dim_fn())
        else:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left" if self._pooling == "last_token" else "right")
            try:
                self._hf_model = AutoModel.from_pretrained(model, dtype=dtype)
            except TypeError:
                self._hf_model = AutoModel.from_pretrained(model, torch_dtype=dtype)
            self._hf_model.to(device)
            self._hf_model.eval()
            self._dim = int(self._hf_model.config.hidden_size)

    @property
    def dim(self) -> int:
        return self._dim

    def format_query(self, text: str) -> str:
        return f"{self.query_prefix}{text}" if self.query_prefix else text

    def format_document(self, text: str) -> str:
        return f"{self.doc_prefix}{text}" if self.doc_prefix else text

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        if self._st_model is not None:
            arr = self._st_model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            mat = np.asarray(arr, dtype=np.float32)
            return np.vstack([normalize(row) for row in mat]).astype(np.float32, copy=False)

        torch = self._torch
        assert self._tokenizer is not None and self._hf_model is not None
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self._hf_model(**enc).last_hidden_state.float()
                mask = enc["attention_mask"]
                if self._pooling == "last_token":
                    left_pad = bool((mask[:, -1].sum() == mask.shape[0]).item())
                    if left_pad:
                        pooled = out[:, -1]
                    else:
                        seq_idx = mask.sum(dim=1) - 1
                        pooled = out[torch.arange(out.shape[0], device=out.device), seq_idx]
                else:
                    mask_f = mask.unsqueeze(-1).float()
                    pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                chunks.append(pooled.cpu().numpy().astype(np.float32, copy=False))
        return np.vstack(chunks).astype(np.float32, copy=False)


class HuggingFaceCrossEncoderReranker(CrossEncoderReranker):
    """HuggingFace Transformers sequence-classification Cross-Encoder (e.g., BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 1024,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(64, int(max_length))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dev_idx = _cuda_device_index(torch, device)
        self.device_name = (
            torch.cuda.get_device_name(dev_idx) if device.startswith("cuda") and torch.cuda.is_available() else device
        )

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = _preferred_cuda_dtype(torch, device)
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(device)
        self.model.eval()

        self._total_pairs: int = 0
        self._total_ms: float = 0.0

    @property
    def estimated_ms_per_pair(self) -> float | None:
        if self._total_pairs <= 0:
            return None
        return self._total_ms / float(self._total_pairs)

    def score_pairs(self, query_text: str, doc_texts: Sequence[str]) -> List[float]:
        if not doc_texts:
            return []
        torch = self._torch
        scores: List[float] = []
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for start in range(0, len(doc_texts), self.batch_size):
                batch_docs = list(doc_texts[start : start + self.batch_size])
                pairs = [[query_text, d] for d in batch_docs]
                enc = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.view(-1).float()
                scores.extend(float(x) for x in logits.cpu().tolist())
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._total_pairs += len(doc_texts)
        self._total_ms += dt_ms
        return scores


class HuggingFaceChatGenerator(LLMGenerator):
    """Open-weight local/Colab GPU chat generator (e.g., google/gemma-4-12B-it, Qwen/Qwen3-8B).

    Tracks strict JSON compliance telemetry (`json_strict`, `json_extracted`, `json_failed`)
    and wall-clock GPU generation latency for honest open-weight LLM evaluation.
    """

    def __init__(
        self,
        model: str = "google/gemma-4-12B-it",
        *,
        device: str | None = None,
        max_new_tokens: int = 320,
        enable_thinking: bool = False,
        hf_token: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = model
        self.max_new_tokens = max(64, int(max_new_tokens))
        self.enable_thinking = bool(enable_thinking)
        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dev_idx = _cuda_device_index(torch, device)
        self.device_name = (
            torch.cuda.get_device_name(dev_idx) if device.startswith("cuda") and torch.cuda.is_available() else device
        )

        dtype = _preferred_cuda_dtype(torch, device)
        load_kwargs: Dict[str, object] = {"dtype": dtype}
        self.precision_label = "bf16" if dtype == torch.bfloat16 else ("fp16" if dtype == torch.float16 else "fp32")
        if device.startswith("cuda"):
            load_kwargs["device_map"] = "auto"
            total_vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024 ** 3)
            if total_vram_gb < 32.0:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
                self.precision_label = "nf4"
        if hf_token:
            load_kwargs["token"] = hf_token

        tok_kwargs: Dict[str, object] = {}
        if hf_token:
            tok_kwargs["token"] = hf_token
        self.tokenizer = AutoTokenizer.from_pretrained(model, **tok_kwargs)

        def _load_with_cls(cls: object) -> object:
            try:
                return cls.from_pretrained(model, **load_kwargs)  # type: ignore[attr-defined]
            except TypeError:
                kw = dict(load_kwargs)
                kw["torch_dtype"] = kw.pop("dtype")
                return cls.from_pretrained(model, **kw)  # type: ignore[attr-defined]

        loaded = None
        last_exc: Exception | None = None
        cls_candidates: List[object] = [AutoModelForCausalLM]
        try:
            from transformers import AutoModelForImageTextToText

            cls_candidates.append(AutoModelForImageTextToText)
        except ImportError:
            pass
        try:
            from transformers import AutoModelForMultimodalLM

            cls_candidates.append(AutoModelForMultimodalLM)
        except ImportError:
            pass
        for cls in cls_candidates:
            try:
                loaded = _load_with_cls(cls)
                break
            except Exception as exc:
                last_exc = exc
        if loaded is None:
            raise RuntimeError(f"Failed to load HuggingFace model '{model}': {last_exc}") from last_exc
        self._hf_model = loaded
        if not device.startswith("cuda"):
            self._hf_model.to(device)
        self._hf_model.eval()

        self.json_strict: int = 0
        self.json_extracted: int = 0
        self.json_failed: int = 0
        self.total_calls: int = 0
        self.total_gen_ms: float = 0.0

    def _format_prompt(self, prompt_text: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a grounded knowledge synthesis engine. "
                    "Respond ONLY with a single valid JSON object matching the requested schema. "
                    "Do not output markdown fences or explanatory prose."
                ),
            },
            {"role": "user", "content": prompt_text},
        ]
        try:
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            )
        except TypeError:
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                return prompt_text

    def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
        if not candidates:
            return CitationResult(answer="No candidate cells.", citations={})
        torch = self._torch
        prompt = _build_citation_prompt(question, candidates)
        formatted = self._format_prompt(prompt)

        model_device = next(self._hf_model.parameters()).device
        inputs = self.tokenizer(formatted, return_tensors="pt").to(model_device)
        input_len = int(inputs["input_ids"].shape[-1])

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = output_ids[0][input_len:]
        if self.enable_thinking:
            raw_with_special = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            if "<|/thought|>" in raw_with_special:
                raw_text = raw_with_special.split("<|/thought|>", 1)[-1].strip()
            else:
                raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        else:
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        result, status = parse_json_citation_with_status(raw_text, candidates)

        self.total_calls += 1
        self.total_gen_ms += dt_ms
        if status == "strict":
            self.json_strict += 1
        elif status == "extracted":
            self.json_extracted += 1
        else:
            self.json_failed += 1
        return result

    def generate_json_prompt(self, prompt_text: str, *, max_new_tokens: int | None = None) -> Dict[str, str]:
        """Generate a strict JSON object from an arbitrary prompt (e.g., open-weight Japanese scenario generation)."""
        torch = self._torch
        formatted = self._format_prompt(prompt_text)
        model_device = next(self._hf_model.parameters()).device
        inputs = self.tokenizer(formatted, return_tensors="pt").to(model_device)
        input_len = int(inputs["input_ids"].shape[-1])
        with torch.no_grad():
            output_ids = self._hf_model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens or max(512, self.max_new_tokens)),
                do_sample=False,
            )
        gen_ids = output_ids[0][input_len:]
        raw_with_special = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        if "<|/thought|>" in raw_with_special:
            raw_text = raw_with_special.split("<|/thought|>", 1)[-1]
            # Remove any trailing special tokens (e.g., <eos>, <end_of_turn>) after thought strip
            for tok in getattr(self.tokenizer, "all_special_tokens", []) or []:
                if tok:
                    raw_text = raw_text.replace(tok, "")
            raw_text = raw_text.strip()
        else:
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        cleaned = re.sub(r"<\|?thought\|?>.*?</\|?thought\|?>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
        cleaned = re.sub(r"<\|?(?:thought|think)\|?>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            snippet = _extract_first_json_object(cleaned)
            if snippet is None:
                raise ValueError(f"Open-weight model '{self.model}' did not emit JSON: {cleaned[:200]!r}")
            parsed = json.loads(snippet)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from '{self.model}', got {type(parsed).__name__}")
        return {str(k): str(v).strip() for k, v in parsed.items()}

    def telemetry_dict(self) -> Dict[str, object]:
        valid = self.json_strict + self.json_extracted
        rate = (valid / float(self.total_calls)) if self.total_calls > 0 else 1.0
        avg_ms = (self.total_gen_ms / float(self.total_calls)) if self.total_calls > 0 else 0.0
        return {
            "model": self.model,
            "precision": getattr(self, "precision_label", "bf16"),
            "device": self.device_name,
            "total_calls": self.total_calls,
            "json_strict": self.json_strict,
            "json_extracted": self.json_extracted,
            "json_failed": self.json_failed,
            "json_valid_rate": rate,
            "avg_gen_ms_per_call": avg_ms,
        }
