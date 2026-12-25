"""Reproducible figure generation for the AHS technical preprint (`paper/figures/`).

Reads 100% of plotted values, significance stars, and callout annotations directly from
committed benchmark JSON artifacts:
  - `docs/pub_step1_sota_baselines.json`
  - `docs/pub_step2_generalization.json`
  - `docs/issue31_autoimmune_fix.json`

Usage:
    uv run --with matplotlib python paper/scripts/generate_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ahs.benchmarks.stats import paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT_DIR = ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito inspired publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _find_row(rows: List[Dict[str, Any]], model_name: str) -> Dict[str, Any]:
    for r in rows:
        if r.get("model_name") == model_name or r.get("system_name") == model_name:
            return r
    raise KeyError(f"Model {model_name!r} not found in rows")


def _boot_stars(after_vals: List[float], before_vals: List[float]) -> str:
    res = paired_bootstrap_ci(after_vals, before_vals)
    p = res.p_value_two_sided
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220)
    plt.close(fig)


def make_fig1_n45_ablation_and_pareto(
    pub2: Dict[str, Any], issue31: Dict[str, Any]
) -> None:
    """Figure 1: (a) Issue #31 Peripheral Self-Tolerance N=45 lift; (b) Accuracy vs Clean Slot Pareto."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Before (#27) vs After (#31) on N=45 (OpenAI & Qwen3) ---
    p1_before = pub2["pillar1"]
    groups = [
        ("OpenAI N=45\nAHS [Lean]", p1_before["openai_n45"], issue31["openai_n45"], "AHS [Lean]"),
        ("OpenAI N=45\nAHS [Lean]+RR", p1_before["openai_n45"], issue31["openai_n45"], "AHS [Lean] + Reranker (bge-reranker-v2-m3)"),
        ("Qwen3 N=45\nAHS [Lean]", p1_before["qwen3_n45"], issue31["qwen3_n45"], "AHS [Lean]"),
        ("Qwen3 N=45\nAHS [Full]", p1_before["qwen3_n45"], issue31["qwen3_n45"], "AHS [Full]"),
    ]
    labels = [g[0] for g in groups]
    before_vals = [_find_row(g[1]["results"], g[3])["revised_v2_recall_at_3"] * 100.0 for g in groups]
    after_vals = [_find_row(g[2]["results"], g[3])["revised_v2_recall_at_3"] * 100.0 for g in groups]
    stars = [
        _boot_stars(
            g[2]["per_query_metrics"][g[3]]["v2_r3"],
            g[1]["per_query_metrics"][g[3]]["v2_r3"],
        )
        for g in groups
    ]

    x = np.arange(len(groups))
    w = 0.34
    ax1.bar(x - w / 2, before_vals, width=w, color="#9CA3AF", edgecolor=C_DARK, linewidth=0.6, label="Before #31 (3-Strike Only)")
    ax1.bar(x + w / 2, after_vals, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.6, label="After #31 (+ Peripheral Tolerance)")

    oai_topk = _find_row(issue31["openai_n45"]["results"], "Static Top-K Vector RAG")["revised_v2_recall_at_3"] * 100.0
    qw_topk = _find_row(issue31["qwen3_n45"]["results"], "Static Top-K Vector RAG")["revised_v2_recall_at_3"] * 100.0
    ax1.hlines(oai_topk, -0.45, 1.45, colors=C_ORANGE, linestyles=":", linewidth=1.4, label=f"Static Top-K (OpenAI {oai_topk:.1f}%)")
    ax1.hlines(qw_topk, 1.55, 3.45, colors=C_GREEN, linestyles="-.", linewidth=1.4, label=f"Static Top-K (Qwen3 {qw_topk:.1f}%)")

    for i, (bv, av, st) in enumerate(zip(before_vals, after_vals, stars)):
        delta = av - bv
        ax1.text(x[i] - w / 2, bv + 1.3, f"{bv:.1f}%", ha="center", va="bottom", fontsize=7.5, color=C_GRAY)
        ax1.text(x[i] + w / 2, av + 1.3, f"{av:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
        ax1.annotate(
            f"+{delta:.1f}pt{st}",
            xy=(x[i] + w / 2, av + 6.3),
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=C_ORANGE,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Revised v2 Recall@3 (%)")
    ax1.set_title("(a) Issue #31 Autoimmune Fix Lift (N=45)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)

    # --- Panel (b): OpenAI N=45 Pareto Frontier (Clean Slot vs v2 Answer Accuracy) ---
    oai_rows = issue31["openai_n45"]["results"]
    plot_specs = [
        ("MemoryBank (Ebbinghaus)", "MemoryBank", C_GRAY, "v", (-4, 8), False),
        ("Static Top-K Vector RAG", "Static Top-K", C_SKY, "s", (6, -14), False),
        ("BM25 + Dense Hybrid (RRF)", "BM25+Dense", C_PURPLE, "D", (-10, 9), False),
        ("Hybrid + Reranker (bge-reranker-v2-m3)", "Hybrid+Reranker", C_ORANGE, "^", (-46, -24), True),
        ("AHS [Full]", "AHS [Full]", C_GREEN, "o", (-95, -34), True),
        ("AHS [Lean]", "AHS [Lean]", C_BLUE, "o", (-102, -4), True),
        ("AHS [Lean] + Reranker (bge-reranker-v2-m3)", "AHS [Lean]+RR", C_DARK, "*", (-92, 24), False),
    ]
    for sys_name, short_name, col, marker, (dx, dy), show_comp in plot_specs:
        r = _find_row(oai_rows, sys_name)
        clean = r["clean_slot_suppression_rate"] * 100.0
        acc = r["v2_answer_accuracy"] * 100.0
        lat = r["overall_effective_latency_ms"]
        comp = r["pool_compression_rate"] * 100.0
        noise = r["noise_contamination_at_3"] * 100.0
        lat_str = f"{lat:.0f}ms" if lat >= 10 else f"{lat:.1f}ms"
        if sys_name.startswith("AHS [Lean] +"):
            label = f"{short_name}\n({lat_str}, {noise:.0f}% noise)"
        elif show_comp:
            comp_str = f"{comp:.0f}%" if comp == 0 else f"{comp:.1f}%"
            label = f"{short_name}\n({lat_str}, {comp_str} comp.)"
        else:
            label = f"{short_name}\n({lat_str})"
        size = 145 if marker == "*" else (95 if "AHS" in sys_name else 70)
        ax2.scatter([clean], [acc], color=col, marker=marker, s=size, edgecolor="white", linewidth=0.7, zorder=5)
        ax2.annotate(
            label,
            xy=(clean, acc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold" if "AHS" in sys_name else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.7),
        )

    ax2.set_xlim(5, 104)
    ax2.set_ylim(15, 95)
    ax2.set_xlabel("Clean Context Slot Rate (%)  [Higher = Less Stale v1 / Noise]")
    ax2.set_ylabel("Revised v2 Answer Accuracy (%)")
    ax2.set_title("(b) Accuracy vs. Context Cleanliness Pareto (OpenAI N=45)")

    fig.tight_layout()
    _save_fig(fig, "fig1_n45_pareto")


def make_fig2_vocab_drift(pub1: Dict[str, Any]) -> None:
    """Figure 2: Step 3a 4-Stage Vocabulary Drift Trajectory + Stage 3 MRR@5."""
    drift_rows = pub1["step3_drift"]["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.35, 0.85]})

    stages = np.array([0, 1, 2, 3])
    stage_labels = ["Stage 0\n(Original)", "Stage 1\n(Mild Drift)", "Stage 2\n(Moderate)", "Stage 3\n(Severe Drift)"]
    series = [
        ("AHS Closed-Loop (LLM Credit)", "AHS Closed-Loop", C_BLUE, "o", "-", 2.3),
        ("AHS Closed-Loop + Reranker (bge-reranker-v2-m3)", "AHS + Static Reranker", C_SKY, "s", "--", 1.8),
        ("Static Top-K Vector RAG", "Static Top-K", C_GRAY, "^", ":", 1.8),
        ("Hybrid + Reranker (bge-reranker-v2-m3)", "Hybrid + Reranker", C_ORANGE, "D", "-.", 1.9),
        ("BM25 + Dense Hybrid (RRF)", "BM25 + Dense Hybrid", C_PURPLE, "v", ":", 1.7),
    ]
    hrr_s3 = _find_row(drift_rows, "Hybrid + Reranker (bge-reranker-v2-m3)")["stage3_r5"] * 100.0

    for sys_name, short_name, col, marker, ls, lw in series:
        r = _find_row(drift_rows, sys_name)
        vals = [r["stage0_r5"] * 100.0, r["stage1_r5"] * 100.0, r["stage2_r5"] * 100.0, r["stage3_r5"] * 100.0]
        lat = r["avg_effective_latency_ms"]
        lat_str = f"{lat:.0f}ms" if lat >= 100 else f"{lat:.1f}ms"
        ax1.plot(stages, vals, label=f"{short_name} ({lat_str})", color=col, marker=marker, linestyle=ls, linewidth=lw, markersize=6)
        if sys_name == "AHS Closed-Loop (LLM Credit)":
            delta_vs_hrr = vals[-1] - hrr_s3
            ax1.annotate(
                f"{vals[-1]:.1f}% (+{delta_vs_hrr:.1f}pt vs H+RR)",
                xy=(3, vals[-1]),
                xytext=(-108, 34),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
            )
        elif sys_name == "AHS Closed-Loop + Reranker (bge-reranker-v2-m3)":
            ax1.annotate(
                f"Static rerank\nundoes drift ({vals[-1]:.1f}%)",
                xy=(3, vals[-1]),
                xytext=(-78, -46),
                textcoords="offset points",
                fontsize=7.3,
                color=C_SKY,
                arrowprops=dict(arrowstyle="->", color=C_SKY, lw=0.8),
            )

    ax1.set_xticks(stages)
    ax1.set_xticklabels(stage_labels)
    ax1.set_ylim(10, 95)
    ax1.set_ylabel("Unseen Query Recall@5 (%)")
    ax1.set_title("(a) 4-Stage Vocabulary Drift Trajectory (BEIR/SciFact)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (b): Stage 3 MRR@5 comparison
    mrr_specs = [
        ("BM25 + Dense Hybrid (RRF)", "BM25+Dense", C_PURPLE),
        ("Hybrid + Reranker (bge-reranker-v2-m3)", "Hybrid+RR", C_ORANGE),
        ("AHS Closed-Loop + Reranker (bge-reranker-v2-m3)", "AHS+Static RR", C_SKY),
        ("Static Top-K Vector RAG", "Static Top-K", C_GRAY),
        ("AHS Closed-Loop (LLM Credit)", "AHS Closed-Loop", C_BLUE),
    ]
    y = np.arange(len(mrr_specs))
    mrr_vals = [_find_row(drift_rows, s[0])["stage3_mrr5"] * 100.0 for s in mrr_specs]
    ax2.barh(y, mrr_vals, color=[s[2] for s in mrr_specs], edgecolor=C_DARK, linewidth=0.6, height=0.58)
    for idx, v in enumerate(mrr_vals):
        ax2.text(v + 1.2, y[idx], f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold" if idx == 4 else "normal")
    ax2.set_yticks(y)
    ax2.set_yticklabels([s[1] for s in mrr_specs])
    ax2.set_xlim(0, 76)
    ax2.set_xlabel("Stage 3 MRR@5 (%)")
    ax2.set_title("(b) Severe-Drift Top-Rank Precision")

    fig.tight_layout()
    _save_fig(fig, "fig2_vocab_drift")


def make_fig3_longmemeval_cost(pub2: Dict[str, Any]) -> None:
    """Figure 3: LongMemEval-S (60q) Total Token Cost (Write + Read, log) vs QA Accuracy."""
    lme_rows = pub2["pillar2"]["rows"]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))

    mem0_row = _find_row(lme_rows, "Mem0-Style (Write-LLM Extract)")
    ahs_row = _find_row(lme_rows, "AHS [Cone-Tangent GS]")
    cheaper_ratio = mem0_row["avg_total_tokens_per_query"] / ahs_row["avg_total_tokens_per_query"]

    specs = [
        ("Static Top-K Vector RAG", C_GRAY, "s", (14, -18)),
        ("BM25 + Dense Hybrid (RRF)", C_PURPLE, "D", (14, 6)),
        ("Recency-Weighted RAG", C_SKY, "v", (20, -2)),
        ("Hybrid + Reranker (bge-reranker-v2-m3)", C_ORANGE, "^", (20, 16)),
        ("AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3)", C_GREEN, "P", (-54, -34)),
        ("AHS [Cone-Tangent GS]", C_BLUE, "o", (-36, 36)),
        ("Mem0-Style (Write-LLM Extract)", C_YELLOW, "*", (-138, -28)),
    ]

    for sys_name, col, marker, (dx, dy) in specs:
        r = _find_row(lme_rows, sys_name)
        tok = r["avg_total_tokens_per_query"]
        acc = r["overall_qa_acc"] * 100.0
        lat = r["avg_effective_latency_ms"]
        w_calls = r["avg_write_llm_calls"]
        if sys_name == "Static Top-K Vector RAG":
            label = f"Static Top-K\n({lat:.2f}ms, 0 write LLM)"
        elif sys_name == "BM25 + Dense Hybrid (RRF)":
            label = f"BM25+Dense\n({lat:.2f}ms, 0 write LLM)"
        elif sys_name == "Recency-Weighted RAG":
            label = f"Recency RAG ({lat:.2f}ms)"
        elif sys_name == "Hybrid + Reranker (bge-reranker-v2-m3)":
            label = f"Hybrid+Reranker ({lat:.0f}ms/q)"
        elif sys_name == "AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3)":
            label = f"AHS+Reranker\n({lat:.0f}ms)"
        elif sys_name == "AHS [Cone-Tangent GS]":
            label = f"AHS [Cone-Tangent GS]\n({lat:.2f}ms, {tok:,.0f} tok/q,\n{cheaper_ratio:.1f}x cheaper than Mem0)"
        else:
            label = f"Mem0-Style\n({tok:,.0f} tok/q;\n{w_calls:.1f} write-LLM calls/user)"

        size = 150 if marker in ("o", "*") else 80
        ax.scatter([tok], [acc], color=col, marker=marker, s=size, edgecolor=C_DARK, linewidth=0.7, zorder=5)
        ax.annotate(
            label,
            xy=(tok, acc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if sys_name in ("AHS [Cone-Tangent GS]", "Mem0-Style (Write-LLM Extract)") else "normal",
            color=C_DARK if col == C_YELLOW else col,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.55, lw=0.8),
        )

    ax.set_xscale("log")
    ax.set_xlim(1800, 65000)
    ax.set_ylim(14, 60)
    ax.set_xlabel("Total Tokens per Query (Write Extraction + Read Context, Log Scale)")
    ax.set_ylabel("LongMemEval-S Cold-Start QA Accuracy (%)")
    ax.set_title("LongMemEval-S (60q, Cold-Start): Accuracy vs. Write+Read Token Budget")

    ax.axvspan(1800, 5500, color=C_BLUE, alpha=0.05, label="Zero Write-LLM Cost Regime (0 write calls/user)")
    ax.axvspan(15000, 65000, color=C_YELLOW, alpha=0.07, label=f"Write-LLM Extraction Regime (~{mem0_row['avg_write_llm_calls']:.0f} write calls/user)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    _save_fig(fig, "fig3_longmemeval_cost")


def make_fig4_ja_and_3seed(pub2: Dict[str, Any], issue31: Dict[str, Any]) -> None:
    """Figure 4: (a) 100% Open-Weight Japanese JQaRA (ruri-v3 + Gemma 4 12B); (b) Qwen3 3-Seed Reproducibility."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel (a): Japanese JQaRA (ruri-v3-310m + Gemma 4 12B) ---
    ja_rows = pub2["pillar3"]["ruri_track"]["results"]
    ja_systems = [
        ("Static Top-K Vector RAG", "Static\nTop-K"),
        ("MemoryBank (Ebbinghaus)", "Memory\nBank"),
        ("Hybrid + Reranker (ruri-v3-reranker-310m)", "Hybrid+\nReranker"),
        ("AHS [Lean]", "AHS\n[Lean]"),
        ("AHS [Lean] + Reranker (ruri-v3-reranker-310m)", "AHS [Lean]\n+RR"),
    ]
    x = np.arange(len(ja_systems))
    w = 0.25
    acc_v = [_find_row(ja_rows, s[0])["v2_answer_accuracy"] * 100.0 for s in ja_systems]
    clean_v = [_find_row(ja_rows, s[0])["clean_slot_suppression_rate"] * 100.0 for s in ja_systems]
    bs_v = [_find_row(ja_rows, s[0])["superbloom_recall_at_3"] * 100.0 for s in ja_systems]

    ax1.bar(x - w, acc_v, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="v2 Answer Acc")
    ax1.bar(x, clean_v, width=w, color=C_GREEN, edgecolor=C_DARK, lw=0.6, label="Clean Slot Rate")
    ax1.bar(x + w, bs_v, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.6, label="Black-Swan Hit@3")

    for i in range(len(ja_systems)):
        ax1.text(x[i] - w, acc_v[i] + 1.2, f"{acc_v[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color=C_BLUE, fontweight="bold")
        ax1.text(x[i], clean_v[i] + 1.2, f"{clean_v[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color=C_GREEN, fontweight="bold")
        ax1.text(x[i] + w, bs_v[i] + 1.2, f"{bs_v[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color=C_ORANGE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[1] for s in ja_systems])
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Japanese JQaRA (100% Open-Weight: ruri-v3 + Gemma 4 12B)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4, ncol=3)

    # --- Panel (b): Qwen3-Embedding-4B 3-Seed Reproducibility (Before vs After #31) ---
    ms_before = pub2["pillar1"]["multiseed_summary"]
    ms_after = issue31["multiseed_summary"]
    ms_specs = [
        ("Static Top-K Vector RAG", "Static\nTop-K", ms_after, C_GRAY),
        ("MemoryBank (Ebbinghaus)", "Memory\nBank", ms_after, "#9CA3AF"),
        ("Hybrid + Reranker (bge-reranker-v2-m3)", "Hybrid+\nReranker", ms_after, C_ORANGE),
        ("AHS [Lean]", "AHS [Lean]\n(Before #31)", ms_before, C_SKY),
        ("AHS [Lean]", "AHS [Lean]\n(After #31)", ms_after, C_BLUE),
        ("AHS [Lean] + Reranker (bge-reranker-v2-m3)", "AHS+RR\n(After #31)", ms_after, C_GREEN),
    ]
    x2 = np.arange(len(ms_specs))
    r3_m = [_find_row(s[2], s[0])["v2_r3_mean"] * 100.0 for s in ms_specs]
    r3_sd = [_find_row(s[2], s[0])["v2_r3_sd"] * 100.0 for s in ms_specs]
    ax2.bar(
        x2,
        r3_m,
        yerr=r3_sd,
        capsize=3.5,
        color=[s[3] for s in ms_specs],
        edgecolor=C_DARK,
        linewidth=0.6,
        error_kw={"elinewidth": 1.1, "ecolor": C_DARK},
        width=0.62,
    )
    for i, (m, sd) in enumerate(zip(r3_m, r3_sd)):
        ax2.text(x2[i], m + sd + 1.8, f"{m:.1f}%\n(±{sd:.1f})", ha="center", va="bottom", fontsize=6.9, fontweight="bold" if i >= 4 else "normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[1] for s in ms_specs], fontsize=7.5)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Revised v2 Recall@3 (Mean ± SD, 3 Seeds)")
    ax2.set_title("(b) Qwen3-Embedding-4B 3-Seed Reproducibility (N=15 × 3)")

    fig.tight_layout()
    _save_fig(fig, "fig4_ja_openweight_and_3seed")


def main() -> int:
    _configure_style()
    pub1 = json.loads((DOCS / "pub_step1_sota_baselines.json").read_text(encoding="utf-8"))
    pub2 = json.loads((DOCS / "pub_step2_generalization.json").read_text(encoding="utf-8"))
    issue31 = json.loads((DOCS / "issue31_autoimmune_fix.json").read_text(encoding="utf-8"))

    make_fig1_n45_ablation_and_pareto(pub2, issue31)
    make_fig2_vocab_drift(pub1)
    make_fig3_longmemeval_cost(pub2)
    make_fig4_ja_and_3seed(pub2, issue31)

    generated = sorted(p.name for p in OUT_DIR.glob("*.pdf"))
    print(f"Generated {len(generated)} publication figures in {OUT_DIR}: {generated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
