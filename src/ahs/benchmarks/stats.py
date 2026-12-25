"""Zero-dependency paired statistical tests for publication-grade benchmark evaluation.

Provides:
  - Paired Bootstrap 95% confidence intervals and finite-sample two-sided percentile bootstrap p-values
  - Exact two-sided McNemar binomial test for paired binary outcomes (overflow-safe arbitrary precision)
  - Exact conditional DP (n_nz <= 25, including ties via doubled integer ranks) and tie-/continuity-corrected
    asymptotic Wilcoxon signed-rank test
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _validate_paired_arrays(a: Sequence[float], b: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have equal length, got {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("Paired arrays must be non-empty")
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("Paired arrays must contain only finite numbers")
    return arr_a, arr_b


@dataclass
class PairedBootstrapResult:
    n: int
    mean_a: float
    mean_b: float
    delta_mean: float
    ci_low: float
    ci_high: float
    alpha: float
    p_value_two_sided: float

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


@dataclass
class McNemarResult:
    n: int
    n10_a_wins: int
    n01_b_wins: int
    discordant: int
    p_value_exact: float
    chi2_cc: float

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


@dataclass
class WilcoxonResult:
    n: int
    n_nonzero: int
    w_plus: float
    w_minus: float
    statistic: float
    p_value: float
    method: str  # "exact" or "normal_approx"

    def to_dict(self) -> Dict[str, float | int | str]:
        return asdict(self)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> PairedBootstrapResult:
    """Compute paired bootstrap confidence interval and two-sided percentile bootstrap p-value for (a - b)."""
    if int(n_resamples) < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr_a, arr_b = _validate_paired_arrays(a, b)
    diffs = arr_a - arr_b
    n = int(diffs.size)
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    delta = float(np.mean(diffs))

    if np.all(diffs == diffs[0]):
        if abs(delta) <= 1e-12:
            p_val = 1.0
        else:
            # Bound below by both the Monte Carlo resolution 2/(B+1) and exact sign probability 2^(1-n)
            p_val = min(1.0, max(2.0 / float(int(n_resamples) + 1), float(2.0 ** (1 - n))))
        return PairedBootstrapResult(
            n=n,
            mean_a=mean_a,
            mean_b=mean_b,
            delta_mean=delta,
            ci_low=delta,
            ci_high=delta,
            alpha=float(alpha),
            p_value_two_sided=p_val,
        )

    rng = np.random.default_rng(seed)
    b_int = int(n_resamples)
    idx = rng.integers(0, n, size=(b_int, n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Finite-sample two-sided percentile bootstrap p-value (Phipson & Smyth 2010: (1 + k)/(B + 1))
    p_le0 = (1.0 + float(np.sum(boot_means <= 0.0))) / float(b_int + 1)
    p_ge0 = (1.0 + float(np.sum(boot_means >= 0.0))) / float(b_int + 1)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))

    return PairedBootstrapResult(
        n=n,
        mean_a=mean_a,
        mean_b=mean_b,
        delta_mean=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=float(alpha),
        p_value_two_sided=p_two,
    )


def exact_mcnemar_test(a_binary: Sequence[float], b_binary: Sequence[float], *, threshold: float = 0.5) -> McNemarResult:
    """Exact two-sided binomial McNemar test on paired binary indicators (a >= threshold vs b >= threshold)."""
    arr_a, arr_b = _validate_paired_arrays(a_binary, b_binary)
    ba = arr_a >= threshold
    bb = arr_b >= threshold
    n10 = int(np.sum(ba & (~bb)))
    n01 = int(np.sum((~ba) & bb))
    disc = n10 + n01
    if disc == 0:
        return McNemarResult(n=int(arr_a.size), n10_a_wins=0, n01_b_wins=0, discordant=0, p_value_exact=1.0, chi2_cc=0.0)

    k = min(n10, n01)
    # Exact two-sided binomial probability under p=0.5 using overflow-safe integer true division
    tail = sum(math.comb(disc, i) for i in range(k + 1))
    p_exact = min(1.0, 2.0 * (tail / (1 << disc)))
    chi2_cc = ((max(0.0, abs(n10 - n01) - 1.0)) ** 2) / float(disc)
    return McNemarResult(
        n=int(arr_a.size),
        n10_a_wins=n10,
        n01_b_wins=n01,
        discordant=disc,
        p_value_exact=p_exact,
        chi2_cc=chi2_cc,
    )


def _rank_abs_with_ties(abs_vals: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Assign 1-indexed average ranks to positive values and return tie group sizes."""
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_vals = abs_vals[order]
    n = int(sorted_vals.size)
    ranks = np.empty(n, dtype=np.float64)
    tie_sizes: List[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_vals[j] - sorted_vals[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def wilcoxon_signed_rank_test(a: Sequence[float], b: Sequence[float]) -> WilcoxonResult:
    """Two-sided Wilcoxon signed-rank test (exact conditional DP for n_nz <= 25 incl. ties, else normal approx)."""
    arr_a, arr_b = _validate_paired_arrays(a, b)
    diffs = arr_a - arr_b
    nz_mask = np.abs(diffs) > 1e-12
    nz = diffs[nz_mask]
    n_nz = int(nz.size)
    if n_nz == 0:
        return WilcoxonResult(
            n=int(arr_a.size),
            n_nonzero=0,
            w_plus=0.0,
            w_minus=0.0,
            statistic=0.0,
            p_value=1.0,
            method="exact",
        )

    ranks, tie_sizes = _rank_abs_with_ties(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_plus, w_minus)

    if n_nz <= 25:
        # Average ranks 0.5*((i+1)+j) are always exact half-integers, so doubled ranks are exact integers
        # even in the presence of arbitrary ties; subset-sum DP computes the exact conditional p-value.
        doubled_ranks = [int(round(2.0 * float(r))) for r in ranks]
        max_sum = sum(doubled_ranks)
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        cur_max = 0
        for dr in doubled_ranks:
            cur_max += dr
            for s in range(cur_max, dr - 1, -1):
                dp[s] += dp[s - dr]
        target = int(round(2.0 * w_stat))
        tail_count = sum(dp[: target + 1])
        p_val = min(1.0, 2.0 * (tail_count / (1 << n_nz)))
        method = "exact"
    else:
        mean_w = n_nz * (n_nz + 1.0) / 4.0
        tie_corr = sum(t * (t * t - 1) for t in tie_sizes) / 48.0
        var_w = (n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0) - tie_corr
        if var_w <= 1e-12:
            p_val = 1.0
        else:
            # Continuity correction toward mean_w
            z = max(0.0, abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
            p_val = min(1.0, math.erfc(z / math.sqrt(2.0)))
        method = "normal_approx"

    return WilcoxonResult(
        n=int(arr_a.size),
        n_nonzero=n_nz,
        w_plus=w_plus,
        w_minus=w_minus,
        statistic=w_stat,
        p_value=p_val,
        method=method,
    )


def sig_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "n.s."


def format_p_value(p_value: float) -> str:
    if p_value < 1e-4:
        return "<0.0001***"
    return f"{p_value:.4f}{sig_stars(p_value)}"
