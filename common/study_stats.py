"""Small-sample statistics for multi-seed training studies (mean, std, t-based 95% CI)."""
from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

# Two-sided 95% Student-t critical values by degrees of freedom.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042,
}


def t_critical_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T95:
        return _T95[df]
    if df > 30:
        return 1.960
    # Between tabulated values: use the next smaller df (conservative).
    return _T95[max(k for k in _T95 if k < df)]


def describe(values: Sequence[float]) -> Dict[str, float]:
    """Mean, sample std, and t-based 95% CI half-width."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci95": float("nan")}
    mean = sum(values) / n
    if n == 1:
        return {"n": 1, "mean": mean, "std": float("nan"), "ci95": float("nan")}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(var)
    return {"n": n, "mean": mean, "std": std, "ci95": t_critical_95(n - 1) * std / math.sqrt(n)}


def paired_differences(
    values: Mapping[int, float],
    reference: Mapping[int, float],
) -> Dict[str, float]:
    """Per-seed differences (values - reference) over seeds present in both."""
    seeds = sorted(set(values) & set(reference))
    diffs = [values[s] - reference[s] for s in seeds]
    stats = describe(diffs)
    stats["positive"] = sum(1 for d in diffs if d > 0)
    stats["t"] = (
        stats["mean"] / (stats["std"] / math.sqrt(stats["n"]))
        if stats["n"] > 1 and stats["std"] > 0
        else float("nan")
    )
    return stats


def two_sided_p_value(t_stat: float, df: int) -> float:
    """Two-sided p-value for a t statistic; NaN when scipy is unavailable."""
    if df <= 0 or math.isnan(t_stat):
        return float("nan")
    try:
        from scipy import stats  # type: ignore
    except ImportError:
        return float("nan")
    return float(2.0 * stats.t.sf(abs(t_stat), df))
