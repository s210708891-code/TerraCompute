"""Benchmark metric aggregation and comparison helpers."""

from __future__ import annotations

from typing import Any, Dict, List

import math

import pandas as pd

STRATEGY_ORDER = ("Traditional", "Cost-Only", "Carbon-Only", "TerraCompute")


def compute_savings_pct(baseline_value: float, candidate_value: float) -> float:
    """Compute percentage reduction relative to baseline (positive = improvement/saving).

    Formula: ((baseline_value - candidate_value) / baseline_value) * 100
    Returns 0.0 safely if baseline is non-positive or inputs are non-finite.
    """
    try:
        b = float(baseline_value)
        c = float(candidate_value)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(b) and math.isfinite(c)) or b <= 1e-12:
        return 0.0
    return round(((b - c) / b) * 100.0, 2)


def format_savings_label(saving_pct: float, strategy: str = "") -> str:
    """Format savings percentage unambiguously so positive savings never read as increases."""
    if strategy == "Traditional":
        return "Baseline (0.00%)"
    try:
        val = float(saving_pct)
    except (TypeError, ValueError):
        return "0.00% vs Traditional"
    if not math.isfinite(val):
        return "N/A vs Traditional"
    if val > 0.0:
        return f"{val:.2f}% saved vs Traditional"
    if val < 0.0:
        return f"{abs(val):.2f}% higher than Traditional"
    return "0.00% vs Traditional"


def _norm_lower_better(values: List[float]) -> List[float]:
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    span = vmax - vmin
    if span <= 1e-12:
        return [0.0 for _ in values]
    return [(v - vmin) / span for v in values]


def compute_strategy_highlights(summary_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Best Cost, Best Carbon, and Best Overall strategies dynamically.

    Best Overall uses a transparent, normalized lower-is-better composite score:
      0.30 * norm(cost) + 0.35 * norm(CO2e) + 0.25 * norm(SLA miss %) + 0.10 * norm(recovery overhead %)
    Never hardcodes a winner — reflects the actual benchmark numbers honestly.
    """
    if not summary_rows:
        return {}

    valid_rows = [dict(r) for r in summary_rows if isinstance(r, dict) and r.get("strategy")]
    if not valid_rows:
        return {}

    best_cost = min(valid_rows, key=lambda r: float(r.get("total_cost_usd", float("inf"))))
    best_carbon = min(valid_rows, key=lambda r: float(r.get("total_co2e_kg", float("inf"))))

    costs = [float(r.get("total_cost_usd", 0.0)) for r in valid_rows]
    co2s = [float(r.get("total_co2e_kg", 0.0)) for r in valid_rows]
    sla_misses = [max(0.0, 100.0 - float(r.get("deadline_success_rate_pct", 0.0))) for r in valid_rows]
    overheads = [float(r.get("recovery_overhead_pct", 0.0)) for r in valid_rows]

    cn = _norm_lower_better(costs)
    gn = _norm_lower_better(co2s)
    sn = _norm_lower_better(sla_misses)
    on = _norm_lower_better(overheads)

    scored = []
    for i, r in enumerate(valid_rows):
        score = 0.30 * cn[i] + 0.35 * gn[i] + 0.25 * sn[i] + 0.10 * on[i]
        scored.append((score, r))
    best_overall_score, best_overall = min(scored, key=lambda pair: pair[0])

    return {
        "best_cost": best_cost,
        "best_carbon": best_carbon,
        "best_overall": best_overall,
        "best_overall_score": round(float(best_overall_score), 4),
    }


def summarize_strategy_metrics(detail_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-job simulation metrics into strategy-level benchmark rows."""
    if not detail_rows:
        return []

    df = pd.DataFrame(detail_rows)
    grouped_rows: List[Dict[str, Any]] = []

    for strategy in STRATEGY_ORDER:
        sub = df[df["strategy"] == strategy]
        if sub.empty:
            continue
        total_base_hours = float(sub["base_duration_hours"].sum()) if "base_duration_hours" in sub else 1.0
        total_lost = float(sub["avg_lost_work_hours"].sum())
        total_rec = float(sub["avg_recovery_time_hours"].sum())
        total_ckpt = float(sub["avg_checkpoint_time_hours"].sum()) if "avg_checkpoint_time_hours" in sub else 0.0
        overhead_pct = ((total_ckpt + total_rec) / max(total_base_hours, 1e-9)) * 100.0

        grouped_rows.append(
            {
                "strategy": strategy,
                "total_cost_usd": round(float(sub["cost_usd"].sum()), 4),
                "total_energy_kwh": round(float(sub["energy_kwh"].sum()), 4),
                "total_co2e_kg": round(float(sub["co2e_kg"].sum()), 4),
                "deadline_success_rate_pct": round(float(sub["deadline_met_rate_pct"].mean()), 2),
                "total_interruptions": round(float(sub["avg_interruptions"].sum()), 3),
                "total_lost_work_hours": round(total_lost, 4),
                "total_recovery_time_hours": round(total_rec, 4),
                "recovery_overhead_pct": round(overhead_pct, 2),
                "cost_saving_vs_traditional_pct": 0.0,
                "co2e_saving_vs_traditional_pct": 0.0,
            }
        )

    baseline = next((r for r in grouped_rows if r["strategy"] == "Traditional"), None)
    if baseline:
        for row in grouped_rows:
            row["cost_saving_vs_traditional_pct"] = compute_savings_pct(
                baseline["total_cost_usd"], row["total_cost_usd"]
            )
            row["co2e_saving_vs_traditional_pct"] = compute_savings_pct(
                baseline["total_co2e_kg"], row["total_co2e_kg"]
            )

    return grouped_rows


def build_comparison_dataframe(summary_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Format strategy summary rows as a clean display DataFrame."""
    df = pd.DataFrame(summary_rows)
    if df.empty:
        return df
    order_map = {name: idx for idx, name in enumerate(STRATEGY_ORDER)}
    df["_order"] = df["strategy"].map(lambda s: order_map.get(s, 99))
    df = df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return df
