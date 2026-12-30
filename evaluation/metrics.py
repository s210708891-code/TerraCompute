"""Benchmark metric aggregation and comparison helpers."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

STRATEGY_ORDER = ("Traditional", "Cost-Only", "Carbon-Only", "TerraCompute")


def compute_savings_pct(baseline_value: float, candidate_value: float) -> float:
    """Compute percentage reduction relative to baseline (positive = reduction/saving)."""
    if baseline_value <= 1e-12:
        return 0.0
    return round(((baseline_value - candidate_value) / baseline_value) * 100.0, 2)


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
