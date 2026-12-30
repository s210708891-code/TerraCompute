"""Four independent batch scheduling strategies for TerraCompute."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import math

import pandas as pd

from carbon.calculator import CostEnergyCarbonBreakdown, estimate_job_metrics
from jobs.validator import JobSpec


_REQUIRED_NUMERIC_SLOT_FIELDS = (
    "hour_offset",
    "spot_price_per_vcpu_hr",
    "on_demand_price_per_vcpu_hr",
    "memory_price_per_gb_hr",
    "storage_price_per_gb_hr",
    "egress_price_per_gb",
    "power_watts_per_vcpu",
    "memory_watts_per_gb",
    "pue",
    "carbon_intensity_gco2_per_kwh",
    "available_vcpu",
    "available_memory_gb",
)


def _to_finite_float(value: Any) -> Optional[float]:
    """Return finite float if valid, otherwise None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _validate_slot_row(
    row: pd.Series,
    pricing_tier: str = "spot",
) -> Tuple[bool, List[str], Optional[float]]:
    """Validate a candidate regional slot before scheduling (never fabricates values).

    - ``pricing_tier == "on_demand"`` validates ``on_demand_pricing_source`` and
      ``on_demand_price_per_vcpu_hr`` (skipping Spot-only price & interruption probability).
    - ``pricing_tier == "spot"`` validates ``spot_pricing_source``,
      ``spot_price_per_vcpu_hr``, and interruption probability in ``[0, 1]``
      (skipping On-Demand-only price).
    - Falls back to legacy ``pricing_source`` when tier-specific columns are absent.
    """
    if pricing_tier not in ("spot", "on_demand"):
        raise ValueError(f"pricing_tier must be 'spot' or 'on_demand', got {pricing_tier!r}.")

    from data.provenance import resolve_tier_pricing_source

    reasons: List[str] = []
    region = str(row.get("region", "unknown"))

    tier_label = "On-Demand pricing" if pricing_tier == "on_demand" else "Spot pricing"
    if resolve_tier_pricing_source(row, pricing_tier) == "UNAVAILABLE":
        reasons.append(f"{region}: {tier_label} marked UNAVAILABLE")

    for src_col, label in (
        ("carbon_source", "carbon"),
        ("data_source", "data_source"),
    ):
        src_val = row.get(src_col)
        if src_val is not None and not pd.isna(src_val) and str(src_val).strip().upper() == "UNAVAILABLE":
            reasons.append(f"{region}: {label} marked UNAVAILABLE")

    excluded_price_col = "spot_price_per_vcpu_hr" if pricing_tier == "on_demand" else "on_demand_price_per_vcpu_hr"
    required_fields = tuple(c for c in _REQUIRED_NUMERIC_SLOT_FIELDS if c != excluded_price_col)
    for col in required_fields:
        val = _to_finite_float(row.get(col))
        if val is None:
            reasons.append(f"{region}: missing/non-finite {col}")
        elif col == "pue" and val <= 0.0:
            reasons.append(f"{region}: non-positive {col}={val}")
        elif val < 0.0:
            reasons.append(f"{region}: negative {col}={val}")

    if pricing_tier == "on_demand":
        p_hr: Optional[float] = 0.0
    else:
        p_raw = (
            row.get("predicted_interruption_prob_hr")
            if "predicted_interruption_prob_hr" in row
            else row.get("spot_interruption_rate_hist")
        )
        p_hr = _to_finite_float(p_raw)
        if p_hr is None or p_hr < 0.0 or p_hr > 1.0:
            reasons.append(f"{region}: invalid interruption probability {p_raw!r}")

    return len(reasons) == 0, reasons, p_hr


def _validate_breakdown(bd: Any) -> bool:
    """Confirm all objective-relevant CostEnergyCarbonBreakdown values are finite."""
    fields = (
        bd.total_cost_usd,
        bd.total_energy_kwh,
        bd.total_co2e_kg,
        bd.interruption_prob_job,
        bd.lost_work_hours,
        bd.total_recovery_time_hours,
        bd.total_effective_hours,
        bd.recovery_overhead_pct,
    )
    return all(_to_finite_float(v) is not None for v in fields)


def filter_valid_slots(
    df: pd.DataFrame,
    max_reasons: int = 12,
    pricing_tier: str = "spot",
) -> Tuple[pd.DataFrame, int, List[str], List[str]]:
    """Filter a regional slot DataFrame to valid, finite, non-UNAVAILABLE rows.

    Returns ``(valid_df, excluded_count, excluded_regions, excluded_reasons)``.
    """
    if pricing_tier not in ("spot", "on_demand"):
        raise ValueError(f"pricing_tier must be 'spot' or 'on_demand', got {pricing_tier!r}.")
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else []), 0, [], []

    keep_indices: List[Any] = []
    excluded_count = 0
    excluded_regions: List[str] = []
    excluded_reasons: List[str] = []

    for idx, row in df.iterrows():
        ok, reasons, _ = _validate_slot_row(row, pricing_tier=pricing_tier)
        if ok:
            keep_indices.append(idx)
        else:
            excluded_count += 1
            reg_id = str(row.get("region", "unknown"))
            if reg_id not in excluded_regions:
                excluded_regions.append(reg_id)
            for reason in reasons:
                if reason not in excluded_reasons and len(excluded_reasons) < max_reasons:
                    excluded_reasons.append(reason)

    return df.loc[keep_indices].copy(), excluded_count, excluded_regions, excluded_reasons


@dataclass
class ScheduleDecision:
    """Standardized output produced by all four scheduling strategies."""

    job_id: str
    strategy: str
    region: str
    start_hour: int
    checkpoint_interval_hours: float
    pricing_tier: str
    deadline_feasible: bool
    estimated_cost_usd: float
    base_compute_cost_usd: float
    checkpoint_cost_usd: float
    recovery_cost_usd: float
    storage_cost_usd: float
    transfer_cost_usd: float
    estimated_energy_kwh: float
    estimated_co2e_kg: float
    predicted_interruption_prob: float
    expected_interruptions: float
    expected_lost_work_hours: float
    expected_recovery_time_hours: float
    expected_total_duration_hours: float
    recovery_overhead_pct: float
    objective_score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_decision_from_breakdown(
    job: JobSpec,
    strategy: str,
    breakdown: CostEnergyCarbonBreakdown,
    deadline_feasible: bool,
    objective_score: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ScheduleDecision:
    """Convert a CostEnergyCarbonBreakdown into a standardized ScheduleDecision."""
    return ScheduleDecision(
        job_id=job.job_id,
        strategy=strategy,
        region=breakdown.region,
        start_hour=breakdown.hour_offset,
        checkpoint_interval_hours=breakdown.checkpoint_interval_hours,
        pricing_tier=breakdown.pricing_tier,
        deadline_feasible=deadline_feasible,
        estimated_cost_usd=breakdown.total_cost_usd,
        base_compute_cost_usd=breakdown.base_compute_cost_usd,
        checkpoint_cost_usd=breakdown.checkpoint_cost_usd,
        recovery_cost_usd=breakdown.recovery_cost_usd,
        storage_cost_usd=breakdown.storage_cost_usd,
        transfer_cost_usd=breakdown.transfer_cost_usd,
        estimated_energy_kwh=breakdown.total_energy_kwh,
        estimated_co2e_kg=breakdown.total_co2e_kg,
        predicted_interruption_prob=breakdown.interruption_prob_job,
        expected_interruptions=breakdown.expected_interruptions,
        expected_lost_work_hours=breakdown.lost_work_hours,
        expected_recovery_time_hours=breakdown.total_recovery_time_hours,
        expected_total_duration_hours=breakdown.total_effective_hours,
        recovery_overhead_pct=breakdown.recovery_overhead_pct,
        objective_score=objective_score,
        metadata=metadata or {},
    )


def filter_feasible_slots(
    job: JobSpec,
    regions_df: pd.DataFrame,
    allow_relaxed_capacity: bool = False,
) -> pd.DataFrame:
    """Return candidate (region, hour_offset) slots satisfying capacity and base deadline."""
    cap_mask = (
        (regions_df["available_vcpu"] >= job.vcpu_required)
        & (regions_df["available_memory_gb"] >= job.memory_gb_required)
    )
    deadline_mask = (
        regions_df["hour_offset"] + math.ceil(job.estimated_duration_hours) <= job.deadline_hours
    )
    # Include fractional deadline tolerance when job fits within exact float deadline
    exact_deadline_mask = (
        regions_df["hour_offset"] + job.estimated_duration_hours <= job.deadline_hours
    )
    candidates = regions_df[cap_mask & deadline_mask].copy()
    if candidates.empty:
        candidates = regions_df[cap_mask & exact_deadline_mask].copy()
    if candidates.empty and allow_relaxed_capacity:
        candidates = regions_df[exact_deadline_mask].copy()
    return candidates


def evaluate_slot_with_ml_prob(
    job: JobSpec,
    slot_row: pd.Series,
    checkpoint_interval_hours: float,
    pricing_tier: str = "spot",
    prob_hr_override: Optional[float] = None,
) -> CostEnergyCarbonBreakdown:
    """Evaluate a single placement slot using carbon.calculator."""
    p_hr = prob_hr_override
    if p_hr is None and "predicted_interruption_prob_hr" in slot_row:
        p_hr = float(slot_row["predicted_interruption_prob_hr"])
    return estimate_job_metrics(
        region_row=slot_row,
        vcpu_required=job.vcpu_required,
        memory_gb_required=job.memory_gb_required,
        duration_hours=job.estimated_duration_hours,
        workload_size_mb=job.workload_size_mb,
        data_transfer_gb=job.data_transfer_gb,
        checkpoint_interval_hours=checkpoint_interval_hours,
        pricing_tier=pricing_tier,
        interruption_prob_hr=p_hr,
    )


def get_all_strategies():
    """Convenience helper returning the four strategy callables without circular imports."""
    from scheduler.traditional import schedule_traditional
    from scheduler.cost_only import schedule_cost_only
    from scheduler.carbon_only import schedule_carbon_only
    from scheduler.optimizer import schedule_terracompute

    return {
        "Traditional": schedule_traditional,
        "Cost-Only": schedule_cost_only,
        "Carbon-Only": schedule_carbon_only,
        "TerraCompute": schedule_terracompute,
    }


__all__ = [
    "ScheduleDecision",
    "build_decision_from_breakdown",
    "filter_feasible_slots",
    "filter_valid_slots",
    "evaluate_slot_with_ml_prob",
    "get_all_strategies",
    "_REQUIRED_NUMERIC_SLOT_FIELDS",
    "_to_finite_float",
    "_validate_slot_row",
    "_validate_breakdown",
]
