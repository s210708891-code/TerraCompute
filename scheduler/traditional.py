"""Traditional baseline scheduler: immediate On-Demand execution in default region."""

from __future__ import annotations

import pandas as pd

from jobs.validator import JobSpec
from scheduler import (
    ScheduleDecision,
    _validate_breakdown,
    build_decision_from_breakdown,
    evaluate_slot_with_ml_prob,
    filter_valid_slots,
)

DEFAULT_REGION = "us-east-1-sim"


def schedule_traditional(
    job: JobSpec,
    regions_df: pd.DataFrame,
    default_region: str = DEFAULT_REGION,
) -> ScheduleDecision:
    """Schedule immediately (hour 0) in the home region on On-Demand pricing.

    Represents a conventional carbon-agnostic, Spot-agnostic FIFO cloud scheduler:
    - No regional migration or temporal shifting.
    - On-Demand compute eliminates Spot interruption risk at a higher unit price.
    - Uses user-specified checkpoint interval (or coarse default) as baseline.
    """
    if regions_df is None or regions_df.empty:
        raise ValueError("Cannot run Traditional scheduler: regional dataset is empty.")

    valid_df, excluded_count, excluded_regions, excluded_reasons = filter_valid_slots(
        regions_df, pricing_tier="on_demand"
    )
    if valid_df.empty:
        detail = "; ".join(excluded_reasons[:5]) if excluded_reasons else "no valid regional slots"
        raise ValueError(
            f"No valid scheduling candidates remain for job '{job.job_id}' in Traditional "
            f"scheduler after filtering invalid/UNAVAILABLE slots "
            f"(excluded={excluded_count}; reasons: {detail})."
        )

    preferred_rows = valid_df[
        (valid_df["region"] == default_region) & (valid_df["hour_offset"] == 0)
    ]
    hour0_rows = valid_df[valid_df["hour_offset"] == 0]
    default_region_excluded = preferred_rows.empty and (default_region in excluded_regions)

    ordered_candidates = pd.concat(
        [preferred_rows, hour0_rows, valid_df], axis=0
    )
    ordered_candidates = ordered_candidates[~ordered_candidates.index.duplicated(keep="first")]

    chosen_bd = None
    for _, row in ordered_candidates.iterrows():
        bd = evaluate_slot_with_ml_prob(
            job=job,
            slot_row=row,
            checkpoint_interval_hours=job.checkpoint_interval_hours,
            pricing_tier="on_demand",
            prob_hr_override=0.0,
        )
        if _validate_breakdown(bd):
            chosen_bd = bd
            break
        excluded_count += 1
        reg_id = str(row.get("region", "unknown"))
        if reg_id not in excluded_regions:
            excluded_regions.append(reg_id)
        msg = f"{reg_id}: non-finite computed cost/energy/CO2e breakdown"
        if msg not in excluded_reasons and len(excluded_reasons) < 12:
            excluded_reasons.append(msg)

    if chosen_bd is None:
        detail = "; ".join(excluded_reasons[:5]) if excluded_reasons else "non-finite breakdown"
        raise ValueError(
            f"No valid scheduling candidates remain for job '{job.job_id}' in Traditional "
            f"scheduler after breakdown validation (excluded={excluded_count}; reasons: {detail})."
        )

    deadline_feasible = (chosen_bd.hour_offset + chosen_bd.total_effective_hours) <= job.deadline_hours

    return build_decision_from_breakdown(
        job=job,
        strategy="Traditional",
        breakdown=chosen_bd,
        deadline_feasible=deadline_feasible,
        objective_score=None,
        metadata={
            "algorithm": "Immediate FIFO On-Demand Baseline",
            "default_region": default_region,
            "default_region_excluded": default_region_excluded,
            "time_shifting": False,
            "carbon_aware": False,
            "spot_risk_aware": False,
            "excluded_invalid_slots_count": excluded_count,
            "excluded_regions": excluded_regions,
            "excluded_invalid_reasons": excluded_reasons,
            "assumptions": "Immediate start at hour_offset=0 on reliable On-Demand instances.",
        },
    )
