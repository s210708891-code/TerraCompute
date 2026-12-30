"""Cost-only scheduler: greedily minimizes nominal Spot compute price."""

from __future__ import annotations

import math

import pandas as pd

from jobs.validator import JobSpec
from scheduler import (
    ScheduleDecision,
    _validate_breakdown,
    build_decision_from_breakdown,
    evaluate_slot_with_ml_prob,
    filter_feasible_slots,
    filter_valid_slots,
)


def schedule_cost_only(
    job: JobSpec,
    regions_df: pd.DataFrame,
) -> ScheduleDecision:
    """Choose the feasible (region, hour) slot with the lowest nominal Spot price.

    Intentionally ignores carbon intensity AND Spot interruption/recovery risk when
    ranking slots — exposing the classic FinOps pitfall where the cheapest hourly
    Spot region may incur higher emissions and costly interruptions.
    """
    if regions_df is None or regions_df.empty:
        raise ValueError("Cannot run Cost-Only scheduler: regional dataset is empty.")

    raw_candidates = filter_feasible_slots(job, regions_df, allow_relaxed_capacity=True)
    if raw_candidates.empty:
        raw_candidates = regions_df.copy()

    candidates, excluded_count, excluded_regions, excluded_reasons = filter_valid_slots(raw_candidates)
    if candidates.empty:
        # Preserve fallback to full dataset if feasible subset held only invalid slots
        fallback_df, fb_excl, fb_regs, fb_reasons = filter_valid_slots(regions_df)
        excluded_count += fb_excl
        for reg in fb_regs:
            if reg not in excluded_regions:
                excluded_regions.append(reg)
        for reason in fb_reasons:
            if reason not in excluded_reasons and len(excluded_reasons) < 12:
                excluded_reasons.append(reason)
        candidates = fallback_df

    if candidates.empty:
        detail = "; ".join(excluded_reasons[:5]) if excluded_reasons else "no valid regional slots"
        raise ValueError(
            f"No valid scheduling candidates remain for job '{job.job_id}' in Cost-Only "
            f"scheduler after filtering invalid/UNAVAILABLE slots "
            f"(excluded={excluded_count}; reasons: {detail})."
        )

    # Rank strictly by nominal base compute + egress + storage (no interruption penalty)
    def _nominal_cost(row: pd.Series) -> float:
        compute_hr = (
            job.vcpu_required * float(row["spot_price_per_vcpu_hr"])
            + job.memory_gb_required * float(row["memory_price_per_gb_hr"])
        )
        data_gb = job.workload_size_mb / 1024.0
        storage = data_gb * float(row["storage_price_per_gb_hr"]) * job.estimated_duration_hours
        transfer = job.data_transfer_gb * float(row["egress_price_per_gb"])
        return compute_hr * job.estimated_duration_hours + storage + transfer

    candidates = candidates.copy()
    candidates["_nominal_cost"] = candidates.apply(_nominal_cost, axis=1)
    candidates = candidates.sort_values(by=["_nominal_cost", "hour_offset"], ascending=[True, True])

    best_row = None
    breakdown = None
    for _, row in candidates.iterrows():
        nom_val = float(row["_nominal_cost"])
        if not math.isfinite(nom_val):
            excluded_count += 1
            reg_id = str(row.get("region", "unknown"))
            if reg_id not in excluded_regions:
                excluded_regions.append(reg_id)
            continue
        bd = evaluate_slot_with_ml_prob(
            job=job,
            slot_row=row,
            checkpoint_interval_hours=job.checkpoint_interval_hours,
            pricing_tier="spot",
        )
        if _validate_breakdown(bd):
            best_row = row
            breakdown = bd
            break
        excluded_count += 1
        reg_id = str(row.get("region", "unknown"))
        if reg_id not in excluded_regions:
            excluded_regions.append(reg_id)
        msg = f"{reg_id}: non-finite computed cost/energy/CO2e breakdown"
        if msg not in excluded_reasons and len(excluded_reasons) < 12:
            excluded_reasons.append(msg)

    if best_row is None or breakdown is None:
        detail = "; ".join(excluded_reasons[:5]) if excluded_reasons else "non-finite breakdown"
        raise ValueError(
            f"No valid scheduling candidates remain for job '{job.job_id}' in Cost-Only "
            f"scheduler after breakdown validation (excluded={excluded_count}; reasons: {detail})."
        )

    deadline_feasible = (breakdown.hour_offset + breakdown.total_effective_hours) <= job.deadline_hours

    return build_decision_from_breakdown(
        job=job,
        strategy="Cost-Only",
        breakdown=breakdown,
        deadline_feasible=deadline_feasible,
        objective_score=round(float(best_row["_nominal_cost"]), 6),
        metadata={
            "algorithm": "Greedy Nominal Spot Price Minimizer",
            "nominal_cost_ranking_usd": round(float(best_row["_nominal_cost"]), 6),
            "carbon_aware": False,
            "spot_risk_aware": False,
            "checkpoint_optimized": False,
            "excluded_invalid_slots_count": excluded_count,
            "excluded_regions": excluded_regions,
            "excluded_invalid_reasons": excluded_reasons,
            "assumptions": "Minimizes hourly Spot + base storage + transfer price without pricing interruption risk or CO2e.",
        },
    )
