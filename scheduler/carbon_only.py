"""Carbon-only scheduler: greedily minimizes grid carbon intensity (gCO2/kWh)."""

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


def schedule_carbon_only(
    job: JobSpec,
    regions_df: pd.DataFrame,
) -> ScheduleDecision:
    """Select the feasible (region, hour) slot with the lowest base CO2e emissions.

    Ignores compute price and Spot interruption probability when ranking slots,
    illustrating the trade-off between pure carbon minimization, budget, and
    reliability.
    """
    if regions_df is None or regions_df.empty:
        raise ValueError("Cannot run Carbon-Only scheduler: regional dataset is empty.")

    raw_candidates = filter_feasible_slots(job, regions_df, allow_relaxed_capacity=True)
    if raw_candidates.empty:
        raw_candidates = regions_df.copy()

    candidates, excluded_count, excluded_regions, excluded_reasons = filter_valid_slots(raw_candidates)
    if candidates.empty:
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
            f"No valid scheduling candidates remain for job '{job.job_id}' in Carbon-Only "
            f"scheduler after filtering invalid/UNAVAILABLE slots "
            f"(excluded={excluded_count}; reasons: {detail})."
        )

    def _base_co2e(row: pd.Series) -> float:
        it_watts = (
            job.vcpu_required * float(row["power_watts_per_vcpu"])
            + job.memory_gb_required * float(row["memory_watts_per_gb"])
        )
        energy_kwh = (it_watts / 1000.0) * float(row["pue"]) * job.estimated_duration_hours
        return energy_kwh * (float(row["carbon_intensity_gco2_per_kwh"]) / 1000.0)

    candidates = candidates.copy()
    candidates["_base_co2e"] = candidates.apply(_base_co2e, axis=1)
    candidates = candidates.sort_values(
        by=["_base_co2e", "carbon_intensity_gco2_per_kwh", "hour_offset"],
        ascending=[True, True, True],
    )

    best_row = None
    breakdown = None
    for _, row in candidates.iterrows():
        co2_val = float(row["_base_co2e"])
        if not math.isfinite(co2_val):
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
            f"No valid scheduling candidates remain for job '{job.job_id}' in Carbon-Only "
            f"scheduler after breakdown validation (excluded={excluded_count}; reasons: {detail})."
        )

    deadline_feasible = (breakdown.hour_offset + breakdown.total_effective_hours) <= job.deadline_hours

    return build_decision_from_breakdown(
        job=job,
        strategy="Carbon-Only",
        breakdown=breakdown,
        deadline_feasible=deadline_feasible,
        objective_score=round(float(best_row["_base_co2e"]), 6),
        metadata={
            "algorithm": "Greedy Base CO2e Minimizer",
            "base_co2e_ranking_kg": round(float(best_row["_base_co2e"]), 6),
            "carbon_aware": True,
            "cost_aware": False,
            "spot_risk_aware": False,
            "checkpoint_optimized": False,
            "excluded_invalid_slots_count": excluded_count,
            "excluded_regions": excluded_regions,
            "excluded_invalid_reasons": excluded_reasons,
            "assumptions": "Minimizes base grid CO2e (power * PUE * duration * CI) ignoring Spot price and recovery overhead.",
        },
    )
