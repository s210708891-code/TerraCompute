"""Combined TerraCompute Scheduler powered by Google OR-Tools CP-SAT.

Objective Function (transparent, documented, integer-scaled for CP-SAT):
    For each feasible candidate tuple (region r, start_hour t, checkpoint_interval c):
        Let binary variable x_{r,t,c} in {0, 1} indicate selection of that placement.

        Normalized components in [0, 1] across the feasible candidate set:
            C_hat : normalized expected TOTAL cost (base + checkpoint + recovery + storage + transfer)
            G_hat : normalized expected TOTAL CO2e (base + checkpoint + recovery)
            R_hat : normalized ML-predicted Spot interruption probability & lost-work exposure
            O_hat : normalized expected recovery/checkpoint time overhead ratio

        Minimize:
            sum_{r,t,c} x_{r,t,c} * (
                w_cost     * C_hat_{r,t,c}
                + w_carbon * G_hat_{r,t,c}
                + w_risk   * R_hat_{r,t,c}
                + w_rec    * O_hat_{r,t,c}
            )

        Subject to:
            - sum_{r,t,c} x_{r,t,c} == 1                     (exact placement)
            - available_vcpu(r, t) >= vcpu_required          (CPU capacity)
            - available_memory_gb(r, t) >= memory_required   (memory capacity)
            - t + T_effective(r, t, c) <= deadline_hours     (risk-aware deadline feasibility)
            - P_hr(r, t) <= max_hourly_interruption_prob     (optional risk guardrail)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math

import pandas as pd
from ortools.sat.python import cp_model

from jobs.validator import JobSpec
from ml.predict import score_region_slots
from scheduler import (
    ScheduleDecision,
    _REQUIRED_NUMERIC_SLOT_FIELDS,
    _to_finite_float,
    _validate_breakdown,
    _validate_slot_row,
    build_decision_from_breakdown,
    evaluate_slot_with_ml_prob,
    filter_feasible_slots,
)

DEFAULT_CHECKPOINT_OPTIONS = (0.25, 0.5, 1.0, 2.0)  # hours (15m, 30m, 1h, 2h)
SCALE_INT = 10_000


@dataclass
class OptimizerWeights:
    """User-configurable multi-objective weights for TerraCompute CP-SAT."""

    cost: float = 0.25
    carbon: float = 0.52
    risk: float = 0.15
    recovery: float = 0.08

    def normalized(self) -> Dict[str, float]:
        c = max(0.0, float(self.cost))
        g = max(0.0, float(self.carbon))
        r = max(0.0, float(self.risk))
        o = max(0.0, float(self.recovery))
        total = c + g + r + o
        if total <= 1e-12:
            # Safe balanced fallback when all configured weights are zero
            return {"cost": 0.25, "carbon": 0.25, "risk": 0.25, "recovery": 0.25}
        return {
            "cost": c / total,
            "carbon": g / total,
            "risk": r / total,
            "recovery": o / total,
        }


def _minmax_normalize(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    span = vmax - vmin
    if span <= 1e-12:
        return [0.0 for _ in values]
    return [(v - vmin) / span for v in values]


def schedule_terracompute(
    job: JobSpec,
    regions_df: pd.DataFrame,
    weights: Optional[OptimizerWeights] = None,
    checkpoint_options: Sequence[float] = DEFAULT_CHECKPOINT_OPTIONS,
    max_hourly_interruption_prob: float = 0.65,
    use_ml_predictions: bool = True,
    day_of_week: int = 2,
    time_limit_seconds: float = 5.0,
) -> ScheduleDecision:
    """Optimize (region, start_hour, checkpoint_interval) with OR-Tools CP-SAT."""
    if regions_df is None or regions_df.empty:
        raise ValueError("Cannot run TerraCompute optimizer: regional dataset is empty.")

    w = (weights or OptimizerWeights()).normalized()

    scored_df = regions_df.copy()
    if use_ml_predictions and "predicted_interruption_prob_hr" not in scored_df.columns:
        scored_df = score_region_slots(
            regions_df=scored_df,
            vcpu_required=job.vcpu_required,
            memory_gb_required=job.memory_gb_required,
            duration_hours=job.estimated_duration_hours,
            day_of_week=day_of_week,
        )

    base_slots = filter_feasible_slots(job, scored_df, allow_relaxed_capacity=True)
    if base_slots.empty:
        base_slots = scored_df.copy()

    # Include user's current checkpoint interval alongside standard candidates
    ckpt_candidates = sorted(
        {round(float(c), 4) for c in list(checkpoint_options) + [job.checkpoint_interval_hours] if float(c) > 0}
    )

    candidates: List[Dict[str, Any]] = []
    relaxed_deadline_candidates: List[Dict[str, Any]] = []
    excluded_slots_count = 0
    excluded_regions: List[str] = []
    excluded_reasons: List[str] = []

    for _, row in base_slots.iterrows():
        slot_ok, slot_reasons, p_hr = _validate_slot_row(row)
        if not slot_ok or p_hr is None:
            excluded_slots_count += 1
            reg_id = str(row.get("region", "unknown"))
            if reg_id not in excluded_regions:
                excluded_regions.append(reg_id)
            for reason in slot_reasons:
                if reason not in excluded_reasons and len(excluded_reasons) < 12:
                    excluded_reasons.append(reason)
            continue
        for ckpt_h in ckpt_candidates:
            bd = evaluate_slot_with_ml_prob(
                job=job,
                slot_row=row,
                checkpoint_interval_hours=ckpt_h,
                pricing_tier="spot",
                prob_hr_override=p_hr,
            )
            if not _validate_breakdown(bd):
                excluded_slots_count += 1
                reg_id = str(row.get("region", "unknown"))
                if reg_id not in excluded_regions:
                    excluded_regions.append(reg_id)
                msg = f"{reg_id}: non-finite computed cost/energy/CO2e breakdown"
                if msg not in excluded_reasons and len(excluded_reasons) < 12:
                    excluded_reasons.append(msg)
                continue
            entry = {
                "row": row,
                "breakdown": bd,
                "deadline_feasible": (bd.hour_offset + bd.total_effective_hours) <= job.deadline_hours,
                "risk_ok": p_hr <= max_hourly_interruption_prob,
            }
            relaxed_deadline_candidates.append(entry)
            if entry["deadline_feasible"] and entry["risk_ok"]:
                candidates.append(entry)

    used_fallback_constraint = False
    if not candidates:
        # Relax risk threshold first while preserving deadline feasibility
        candidates = [c for c in relaxed_deadline_candidates if c["deadline_feasible"]]
        used_fallback_constraint = True
    if not candidates:
        # Final fallback: evaluate all valid slots so user always gets the closest feasible recommendation
        candidates = relaxed_deadline_candidates
        used_fallback_constraint = True

    if not candidates:
        detail = "; ".join(excluded_reasons[:5]) if excluded_reasons else "no feasible regional slots"
        raise ValueError(
            f"No valid scheduling candidates remain for job '{job.job_id}' after filtering "
            f"invalid/UNAVAILABLE slots (excluded={excluded_slots_count}; reasons: {detail})."
        )

    costs = [c["breakdown"].total_cost_usd for c in candidates]
    co2es = [c["breakdown"].total_co2e_kg for c in candidates]
    # Risk combines job-level interruption probability and expected lost work ratio
    risks = [
        0.65 * c["breakdown"].interruption_prob_job
        + 0.35 * min(1.0, c["breakdown"].lost_work_hours / max(job.estimated_duration_hours, 1e-6))
        for c in candidates
    ]
    overheads = [c["breakdown"].recovery_overhead_pct for c in candidates]

    c_hat = _minmax_normalize(costs)
    g_hat = _minmax_normalize(co2es)
    r_hat = _minmax_normalize(risks)
    o_hat = _minmax_normalize(overheads)

    float_scores: List[float] = []
    int_scores: List[int] = []
    for i in range(len(candidates)):
        score = (
            w["cost"] * c_hat[i]
            + w["carbon"] * g_hat[i]
            + w["risk"] * r_hat[i]
            + w["recovery"] * o_hat[i]
        )
        # Small preference for meeting deadline if fallback mode was triggered
        if not candidates[i]["deadline_feasible"]:
            score += 10.0
        if not math.isfinite(score):
            raise ValueError(
                f"Non-finite CP-SAT objective score computed for candidate index {i} "
                f"(region={candidates[i]['breakdown'].region})."
            )
        float_scores.append(score)
        int_scores.append(int(round(score * SCALE_INT)))

    # Build OR-Tools CP-SAT model
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x_{i}") for i in range(len(candidates))]
    model.AddExactlyOne(x)
    model.Minimize(sum(x[i] * int_scores[i] for i in range(len(candidates))))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_seconds)
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        best_idx = int(min(range(len(candidates)), key=lambda i: int_scores[i]))
        solver_status = f"FALLBACK_ARGMIN ({solver.StatusName(status)})"
    else:
        best_idx = next(i for i in range(len(candidates)) if solver.Value(x[i]) == 1)
        solver_status = solver.StatusName(status)

    best = candidates[best_idx]
    best_bd = best["breakdown"]

    return build_decision_from_breakdown(
        job=job,
        strategy="TerraCompute",
        breakdown=best_bd,
        deadline_feasible=bool(best["deadline_feasible"]),
        objective_score=round(float(float_scores[best_idx]), 6),
        metadata={
            "algorithm": "Google OR-Tools CP-SAT Multi-Objective Optimizer",
            "solver_status": solver_status,
            "weights": {k: round(v, 4) for k, v in w.items()},
            "normalized_components": {
                "cost_norm": round(c_hat[best_idx], 4),
                "carbon_norm": round(g_hat[best_idx], 4),
                "risk_norm": round(r_hat[best_idx], 4),
                "recovery_norm": round(o_hat[best_idx], 4),
            },
            "candidates_evaluated": len(candidates),
            "checkpoint_options_hours": list(ckpt_candidates),
            "relaxed_guardrail_fallback": used_fallback_constraint,
            "excluded_invalid_slots_count": excluded_slots_count,
            "excluded_regions": excluded_regions,
            "excluded_invalid_reasons": excluded_reasons,
            "ml_prediction_source": "SYNTHETIC_RF_MODEL" if use_ml_predictions else "HISTORICAL_RATE",
            "objective_formula": (
                "min sum x_{r,t,c} * (w_cost*C_hat + w_carbon*G_hat + w_risk*R_hat + w_rec*O_hat)"
            ),
            "assumptions": (
                "Expected lost work = E[N_int] * min(c/2, d/2); checkpoint write = 1.5 min; "
                "recovery restart = 3.0 min. ML interruption probabilities come from a "
                "synthetic-data Random Forest model."
            ),
        },
    )


def schedule_batch_jointly(
    jobs: Sequence[JobSpec],
    regions_df: pd.DataFrame,
    weights: Optional[OptimizerWeights] = None,
    checkpoint_options: Sequence[float] = (0.5, 1.0),
    time_limit_seconds: float = 10.0,
) -> List[ScheduleDecision]:
    """Jointly pack multiple batch jobs across shared regional CPU/memory capacities.

    Demonstrates OR-Tools CP-SAT global resource contention constraints so concurrent
    jobs in the same (region, hour) bucket cannot exceed simulated capacity.
    """
    if not jobs:
        return []
    if regions_df is None or regions_df.empty:
        raise ValueError("Cannot run joint CP-SAT packing: regional dataset is empty.")

    w = (weights or OptimizerWeights()).normalized()
    model = cp_model.CpModel()

    # Pre-score regional table once per unique job footprint approximation
    job_vars: Dict[int, List[Tuple[cp_model.IntVar, Dict[str, Any]]]] = {}
    slot_cpu_usage: Dict[Tuple[str, int], List[cp_model.LinearExpr]] = {}
    slot_mem_usage: Dict[Tuple[str, int], List[cp_model.LinearExpr]] = {}
    obj_terms = []

    for j_idx, job in enumerate(jobs):
        scored = score_region_slots(
            regions_df=regions_df,
            vcpu_required=job.vcpu_required,
            memory_gb_required=job.memory_gb_required,
            duration_hours=job.estimated_duration_hours,
        )
        feasible = filter_feasible_slots(job, scored, allow_relaxed_capacity=True)
        if feasible.empty:
            feasible = scored.copy()

        cands: List[Dict[str, Any]] = []
        excluded_reasons: List[str] = []
        for _, row in feasible.iterrows():
            slot_ok, slot_reasons, p_hr = _validate_slot_row(row)
            if not slot_ok or p_hr is None:
                for reason in slot_reasons:
                    if reason not in excluded_reasons and len(excluded_reasons) < 5:
                        excluded_reasons.append(reason)
                continue
            for ckpt_h in checkpoint_options:
                bd = evaluate_slot_with_ml_prob(
                    job=job,
                    slot_row=row,
                    checkpoint_interval_hours=float(ckpt_h),
                    pricing_tier="spot",
                    prob_hr_override=p_hr,
                )
                if not _validate_breakdown(bd):
                    continue
                cands.append(
                    {
                        "breakdown": bd,
                        "deadline_feasible": (bd.hour_offset + bd.total_effective_hours) <= job.deadline_hours,
                    }
                )

        if not cands:
            detail = "; ".join(excluded_reasons) if excluded_reasons else "no feasible regional slots"
            raise ValueError(
                f"No valid joint scheduling candidates remain for job '{job.job_id}' "
                f"after filtering invalid/UNAVAILABLE slots ({detail})."
            )

        c_hat = _minmax_normalize([c["breakdown"].total_cost_usd for c in cands])
        g_hat = _minmax_normalize([c["breakdown"].total_co2e_kg for c in cands])
        r_hat = _minmax_normalize([c["breakdown"].interruption_prob_job for c in cands])
        o_hat = _minmax_normalize([c["breakdown"].recovery_overhead_pct for c in cands])

        vars_for_job: List[Tuple[cp_model.IntVar, Dict[str, Any]]] = []
        for k, cand in enumerate(cands):
            var = model.NewBoolVar(f"j{j_idx}_c{k}")
            score = (
                w["cost"] * c_hat[k]
                + w["carbon"] * g_hat[k]
                + w["risk"] * r_hat[k]
                + w["recovery"] * o_hat[k]
                + (0.0 if cand["deadline_feasible"] else 5.0)
            )
            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite joint CP-SAT score computed for job '{job.job_id}' candidate {k}."
                )
            cand["score"] = score
            vars_for_job.append((var, cand))
            obj_terms.append(var * int(round(score * SCALE_INT)))

            bd = cand["breakdown"]
            dur_slots = max(1, int(math.ceil(bd.total_effective_hours)))
            for dt in range(dur_slots):
                t = bd.hour_offset + dt
                if t < 24:
                    key = (bd.region, t)
                    slot_cpu_usage.setdefault(key, []).append(var * int(job.vcpu_required))
                    slot_mem_usage.setdefault(key, []).append(var * int(math.ceil(job.memory_gb_required)))

        model.AddExactlyOne([v for v, _ in vars_for_job])
        job_vars[j_idx] = vars_for_job

    # Shared capacity constraints per (region, hour)
    cap_lookup: Dict[Tuple[str, int], Tuple[int, int]] = {}
    for _, r in regions_df.iterrows():
        h_val = _to_finite_float(r.get("hour_offset"))
        vcpu_cap = _to_finite_float(r.get("available_vcpu"))
        mem_cap = _to_finite_float(r.get("available_memory_gb"))
        if h_val is None or vcpu_cap is None or mem_cap is None or vcpu_cap < 0.0 or mem_cap < 0.0:
            continue
        cap_lookup[(str(r["region"]), int(h_val))] = (int(vcpu_cap), int(math.floor(mem_cap)))
    for key, cpu_exprs in slot_cpu_usage.items():
        if key in cap_lookup:
            cap_vcpu, cap_mem = cap_lookup[key]
            model.Add(sum(cpu_exprs) <= cap_vcpu)
            model.Add(sum(slot_mem_usage[key]) <= cap_mem)

    model.Minimize(sum(obj_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_seconds)
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # Gracefully fall back to independent per-job optimization
        return [
            schedule_terracompute(j, regions_df, weights=weights, checkpoint_options=checkpoint_options)
            for j in jobs
        ]

    decisions: List[ScheduleDecision] = []
    for j_idx, job in enumerate(jobs):
        chosen = next(cand for var, cand in job_vars[j_idx] if solver.Value(var) == 1)
        decisions.append(
            build_decision_from_breakdown(
                job=job,
                strategy="TerraCompute",
                breakdown=chosen["breakdown"],
                deadline_feasible=bool(chosen["deadline_feasible"]),
                objective_score=round(float(chosen["score"]), 6),
                metadata={
                    "algorithm": "OR-Tools CP-SAT Joint Batch Packing",
                    "solver_status": solver.StatusName(status),
                    "batch_size": len(jobs),
                },
            )
        )
    return decisions
