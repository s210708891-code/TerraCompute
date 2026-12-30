"""Read-only decision explainability layer for TerraCompute's four schedulers.

Strict design principles:
- NEVER alters scheduling algorithms or decision-making behavior.
- NEVER invents weights, scores, or performance claims.
- Derives every explanation strictly from actual ``ScheduleDecision`` outputs,
  persisted benchmark rows, and Phase 2 ``REAL`` / ``SIMULATED`` / ``UNAVAILABLE``
  provenance metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence
import math

import pandas as pd

from data.real_data import extract_dataset_provenance_metadata


@dataclass
class DecisionExplanation:
    """Structured, factual explanation of a single scheduling decision."""

    strategy: str
    region: str
    start_hour: int
    checkpoint_interval_hours: float
    pricing_tier: str
    estimated_cost_usd: Optional[float]
    estimated_energy_kwh: Optional[float]
    estimated_co2e_kg: Optional[float]
    deadline_feasible: bool
    predicted_interruption_prob: Optional[float]
    expected_lost_work_hours: Optional[float]
    expected_recovery_time_hours: Optional[float]
    recovery_overhead_pct: Optional[float]
    objective_score: Optional[float]
    main_reason: str
    trade_off_note: str
    objective_components: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, str] = field(default_factory=dict)
    provenance_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clean_text(value: Any) -> str:
    """Return stripped text for present values; empty string for None, NaN, pd.NA, or inf."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return str(value).strip()


def _safe_float(value: Any) -> Optional[float]:
    """Convert value to a finite float or return None if missing/unavailable."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _fmt_num(value: Optional[float], spec: str, suffix: str = "", prefix: str = "") -> str:
    if value is None:
        return "UNAVAILABLE"
    return f"{prefix}{value:{spec}}{suffix}"


def _decision_to_dict(decision: Any) -> Dict[str, Any]:
    if isinstance(decision, Mapping):
        return dict(decision)
    if hasattr(decision, "to_dict"):
        return dict(decision.to_dict())
    raise TypeError(f"Unsupported decision object type: {type(decision)!r}")


def _extract_slot_provenance(
    regions_df: Optional[pd.DataFrame],
    region: str,
    start_hour: int,
    decision_dict: Dict[str, Any],
) -> tuple[Dict[str, str], List[str]]:
    """Derive exact REAL / SIMULATED / UNAVAILABLE provenance for one selected slot."""
    metadata = decision_dict.get("metadata") or {}
    pricing_tier = str(decision_dict.get("pricing_tier", "spot"))
    strategy = str(decision_dict.get("strategy", ""))

    # Default honest labels when regions_df is unavailable
    prov: Dict[str, str] = {
        "dataset_mode": "UNAVAILABLE",
        "pricing_source": "UNAVAILABLE",
        "on_demand_pricing_source": "UNAVAILABLE",
        "spot_pricing_source": "UNAVAILABLE",
        "carbon_source": "UNAVAILABLE",
        "interruption_source": "NOT_APPLICABLE (On-Demand)" if pricing_tier == "on_demand" else "SIMULATED",
        "capacity_source": "UNAVAILABLE",
        "ml_prediction_source": (
            "NOT_USED (On-Demand)"
            if pricing_tier == "on_demand"
            else str(metadata.get("ml_prediction_source") or "SYNTHETIC_RF_MODEL")
        ),
        "retrieved_at": "",
    }
    warnings: List[str] = []

    if regions_df is not None and not regions_df.empty:
        from data.provenance import derive_pricing_source, resolve_tier_pricing_source

        ds_meta = extract_dataset_provenance_metadata(regions_df)
        prov["dataset_mode"] = str(ds_meta["dataset_mode"])
        prov["retrieved_at"] = str(ds_meta["retrieval_timestamp"])

        match = regions_df[
            (regions_df["region"].astype(str) == str(region))
            & (regions_df["hour_offset"].astype(int) == int(start_hour))
        ]
        if match.empty:
            match = regions_df[regions_df["region"].astype(str) == str(region)]
        if not match.empty:
            row = match.iloc[0]
            od_src = resolve_tier_pricing_source(row, "on_demand")
            sp_src = resolve_tier_pricing_source(row, "spot")
            prov["on_demand_pricing_source"] = od_src
            prov["spot_pricing_source"] = sp_src
            prov["pricing_source"] = (
                derive_pricing_source(od_src, sp_src)
                if ("on_demand_pricing_source" in row or "spot_pricing_source" in row)
                else (_clean_text(row.get("pricing_source")) or "SIMULATED")
            )
            prov["carbon_source"] = _clean_text(row.get("carbon_source")) or "SIMULATED"
            prov["capacity_source"] = _clean_text(row.get("capacity_source")) or "SIMULATED"
            if pricing_tier != "on_demand":
                prov["interruption_source"] = _clean_text(row.get("interruption_source")) or "SIMULATED"
            retrieved_txt = _clean_text(row.get("retrieved_at"))
            if retrieved_txt:
                prov["retrieved_at"] = retrieved_txt

            tier_reason_key = (
                "on_demand_pricing_fallback_reason"
                if pricing_tier == "on_demand"
                else "spot_pricing_fallback_reason"
            )
            tier_label = "On-Demand pricing" if pricing_tier == "on_demand" else "Spot pricing"
            tier_reason_txt = _clean_text(row.get(tier_reason_key))
            if not tier_reason_txt and tier_reason_key not in row:
                tier_reason_txt = _clean_text(row.get("pricing_fallback_reason"))
            if tier_reason_txt:
                warnings.append(f"{region} {tier_label}: {tier_reason_txt}")

            carbon_reason_txt = _clean_text(row.get("carbon_fallback_reason"))
            if carbon_reason_txt:
                warnings.append(f"{region} carbon intensity: {carbon_reason_txt}")
        else:
            warnings.append(
                f"Selected slot ({region}, hour +{start_hour}h) was not found in regions_df; provenance marked UNAVAILABLE."
            )
    else:
        warnings.append(
            "Regional dataset was not provided for provenance lookup; pricing, carbon, and capacity provenance marked UNAVAILABLE."
        )

    # Clear, honest influence warnings using the strategy's own pricing tier
    relevant_pricing_src = (
        prov["on_demand_pricing_source"] if pricing_tier == "on_demand" else prov["spot_pricing_source"]
    )
    tier_name = "On-Demand" if pricing_tier == "on_demand" else "Spot"
    if relevant_pricing_src == "UNAVAILABLE":
        warnings.append(f"{strategy}: {tier_name} pricing input is UNAVAILABLE; cost estimate cannot be verified.")
    elif relevant_pricing_src == "SIMULATED":
        warnings.append(f"{strategy}: Cost decision uses SIMULATED {tier_name} cloud pricing.")
    if prov["on_demand_pricing_source"] != prov["spot_pricing_source"]:
        warnings.append(
            f"{strategy}: Regional pricing availability is mixed "
            f"(On-Demand={prov['on_demand_pricing_source']}, Spot={prov['spot_pricing_source']}; "
            f"summary={prov['pricing_source']})."
        )

    if prov["carbon_source"] == "UNAVAILABLE":
        warnings.append(f"{strategy}: Carbon intensity input is UNAVAILABLE; CO2e estimate cannot be verified.")
    elif prov["carbon_source"] == "SIMULATED":
        warnings.append(f"{strategy}: CO2e decision uses SIMULATED grid carbon intensity.")

    if pricing_tier != "on_demand":
        warnings.append(
            f"{strategy}: Interruption risk/recovery uses {prov['interruption_source']} rates "
            f"and {prov['ml_prediction_source']} estimates (not live cloud-provider forecasts)."
        )
    if prov["capacity_source"] == "SIMULATED":
        warnings.append(f"{strategy}: CPU/memory feasibility checks use SIMULATED capacity profiles.")

    excl_count = int(metadata.get("excluded_invalid_slots_count") or 0)
    if excl_count > 0:
        excl_regs = metadata.get("excluded_regions") or []
        reg_note = f" from {', '.join(str(r) for r in excl_regs)}" if excl_regs else ""
        warnings.append(
            f"{strategy}: Excluded {excl_count} invalid/UNAVAILABLE candidate slot(s){reg_note}."
        )

    # Deduplicate warnings while preserving order
    dedup_warnings = list(dict.fromkeys(warnings))
    return prov, dedup_warnings


def _build_terracompute_components(decision_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Extract actual OR-Tools CP-SAT weights and normalized components without inventing any."""
    metadata = decision_dict.get("metadata") or {}
    weights = metadata.get("weights")
    norm = metadata.get("normalized_components")
    if not isinstance(weights, dict) or not isinstance(norm, dict):
        return {}

    key_map = [
        ("cost", "cost_norm", "Total Cost"),
        ("carbon", "carbon_norm", "Total CO2e (includes Energy x PUE x CI)"),
        ("risk", "risk_norm", "Interruption Risk & Lost Work"),
        ("recovery", "recovery_norm", "Recovery & Checkpoint Overhead"),
    ]
    rows: List[Dict[str, Any]] = []
    weighted_sum = 0.0
    for w_key, n_key, label in key_map:
        w_val = _safe_float(weights.get(w_key))
        n_val = _safe_float(norm.get(n_key))
        if w_val is None or n_val is None:
            continue
        contrib = round(w_val * n_val, 6)
        weighted_sum += contrib
        rows.append(
            {
                "component": label,
                "weight": round(w_val, 4),
                "normalized_score": round(n_val, 4),
                "weighted_contribution": contrib,
            }
        )

    return {
        "solver_status": str(metadata.get("solver_status", "UNKNOWN")),
        "candidates_evaluated": metadata.get("candidates_evaluated"),
        "relaxed_guardrail_fallback": bool(metadata.get("relaxed_guardrail_fallback", False)),
        "objective_formula": str(metadata.get("objective_formula", "")),
        "weighted_sum_check": round(weighted_sum, 6),
        "rows": rows,
        "energy_note": (
            "Energy (kWh = IT power x effective duration x PUE) is not a separate CP-SAT weight; "
            "it directly drives the Total CO2e and Recovery Overhead terms."
        ),
    }


def _build_main_reason(
    decision_dict: Dict[str, Any],
    obj_components: Dict[str, Any],
) -> str:
    strategy = str(decision_dict.get("strategy", "Unknown"))
    region = str(decision_dict.get("region", "unknown"))
    start_hour = int(decision_dict.get("start_hour", 0))
    ckpt_h = _safe_float(decision_dict.get("checkpoint_interval_hours"))
    cost = _safe_float(decision_dict.get("estimated_cost_usd"))
    energy = _safe_float(decision_dict.get("estimated_energy_kwh"))
    co2e = _safe_float(decision_dict.get("estimated_co2e_kg"))
    p_int = _safe_float(decision_dict.get("predicted_interruption_prob"))
    overhead = _safe_float(decision_dict.get("recovery_overhead_pct"))
    deadline_ok = bool(decision_dict.get("deadline_feasible", False))
    metadata = decision_dict.get("metadata") or {}

    if strategy == "Traditional":
        return (
            f"Immediate FIFO baseline placed at hour +{start_hour}h in default region {region} "
            f"using On-Demand pricing (no time-shifting or carbon/Spot optimization), resulting in "
            f"{_fmt_num(cost, '.4f', prefix='$')} cost, {_fmt_num(energy, '.4f', suffix=' kWh')} energy, "
            f"{_fmt_num(co2e, '.4f', suffix=' kg')} CO2e, and 0% Spot interruption risk."
        )

    if strategy == "Cost-Only":
        nom = _safe_float(metadata.get("nominal_cost_ranking_usd"))
        return (
            f"Selected ({region}, +{start_hour}h) because it had the lowest nominal Spot price "
            f"({_fmt_num(nom, '.4f', prefix='$')}) among feasible slots. Does not penalize carbon "
            f"intensity or Spot interruption risk (job interruption prob: "
            f"{_fmt_num(p_int * 100.0 if p_int is not None else None, '.1f', suffix='%')}, "
            f"recovery overhead: {_fmt_num(overhead, '.2f', suffix='%')})."
        )

    if strategy == "Carbon-Only":
        base_co2 = _safe_float(metadata.get("base_co2e_ranking_kg"))
        return (
            f"Selected ({region}, +{start_hour}h) because it had the lowest base grid CO2e "
            f"({_fmt_num(base_co2, '.4f', suffix=' kg')}) among feasible slots. Does not optimize "
            f"Spot cost or interruption risk (total est. cost: {_fmt_num(cost, '.4f', prefix='$')}, "
            f"job interruption prob: {_fmt_num(p_int * 100.0 if p_int is not None else None, '.1f', suffix='%')})."
        )

    if strategy == "TerraCompute":
        status = obj_components.get("solver_status") or metadata.get("solver_status") or "UNKNOWN"
        n_cands = obj_components.get("candidates_evaluated") or metadata.get("candidates_evaluated")
        score = _safe_float(decision_dict.get("objective_score"))
        sla_txt = "meets deadline" if deadline_ok else "uses closest available fallback (misses deadline)"
        fallback_txt = (
            " Risk guardrail was relaxed to retain a feasible candidate."
            if metadata.get("relaxed_guardrail_fallback")
            else ""
        )
        return (
            f"OR-Tools CP-SAT ({status}) evaluated {n_cands if n_cands is not None else 'N/A'} "
            f"(region, start_hour, checkpoint) candidates and chose ({region}, +{start_hour}h, "
            f"checkpoint={_fmt_num(ckpt_h, '.2f', suffix='h')}) with objective score "
            f"{_fmt_num(score, '.4f')}; {sla_txt}.{fallback_txt}"
        )

    return (
        f"Selected ({region}, +{start_hour}h) with cost {_fmt_num(cost, '.4f', prefix='$')}, "
        f"energy {_fmt_num(energy, '.4f', suffix=' kWh')}, and CO2e {_fmt_num(co2e, '.4f', suffix=' kg')}."
    )


def _build_trade_off_note(
    decision_dict: Dict[str, Any],
    all_dicts: Sequence[Dict[str, Any]],
) -> str:
    """Honestly describe cost/CO2e/SLA trade-offs relative to actual peer decisions."""
    if not all_dicts:
        return "Single-strategy view; provide all four decisions to compute cross-strategy trade-offs."

    strategy = str(decision_dict.get("strategy", ""))
    cost = _safe_float(decision_dict.get("estimated_cost_usd"))
    co2e = _safe_float(decision_dict.get("estimated_co2e_kg"))
    p_int = _safe_float(decision_dict.get("predicted_interruption_prob"))
    deadline_ok = bool(decision_dict.get("deadline_feasible", False))

    valid_costs = [(str(d.get("strategy")), _safe_float(d.get("estimated_cost_usd"))) for d in all_dicts]
    valid_costs = [(s, v) for s, v in valid_costs if v is not None]
    valid_co2 = [(str(d.get("strategy")), _safe_float(d.get("estimated_co2e_kg"))) for d in all_dicts]
    valid_co2 = [(s, v) for s, v in valid_co2 if v is not None]

    notes: List[str] = []
    if cost is not None and valid_costs:
        min_cost_strat, min_cost_val = min(valid_costs, key=lambda x: x[1])
        diff_cost = cost - min_cost_val
        if diff_cost > 1e-6 and min_cost_strat != strategy:
            notes.append(f"+${diff_cost:.4f} vs lowest-cost option ({min_cost_strat}: ${min_cost_val:.4f})")
        elif min_cost_strat == strategy:
            notes.append("Lowest estimated cost among compared strategies")

    if co2e is not None and valid_co2:
        min_co2_strat, min_co2_val = min(valid_co2, key=lambda x: x[1])
        diff_co2 = co2e - min_co2_val
        if diff_co2 > 1e-6 and min_co2_strat != strategy:
            notes.append(f"+{diff_co2:.4f} kg vs lowest-CO2e option ({min_co2_strat}: {min_co2_val:.4f} kg)")
        elif min_co2_strat == strategy:
            notes.append("Lowest estimated CO2e among compared strategies")

    if not deadline_ok:
        notes.append("WARNING: expected completion exceeds job deadline")
    elif p_int is not None and p_int > 0.35:
        notes.append(f"Elevated Spot interruption risk ({p_int * 100.0:.1f}%)")

    return "; ".join(notes) + "." if notes else "Trade-off metrics unavailable."


def explain_decision(
    decision: Any,
    all_decisions: Optional[Sequence[Any]] = None,
    regions_df: Optional[pd.DataFrame] = None,
) -> DecisionExplanation:
    """Build a factual, provenance-aware DecisionExplanation from one ScheduleDecision."""
    d = _decision_to_dict(decision)
    peers = [_decision_to_dict(x) for x in all_decisions] if all_decisions else []

    strategy = str(d.get("strategy", "Unknown"))
    region = str(d.get("region", "UNAVAILABLE"))
    start_hour = int(d.get("start_hour", 0))
    obj_components = _build_terracompute_components(d) if strategy == "TerraCompute" else {}
    prov, prov_warnings = _extract_slot_provenance(regions_df, region, start_hour, d)

    return DecisionExplanation(
        strategy=strategy,
        region=region,
        start_hour=start_hour,
        checkpoint_interval_hours=_safe_float(d.get("checkpoint_interval_hours")) or 0.0,
        pricing_tier=str(d.get("pricing_tier", "spot")),
        estimated_cost_usd=_safe_float(d.get("estimated_cost_usd")),
        estimated_energy_kwh=_safe_float(d.get("estimated_energy_kwh")),
        estimated_co2e_kg=_safe_float(d.get("estimated_co2e_kg")),
        deadline_feasible=bool(d.get("deadline_feasible", False)),
        predicted_interruption_prob=_safe_float(d.get("predicted_interruption_prob")),
        expected_lost_work_hours=_safe_float(d.get("expected_lost_work_hours")),
        expected_recovery_time_hours=_safe_float(d.get("expected_recovery_time_hours")),
        recovery_overhead_pct=_safe_float(d.get("recovery_overhead_pct")),
        objective_score=_safe_float(d.get("objective_score")),
        main_reason=_build_main_reason(d, obj_components),
        trade_off_note=_build_trade_off_note(d, peers),
        objective_components=obj_components,
        provenance=prov,
        provenance_warnings=prov_warnings,
    )


def explain_four_strategy_comparison(
    decisions: Sequence[Any],
    regions_df: Optional[pd.DataFrame] = None,
) -> List[DecisionExplanation]:
    """Explain all four strategies side-by-side with honest cross-strategy trade-offs."""
    return [
        explain_decision(dec, all_decisions=decisions, regions_df=regions_df)
        for dec in decisions
    ]


def build_comparison_explanation_df(explanations: Sequence[DecisionExplanation]) -> pd.DataFrame:
    """Build a crisp comparison DataFrame matching the explainable scheduling schema."""
    rows: List[Dict[str, Any]] = []
    for ex in explanations:
        rows.append(
            {
                "Strategy": ex.strategy,
                "Selected Region": ex.region,
                "Start Hour": f"+{ex.start_hour}h",
                "Cost ($)": _fmt_num(ex.estimated_cost_usd, ".4f"),
                "Energy (kWh)": _fmt_num(ex.estimated_energy_kwh, ".4f"),
                "CO2e (kg)": _fmt_num(ex.estimated_co2e_kg, ".4f"),
                "SLA Met": "Yes" if ex.deadline_feasible else "No",
                "Pricing Prov.": ex.provenance.get("pricing_source", "UNAVAILABLE"),
                "On-Demand Prov.": ex.provenance.get("on_demand_pricing_source", ex.provenance.get("pricing_source", "UNAVAILABLE")),
                "Spot Prov.": ex.provenance.get("spot_pricing_source", ex.provenance.get("pricing_source", "UNAVAILABLE")),
                "Carbon Prov.": ex.provenance.get("carbon_source", "UNAVAILABLE"),
                "Explanation": f"{ex.main_reason} Trade-off: {ex.trade_off_note}",
            }
        )
    return pd.DataFrame(rows)


def explain_benchmark_summary(
    summary_rows: Sequence[Mapping[str, Any]],
    metadata: Optional[Mapping[str, Any]] = None,
    detail_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Derive factual strategy-level explanations directly from persisted benchmark rows."""
    if not summary_rows:
        return []

    meta = dict(metadata or {})
    dataset_mode = str(meta.get("dataset_mode", "SIMULATED"))
    pricing_src = str(meta.get("pricing_source", "SIMULATED"))
    od_pricing_src = str(meta.get("on_demand_pricing_source", pricing_src))
    sp_pricing_src = str(meta.get("spot_pricing_source", pricing_src))
    carbon_src = str(meta.get("carbon_source", "SIMULATED"))

    min_cost_row = min(summary_rows, key=lambda r: float(r.get("total_cost_usd", float("inf"))))
    min_co2_row = min(summary_rows, key=lambda r: float(r.get("total_co2e_kg", float("inf"))))
    max_sla_row = max(summary_rows, key=lambda r: float(r.get("deadline_success_rate_pct", -1.0)))

    # Identify most frequently selected region per strategy if per-job details exist
    dominant_regions: Dict[str, str] = {}
    if detail_rows:
        ddf = pd.DataFrame(list(detail_rows))
        if not ddf.empty and {"strategy", "region"}.issubset(ddf.columns):
            for strat, grp in ddf.groupby("strategy"):
                counts = grp["region"].value_counts()
                dominant_regions[str(strat)] = ", ".join(
                    f"{reg} ({cnt})" for reg, cnt in counts.items()
                )

    out: List[Dict[str, Any]] = []
    for row in summary_rows:
        strat = str(row.get("strategy", "Unknown"))
        cost = _safe_float(row.get("total_cost_usd"))
        energy = _safe_float(row.get("total_energy_kwh"))
        co2e = _safe_float(row.get("total_co2e_kg"))
        sla = _safe_float(row.get("deadline_success_rate_pct"))
        ints = _safe_float(row.get("total_interruptions"))
        ovh = _safe_float(row.get("recovery_overhead_pct"))
        c_save = _safe_float(row.get("cost_saving_vs_traditional_pct"))
        g_save = _safe_float(row.get("co2e_saving_vs_traditional_pct"))

        traits: List[str] = []
        if strat == str(min_cost_row.get("strategy")):
            traits.append("lowest total cost")
        if strat == str(min_co2_row.get("strategy")):
            traits.append("lowest total CO2e")
        if sla is not None and abs(sla - float(max_sla_row.get("deadline_success_rate_pct", -1.0))) < 1e-6:
            traits.append("tied/highest SLA success rate")

        reason_parts = [
            f"Cost {_fmt_num(cost, '.4f', prefix='$')} ({_fmt_num(c_save, '+.2f', suffix='%')} vs Traditional)",
            f"CO2e {_fmt_num(co2e, '.4f', suffix=' kg')} ({_fmt_num(g_save, '+.2f', suffix='%')} vs Traditional)",
            f"SLA {_fmt_num(sla, '.1f', suffix='%')}",
            f"avg interruptions {_fmt_num(ints, '.2f')}",
            f"recovery overhead {_fmt_num(ovh, '.2f', suffix='%')}",
        ]
        if traits:
            reason_parts.insert(0, f"Achieved {', '.join(traits)}")

        out.append(
            {
                "Strategy": strat,
                "Selected Region(s)": dominant_regions.get(strat, "See per-job details"),
                "Cost ($)": _fmt_num(cost, ".4f"),
                "Energy (kWh)": _fmt_num(energy, ".4f"),
                "CO2e (kg)": _fmt_num(co2e, ".4f"),
                "Dataset Mode": dataset_mode,
                "Pricing Prov.": pricing_src.split(" ")[0],
                "On-Demand Prov.": od_pricing_src.split(" ")[0],
                "Spot Prov.": sp_pricing_src.split(" ")[0],
                "Carbon Prov.": carbon_src.split(" ")[0],
                "Explanation": "; ".join(reason_parts) + ".",
            }
        )
    return out
