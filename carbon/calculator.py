"""Energy, CO2e, and FinOps cost calculator with strict non-double-counting.

Accounting Partition (avoids double-counting recovery energy and cost):
    Total Effective Compute Time:
        T_eff = T_base + T_ckpt + T_lost + T_rec
    Where:
        - T_base : Useful forward compute duration (hours).
        - T_ckpt : Non-interruption checkpoint serialization overhead (hours).
        - T_lost : Recomputed work lost between latest valid checkpoint and interruption (hours).
        - T_rec  : Instance re-acquisition, environment bootstrap, and checkpoint restore (hours).

    Energy (kWh):
        E_part = ((vcpu * W_vcpu + mem_gb * W_mem) / 1000) * T_part * PUE
        E_total = E_base + E_ckpt + E_recovery   (where E_recovery uses T_lost + T_rec only)

    Carbon Emissions (kg CO2e):
        CO2e_total = E_total * (carbon_intensity_gco2_per_kwh / 1000)

    Total Cost (USD):
        cost_total = base_compute_cost + checkpoint_cost + recovery_cost
                     + storage_cost + transfer_cost
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Mapping
import math

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGIONS_CSV = PROJECT_ROOT / "data" / "regions.csv"

# Transparent prototype assumptions (hours)
DEFAULT_CHECKPOINT_WRITE_HOURS = 1.5 / 60.0       # 1.5 minutes per snapshot
DEFAULT_RECOVERY_RESTART_HOURS = 3.0 / 60.0       # 3.0 minutes per Spot reclaim/restore
DEFAULT_CHECKPOINT_STORAGE_OVERHEAD_FACTOR = 0.25 # Incremental snapshot storage vs input size


@dataclass
class CostEnergyCarbonBreakdown:
    """Non-overlapping breakdown of time, energy, carbon, and cost metrics."""

    region: str
    pricing_tier: str
    hour_offset: int
    checkpoint_interval_hours: float

    # Time breakdown (hours)
    base_compute_time_hours: float
    checkpoint_time_hours: float
    lost_work_hours: float
    recovery_restart_hours: float
    total_recovery_time_hours: float
    total_effective_hours: float
    recovery_overhead_pct: float

    # Interruption risk summary
    interruption_prob_hr: float
    interruption_prob_job: float
    expected_interruptions: float
    num_checkpoints: int

    # Energy breakdown (kWh)
    power_kw_with_pue: float
    base_energy_kwh: float
    checkpoint_energy_kwh: float
    recovery_energy_kwh: float
    total_energy_kwh: float

    # CO2e / Energy transparency (additive defaults preserve legacy callers)
    carbon_intensity_gco2_per_kwh: float
    base_co2e_kg: float
    checkpoint_co2e_kg: float
    recovery_co2e_kg: float
    total_co2e_kg: float

    # Cost breakdown (USD)
    base_compute_cost_usd: float
    checkpoint_cost_usd: float
    recovery_cost_usd: float
    storage_cost_usd: float
    transfer_cost_usd: float
    total_cost_usd: float

    # Additive energy transparency fields (pre-PUE IT energy vs PUE facility overhead)
    it_power_kw: float = 0.0
    pue: float = 1.0
    it_workload_energy_kwh: float = 0.0
    pue_overhead_energy_kwh: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_regions_data(csv_path: Path | str = DEFAULT_REGIONS_CSV) -> pd.DataFrame:
    """Load the simulated regional cloud dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Regional dataset not found at {path}.")
    df = pd.read_csv(path)
    required = {
        "region",
        "hour_offset",
        "hour_of_day",
        "spot_price_per_vcpu_hr",
        "on_demand_price_per_vcpu_hr",
        "memory_price_per_gb_hr",
        "storage_price_per_gb_hr",
        "egress_price_per_gb",
        "power_watts_per_vcpu",
        "memory_watts_per_gb",
        "pue",
        "carbon_intensity_gco2_per_kwh",
        "spot_interruption_rate_hist",
        "available_vcpu",
        "available_memory_gb",
        "availability_score",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Regional dataset missing required columns: {sorted(missing)}")

    # Preserve backward compatibility while ensuring honest provenance metadata exists.
    provenance_defaults = {
        "data_source": "SIMULATED",
        "pricing_source": "SIMULATED",
        "pricing_provider": "Local simulated regions.csv",
        "pricing_units": "USD/vCPU-hr + USD/GB-hr",
        "pricing_fallback_reason": "",
        "carbon_source": "SIMULATED",
        "carbon_provider": "Local simulated regions.csv",
        "carbon_units": "gCO2/kWh",
        "carbon_fallback_reason": "",
        "interruption_source": "SIMULATED",
        "capacity_source": "SIMULATED",
        "retrieved_at": "",
    }
    for col, default_val in provenance_defaults.items():
        if col not in df.columns:
            df[col] = default_val
    from data.provenance import _backfill_tier_pricing_provenance

    return _backfill_tier_pricing_provenance(df)


def hourly_prob_to_rate(prob_hr: float) -> float:
    """Convert hourly interruption probability to continuous hazard rate lambda.

    Uses lambda = -ln(1 - p_hr), clipped safely away from 1.0 to avoid infinity.
    """
    p = min(max(float(prob_hr), 0.0), 0.995)
    return -math.log(1.0 - p)


def _compute_it_power_kw(
    vcpu: int,
    memory_gb: float,
    watts_per_vcpu: float,
    watts_per_gb: float,
) -> float:
    it_watts = (float(vcpu) * float(watts_per_vcpu)) + (float(memory_gb) * float(watts_per_gb))
    return it_watts / 1000.0


def _compute_power_kw_with_pue(
    vcpu: int,
    memory_gb: float,
    watts_per_vcpu: float,
    watts_per_gb: float,
    pue: float,
) -> float:
    return _compute_it_power_kw(vcpu, memory_gb, watts_per_vcpu, watts_per_gb) * float(pue)


def estimate_job_metrics(
    region_row: Mapping[str, Any],
    vcpu_required: int,
    memory_gb_required: float,
    duration_hours: float,
    workload_size_mb: float,
    data_transfer_gb: float = 0.5,
    checkpoint_interval_hours: float = 0.5,
    pricing_tier: str = "spot",
    interruption_prob_hr: float | None = None,
    checkpoint_write_hours: float = DEFAULT_CHECKPOINT_WRITE_HOURS,
    recovery_restart_hours: float = DEFAULT_RECOVERY_RESTART_HOURS,
) -> CostEnergyCarbonBreakdown:
    """Estimate expected energy, CO2e, and cost for a single placement candidate.

    Uses analytical expected renewal metrics for Spot interruption overhead while
    strictly partitioning base, checkpoint, and recovery components to avoid
    double-counting.
    """
    if duration_hours <= 0:
        raise ValueError("duration_hours must be > 0.")
    if checkpoint_interval_hours <= 0:
        raise ValueError("checkpoint_interval_hours must be > 0.")
    if pricing_tier not in ("spot", "on_demand"):
        raise ValueError("pricing_tier must be 'spot' or 'on_demand'.")

    region = str(region_row["region"])
    hour_offset = int(region_row["hour_offset"])
    ci = float(region_row["carbon_intensity_gco2_per_kwh"])

    # Hourly pricing per unit
    if pricing_tier == "on_demand":
        vcpu_price_hr = float(region_row["on_demand_price_per_vcpu_hr"])
        p_hr = 0.0
    else:
        vcpu_price_hr = float(region_row["spot_price_per_vcpu_hr"])
        p_hr = (
            float(interruption_prob_hr)
            if interruption_prob_hr is not None
            else float(region_row["spot_interruption_rate_hist"])
        )
        p_hr = min(max(p_hr, 0.0), 0.995)

    mem_price_hr = float(region_row["memory_price_per_gb_hr"])
    storage_price_gb_hr = float(region_row["storage_price_per_gb_hr"])
    egress_price_gb = float(region_row["egress_price_per_gb"])

    compute_rate_hr = (float(vcpu_required) * vcpu_price_hr) + (
        float(memory_gb_required) * mem_price_hr
    )

    # Hazard rate & expected interruptions during base useful runtime
    lam = hourly_prob_to_rate(p_hr)
    expected_interruptions = lam * float(duration_hours)
    p_job = 1.0 - math.exp(-expected_interruptions) if expected_interruptions > 0 else 0.0

    # Time partition (no overlap!)
    t_base = float(duration_hours)
    num_checkpoints = max(0, int(math.floor(t_base / float(checkpoint_interval_hours))))
    # Cap checkpoint count to avoid unrealistic micro-checkpoint thrashing
    num_checkpoints = min(num_checkpoints, 96)
    t_ckpt = num_checkpoints * float(checkpoint_write_hours)

    # Expected lost work per interruption assuming uniform arrival within an interval
    avg_loss_per_int = min(float(checkpoint_interval_hours) / 2.0, t_base / 2.0)
    t_lost = expected_interruptions * avg_loss_per_int
    t_restart = expected_interruptions * float(recovery_restart_hours)
    t_recovery_total = t_lost + t_restart

    t_effective = t_base + t_ckpt + t_recovery_total
    overhead_pct = ((t_ckpt + t_recovery_total) / t_base) * 100.0

    # Power & energy partition (strict separation of pre-PUE IT energy vs PUE overhead)
    pue_val = float(region_row["pue"])
    it_power_kw = _compute_it_power_kw(
        vcpu=vcpu_required,
        memory_gb=memory_gb_required,
        watts_per_vcpu=float(region_row["power_watts_per_vcpu"]),
        watts_per_gb=float(region_row["memory_watts_per_gb"]),
    )
    power_kw = it_power_kw * pue_val
    e_base = power_kw * t_base
    e_ckpt = power_kw * t_ckpt
    e_recovery = power_kw * t_recovery_total
    e_total = e_base + e_ckpt + e_recovery
    e_it_workload = it_power_kw * t_effective
    e_pue_overhead = max(0.0, e_total - e_it_workload)

    # Carbon partition (kg CO2e)
    ci_kg_per_kwh = ci / 1000.0
    g_base = e_base * ci_kg_per_kwh
    g_ckpt = e_ckpt * ci_kg_per_kwh
    g_recovery = e_recovery * ci_kg_per_kwh
    g_total = g_base + g_ckpt + g_recovery

    # Cost partition (USD)
    c_base = compute_rate_hr * t_base
    c_ckpt = compute_rate_hr * t_ckpt
    c_recovery = compute_rate_hr * t_recovery_total

    data_gb = max(0.0, float(workload_size_mb) / 1024.0)
    ckpt_storage_gb = data_gb * DEFAULT_CHECKPOINT_STORAGE_OVERHEAD_FACTOR * min(num_checkpoints, 4)
    total_storage_gb = data_gb + ckpt_storage_gb
    c_storage = total_storage_gb * storage_price_gb_hr * t_effective

    c_transfer = max(0.0, float(data_transfer_gb)) * egress_price_gb
    c_total = c_base + c_ckpt + c_recovery + c_storage + c_transfer

    return CostEnergyCarbonBreakdown(
        region=region,
        pricing_tier=pricing_tier,
        hour_offset=hour_offset,
        checkpoint_interval_hours=round(float(checkpoint_interval_hours), 4),
        base_compute_time_hours=round(t_base, 6),
        checkpoint_time_hours=round(t_ckpt, 6),
        lost_work_hours=round(t_lost, 6),
        recovery_restart_hours=round(t_restart, 6),
        total_recovery_time_hours=round(t_recovery_total, 6),
        total_effective_hours=round(t_effective, 6),
        recovery_overhead_pct=round(overhead_pct, 4),
        interruption_prob_hr=round(p_hr, 6),
        interruption_prob_job=round(p_job, 6),
        expected_interruptions=round(expected_interruptions, 6),
        num_checkpoints=num_checkpoints,
        power_kw_with_pue=round(power_kw, 6),
        base_energy_kwh=round(e_base, 6),
        checkpoint_energy_kwh=round(e_ckpt, 6),
        recovery_energy_kwh=round(e_recovery, 6),
        total_energy_kwh=round(e_total, 6),
        carbon_intensity_gco2_per_kwh=round(ci, 2),
        base_co2e_kg=round(g_base, 6),
        checkpoint_co2e_kg=round(g_ckpt, 6),
        recovery_co2e_kg=round(g_recovery, 6),
        total_co2e_kg=round(g_total, 6),
        base_compute_cost_usd=round(c_base, 6),
        checkpoint_cost_usd=round(c_ckpt, 6),
        recovery_cost_usd=round(c_recovery, 6),
        storage_cost_usd=round(c_storage, 6),
        transfer_cost_usd=round(c_transfer, 6),
        total_cost_usd=round(c_total, 6),
        it_power_kw=round(it_power_kw, 6),
        pue=round(pue_val, 4),
        it_workload_energy_kwh=round(e_it_workload, 6),
        pue_overhead_energy_kwh=round(e_pue_overhead, 6),
    )


def calculate_realized_run_metrics(
    region_row: Mapping[str, Any],
    vcpu_required: int,
    memory_gb_required: float,
    base_duration_hours: float,
    workload_size_mb: float,
    data_transfer_gb: float,
    checkpoint_interval_hours: float,
    pricing_tier: str,
    interruptions_count: int,
    realized_lost_work_hours: float,
    realized_recovery_restart_hours: float,
    checkpoint_write_hours: float = DEFAULT_CHECKPOINT_WRITE_HOURS,
) -> CostEnergyCarbonBreakdown:
    """Compute exact energy, CO2e, and cost for an observed/simulated discrete run.

    Used by benchmarking to charge base useful work exactly once and add only
    actual checkpoint writes, lost recompute work, and restart overhead.
    """
    t_base = float(base_duration_hours)
    num_checkpoints = min(96, max(0, int(math.floor(t_base / max(checkpoint_interval_hours, 1e-6)))))
    t_ckpt = num_checkpoints * float(checkpoint_write_hours)
    t_lost = max(0.0, float(realized_lost_work_hours))
    t_restart = max(0.0, float(realized_recovery_restart_hours))
    t_recovery_total = t_lost + t_restart
    t_effective = t_base + t_ckpt + t_recovery_total
    overhead_pct = ((t_ckpt + t_recovery_total) / t_base) * 100.0 if t_base > 0 else 0.0

    vcpu_price_hr = (
        float(region_row["on_demand_price_per_vcpu_hr"])
        if pricing_tier == "on_demand"
        else float(region_row["spot_price_per_vcpu_hr"])
    )
    mem_price_hr = float(region_row["memory_price_per_gb_hr"])
    storage_price_gb_hr = float(region_row["storage_price_per_gb_hr"])
    egress_price_gb = float(region_row["egress_price_per_gb"])
    compute_rate_hr = (float(vcpu_required) * vcpu_price_hr) + (
        float(memory_gb_required) * mem_price_hr
    )

    pue_val = float(region_row["pue"])
    it_power_kw = _compute_it_power_kw(
        vcpu=vcpu_required,
        memory_gb=memory_gb_required,
        watts_per_vcpu=float(region_row["power_watts_per_vcpu"]),
        watts_per_gb=float(region_row["memory_watts_per_gb"]),
    )
    power_kw = it_power_kw * pue_val
    ci = float(region_row["carbon_intensity_gco2_per_kwh"])
    ci_kg = ci / 1000.0

    e_base = power_kw * t_base
    e_ckpt = power_kw * t_ckpt
    e_recovery = power_kw * t_recovery_total
    e_total = e_base + e_ckpt + e_recovery
    e_it_workload = it_power_kw * t_effective
    e_pue_overhead = max(0.0, e_total - e_it_workload)

    g_base = e_base * ci_kg
    g_ckpt = e_ckpt * ci_kg
    g_recovery = e_recovery * ci_kg
    g_total = g_base + g_ckpt + g_recovery

    c_base = compute_rate_hr * t_base
    c_ckpt = compute_rate_hr * t_ckpt
    c_recovery = compute_rate_hr * t_recovery_total
    data_gb = max(0.0, float(workload_size_mb) / 1024.0)
    ckpt_storage_gb = data_gb * DEFAULT_CHECKPOINT_STORAGE_OVERHEAD_FACTOR * min(num_checkpoints, 4)
    c_storage = (data_gb + ckpt_storage_gb) * storage_price_gb_hr * t_effective
    c_transfer = max(0.0, float(data_transfer_gb)) * egress_price_gb
    c_total = c_base + c_ckpt + c_recovery + c_storage + c_transfer

    return CostEnergyCarbonBreakdown(
        region=str(region_row["region"]),
        pricing_tier=pricing_tier,
        hour_offset=int(region_row["hour_offset"]),
        checkpoint_interval_hours=round(float(checkpoint_interval_hours), 4),
        base_compute_time_hours=round(t_base, 6),
        checkpoint_time_hours=round(t_ckpt, 6),
        lost_work_hours=round(t_lost, 6),
        recovery_restart_hours=round(t_restart, 6),
        total_recovery_time_hours=round(t_recovery_total, 6),
        total_effective_hours=round(t_effective, 6),
        recovery_overhead_pct=round(overhead_pct, 4),
        interruption_prob_hr=(
            0.0
            if pricing_tier == "on_demand"
            else round(float(region_row["spot_interruption_rate_hist"]), 6)
        ),
        interruption_prob_job=1.0 if interruptions_count > 0 else 0.0,
        expected_interruptions=float(interruptions_count),
        num_checkpoints=num_checkpoints,
        power_kw_with_pue=round(power_kw, 6),
        base_energy_kwh=round(e_base, 6),
        checkpoint_energy_kwh=round(e_ckpt, 6),
        recovery_energy_kwh=round(e_recovery, 6),
        total_energy_kwh=round(e_total, 6),
        carbon_intensity_gco2_per_kwh=round(ci, 2),
        base_co2e_kg=round(g_base, 6),
        checkpoint_co2e_kg=round(g_ckpt, 6),
        recovery_co2e_kg=round(g_recovery, 6),
        total_co2e_kg=round(g_total, 6),
        base_compute_cost_usd=round(c_base, 6),
        checkpoint_cost_usd=round(c_ckpt, 6),
        recovery_cost_usd=round(c_recovery, 6),
        storage_cost_usd=round(c_storage, 6),
        transfer_cost_usd=round(c_transfer, 6),
        total_cost_usd=round(c_total, 6),
        it_power_kw=round(it_power_kw, 6),
        pue=round(pue_val, 4),
        it_workload_energy_kwh=round(e_it_workload, 6),
        pue_overhead_energy_kwh=round(e_pue_overhead, 6),
    )
