"""Timestamp, unit, missing-value, and stale-data validation helpers for TerraCompute."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import math
import re

from data.provenance import FetchResult, REGION_MAPPINGS, REFERENCE_VM_VCPUS


def _parse_utc_iso(raw: str) -> Optional[datetime]:
    """Parse an ISO-8601 UTC timestamp string safely, returning timezone-aware UTC datetime."""
    text = (raw or "").strip()
    if not text:
        return None
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _parse_memory_gib(raw: Any) -> Optional[float]:
    """Parse AWS memory strings like '16 GiB' into a finite positive float (GiB)."""
    if raw is None:
        return None
    text = str(raw).strip()
    match = re.match(r"^(\d+(?:\.\d+)?)\s*(GiB|GB)?$", text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        val = float(match.group(1))
    except ValueError:
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _positive_finite_float(raw: Any) -> Optional[float]:
    """Parse a positive finite float safely; reject bool, None, malformed, NaN, inf, and <= 0."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def validate_azure_pricing_tiers(
    res: FetchResult,
    expected_region_id: str,
    vcpu_count: int = REFERENCE_VM_VCPUS,
) -> Dict[str, Any]:
    """Validate Azure On-Demand and Spot VM pricing tiers independently.

    Returns a dictionary containing:
    - ``common_ok``: mapping, status, currency, and unit checks passed
    - ``on_demand_ok``: On-Demand VM & per-vCPU pricing independently valid
    - ``spot_ok``: Spot VM & per-vCPU pricing independently valid
    - ``on_demand_issues`` / ``spot_issues`` / ``all_issues``
    """
    common_issues: List[str] = []
    od_issues: List[str] = []
    sp_issues: List[str] = []

    mapping = REGION_MAPPINGS.get(expected_region_id)
    if mapping is None:
        msg = f"Unknown region mapping '{expected_region_id}'."
        return {
            "common_ok": False,
            "on_demand_ok": False,
            "spot_ok": False,
            "on_demand_issues": [msg],
            "spot_issues": [msg],
            "all_issues": [msg],
        }

    expected_arm = mapping["azure_region"]
    if expected_arm not in res.provider:
        common_issues.append(
            f"Azure provider mismatch for '{expected_region_id}': expected '{expected_arm}' in '{res.provider}'."
        )
    if res.status != "REAL":
        common_issues.append(f"Pricing fetch status is '{res.status}', not 'REAL'.")
        all_issues = list(common_issues)
        return {
            "common_ok": False,
            "on_demand_ok": False,
            "spot_ok": False,
            "on_demand_issues": list(common_issues),
            "spot_issues": list(common_issues),
            "all_issues": all_issues,
        }
    if res.data.get("currency") != "USD":
        common_issues.append(f"Expected currency 'USD', got {res.data.get('currency')!r}.")
    if "USD/vCPU-hr" not in res.units:
        common_issues.append(f"Unexpected pricing units: {res.units!r} (expected USD/vCPU-hr).")

    common_ok = len(common_issues) == 0
    if not common_ok:
        od_issues.extend(common_issues)
        sp_issues.extend(common_issues)

    # 1. On-Demand tier validation (independent of Spot availability)
    raw_od_vm = res.data.get("on_demand_vm_hr")
    raw_od_vcpu = res.data.get("on_demand_price_per_vcpu_hr")
    od_vm = _positive_finite_float(raw_od_vm)
    od_vcpu = _positive_finite_float(raw_od_vcpu)
    if raw_od_vm is None or raw_od_vcpu is None:
        od_issues.append("On-Demand VM hourly price is missing/unavailable.")
    else:
        if od_vm is None:
            od_issues.append(f"Invalid non-positive price for on_demand_vm_hr: {raw_od_vm!r}.")
        if od_vcpu is None:
            od_issues.append(f"Invalid non-positive price for on_demand_vcpu: {raw_od_vcpu!r}.")
        if od_vm is not None and od_vcpu is not None and abs(od_vcpu * float(vcpu_count) - od_vm) > 1e-4:
            od_issues.append(
                f"On-Demand per-vCPU decomposition mismatch: {od_vcpu} * {vcpu_count} != {od_vm}."
            )
    od_ok = common_ok and len(od_issues) == 0

    # 2. Spot tier validation (independent of On-Demand availability)
    raw_sp_vm = res.data.get("spot_vm_hr")
    raw_sp_vcpu = res.data.get("spot_price_per_vcpu_hr")
    sp_vm = _positive_finite_float(raw_sp_vm)
    sp_vcpu = _positive_finite_float(raw_sp_vcpu)
    if raw_sp_vm is None or raw_sp_vcpu is None:
        sp_issues.append("Spot VM hourly price is missing/unavailable.")
    else:
        if sp_vm is None:
            sp_issues.append(f"Invalid non-positive price for spot_vm_hr: {raw_sp_vm!r}.")
        if sp_vcpu is None:
            sp_issues.append(f"Invalid non-positive price for spot_vcpu: {raw_sp_vcpu!r}.")
        if sp_vm is not None and sp_vcpu is not None and abs(sp_vcpu * float(vcpu_count) - sp_vm) > 1e-4:
            sp_issues.append(
                f"Spot per-vCPU decomposition mismatch: {sp_vcpu} * {vcpu_count} != {sp_vm}."
            )
    sp_ok = common_ok and len(sp_issues) == 0

    # Cross-tier sanity check when both tiers are valid: anomalous Spot > On-Demand invalidates Spot only
    if od_ok and sp_ok and od_vcpu is not None and sp_vcpu is not None and sp_vcpu > od_vcpu + 1e-9:
        sp_issues.append(
            f"Anomalous Azure pricing: Spot rate ({sp_vcpu}/vCPU-hr) exceeds On-Demand rate ({od_vcpu}/vCPU-hr)."
        )
        sp_ok = False

    all_issues = list(dict.fromkeys(common_issues + od_issues + sp_issues))
    return {
        "common_ok": common_ok,
        "on_demand_ok": od_ok,
        "spot_ok": sp_ok,
        "on_demand_issues": od_issues,
        "spot_issues": sp_issues,
        "all_issues": all_issues,
    }


def validate_azure_pricing_result(
    res: FetchResult,
    expected_region_id: str,
    vcpu_count: int = REFERENCE_VM_VCPUS,
) -> tuple[bool, List[str]]:
    """Validate Azure VM pricing units, SKU mapping, and per-vCPU math integrity."""
    tier_val = validate_azure_pricing_tiers(
        res=res,
        expected_region_id=expected_region_id,
        vcpu_count=vcpu_count,
    )
    ok = bool(tier_val["on_demand_ok"] and tier_val["spot_ok"] and not tier_val["all_issues"])
    return ok, list(tier_val["all_issues"])


def validate_aws_pricing_result(
    res: FetchResult,
    expected_region_id: str,
) -> tuple[bool, List[str]]:
    """Validate AWS EC2 On-Demand pricing units, currency, OS, and per-vCPU math integrity."""
    issues: List[str] = []
    mapping = REGION_MAPPINGS.get(expected_region_id)
    if mapping is None:
        issues.append(f"Unknown region mapping '{expected_region_id}'.")
        return False, issues
    if res.status != "REAL":
        issues.append(f"AWS pricing fetch status is '{res.status}', not 'REAL'.")
        return False, issues

    expected_aws = mapping.get("aws_region", "")
    if expected_aws and res.data.get("aws_region") != expected_aws:
        issues.append(
            f"AWS region mismatch for '{expected_region_id}': expected '{expected_aws}', got {res.data.get('aws_region')!r}."
        )
    if res.data.get("currency") != "USD":
        issues.append(f"Expected AWS currency 'USD', got {res.data.get('currency')!r}.")
    if res.data.get("pricing_unit") != "USD/hr":
        issues.append(f"Unexpected AWS pricing unit: {res.data.get('pricing_unit')!r} (expected 'USD/hr').")
    if str(res.data.get("operating_system", "")).lower() != "linux":
        issues.append(f"Expected OS 'Linux', got {res.data.get('operating_system')!r}.")

    vcpu = res.data.get("vcpu_count")
    mem = res.data.get("memory_gib")
    vm_hr = res.data.get("on_demand_vm_hr")
    vcpu_hr = res.data.get("on_demand_price_per_vcpu_hr")
    if vcpu is None or int(vcpu) <= 0:
        issues.append(f"Invalid AWS vcpu_count: {vcpu!r}.")
    if mem is None or float(mem) <= 0.0:
        issues.append(f"Invalid AWS memory_gib: {mem!r}.")
    if vm_hr is None or not math.isfinite(float(vm_hr)) or float(vm_hr) <= 0.0:
        issues.append(f"Invalid AWS on_demand_vm_hr: {vm_hr!r}.")
    if vcpu_hr is None or not math.isfinite(float(vcpu_hr)) or float(vcpu_hr) <= 0.0:
        issues.append(f"Invalid AWS on_demand_price_per_vcpu_hr: {vcpu_hr!r}.")
    if vcpu and vm_hr is not None and vcpu_hr is not None:
        if abs(float(vcpu_hr) * float(vcpu) - float(vm_hr)) > 1e-4:
            issues.append(
                f"AWS per-vCPU decomposition mismatch: {vcpu_hr} * {vcpu} != {vm_hr}."
            )
    if res.data.get("spot_price_status") != "UNAVAILABLE":
        issues.append("Unauthenticated AWS Spot pricing must remain marked UNAVAILABLE.")

    return len(issues) == 0, issues


def validate_carbon_observation(
    carbon_intensity: Any,
    units: str,
    status: str,
    observation_timestamp: str,
    retrieved_at: str,
    max_age_hours: float = 6.0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Validate carbon intensity units, value bounds, UTC timestamps, and freshness."""
    issues: List[str] = []
    if units not in ("gCO2/kWh", "gCO2eq/kWh"):
        issues.append(f"Unsupported carbon intensity unit: {units!r} (expected gCO2/kWh or gCO2eq/kWh).")

    ci_val: Optional[float] = None
    try:
        parsed = float(carbon_intensity)
        if math.isfinite(parsed) and 0.0 <= parsed <= 2000.0:
            ci_val = round(parsed, 1)
        else:
            issues.append(f"Carbon intensity out of valid bounds [0, 2000]: {carbon_intensity!r}.")
    except (TypeError, ValueError):
        issues.append(f"Invalid carbon intensity value: {carbon_intensity!r}.")

    effective_status = status
    if ci_val is None or units not in ("gCO2/kWh", "gCO2eq/kWh"):
        effective_status = "UNAVAILABLE"

    obs_dt = _parse_utc_iso(observation_timestamp)
    ret_dt = _parse_utc_iso(retrieved_at)
    ref_now = now_utc.astimezone(timezone.utc) if now_utc else (ret_dt or datetime.now(timezone.utc))

    age_hours: Optional[float] = None
    is_stale = False
    freshness = "Unavailable"

    if effective_status == "SIMULATED":
        freshness = "Simulated (static)"
    elif effective_status == "REAL":
        if obs_dt is None:
            issues.append(f"Missing or invalid UTC observation timestamp: {observation_timestamp!r}.")
            freshness = "Unknown timestamp"
            is_stale = True
        else:
            age_hours = round(max(0.0, (ref_now - obs_dt).total_seconds() / 3600.0), 2)
            # Small negative diff (e.g. forecast slot slightly ahead of now) is treated as fresh (0.0h)
            if (obs_dt - ref_now).total_seconds() > 3600.0 * 48.0:
                issues.append(f"Observation timestamp unexpectedly far in the future: {observation_timestamp!r}.")
                is_stale = True
                freshness = "Timestamp anomaly"
            elif age_hours > max_age_hours:
                is_stale = True
                freshness = f"Stale (>{max_age_hours:.0f}h old)"
                issues.append(f"Observation is stale ({age_hours:.2f}h old > {max_age_hours:.1f}h limit).")
            else:
                freshness = "Fresh"
    else:
        freshness = "Unavailable"

    return {
        "valid": len(issues) == 0 and effective_status != "UNAVAILABLE",
        "effective_status": effective_status,
        "carbon_intensity_gco2_per_kwh": ci_val,
        "age_hours": age_hours,
        "is_stale": is_stale,
        "freshness": freshness,
        "issues": issues,
    }


__all__ = [
    "validate_azure_pricing_tiers",
    "validate_azure_pricing_result",
    "validate_aws_pricing_result",
    "validate_carbon_observation",
]
