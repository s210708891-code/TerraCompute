"""Shared data provenance constants, models, and metadata helpers for TerraCompute."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SIMULATED_CSV = PROJECT_ROOT / "data" / "regions.csv"
LIVE_DATA_DIR = PROJECT_ROOT / "artifacts" / "data"
LIVE_REGIONS_CSV = LIVE_DATA_DIR / "regions_live.csv"
LIVE_PROVENANCE_JSON = LIVE_DATA_DIR / "regions_live_provenance.json"
CROSS_CLOUD_PRICING_JSON = LIVE_DATA_DIR / "cross_cloud_pricing.json"
CROSS_CLOUD_CARBON_JSON = LIVE_DATA_DIR / "cross_cloud_carbon.json"

# Explicit, documented geographical mappings between cloud regions and electricity-grid zones.
# Note: Cloud region names are NOT electricity-grid zone names; AWS & Azure regions in the
# same geography share the same physical grid zone.
GRID_ZONE_MAPPINGS: Dict[str, Dict[str, str]] = {
    "us-east-1-sim": {
        "aws_region": "us-east-1",
        "azure_region": "eastus",
        "grid_zone": "US-MIDA-PJM",
        "grid_name": "PJM Interconnection (US Mid-Atlantic / Virginia)",
        "carbon_provider_type": "electricity_maps",
    },
    "eu-north-1-sim": {
        "aws_region": "eu-north-1",
        "azure_region": "swedencentral",
        "grid_zone": "SE-SE3",
        "grid_name": "Sweden Bidding Zone SE3 (Stockholm / Central)",
        "carbon_provider_type": "electricity_maps",
    },
    "ap-south-1-sim": {
        "aws_region": "ap-south-1",
        "azure_region": "centralindia",
        "grid_zone": "IN-WE",
        "grid_name": "Western India Grid (Mumbai / Pune)",
        "carbon_provider_type": "electricity_maps",
    },
    "uk-south-gb": {
        "aws_region": "eu-west-2",
        "azure_region": "uksouth",
        "grid_zone": "GB-LDN",
        "grid_name": "Great Britain / UKPN London (NESO regionid=13)",
        "carbon_provider_type": "uk_neso_london",
    },
}

# Reference VM SKU used for consistent per-vCPU Azure pricing normalization
REFERENCE_VM_SKU = "Standard_D4s_v5"
REFERENCE_VM_VCPUS = 4
REFERENCE_VM_MEM_GB = 16

# Honest geographic mappings between TerraCompute region IDs and external providers
REGION_MAPPINGS: Dict[str, Dict[str, str]] = {
    "us-east-1-sim": {
        "display_name": "US East (Virginia / Azure eastus / AWS us-east-1)",
        "azure_region": "eastus",
        "aws_region": "us-east-1",
        "aws_location": "US East (N. Virginia)",
        "electricity_maps_zone": "US-MIDA-PJM",
        "carbon_provider_type": "electricity_maps",
    },
    "eu-north-1-sim": {
        "display_name": "EU North (Stockholm / Azure swedencentral / AWS eu-north-1)",
        "azure_region": "swedencentral",
        "aws_region": "eu-north-1",
        "aws_location": "EU (Stockholm)",
        "electricity_maps_zone": "SE-SE3",
        "carbon_provider_type": "electricity_maps",
    },
    "ap-south-1-sim": {
        "display_name": "AP South (India / Azure centralindia / AWS ap-south-1)",
        "azure_region": "centralindia",
        "aws_region": "ap-south-1",
        "aws_location": "Asia Pacific (Mumbai)",
        "electricity_maps_zone": "IN-WE",
        "carbon_provider_type": "electricity_maps",
    },
    "uk-south-gb": {
        "display_name": "UK South (Great Britain / Azure uksouth / AWS eu-west-2)",
        "azure_region": "uksouth",
        "aws_region": "eu-west-2",
        "aws_location": "EU (London)",
        "electricity_maps_zone": "GB",
        "carbon_provider_type": "uk_neso",
        "template_simulated_region": "eu-north-1-sim",
    },
}

_CORE_SIMULATED_ONLY_FIELDS = (
    "spot_interruption_rate_hist",
    "price_volatility_index",
    "available_vcpu",
    "available_memory_gb",
    "availability_score",
    "demand_level",
    "storage_price_per_gb_hr",
    "egress_price_per_gb",
    "power_watts_per_vcpu",
    "memory_watts_per_gb",
    "pue",
)


@dataclass
class FetchResult:
    """Validated outcome from a single external data source request."""

    status: str  # REAL | UNAVAILABLE
    provider: str
    units: str
    retrieved_at: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_source_label(value: Any, default: str = "SIMULATED") -> str:
    """Normalize a provenance status label safely, handling None/NaN/empty strings."""
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    text = str(value).strip().upper()
    return text if text else default


def derive_pricing_source(on_demand_source: Any, spot_source: Any) -> str:
    """Derive symmetric legacy ``pricing_source`` from On-Demand and Spot tier statuses.

    Rules (order-independent):
    - REAL + REAL = REAL
    - SIMULATED + SIMULATED = SIMULATED
    - UNAVAILABLE + UNAVAILABLE = UNAVAILABLE
    - REAL + SIMULATED = PARTIAL_REAL
    - REAL + UNAVAILABLE = PARTIAL_REAL
    - SIMULATED + UNAVAILABLE = UNAVAILABLE
    """
    od = _clean_source_label(on_demand_source, default="SIMULATED")
    sp = _clean_source_label(spot_source, default="SIMULATED")
    if od == sp:
        return od
    pair = {od, sp}
    if "REAL" in pair:
        return "PARTIAL_REAL"
    if "UNAVAILABLE" in pair:
        return "UNAVAILABLE"
    return "SIMULATED"


def resolve_tier_pricing_source(
    row: Any,
    tier: str,
    default: str = "SIMULATED",
) -> str:
    """Resolve ``on_demand`` or ``spot`` pricing source with legacy ``pricing_source`` fallback."""
    if tier not in ("on_demand", "spot"):
        raise ValueError(f"tier must be 'on_demand' or 'spot', got {tier!r}.")
    tier_col = "on_demand_pricing_source" if tier == "on_demand" else "spot_pricing_source"
    tier_raw = row.get(tier_col) if hasattr(row, "get") else None
    tier_val = _clean_source_label(tier_raw, default="")
    if tier_val:
        return tier_val
    shared_raw = row.get("pricing_source") if hasattr(row, "get") else None
    return _clean_source_label(shared_raw, default=default)


def build_field_provenance_rows(df: pd.DataFrame) -> List[Dict[str, str]]:
    """Summarize REAL / SIMULATED / UNAVAILABLE provenance across all regions and fields."""
    if df.empty:
        return []

    rows: List[Dict[str, str]] = []
    for region, grp in df.groupby("region", sort=True):
        first = grp.iloc[0]
        retrieved = str(first.get("retrieved_at", ""))
        od_src = resolve_tier_pricing_source(first, "on_demand")
        sp_src = resolve_tier_pricing_source(first, "spot")
        od_prov = str(
            first.get("on_demand_pricing_provider")
            if "on_demand_pricing_provider" in grp.columns
            else first.get("pricing_provider", "Local simulated regions.csv")
        )
        sp_prov = str(
            first.get("spot_pricing_provider")
            if "spot_pricing_provider" in grp.columns
            else first.get("pricing_provider", "Local simulated regions.csv")
        )
        od_note = str(
            first.get("on_demand_pricing_fallback_reason")
            if "on_demand_pricing_fallback_reason" in grp.columns
            else first.get("pricing_fallback_reason", "")
        )
        sp_note = str(
            first.get("spot_pricing_fallback_reason")
            if "spot_pricing_fallback_reason" in grp.columns
            else first.get("pricing_fallback_reason", "")
        )
        units_txt = str(first.get("pricing_units", "USD/vCPU-hr + USD/GB-hr"))
        carbon_src = str(first.get("carbon_source", "SIMULATED"))

        rows.extend(
            [
                {
                    "region": str(region),
                    "field_group": "Cloud VM Pricing (On-Demand)",
                    "status": od_src,
                    "source": od_prov,
                    "units": units_txt,
                    "retrieved_at": retrieved,
                    "note": od_note,
                },
                {
                    "region": str(region),
                    "field_group": "Cloud VM Pricing (Spot)",
                    "status": sp_src,
                    "source": sp_prov,
                    "units": units_txt,
                    "retrieved_at": retrieved,
                    "note": sp_note,
                },
                {
                    "region": str(region),
                    "field_group": "Electricity Carbon Intensity",
                    "status": carbon_src,
                    "source": str(first.get("carbon_provider", "Local simulated regions.csv")),
                    "units": str(first.get("carbon_units", "gCO2/kWh")),
                    "retrieved_at": retrieved,
                    "note": str(first.get("carbon_fallback_reason", "")),
                },
                {
                    "region": str(region),
                    "field_group": "Spot Interruption Rate & Volatility",
                    "status": str(first.get("interruption_source", "SIMULATED")),
                    "source": "Local simulated regions.csv",
                    "units": "probability/hr, index [0-1]",
                    "retrieved_at": retrieved,
                    "note": "No open unauthenticated live Spot interruption feed.",
                },
                {
                    "region": str(region),
                    "field_group": "Available vCPU, Memory, Demand & Availability",
                    "status": str(first.get("capacity_source", "SIMULATED")),
                    "source": "Local simulated regions.csv",
                    "units": "vCPU, GB, score [0-1]",
                    "retrieved_at": retrieved,
                    "note": "Simulated diurnal capacity envelope.",
                },
                {
                    "region": str(region),
                    "field_group": "Storage, Egress, Wattage & PUE Defaults",
                    "status": "SIMULATED",
                    "source": "Local simulated regions.csv",
                    "units": "USD/GB-hr, USD/GB, W, ratio",
                    "retrieved_at": retrieved,
                    "note": "Representative academic modeling parameters.",
                },
            ]
        )
    return rows


_TIER_PRICING_PROVENANCE_PAIRS = (
    ("on_demand_pricing_source", "pricing_source"),
    ("spot_pricing_source", "pricing_source"),
    ("on_demand_pricing_provider", "pricing_provider"),
    ("spot_pricing_provider", "pricing_provider"),
    ("on_demand_pricing_fallback_reason", "pricing_fallback_reason"),
    ("spot_pricing_fallback_reason", "pricing_fallback_reason"),
)


def _backfill_tier_pricing_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Populate missing tier-specific pricing provenance columns from shared columns.

    Never overwrites existing tier-specific provenance columns or alters ``pricing_source``.
    """
    for tier_col, shared_col in _TIER_PRICING_PROVENANCE_PAIRS:
        if tier_col not in df.columns:
            df[tier_col] = df[shared_col].copy()
    return df


def _attach_simulated_provenance_defaults(df: pd.DataFrame, retrieved_at: str) -> pd.DataFrame:
    out = df.copy()
    defaults = {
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
        "retrieved_at": retrieved_at,
    }
    for col, val in defaults.items():
        if col not in out.columns:
            out[col] = val
    return _backfill_tier_pricing_provenance(out)


def detect_regional_availability_disparity(df: pd.DataFrame) -> List[str]:
    """Warn when regions being compared have inconsistent REAL/SIMULATED/UNAVAILABLE availability."""
    if df.empty or "region" not in df.columns:
        return []

    warnings: List[str] = []
    grouped = df.groupby("region", sort=True).first()
    has_tier_cols = (
        "on_demand_pricing_source" in grouped.columns or "spot_pricing_source" in grouped.columns
    )
    if has_tier_cols:
        checks = (
            ("on_demand_pricing_source", "On-Demand cloud pricing", "on_demand"),
            ("spot_pricing_source", "Spot cloud pricing", "spot"),
            ("carbon_source", "electricity carbon intensity", None),
        )
    else:
        checks = (
            ("pricing_source", "cloud pricing", None),
            ("carbon_source", "electricity carbon intensity", None),
        )

    for col, label, tier in checks:
        if tier is not None:
            status_map = {
                str(reg): resolve_tier_pricing_source(row, tier)
                for reg, row in grouped.iterrows()
            }
        else:
            if col not in grouped.columns:
                continue
            status_map = {str(reg): _clean_source_label(val) for reg, val in grouped[col].items()}
        distinct_statuses = sorted(set(status_map.values()))
        if len(distinct_statuses) > 1:
            by_status: Dict[str, List[str]] = {}
            for reg, st in status_map.items():
                by_status.setdefault(st, []).append(reg)
            parts = [f"{st}: {', '.join(regs)}" for st, regs in sorted(by_status.items())]
            warnings.append(
                f"Mixed data availability for {label} across regions ({'; '.join(parts)}). "
                "Cross-region comparisons combine heterogeneous data sources."
            )
    return warnings


def extract_dataset_provenance_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract standardized dataset provenance metadata for benchmarks and exports."""
    if df.empty:
        return {
            "dataset_mode": "UNAVAILABLE",
            "retrieval_timestamp": "",
            "pricing_source": "UNAVAILABLE",
            "on_demand_pricing_source": "UNAVAILABLE",
            "spot_pricing_source": "UNAVAILABLE",
            "carbon_source": "UNAVAILABLE",
            "simulated_field_count": 0,
            "unavailable_fields": [],
            "availability_disparity_warnings": [],
        }

    grouped = df.groupby("region", sort=True).first()
    od_statuses = sorted({resolve_tier_pricing_source(row, "on_demand") for _, row in grouped.iterrows()})
    sp_statuses = sorted({resolve_tier_pricing_source(row, "spot") for _, row in grouped.iterrows()})
    pricing_statuses = sorted(
        {
            derive_pricing_source(
                resolve_tier_pricing_source(row, "on_demand"),
                resolve_tier_pricing_source(row, "spot"),
            )
            for _, row in grouped.iterrows()
        }
    )
    carbon_statuses = (
        sorted({_clean_source_label(v) for v in grouped["carbon_source"]})
        if "carbon_source" in grouped
        else ["SIMULATED"]
    )

    def _collect_providers(tier_col: str) -> List[str]:
        if tier_col in grouped:
            vals = sorted({str(v).strip() for v in grouped[tier_col].dropna() if str(v).strip()})
            if vals:
                return vals
        if "pricing_provider" in grouped:
            vals = sorted({str(v).strip() for v in grouped["pricing_provider"].dropna() if str(v).strip()})
            if vals:
                return vals
        return ["Local simulated regions.csv"]

    od_providers = _collect_providers("on_demand_pricing_provider")
    sp_providers = _collect_providers("spot_pricing_provider")
    pricing_providers = sorted(set(od_providers) | set(sp_providers))
    carbon_providers = (
        sorted({str(v).strip() for v in grouped["carbon_provider"].dropna() if str(v).strip()})
        if "carbon_provider" in grouped
        else ["Local simulated regions.csv"]
    )

    # Determine overall dataset mode honestly (never label hybrid or unavailable as REAL)
    has_real = (
        ("REAL" in od_statuses)
        or ("REAL" in sp_statuses)
        or ("PARTIAL_REAL" in pricing_statuses)
        or ("REAL" in carbon_statuses)
    )
    has_unavail = (
        ("UNAVAILABLE" in od_statuses)
        or ("UNAVAILABLE" in sp_statuses)
        or ("UNAVAILABLE" in carbon_statuses)
    )
    if has_real:
        dataset_mode = "REAL_HYBRID"
    elif has_unavail:
        dataset_mode = "UNAVAILABLE"
    elif "data_source" in df.columns and (df["data_source"].astype(str) == "SIMULATED_FALLBACK").any():
        dataset_mode = "SIMULATED_FALLBACK"
    else:
        dataset_mode = "SIMULATED"

    # Count distinct core schema fields containing SIMULATED data (zero double-counting)
    sim_field_count = len(_CORE_SIMULATED_ONLY_FIELDS)
    od_sim = "SIMULATED" in od_statuses
    sp_sim = "SIMULATED" in sp_statuses
    if od_sim:
        sim_field_count += 1  # on_demand_price_per_vcpu_hr
    if sp_sim:
        sim_field_count += 1  # spot_price_per_vcpu_hr
    if od_sim or sp_sim:
        sim_field_count += 1  # memory_price_per_gb_hr
    if "SIMULATED" in carbon_statuses:
        sim_field_count += 1  # carbon_intensity_gco2_per_kwh

    unavailable_fields: List[str] = []
    for reg, row in grouped.iterrows():
        if resolve_tier_pricing_source(row, "on_demand") == "UNAVAILABLE":
            unavailable_fields.append(f"{reg}:on_demand_pricing")
        if resolve_tier_pricing_source(row, "spot") == "UNAVAILABLE":
            unavailable_fields.append(f"{reg}:spot_pricing")
        if _clean_source_label(row.get("carbon_source", "SIMULATED")) == "UNAVAILABLE":
            unavailable_fields.append(f"{reg}:carbon")

    ts_values = (
        sorted({str(v) for v in df["retrieved_at"].dropna() if str(v).strip()})
        if "retrieved_at" in df.columns
        else []
    )
    retrieval_ts = ts_values[-1] if ts_values else ""

    pricing_source_label = f"{'/'.join(pricing_statuses)} ({'; '.join(pricing_providers)})"
    od_source_label = f"{'/'.join(od_statuses)} ({'; '.join(od_providers)})"
    sp_source_label = f"{'/'.join(sp_statuses)} ({'; '.join(sp_providers)})"
    carbon_source_label = f"{'/'.join(carbon_statuses)} ({'; '.join(carbon_providers)})"

    return {
        "dataset_mode": dataset_mode,
        "retrieval_timestamp": retrieval_ts,
        "pricing_source": pricing_source_label,
        "on_demand_pricing_source": od_source_label,
        "spot_pricing_source": sp_source_label,
        "carbon_source": carbon_source_label,
        "simulated_field_count": sim_field_count,
        "unavailable_fields": unavailable_fields,
        "availability_disparity_warnings": detect_regional_availability_disparity(df),
    }


__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_SIMULATED_CSV",
    "LIVE_DATA_DIR",
    "LIVE_REGIONS_CSV",
    "LIVE_PROVENANCE_JSON",
    "CROSS_CLOUD_PRICING_JSON",
    "CROSS_CLOUD_CARBON_JSON",
    "GRID_ZONE_MAPPINGS",
    "REGION_MAPPINGS",
    "REFERENCE_VM_SKU",
    "REFERENCE_VM_VCPUS",
    "REFERENCE_VM_MEM_GB",
    "FetchResult",
    "derive_pricing_source",
    "resolve_tier_pricing_source",
    "build_field_provenance_rows",
    "detect_regional_availability_disparity",
    "extract_dataset_provenance_metadata",
]
