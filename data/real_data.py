"""Authoritative real-world regional data orchestrator and compatibility facade.

Implementation is split into focused submodules:
- ``data.provenance``       : shared constants, mappings, ``FetchResult``, provenance helpers
- ``data.validation``       : timestamp, unit, missing-value, and freshness validators
- ``data.azure_pricing``    : Azure Retail Prices API integration (unauthenticated)
- ``data.aws_pricing``      : AWS public EC2 On-Demand pricing & cross-cloud comparison
- ``data.carbon_intensity`` : UK NESO & Electricity Maps integration & cross-cloud carbon comparison

All previous public and shared symbols are re-exported here for 100% backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import json

import pandas as pd
import requests

from data.aws_pricing import (
    AWS_EC2_ONDEMAND_URL_TEMPLATE,
    AWS_FALLBACK_INSTANCES,
    AWS_REFERENCE_INSTANCE,
    CrossCloudPricingBundle,
    fetch_aws_ec2_ondemand_price,
    fetch_cross_cloud_pricing_comparison,
    load_cached_cross_cloud_bundle,
)
from data.azure_pricing import (
    AZURE_RETAIL_PRICES_URL,
    fetch_azure_vm_prices,
)
from data.carbon_intensity import (
    ELECTRICITYMAPS_API_URL,
    UK_CARBON_INTENSITY_URL,
    UK_LONDON_REGIONAL_URL,
    CrossCloudCarbonBundle,
    fetch_cross_cloud_carbon_comparison,
    fetch_electricity_maps_carbon_intensity,
    fetch_uk_carbon_intensity_24h,
    fetch_uk_london_carbon_intensity,
    load_cached_cross_cloud_carbon_bundle,
)
from data.provenance import (
    CROSS_CLOUD_CARBON_JSON,
    CROSS_CLOUD_PRICING_JSON,
    DEFAULT_SIMULATED_CSV,
    GRID_ZONE_MAPPINGS,
    LIVE_DATA_DIR,
    LIVE_PROVENANCE_JSON,
    LIVE_REGIONS_CSV,
    PROJECT_ROOT,
    REFERENCE_VM_MEM_GB,
    REFERENCE_VM_SKU,
    REFERENCE_VM_VCPUS,
    REGION_MAPPINGS,
    FetchResult,
    _CORE_SIMULATED_ONLY_FIELDS,
    _attach_simulated_provenance_defaults,
    _now_iso,
    build_field_provenance_rows,
    derive_pricing_source,
    detect_regional_availability_disparity,
    extract_dataset_provenance_metadata,
    resolve_tier_pricing_source,
)
from data.validation import (
    _parse_memory_gib,
    _parse_utc_iso,
    validate_aws_pricing_result,
    validate_azure_pricing_result,
    validate_azure_pricing_tiers,
    validate_carbon_observation,
)


@dataclass
class RegionalDatasetBundle:
    """Regional DataFrame paired with explicit provenance metadata and warnings."""

    df: pd.DataFrame
    mode: str  # REAL_HYBRID | SIMULATED_FALLBACK | SIMULATED
    retrieved_at: str
    warnings: List[str] = field(default_factory=list)
    field_provenance: List[Dict[str, str]] = field(default_factory=list)
    source_summary: Dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "retrieved_at": self.retrieved_at,
            "warnings": list(self.warnings),
            "field_provenance": list(self.field_provenance),
            "source_summary": dict(self.source_summary),
        }


def fetch_real_regional_data(
    base_simulated_csv: Path | str = DEFAULT_SIMULATED_CSV,
    include_uk_region: bool = True,
    save_cache: bool = True,
    electricity_maps_api_key: Optional[str] = None,
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
    allow_simulated_fallback: bool = True,
) -> RegionalDatasetBundle:
    """Build a schema-compatible regional dataset enriched with verified real-world APIs.

    Never silently substitutes simulated values: every failed or unconfigured API call
    generates a clear warning string and explicit provenance fields (``REAL``,
    ``SIMULATED``, or ``UNAVAILABLE``).
    """
    retrieved_at = _now_iso()
    base_path = Path(base_simulated_csv)
    if not base_path.exists():
        raise FileNotFoundError(f"Base simulated regional dataset not found at {base_path}.")
    sim_df = _attach_simulated_provenance_defaults(pd.read_csv(base_path), retrieved_at)

    warnings: List[str] = []
    region_frames: List[pd.DataFrame] = []
    real_pricing_regions: List[str] = []
    real_carbon_regions: List[str] = []
    unavailable_sources: List[str] = []
    uk_timestamp_validation: Optional[Dict[str, Any]] = None

    target_regions = ["us-east-1-sim", "eu-north-1-sim", "ap-south-1-sim"]
    if include_uk_region:
        target_regions.append("uk-south-gb")

    for region_id in target_regions:
        mapping = REGION_MAPPINGS[region_id]
        template_id = mapping.get("template_simulated_region", region_id)
        template_rows = sim_df[sim_df["region"] == template_id].copy()
        if template_rows.empty:
            warnings.append(
                f"[{region_id}] No base simulated template found for '{template_id}'; skipping region."
            )
            continue

        template_rows["region"] = region_id
        template_rows["display_name"] = mapping["display_name"]
        template_rows["retrieved_at"] = retrieved_at

        # ----------------------------------------------------- 1. Cloud Pricing (Azure)
        azure_res = fetch_azure_vm_prices(
            arm_region=mapping["azure_region"],
            timeout_sec=timeout_sec,
            http_get=http_get,
        )
        if azure_res.status == "REAL":
            tier_val = validate_azure_pricing_tiers(azure_res, expected_region_id=region_id)
        else:
            tier_val = {
                "common_ok": False,
                "on_demand_ok": False,
                "spot_ok": False,
                "on_demand_issues": [azure_res.error],
                "spot_issues": [azure_res.error],
                "all_issues": [azure_res.error],
            }

        od_ok = bool(tier_val["on_demand_ok"])
        sp_ok = bool(tier_val["spot_ok"])
        pricing_ok = od_ok and sp_ok
        pricing_issues = list(tier_val["all_issues"])

        # On-Demand tier provenance (independent of Spot)
        if od_ok:
            template_rows["on_demand_price_per_vcpu_hr"] = float(
                azure_res.data["on_demand_price_per_vcpu_hr"]
            )
            template_rows["on_demand_pricing_source"] = "REAL"
            template_rows["on_demand_pricing_provider"] = azure_res.provider
            template_rows["on_demand_pricing_fallback_reason"] = ""
        else:
            od_reason = "; ".join(tier_val["on_demand_issues"])
            if allow_simulated_fallback:
                template_rows["on_demand_pricing_source"] = "SIMULATED"
                template_rows["on_demand_pricing_provider"] = "Local simulated regions.csv"
                template_rows["on_demand_pricing_fallback_reason"] = (
                    f"UNAVAILABLE real API -> fallback to simulated: {od_reason}"
                )
            else:
                template_rows["on_demand_price_per_vcpu_hr"] = float("nan")
                template_rows["on_demand_pricing_source"] = "UNAVAILABLE"
                template_rows["on_demand_pricing_provider"] = azure_res.provider
                template_rows["on_demand_pricing_fallback_reason"] = od_reason

        # Spot tier provenance (independent of On-Demand)
        if sp_ok:
            template_rows["spot_price_per_vcpu_hr"] = float(
                azure_res.data["spot_price_per_vcpu_hr"]
            )
            template_rows["spot_pricing_source"] = "REAL"
            template_rows["spot_pricing_provider"] = azure_res.provider
            template_rows["spot_pricing_fallback_reason"] = ""
        else:
            sp_reason = "; ".join(tier_val["spot_issues"])
            if allow_simulated_fallback:
                template_rows["spot_pricing_source"] = "SIMULATED"
                template_rows["spot_pricing_provider"] = "Local simulated regions.csv"
                template_rows["spot_pricing_fallback_reason"] = (
                    f"UNAVAILABLE real API -> fallback to simulated: {sp_reason}"
                )
            else:
                template_rows["spot_price_per_vcpu_hr"] = float("nan")
                template_rows["spot_pricing_source"] = "UNAVAILABLE"
                template_rows["spot_pricing_provider"] = azure_res.provider
                template_rows["spot_pricing_fallback_reason"] = sp_reason

        # Avoid double-counting bundled Azure RAM without under-pricing simulated fallbacks
        if od_ok and (sp_ok or not allow_simulated_fallback):
            template_rows["memory_price_per_gb_hr"] = 0.0

        # Derive legacy shared pricing_source symmetrically from tier sources (Stage 3)
        od_src = str(template_rows["on_demand_pricing_source"].iloc[0])
        sp_src = str(template_rows["spot_pricing_source"].iloc[0])
        derived_p_src = derive_pricing_source(od_src, sp_src)
        template_rows["pricing_source"] = derived_p_src

        if pricing_ok:
            template_rows["pricing_provider"] = azure_res.provider
            template_rows["pricing_units"] = azure_res.units
            template_rows["pricing_fallback_reason"] = ""
            real_pricing_regions.append(region_id)
        else:
            od_prov = str(template_rows["on_demand_pricing_provider"].iloc[0])
            sp_prov = str(template_rows["spot_pricing_provider"].iloc[0])
            if not od_ok:
                unavailable_sources.append(f"{region_id}:on_demand_pricing")
            if not sp_ok:
                unavailable_sources.append(f"{region_id}:spot_pricing")

            if od_ok or sp_ok:
                template_rows["pricing_provider"] = f"On-Demand: {od_prov}; Spot: {sp_prov}"
                template_rows["pricing_units"] = azure_res.units
            reason = "; ".join(pricing_issues)
            if allow_simulated_fallback:
                template_rows["pricing_fallback_reason"] = (
                    f"UNAVAILABLE real API -> fallback to simulated: {reason}"
                )
                warnings.append(
                    f"[{region_id}] Azure Retail Prices API partially/fully unavailable/invalid ({reason}). "
                    f"Derived pricing_source={derived_p_src} (On-Demand={od_src}, Spot={sp_src})."
                )
            else:
                template_rows["pricing_fallback_reason"] = reason
                warnings.append(
                    f"[{region_id}] Pricing marked {derived_p_src} "
                    f"(On-Demand={od_src}, Spot={sp_src}): {reason}"
                )

        # ----------------------------------------------------- 2. Carbon Intensity
        if mapping["carbon_provider_type"] == "uk_neso":
            ci_res = fetch_uk_carbon_intensity_24h(timeout_sec=timeout_sec, http_get=http_get)
            if ci_res.status == "REAL":
                hourly_map: Dict[int, float] = ci_res.data["hourly_ci"]
                template_rows["carbon_intensity_gco2_per_kwh"] = template_rows["hour_offset"].map(
                    lambda h: float(hourly_map.get(int(h), hourly_map[0]))
                )
                template_rows["carbon_source"] = "REAL"
                template_rows["carbon_provider"] = ci_res.provider
                template_rows["carbon_units"] = ci_res.units
                template_rows["carbon_fallback_reason"] = ""
                uk_timestamp_validation = ci_res.data.get("timestamp_validation")
                real_carbon_regions.append(region_id)
            else:
                unavailable_sources.append(f"{region_id}:carbon")
                if allow_simulated_fallback:
                    template_rows["carbon_source"] = "SIMULATED"
                    template_rows["carbon_fallback_reason"] = (
                        f"UNAVAILABLE real API -> fallback to simulated: {ci_res.error}"
                    )
                    warnings.append(
                        f"[{region_id}] UK NESO Carbon Intensity API unavailable ({ci_res.error}). "
                        "Falling back to SIMULATED carbon intensity."
                    )
                else:
                    template_rows["carbon_source"] = "UNAVAILABLE"
                    template_rows["carbon_intensity_gco2_per_kwh"] = float("nan")
                    template_rows["carbon_fallback_reason"] = ci_res.error
                    warnings.append(f"[{region_id}] Carbon intensity marked UNAVAILABLE: {ci_res.error}")
        else:
            em_res = fetch_electricity_maps_carbon_intensity(
                zone=mapping["electricity_maps_zone"],
                api_key=electricity_maps_api_key,
                timeout_sec=timeout_sec,
                http_get=http_get,
            )
            if em_res.status == "REAL":
                live_ci = float(em_res.data["carbon_intensity_gco2_per_kwh"])
                template_rows["carbon_intensity_gco2_per_kwh"] = live_ci
                template_rows["carbon_source"] = "REAL"
                template_rows["carbon_provider"] = em_res.provider
                template_rows["carbon_units"] = em_res.units
                template_rows["carbon_fallback_reason"] = ""
                real_carbon_regions.append(region_id)
            else:
                unavailable_sources.append(f"{region_id}:carbon")
                if allow_simulated_fallback:
                    template_rows["carbon_source"] = "SIMULATED"
                    template_rows["carbon_fallback_reason"] = (
                        f"UNAVAILABLE real API -> fallback to simulated: {em_res.error}"
                    )
                    warnings.append(
                        f"[{region_id}] Real carbon intensity unavailable ({em_res.error}). "
                        "Using SIMULATED carbon intensity from data/regions.csv."
                    )
                else:
                    template_rows["carbon_source"] = "UNAVAILABLE"
                    template_rows["carbon_intensity_gco2_per_kwh"] = float("nan")
                    template_rows["carbon_fallback_reason"] = em_res.error
                    warnings.append(f"[{region_id}] Carbon intensity marked UNAVAILABLE: {em_res.error}")

        # Honest overall row label (never label hybrid or partial-real rows as purely REAL!)
        p_src = str(template_rows["pricing_source"].iloc[0])
        c_src = str(template_rows["carbon_source"].iloc[0])
        if p_src == "REAL" and c_src == "REAL":
            template_rows["data_source"] = "REAL_PRICING_AND_CARBON_HYBRID"
        elif p_src in ("REAL", "PARTIAL_REAL") or c_src == "REAL":
            template_rows["data_source"] = "PARTIAL_REAL_HYBRID"
        elif p_src == "UNAVAILABLE" or c_src == "UNAVAILABLE":
            template_rows["data_source"] = "UNAVAILABLE"
        else:
            template_rows["data_source"] = "SIMULATED_FALLBACK"

        region_frames.append(template_rows)

    combined = pd.concat(region_frames, ignore_index=True)
    has_any_real = bool(
        real_pricing_regions
        or real_carbon_regions
        or (combined["on_demand_pricing_source"] == "REAL").any()
        or (combined["spot_pricing_source"] == "REAL").any()
    )
    mode = "REAL_HYBRID" if has_any_real else "SIMULATED_FALLBACK"
    disparity_warnings = detect_regional_availability_disparity(combined)
    warnings.extend(disparity_warnings)

    source_summary = {
        "real_pricing_regions": real_pricing_regions,
        "real_carbon_regions": real_carbon_regions,
        "unavailable_sources": unavailable_sources,
        "availability_disparity_warnings": disparity_warnings,
        "uk_neso_timestamp_validation": uk_timestamp_validation,
        "simulated_only_fields": list(_CORE_SIMULATED_ONLY_FIELDS),
        "reference_vm_sku": REFERENCE_VM_SKU,
        "total_regions": len(region_frames),
        "total_rows": len(combined),
    }
    bundle = RegionalDatasetBundle(
        df=combined,
        mode=mode,
        retrieved_at=retrieved_at,
        warnings=warnings,
        field_provenance=build_field_provenance_rows(combined),
        source_summary=source_summary,
    )

    if save_cache and has_any_real:
        LIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        combined.to_csv(LIVE_REGIONS_CSV, index=False)
        LIVE_PROVENANCE_JSON.write_text(
            json.dumps(bundle.to_metadata_dict(), indent=2),
            encoding="utf-8",
        )

    return bundle


def load_cached_live_bundle(
    csv_path: Path | str = LIVE_REGIONS_CSV,
    provenance_path: Path | str = LIVE_PROVENANCE_JSON,
) -> Optional[RegionalDatasetBundle]:
    """Load the most recently validated live-hybrid snapshot from artifacts/data if present."""
    c_path = Path(csv_path)
    p_path = Path(provenance_path)
    if not c_path.exists() or not p_path.exists():
        return None
    try:
        df = pd.read_csv(c_path)
        meta = json.loads(p_path.read_text(encoding="utf-8"))
        return RegionalDatasetBundle(
            df=df,
            mode=str(meta.get("mode", "REAL_HYBRID")),
            retrieved_at=str(meta.get("retrieved_at", "")),
            warnings=list(meta.get("warnings", [])),
            field_provenance=list(meta.get("field_provenance", [])) or build_field_provenance_rows(df),
            source_summary=dict(meta.get("source_summary", {})),
        )
    except Exception:
        return None


__all__ = [
    # Provenance & shared constants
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
    # Validation
    "validate_azure_pricing_tiers",
    "validate_azure_pricing_result",
    "validate_aws_pricing_result",
    "validate_carbon_observation",
    # Azure pricing
    "AZURE_RETAIL_PRICES_URL",
    "fetch_azure_vm_prices",
    # AWS pricing & cross-cloud pricing comparison
    "AWS_EC2_ONDEMAND_URL_TEMPLATE",
    "AWS_REFERENCE_INSTANCE",
    "AWS_FALLBACK_INSTANCES",
    "CrossCloudPricingBundle",
    "fetch_aws_ec2_ondemand_price",
    "fetch_cross_cloud_pricing_comparison",
    "load_cached_cross_cloud_bundle",
    # Carbon intensity & cross-cloud carbon comparison
    "UK_CARBON_INTENSITY_URL",
    "UK_LONDON_REGIONAL_URL",
    "ELECTRICITYMAPS_API_URL",
    "CrossCloudCarbonBundle",
    "fetch_uk_carbon_intensity_24h",
    "fetch_uk_london_carbon_intensity",
    "fetch_electricity_maps_carbon_intensity",
    "fetch_cross_cloud_carbon_comparison",
    "load_cached_cross_cloud_carbon_bundle",
    # Regional hybrid dataset orchestrator
    "RegionalDatasetBundle",
    "fetch_real_regional_data",
    "load_cached_live_bundle",
]
