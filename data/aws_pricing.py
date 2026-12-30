"""Official AWS public EC2 On-Demand pricing and AWS vs Azure comparison helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote
import json
import math

import pandas as pd
import requests

from data.azure_pricing import fetch_azure_vm_prices
from data.provenance import (
    CROSS_CLOUD_PRICING_JSON,
    FetchResult,
    LIVE_DATA_DIR,
    REFERENCE_VM_MEM_GB,
    REFERENCE_VM_SKU,
    REFERENCE_VM_VCPUS,
    REGION_MAPPINGS,
    _now_iso,
)
from data.validation import (
    _parse_memory_gib,
    validate_aws_pricing_result,
    validate_azure_pricing_result,
)

AWS_EC2_ONDEMAND_URL_TEMPLATE = (
    "https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/"
    "ec2-ondemand-without-sec-sel/{location}/Linux/index.json"
)

# Comparable AWS general-purpose Linux x86 instances (4 vCPU, 16 GiB RAM)
AWS_REFERENCE_INSTANCE = "m6i.xlarge"
AWS_FALLBACK_INSTANCES = ("m6i.xlarge", "m5.xlarge", "m7i.xlarge")


@dataclass
class CrossCloudPricingBundle:
    """Side-by-side AWS vs Azure hourly VM pricing comparison with provenance."""

    rows: List[Dict[str, Any]]
    retrieved_at: str
    warnings: List[str] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieved_at": self.retrieved_at,
            "warnings": list(self.warnings),
            "summary": dict(self.summary),
            "rows": list(self.rows),
        }


def fetch_aws_ec2_ondemand_price(
    aws_region: str,
    aws_location: str,
    instance_candidates: tuple[str, ...] = AWS_FALLBACK_INSTANCES,
    timeout_sec: float = 15.0,
    http_get: Callable[..., Any] = requests.get,
) -> FetchResult:
    """Fetch official public AWS EC2 Linux On-Demand hourly pricing (NO credentials).

    Uses the public AWS Pricing Calculator JSON feed (``meteredUnitMaps``) for the
    requested AWS location (~0.9-1.5 MB per region instead of the 300-460 MB bulk file).
    AWS Spot prices are NOT available via an unauthenticated public endpoint and are
    therefore strictly flagged ``UNAVAILABLE``.
    """
    retrieved_at = _now_iso()
    url = AWS_EC2_ONDEMAND_URL_TEMPLATE.format(location=quote(aws_location))
    provider = f"AWS Public EC2 Pricing (meteredUnitMaps, Linux, {aws_region})"
    units = "USD/hr"

    try:
        resp = http_get(url, timeout=timeout_sec)
        if getattr(resp, "status_code", 0) != 200:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=f"HTTP {getattr(resp, 'status_code', 'unknown')} from AWS public pricing feed ({aws_location}).",
            )
        payload = resp.json()
        regions_obj = payload.get("regions") if isinstance(payload, dict) else None
        if not isinstance(regions_obj, dict) or not regions_obj:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=f"Invalid or empty 'regions' object returned by AWS pricing feed ({aws_location}).",
            )
    except Exception as exc:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"AWS public pricing request failed ({aws_region}): {exc}",
        )

    # Locate the matching regional map
    region_items = regions_obj.get(aws_location)
    if not isinstance(region_items, dict):
        # Single-region feeds occasionally use minor label variations; take first dict value if unique
        if len(regions_obj) == 1:
            region_items = next(iter(regions_obj.values()))
        else:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=f"AWS location '{aws_location}' not found in pricing feed keys: {list(regions_obj.keys())[:5]}.",
            )

    # Search candidates in preference order, selecting plain Shared Linux On-Demand entries
    for candidate_type in instance_candidates:
        matches: List[Dict[str, Any]] = []
        for entry_key, entry in region_items.items():
            if not isinstance(entry, dict):
                continue
            inst_type = str(entry.get("Instance Type") or "").strip()
            if inst_type != candidate_type:
                continue
            os_name = str(entry.get("Operating System") or "").strip()
            if os_name and os_name.lower() != "linux":
                continue
            key_lower = str(entry_key).lower()
            # Exclude SQL add-ons, BYOL, Dedicated, RHEL/SUSE, and Reservation terms
            if any(
                bad in key_lower
                for bad in ("sql", "windows", "rhel", "suse", "dedicated", "reserved", "byol", "ubuntu pro")
            ):
                continue
            tenancy = str(entry.get("Tenancy") or "").strip().lower()
            if tenancy and tenancy != "shared":
                continue
            try:
                price = float(entry.get("price"))
                vcpu = int(float(entry.get("vCPU")))
            except (TypeError, ValueError):
                continue
            mem_gib = _parse_memory_gib(entry.get("Memory"))
            if not math.isfinite(price) or price <= 0.0 or vcpu <= 0 or mem_gib is None:
                continue
            matches.append(
                {
                    "instance_type": inst_type,
                    "vcpu_count": vcpu,
                    "memory_gib": mem_gib,
                    "operating_system": "Linux",
                    "on_demand_vm_hr": round(price, 6),
                    "on_demand_price_per_vcpu_hr": round(price / float(vcpu), 6),
                    "entry_key": str(entry_key),
                }
            )
        if matches:
            best = min(matches, key=lambda m: m["on_demand_vm_hr"])
            return FetchResult(
                status="REAL",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                data={
                    "aws_region": aws_region,
                    "aws_location": aws_location,
                    "instance_type": best["instance_type"],
                    "vcpu_count": best["vcpu_count"],
                    "memory_gib": best["memory_gib"],
                    "operating_system": best["operating_system"],
                    "on_demand_vm_hr": best["on_demand_vm_hr"],
                    "on_demand_price_per_vcpu_hr": best["on_demand_price_per_vcpu_hr"],
                    "spot_vm_hr": None,
                    "spot_price_status": "UNAVAILABLE",
                    "spot_unavailable_reason": (
                        "AWS Spot pricing requires authenticated EC2 DescribeSpotPriceHistory API "
                        "(not exposed on an unauthenticated public endpoint)."
                    ),
                    "currency": "USD",
                    "pricing_unit": "USD/hr",
                    "source_url": url,
                    "is_fallback_instance_type": best["instance_type"] != instance_candidates[0],
                    "matched_entry_key": best["entry_key"],
                },
            )

    return FetchResult(
        status="UNAVAILABLE",
        provider=provider,
        units=units,
        retrieved_at=retrieved_at,
        error=(
            f"None of candidate Linux instances {list(instance_candidates)} found with valid USD/hr "
            f"pricing in AWS region '{aws_region}' ({aws_location})."
        ),
    )


def fetch_cross_cloud_pricing_comparison(
    include_uk_region: bool = True,
    save_cache: bool = True,
    timeout_sec: float = 15.0,
    http_get: Callable[..., Any] = requests.get,
) -> CrossCloudPricingBundle:
    """Compare real public AWS EC2 vs Azure VM hourly pricing on comparable Linux SKUs.

    Never fabricates or copies values between providers: unavailable AWS or Azure
    fields remain ``None`` / ``UNAVAILABLE`` with explicit warnings.
    """
    retrieved_at = _now_iso()
    target_regions = ["us-east-1-sim", "eu-north-1-sim", "ap-south-1-sim"]
    if include_uk_region:
        target_regions.append("uk-south-gb")

    rows: List[Dict[str, Any]] = []
    warnings: List[str] = [
        "AWS Spot pricing is UNAVAILABLE without authenticated EC2 API credentials "
        "(ec2:DescribeSpotPriceHistory). It is never fabricated or copied from Azure.",
    ]
    aws_real_count = 0
    azure_real_count = 0
    equivalent_count = 0

    for region_id in target_regions:
        mapping = REGION_MAPPINGS[region_id]

        # 1. Azure Retail Prices API (On-Demand & Spot)
        az_res = fetch_azure_vm_prices(
            arm_region=mapping["azure_region"],
            timeout_sec=timeout_sec,
            http_get=http_get,
        )
        az_ok, az_issues = (
            validate_azure_pricing_result(az_res, expected_region_id=region_id)
            if az_res.status == "REAL"
            else (False, [az_res.error])
        )
        if az_ok:
            azure_real_count += 1
        else:
            warnings.append(f"[{region_id}] Azure pricing UNAVAILABLE: {'; '.join(az_issues)}")

        # 2. AWS Public EC2 On-Demand Pricing (Spot strictly UNAVAILABLE)
        aws_res = fetch_aws_ec2_ondemand_price(
            aws_region=mapping["aws_region"],
            aws_location=mapping["aws_location"],
            timeout_sec=timeout_sec,
            http_get=http_get,
        )
        aws_ok, aws_issues = (
            validate_aws_pricing_result(aws_res, expected_region_id=region_id)
            if aws_res.status == "REAL"
            else (False, [aws_res.error])
        )
        if aws_ok:
            aws_real_count += 1
            if aws_res.data.get("is_fallback_instance_type"):
                warnings.append(
                    f"[{region_id}] Preferred AWS SKU '{AWS_REFERENCE_INSTANCE}' not found; "
                    f"using '{aws_res.data['instance_type']}' ({aws_res.data['vcpu_count']} vCPU, "
                    f"{aws_res.data['memory_gib']} GiB Linux)."
                )
        else:
            warnings.append(f"[{region_id}] AWS pricing UNAVAILABLE: {'; '.join(aws_issues)}")

        # Spec equivalence check (NEVER compare incompatible specs silently!)
        az_vcpu = REFERENCE_VM_VCPUS if az_ok else None
        az_mem = float(REFERENCE_VM_MEM_GB) if az_ok else None
        aws_vcpu = int(aws_res.data["vcpu_count"]) if aws_ok else None
        aws_mem = float(aws_res.data["memory_gib"]) if aws_ok else None

        spec_equivalent = False
        spec_diff_note = "Unavailable for comparison (one or both providers missing)."
        if az_ok and aws_ok:
            if az_vcpu == aws_vcpu and abs(az_mem - aws_mem) < 1e-6:
                spec_equivalent = True
                equivalent_count += 1
                spec_diff_note = (
                    f"Equivalent vCPU/RAM/OS ({aws_vcpu} vCPU, {aws_mem:.0f} GiB Linux); "
                    "note underlying CPU/storage microarchitecture may differ (Azure Dsv5 vs AWS m6i/m5/m7i)."
                )
            else:
                spec_diff_note = (
                    f"SPEC MISMATCH: Azure {REFERENCE_VM_SKU} ({az_vcpu} vCPU, {az_mem:.0f} GiB) "
                    f"vs AWS {aws_res.data['instance_type']} ({aws_vcpu} vCPU, {aws_mem:.0f} GiB)."
                )
                warnings.append(f"[{region_id}] {spec_diff_note}")

        az_od = float(az_res.data["on_demand_vm_hr"]) if az_ok else None
        az_sp = float(az_res.data["spot_vm_hr"]) if az_ok else None
        aws_od = float(aws_res.data["on_demand_vm_hr"]) if aws_ok else None

        diff_aws_minus_az: Optional[float] = None
        cheaper_provider = "UNAVAILABLE"
        if spec_equivalent and az_od is not None and aws_od is not None:
            diff_aws_minus_az = round(aws_od - az_od, 6)
            if abs(diff_aws_minus_az) < 1e-6:
                cheaper_provider = "TIE"
            elif diff_aws_minus_az < 0:
                cheaper_provider = "AWS"
            else:
                cheaper_provider = "Azure"
        elif az_od is not None and aws_od is not None and not spec_equivalent:
            cheaper_provider = "INCOMPARABLE_SPECS"

        rows.append(
            {
                "region": region_id,
                "currency": "USD",
                "pricing_unit": "USD/hr",
                "operating_system": "Linux",
                # Azure fields
                "azure_region": mapping["azure_region"],
                "azure_sku": REFERENCE_VM_SKU,
                "azure_vcpu": az_vcpu,
                "azure_memory_gib": az_mem,
                "azure_ondemand_usd_hr": az_od,
                "azure_spot_usd_hr": az_sp,
                "azure_pricing_status": "REAL" if az_ok else "UNAVAILABLE",
                "azure_source": az_res.provider,
                # AWS fields (Spot strictly UNAVAILABLE!)
                "aws_region": mapping["aws_region"],
                "aws_instance_type": aws_res.data.get("instance_type") if aws_ok else None,
                "aws_vcpu": aws_vcpu,
                "aws_memory_gib": aws_mem,
                "aws_ondemand_usd_hr": aws_od,
                "aws_spot_usd_hr": None,
                "aws_spot_status": "UNAVAILABLE",
                "aws_pricing_status": "REAL" if aws_ok else "UNAVAILABLE",
                "aws_source": aws_res.provider,
                # Comparison metadata
                "spec_equivalent": spec_equivalent,
                "spec_diff_note": spec_diff_note,
                "aws_minus_azure_ondemand_usd_hr": diff_aws_minus_az,
                "cheaper_ondemand_provider": cheaper_provider,
                "retrieved_at": retrieved_at,
            }
        )

    bundle = CrossCloudPricingBundle(
        rows=rows,
        retrieved_at=retrieved_at,
        warnings=warnings,
        summary={
            "total_regions": len(rows),
            "aws_real_ondemand_regions": aws_real_count,
            "azure_real_ondemand_regions": azure_real_count,
            "equivalent_spec_regions": equivalent_count,
            "aws_spot_status": "UNAVAILABLE",
            "currency": "USD",
            "pricing_unit": "USD/hr",
            "operating_system": "Linux",
            "execution_note": (
                "Pricing comparison only — TerraCompute executes batch jobs locally "
                "and does NOT provision or execute workloads on AWS or Azure."
            ),
        },
    )

    if save_cache and (aws_real_count > 0 or azure_real_count > 0):
        LIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        CROSS_CLOUD_PRICING_JSON.write_text(
            json.dumps(bundle.to_dict(), indent=2), encoding="utf-8"
        )

    return bundle


def load_cached_cross_cloud_bundle(
    cache_path: Path | str = CROSS_CLOUD_PRICING_JSON,
) -> Optional[CrossCloudPricingBundle]:
    """Load the most recently saved AWS vs Azure cross-cloud pricing snapshot."""
    path = Path(cache_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CrossCloudPricingBundle(
            rows=list(payload.get("rows", [])),
            retrieved_at=str(payload.get("retrieved_at", "")),
            warnings=list(payload.get("warnings", [])),
            summary=dict(payload.get("summary", {})),
        )
    except Exception:
        return None


__all__ = [
    "AWS_EC2_ONDEMAND_URL_TEMPLATE",
    "AWS_REFERENCE_INSTANCE",
    "AWS_FALLBACK_INSTANCES",
    "CrossCloudPricingBundle",
    "fetch_aws_ec2_ondemand_price",
    "fetch_cross_cloud_pricing_comparison",
    "load_cached_cross_cloud_bundle",
]
