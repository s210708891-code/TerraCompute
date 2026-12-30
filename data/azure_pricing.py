"""Official Azure Retail Prices API integration (unauthenticated, public)."""

from __future__ import annotations

from typing import Any, Callable, Optional
import math

import requests

from data.provenance import FetchResult, REFERENCE_VM_SKU, REFERENCE_VM_VCPUS, _now_iso

AZURE_RETAIL_PRICES_URL = "https://prices.azure.com/api/retail/prices"


def fetch_azure_vm_prices(
    arm_region: str,
    sku_name: str = REFERENCE_VM_SKU,
    vcpu_count: int = REFERENCE_VM_VCPUS,
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
) -> FetchResult:
    """Fetch live Linux On-Demand and Spot VM pricing from the Azure Retail Prices API.

    Public, official, unauthenticated endpoint. Returns per-vCPU normalized hourly USD
    rates (memory bundled in VM rate). Validates finite positive numbers safely.
    """
    retrieved_at = _now_iso()
    provider = f"Azure Retail Prices API ({sku_name}, Linux, {arm_region})"
    units = "USD/vCPU-hr (memory bundled in VM rate)"
    odata_filter = (
        f"serviceName eq 'Virtual Machines' and armRegionName eq '{arm_region}' "
        f"and armSkuName eq '{sku_name}' and priceType eq 'Consumption'"
    )

    try:
        resp = http_get(
            AZURE_RETAIL_PRICES_URL,
            params={"$filter": odata_filter},
            timeout=timeout_sec,
        )
        if getattr(resp, "status_code", 0) != 200:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=f"HTTP {getattr(resp, 'status_code', 'unknown')} from Azure Retail Prices API.",
            )
        payload = resp.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("Items"), list):
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error="Invalid JSON schema returned by Azure Retail Prices API.",
            )
    except Exception as exc:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"Azure Retail Prices API request failed: {exc}",
        )

    on_demand_vm: Optional[float] = None
    spot_vm: Optional[float] = None
    currency = "USD"
    effective_od = ""
    effective_spot = ""

    for item in payload["Items"]:
        if not isinstance(item, dict):
            continue
        prod = str(item.get("productName", ""))
        sku = str(item.get("skuName", ""))
        uom = str(item.get("unitOfMeasure", ""))
        if "Windows" in prod or "Low Priority" in sku or "1 Hour" not in uom:
            continue
        try:
            price = float(item.get("retailPrice"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(price) or price <= 0.0:
            continue
        currency = str(item.get("currencyCode") or "USD")
        if "Spot" in sku:
            if spot_vm is None or price < spot_vm:
                spot_vm = price
                effective_spot = str(item.get("effectiveStartDate") or "")
        elif sku == sku_name:
            if on_demand_vm is None or price < on_demand_vm:
                on_demand_vm = price
                effective_od = str(item.get("effectiveStartDate") or "")

    if on_demand_vm is None and spot_vm is None:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"No valid Linux {sku_name} hourly Consumption/Spot items found for '{arm_region}'.",
        )

    if currency != "USD":
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"Unsupported currency '{currency}' returned by Azure Retail Prices API (expected USD).",
        )

    # Note: If only On-Demand is available, Spot stays None so caller explicitly flags fallback.
    return FetchResult(
        status="REAL",
        provider=provider,
        units=units,
        retrieved_at=retrieved_at,
        data={
            "on_demand_vm_hr": round(on_demand_vm, 6) if on_demand_vm is not None else None,
            "spot_vm_hr": round(spot_vm, 6) if spot_vm is not None else None,
            "on_demand_price_per_vcpu_hr": (
                round(on_demand_vm / float(vcpu_count), 6) if on_demand_vm is not None else None
            ),
            "spot_price_per_vcpu_hr": (
                round(spot_vm / float(vcpu_count), 6) if spot_vm is not None else None
            ),
            "effective_on_demand": effective_od,
            "effective_spot": effective_spot,
            "currency": currency,
        },
    )


__all__ = [
    "AZURE_RETAIL_PRICES_URL",
    "fetch_azure_vm_prices",
]
