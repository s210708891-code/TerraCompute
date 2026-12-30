"""Public electricity tariff integration, validation, and provenance tracking.

STRICT SEPARATION:
- Electricity tariffs (e.g., SEK/kWh wholesale spot, industrial tariffs) are
  completely separate from AWS/Azure VM pricing (USD/hr or USD/vCPU-hr).
- Wholesale day-ahead spot prices do NOT include grid transmission fees, taxes,
  or industrial supply contracts, and are explicitly tagged
  ``tariff_type="WHOLESALE_SPOT"`` with ``is_industrial_datacenter_tariff=False``.
- Regions lacking a verified unauthenticated industrial data-centre tariff API
  are honestly marked ``status="UNAVAILABLE"`` (never fabricated or imputed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import json
import math

import pandas as pd
import requests

from data.provenance import GRID_ZONE_MAPPINGS, LIVE_DATA_DIR, _now_iso
from data.validation import _parse_utc_iso

ELPRISET_SE3_URL_TEMPLATE = "https://www.elprisetjustnu.se/api/v1/prices/{year}/{month:02d}-{day:02d}_SE3.json"
ELECTRICITY_TARIFFS_JSON = LIVE_DATA_DIR / "electricity_tariffs.json"

ALLOWED_TARIFF_TYPES = frozenset({"WHOLESALE_SPOT", "RETAIL", "INDUSTRIAL_TARIFF", "UNAVAILABLE"})
ALLOWED_CURRENCIES = frozenset({"SEK", "EUR", "USD", "GBP", "INR"})

_UNAVAILABLE_TARIFF_REASONS: Dict[str, str] = {
    "us-east-1-sim": (
        "No unauthenticated public industrial data-centre electricity tariff API is available for PJM (Virginia). "
        "PJM Data Miner exposes wholesale LMPs (USD/MWh) rather than industrial retail tariffs and requires registration."
    ),
    "ap-south-1-sim": (
        "No unified unauthenticated public industrial electricity tariff API is available for Western India (IN-WE). "
        "HT industrial tariffs are published separately by state SERCs without a live machine-readable feed."
    ),
    "uk-south-gb": (
        "No unauthenticated live hourly industrial data-centre electricity tariff API is available for Great Britain (GB). "
        "ONS/DESNZ publish periodic non-domestic/industrial tables rather than live hourly tariff rates."
    ),
}


@dataclass
class ElectricityTariffBundle:
    """Normalized electricity tariff records with explicit provenance and type distinction."""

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


def validate_electricity_tariff(
    price_per_kwh: Any,
    currency: str,
    units: str,
    tariff_type: str,
    status: str,
    valid_from: str = "",
    valid_to: str = "",
    max_age_hours: float = 36.0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Validate an electricity tariff record (price, currency, unit, type, and UTC timestamps).

    Never allows ``WHOLESALE_SPOT`` or ``UNAVAILABLE`` records to masquerade as
    industrial data-centre tariffs, and never labels invalid values ``REAL``.
    """
    issues: List[str] = []
    norm_status = str(status or "").strip().upper() or "UNAVAILABLE"
    norm_type = str(tariff_type or "").strip().upper() or "UNAVAILABLE"
    norm_ccy = str(currency or "").strip().upper()
    norm_unit = str(units or "").strip()

    if norm_type not in ALLOWED_TARIFF_TYPES:
        issues.append(f"Unsupported tariff_type {tariff_type!r}; expected one of {sorted(ALLOWED_TARIFF_TYPES)}.")

    price_val: Optional[float] = None
    if norm_status == "REAL":
        if isinstance(price_per_kwh, bool) or price_per_kwh is None:
            issues.append("Missing electricity tariff price for REAL record.")
        else:
            try:
                cand = float(price_per_kwh)
                if not math.isfinite(cand) or cand < 0.0:
                    issues.append(f"Invalid non-finite or negative tariff price: {price_per_kwh!r}.")
                elif cand > 50.0:
                    issues.append(f"Tariff price {cand!r} {norm_unit} exceeds sanity bound (50/kWh).")
                else:
                    price_val = round(cand, 5)
            except (TypeError, ValueError):
                issues.append(f"Non-numeric tariff price: {price_per_kwh!r}.")

        if norm_ccy not in ALLOWED_CURRENCIES:
            issues.append(f"Unsupported or missing tariff currency: {currency!r}.")
        if not norm_unit.endswith("/kWh"):
            issues.append(f"Invalid tariff unit {units!r} (must end with '/kWh').")
        elif norm_ccy and not norm_unit.startswith(norm_ccy):
            issues.append(f"Tariff unit {units!r} does not match currency {norm_ccy!r}.")

    dt_from = _parse_utc_iso(valid_from) if valid_from else None
    dt_to = _parse_utc_iso(valid_to) if valid_to else None
    if valid_from and dt_from is None:
        issues.append(f"Invalid valid_from UTC timestamp: {valid_from!r}.")
    if valid_to and dt_to is None:
        issues.append(f"Invalid valid_to UTC timestamp: {valid_to!r}.")
    if dt_from is not None and dt_to is not None and dt_to <= dt_from:
        issues.append("Tariff valid_to timestamp must be strictly after valid_from.")

    is_stale = False
    age_hours: Optional[float] = None
    freshness = "UNAVAILABLE" if norm_status != "REAL" else "UNKNOWN"
    if norm_status == "REAL" and dt_from is not None:
        ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
        ref_end = dt_to if dt_to is not None else dt_from
        age_hours = round((ref_now - ref_end).total_seconds() / 3600.0, 2)
        if age_hours > float(max_age_hours):
            is_stale = True
            freshness = "STALE"
            issues.append(f"Tariff observation is stale ({age_hours:.1f}h old > {max_age_hours:.1f}h limit).")
        else:
            freshness = "FRESH"

    # Hard safety: invalid REAL tariff downgrades cleanly to UNAVAILABLE
    effective_status = norm_status
    if norm_status == "REAL" and (price_val is None or any("currency" in m or "unit" in m or "tariff_type" in m or "Invalid valid_" in m or "strictly after" in m for m in issues)):
        effective_status = "UNAVAILABLE"
        price_val = None

    return {
        "effective_status": effective_status,
        "price_per_kwh": price_val,
        "currency": norm_ccy if effective_status == "REAL" else "",
        "units": norm_unit if effective_status == "REAL" else "",
        "tariff_type": norm_type,
        "is_industrial_datacenter_tariff": norm_type == "INDUSTRIAL_TARIFF" and effective_status == "REAL",
        "is_stale": is_stale,
        "age_hours": age_hours,
        "freshness": freshness,
        "issues": issues,
    }


def fetch_se3_wholesale_spot_tariff(
    target_date_utc: Optional[datetime] = None,
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
    max_age_hours: float = 36.0,
) -> Dict[str, Any]:
    """Fetch Sweden SE3 day-ahead wholesale spot electricity prices from elprisetjustnu.se.

    Public, unauthenticated endpoint returning interval spot prices in ``SEK/kWh`` and
    ``EUR/kWh``. Explicitly labelled ``WHOLESALE_SPOT`` — excludes grid fees, taxes,
    and industrial supply contracts. Never converted to USD without explicit FX rate.
    """
    retrieved_at = _now_iso()
    ref_now = (
        target_date_utc.astimezone(timezone.utc)
        if target_date_utc is not None
        else datetime.now(timezone.utc)
    )
    url = ELPRISET_SE3_URL_TEMPLATE.format(
        year=ref_now.year, month=ref_now.month, day=ref_now.day
    )
    provider = "elprisetjustnu.se (Sweden SE3 day-ahead wholesale spot)"

    base_unavail = {
        "region": "eu-north-1-sim",
        "grid_zone": "SE-SE3",
        "tariff_type": "WHOLESALE_SPOT",
        "is_industrial_datacenter_tariff": False,
        "price_per_kwh": None,
        "currency": "",
        "units": "",
        "secondary_price_per_kwh": None,
        "secondary_currency": "",
        "secondary_units": "",
        "exchange_rate_eur_sek": None,
        "valid_from": "",
        "valid_to": "",
        "retrieved_at": retrieved_at,
        "provider": provider,
        "source_url": url,
        "status": "UNAVAILABLE",
        "freshness": "UNAVAILABLE",
        "age_hours": None,
        "is_stale": False,
        "fallback_reason": "",
        "notes": "Day-ahead wholesale spot price excludes grid fees, taxes, and industrial retail contracts.",
    }

    try:
        resp = http_get(url, timeout=timeout_sec)
        status_code = getattr(resp, "status_code", 0)
        if status_code != 200:
            base_unavail["fallback_reason"] = f"HTTP {status_code or 'unknown'} from elprisetjustnu.se SE3 API."
            return base_unavail
        entries = resp.json()
        if not isinstance(entries, list) or not entries:
            base_unavail["fallback_reason"] = "Empty or non-list payload returned by elprisetjustnu.se SE3 API."
            return base_unavail
    except Exception as exc:
        base_unavail["fallback_reason"] = f"elprisetjustnu.se SE3 request failed: {exc}"
        return base_unavail

    parsed_slots: List[Dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        t_start_raw = str(item.get("time_start") or "").strip()
        t_end_raw = str(item.get("time_end") or "").strip()
        dt_start = _parse_utc_iso(t_start_raw)
        dt_end = _parse_utc_iso(t_end_raw)
        if dt_start is None or dt_end is None or dt_end <= dt_start:
            continue
        try:
            eur_val = float(item.get("EUR_per_kWh"))
            sek_val = float(item.get("SEK_per_kWh"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(eur_val) and math.isfinite(sek_val)):
            continue
        exr_raw = item.get("EXR")
        try:
            exr_val = float(exr_raw) if exr_raw is not None else None
            if exr_val is not None and (not math.isfinite(exr_val) or exr_val <= 0.0):
                exr_val = None
        except (TypeError, ValueError):
            exr_val = None
        parsed_slots.append(
            {
                "dt_start": dt_start,
                "dt_end": dt_end,
                "valid_from": dt_start.isoformat().replace("+00:00", "Z"),
                "valid_to": dt_end.isoformat().replace("+00:00", "Z"),
                "eur_per_kwh": eur_val,
                "sek_per_kwh": sek_val,
                "exr": exr_val,
            }
        )

    if not parsed_slots:
        base_unavail["fallback_reason"] = "No valid timestamped price slots found in SE3 API response."
        return base_unavail

    parsed_slots.sort(key=lambda s: s["dt_start"])
    # Pick active interval covering ref_now; otherwise nearest latest slot.
    active = next((s for s in parsed_slots if s["dt_start"] <= ref_now < s["dt_end"]), None)
    if active is None:
        past_slots = [s for s in parsed_slots if s["dt_start"] <= ref_now]
        active = past_slots[-1] if past_slots else parsed_slots[0]

    val_check = validate_electricity_tariff(
        price_per_kwh=active["eur_per_kwh"],
        currency="EUR",
        units="EUR/kWh",
        tariff_type="WHOLESALE_SPOT",
        status="REAL",
        valid_from=active["valid_from"],
        valid_to=active["valid_to"],
        max_age_hours=max_age_hours,
        now_utc=ref_now,
    )
    if val_check["effective_status"] != "REAL":
        base_unavail["fallback_reason"] = "; ".join(val_check["issues"]) or "SE3 tariff validation failed."
        return base_unavail

    daily_avg_eur = round(sum(s["eur_per_kwh"] for s in parsed_slots) / len(parsed_slots), 5)
    daily_avg_sek = round(sum(s["sek_per_kwh"] for s in parsed_slots) / len(parsed_slots), 5)

    return {
        "region": "eu-north-1-sim",
        "grid_zone": "SE-SE3",
        "tariff_type": "WHOLESALE_SPOT",
        "is_industrial_datacenter_tariff": False,
        "price_per_kwh": val_check["price_per_kwh"],
        "currency": val_check["currency"],
        "units": val_check["units"],
        "secondary_price_per_kwh": round(active["sek_per_kwh"], 5),
        "secondary_currency": "SEK",
        "secondary_units": "SEK/kWh",
        "daily_avg_eur_per_kwh": daily_avg_eur,
        "daily_avg_sek_per_kwh": daily_avg_sek,
        "exchange_rate_eur_sek": round(active["exr"], 6) if active["exr"] is not None else None,
        "slots_count": len(parsed_slots),
        "valid_from": active["valid_from"],
        "valid_to": active["valid_to"],
        "retrieved_at": retrieved_at,
        "provider": provider,
        "source_url": url,
        "status": val_check["effective_status"],
        "freshness": val_check["freshness"],
        "age_hours": val_check["age_hours"],
        "is_stale": val_check["is_stale"],
        "fallback_reason": "; ".join(val_check["issues"]) if val_check["issues"] else "",
        "notes": (
            "Wholesale day-ahead spot price (EUR/kWh & SEK/kWh) — excludes grid fees, taxes, "
            "and industrial supply contracts. NOT converted to USD without an explicit FX rate."
        ),
    }


def fetch_electricity_tariff_bundle(
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
    save_cache: bool = True,
    now_utc: Optional[datetime] = None,
) -> ElectricityTariffBundle:
    """Build normalized electricity tariff bundle across TerraCompute's four regions."""
    retrieved_at = _now_iso()
    rows: List[Dict[str, Any]] = []
    warnings: List[str] = [
        "Electricity tariffs are strictly separate from AWS/Azure VM pricing (cloud compute rates are NOT electricity prices).",
        "No unauthenticated live API provides comparable industrial data-centre electricity tariffs across all 4 regions.",
    ]

    real_wholesale_count = 0
    for region_id, gmap in GRID_ZONE_MAPPINGS.items():
        if region_id == "eu-north-1-sim":
            rec = fetch_se3_wholesale_spot_tariff(
                target_date_utc=now_utc,
                timeout_sec=timeout_sec,
                http_get=http_get,
            )
            if rec["status"] == "REAL":
                real_wholesale_count += 1
                warnings.append(
                    "[eu-north-1-sim / SE-SE3] Retrieved REAL day-ahead WHOLESALE_SPOT price "
                    "(EUR/kWh & SEK/kWh). Do NOT treat as an industrial retail data-centre tariff."
                )
            else:
                warnings.append(
                    f"[eu-north-1-sim / SE-SE3] Wholesale spot price UNAVAILABLE: {rec['fallback_reason']}"
                )
            rows.append(rec)
        else:
            reason = _UNAVAILABLE_TARIFF_REASONS.get(
                region_id,
                f"No verified public industrial electricity tariff API configured for {region_id}.",
            )
            rows.append(
                {
                    "region": region_id,
                    "grid_zone": gmap["grid_zone"],
                    "tariff_type": "INDUSTRIAL_TARIFF",
                    "is_industrial_datacenter_tariff": False,
                    "price_per_kwh": None,
                    "currency": "",
                    "units": "",
                    "secondary_price_per_kwh": None,
                    "secondary_currency": "",
                    "secondary_units": "",
                    "exchange_rate_eur_sek": None,
                    "valid_from": "",
                    "valid_to": "",
                    "retrieved_at": retrieved_at,
                    "provider": "UNAVAILABLE",
                    "source_url": "",
                    "status": "UNAVAILABLE",
                    "freshness": "UNAVAILABLE",
                    "age_hours": None,
                    "is_stale": False,
                    "fallback_reason": reason,
                    "notes": "Industrial data-centre electricity tariff is UNAVAILABLE; zero fabricated values used.",
                }
            )

    bundle = ElectricityTariffBundle(
        rows=rows,
        retrieved_at=retrieved_at,
        warnings=warnings,
        summary={
            "total_regions": len(rows),
            "real_industrial_tariff_regions": 0,
            "real_wholesale_spot_regions": real_wholesale_count,
            "unavailable_regions": len(rows) - real_wholesale_count,
        },
    )

    if save_cache:
        LIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        ELECTRICITY_TARIFFS_JSON.write_text(
            json.dumps(bundle.to_dict(), indent=2), encoding="utf-8"
        )
    return bundle


def load_cached_electricity_tariff_bundle(
    cache_path: Path | str = ELECTRICITY_TARIFFS_JSON,
) -> Optional[ElectricityTariffBundle]:
    """Load the most recently saved ElectricityTariffBundle snapshot."""
    path = Path(cache_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return ElectricityTariffBundle(
            rows=list(payload.get("rows", [])),
            retrieved_at=str(payload.get("retrieved_at", "")),
            warnings=list(payload.get("warnings", [])),
            summary=dict(payload.get("summary", {})),
        )
    except Exception:
        return None


def estimate_electricity_cost_from_tariff(
    energy_kwh: float,
    tariff_row: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Estimate electricity cost ONLY when tariff status is REAL and price/energy are valid.

    Preserves the tariff's original currency (e.g., EUR, SEK) and NEVER mixes it into
    USD cloud VM costs without an explicit FX rate.
    """
    if not isinstance(tariff_row, dict):
        return None
    if str(tariff_row.get("status") or "").upper() != "REAL":
        return None
    price = tariff_row.get("price_per_kwh")
    currency = str(tariff_row.get("currency") or "").strip().upper()
    units = str(tariff_row.get("units") or "").strip()
    if price is None or not currency or not units.endswith("/kWh"):
        return None
    try:
        e_val = float(energy_kwh)
        p_val = float(price)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(e_val) and math.isfinite(p_val)) or e_val < 0.0 or p_val < 0.0:
        return None

    return {
        "estimated_electricity_cost": round(e_val * p_val, 6),
        "currency": currency,
        "tariff_units": units,
        "tariff_type": str(tariff_row.get("tariff_type") or "UNAVAILABLE"),
        "is_industrial_datacenter_tariff": bool(tariff_row.get("is_industrial_datacenter_tariff", False)),
        "energy_kwh": round(e_val, 6),
        "provider": str(tariff_row.get("provider") or ""),
        "note": "Indicative electricity cost in original tariff currency; separate from USD cloud VM billing.",
    }


__all__ = [
    "ELPRISET_SE3_URL_TEMPLATE",
    "ELECTRICITY_TARIFFS_JSON",
    "ALLOWED_TARIFF_TYPES",
    "ALLOWED_CURRENCIES",
    "ElectricityTariffBundle",
    "validate_electricity_tariff",
    "fetch_se3_wholesale_spot_tariff",
    "fetch_electricity_tariff_bundle",
    "load_cached_electricity_tariff_bundle",
    "estimate_electricity_cost_from_tariff",
]
