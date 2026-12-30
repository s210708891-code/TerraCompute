"""UK NESO and Electricity Maps carbon-intensity integration and cross-cloud comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import json
import math
import os

import pandas as pd
import requests

from data.aws_pricing import CrossCloudPricingBundle, load_cached_cross_cloud_bundle
from data.provenance import (
    CROSS_CLOUD_CARBON_JSON,
    DEFAULT_SIMULATED_CSV,
    FetchResult,
    GRID_ZONE_MAPPINGS,
    LIVE_DATA_DIR,
    REFERENCE_VM_MEM_GB,
    REFERENCE_VM_VCPUS,
    REGION_MAPPINGS,
    _now_iso,
)
from data.validation import _parse_utc_iso, validate_carbon_observation

UK_CARBON_INTENSITY_URL = "https://api.carbonintensity.org.uk/intensity"
UK_LONDON_REGIONAL_URL = "https://api.carbonintensity.org.uk/regional/regionid/13"
ELECTRICITYMAPS_API_URL = "https://api.electricitymap.org/v3/carbon-intensity/latest"
MAX_CARBON_INTENSITY_GCO2_PER_KWH = 2000.0
SUPPORTED_ELECTRICITY_MAPS_ZONES = frozenset(
    {
        gmap["grid_zone"]
        for gmap in GRID_ZONE_MAPPINGS.values()
        if gmap.get("grid_zone")
    }
    | {
        rmap["electricity_maps_zone"]
        for rmap in REGION_MAPPINGS.values()
        if rmap.get("electricity_maps_zone")
    }
)


@dataclass
class CrossCloudCarbonBundle:
    """Geographical grid carbon intensity & estimated CO2e comparison across AWS/Azure."""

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


def fetch_uk_carbon_intensity_24h(
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
    max_age_hours: float = 6.0,
    now_utc: Optional[datetime] = None,
) -> FetchResult:
    """Fetch 24-hour Great Britain grid carbon intensity from the official UK NESO API.

    Public, official, unauthenticated endpoint returning 48 half-hour slots aggregated
    cleanly into 24 hourly gCO2/kWh values.
    """
    retrieved_at = _now_iso()
    provider = "UK NESO Carbon Intensity API (Great Britain)"
    units = "gCO2/kWh"
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    start_iso = ref_now.strftime("%Y-%m-%dT%H:%MZ")
    url = f"{UK_CARBON_INTENSITY_URL}/{start_iso}/fw24h"

    try:
        resp = http_get(url, timeout=timeout_sec)
        if getattr(resp, "status_code", 0) != 200:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=f"HTTP {getattr(resp, 'status_code', 'unknown')} from UK NESO Carbon Intensity API.",
            )
        payload = resp.json()
        entries = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(entries, list) or not entries:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error="Invalid or empty data array returned by UK NESO Carbon Intensity API.",
            )
    except Exception as exc:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"UK NESO Carbon Intensity API request failed: {exc}",
        )

    # Parse, validate UTC timestamps, sort chronologically, and verify 30-minute spacing
    parsed_slots: List[tuple[datetime, Optional[datetime], float, str]] = []
    invalid_timestamp_count = 0
    invalid_value_count = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        intensity = entry.get("intensity")
        if not isinstance(intensity, dict):
            continue
        raw_val = intensity.get("actual") if intensity.get("actual") is not None else intensity.get("forecast")
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            invalid_value_count += 1
            continue
        if not math.isfinite(val) or val < 0.0 or val > MAX_CARBON_INTENSITY_GCO2_PER_KWH:
            invalid_value_count += 1
            continue

        raw_from = str(entry.get("from") or "").strip()
        raw_to = str(entry.get("to") or "").strip()
        dt_from = _parse_utc_iso(raw_from)
        if dt_from is None:
            invalid_timestamp_count += 1
            continue
        dt_to = _parse_utc_iso(raw_to) if raw_to else None
        if dt_to is not None and dt_to <= dt_from:
            invalid_timestamp_count += 1
            continue
        parsed_slots.append((dt_from, dt_to, val, raw_from))

    if not parsed_slots:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=(
                "UK NESO Carbon Intensity API returned no valid timestamped intensity readings "
                f"(invalid_timestamps={invalid_timestamp_count}, invalid_values={invalid_value_count})."
            ),
        )

    # Sort chronologically and check monotonicity/spacing (expected 30-minute slots)
    was_sorted = all(
        parsed_slots[i][0] < parsed_slots[i + 1][0] for i in range(len(parsed_slots) - 1)
    )
    parsed_slots.sort(key=lambda item: item[0])
    # Deduplicate identical `from` timestamps keeping first valid entry
    deduped_slots: List[tuple[datetime, Optional[datetime], float, str]] = []
    seen_ts = set()
    for slot in parsed_slots:
        if slot[0] not in seen_ts:
            seen_ts.add(slot[0])
            deduped_slots.append(slot)

    gap_count = 0
    non_30min_count = 0
    for i in range(len(deduped_slots) - 1):
        delta_min = (deduped_slots[i + 1][0] - deduped_slots[i][0]).total_seconds() / 60.0
        if abs(delta_min - 30.0) > 1e-6:
            non_30min_count += 1
            if delta_min > 30.0:
                gap_count += 1

    # Aggregate into true relative UTC hour buckets (0..23)
    base_dt = deduped_slots[0][0]
    buckets: Dict[int, List[float]] = {}
    for dt_from, _, val, _ in deduped_slots:
        hour_offset = int((dt_from - base_dt).total_seconds() // 3600)
        if 0 <= hour_offset < 24:
            buckets.setdefault(hour_offset, []).append(val)

    if not buckets:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error="UK NESO Carbon Intensity API yielded no readings within the 24-hour horizon.",
        )

    hourly_ci: Dict[int, float] = {}
    missing_hours: List[int] = []
    last_known = round(sum(buckets[min(buckets)]) / len(buckets[min(buckets)]), 1)
    for hour_idx in range(24):
        vals = buckets.get(hour_idx)
        if vals:
            last_known = round(sum(vals) / len(vals), 1)
            hourly_ci[hour_idx] = last_known
        else:
            missing_hours.append(hour_idx)
            hourly_ci[hour_idx] = last_known

    # Evaluate forecast window freshness relative to reference UTC time
    age_hours = round((ref_now - base_dt).total_seconds() / 3600.0, 2)
    is_stale = age_hours > float(max_age_hours)
    freshness = "STALE" if is_stale else "FRESH"

    return FetchResult(
        status="REAL",
        provider=provider,
        units=units,
        retrieved_at=retrieved_at,
        data={
            "hourly_ci": hourly_ci,
            "first_slot_from": deduped_slots[0][3],
            "last_slot_to": deduped_slots[-1][1].isoformat().replace("+00:00", "Z")
            if deduped_slots[-1][1] is not None
            else deduped_slots[-1][3],
            "raw_slots_count": len(deduped_slots),
            "timestamp_validation": {
                "valid_slots": len(deduped_slots),
                "invalid_timestamps": invalid_timestamp_count,
                "invalid_values": invalid_value_count,
                "was_chronological": was_sorted,
                "interval_minutes_ok": non_30min_count == 0,
                "gap_count": gap_count,
                "hours_covered": len(buckets),
                "missing_hours_filled": missing_hours,
                "age_hours": age_hours,
                "is_stale": is_stale,
                "freshness": freshness,
            },
        },
    )


def fetch_electricity_maps_carbon_intensity(
    zone: str,
    api_key: Optional[str] = None,
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
    max_age_hours: float = 6.0,
    now_utc: Optional[datetime] = None,
) -> FetchResult:
    """Fetch live carbon intensity from Electricity Maps API v3 (optional auth env var).

    Reads ``ELECTRICITYMAPS_API_KEY`` from the environment when ``api_key`` is omitted.
    Never embeds, returns, or logs credentials.
    """
    retrieved_at = _now_iso()
    norm_zone = str(zone or "").strip().upper()
    provider = f"Electricity Maps API v3 (zone={norm_zone or 'UNKNOWN'})"
    units = "gCO2eq/kWh"

    if not norm_zone or norm_zone not in SUPPORTED_ELECTRICITY_MAPS_ZONES:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=(
                f"Unsupported or unmapped Electricity Maps zone {zone!r}. "
                f"Configured zones: {sorted(SUPPORTED_ELECTRICITY_MAPS_ZONES)}."
            ),
        )

    token = (api_key if api_key is not None else os.getenv("ELECTRICITYMAPS_API_KEY", "")).strip()

    if not token:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error="ELECTRICITYMAPS_API_KEY environment variable is not set.",
        )

    try:
        resp = http_get(
            ELECTRICITYMAPS_API_URL,
            params={"zone": norm_zone},
            headers={"auth-token": token},
            timeout=timeout_sec,
        )
        status_code = getattr(resp, "status_code", 0)
        if status_code in (401, 403):
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=(
                    f"Electricity Maps API authentication failed (HTTP {status_code}). "
                    "Verify ELECTRICITYMAPS_API_KEY permissions and validity."
                ),
            )
        if status_code != 200:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=f"HTTP {status_code or 'unknown'} from Electricity Maps API.",
            )
        payload = resp.json()
        raw_ci = payload.get("carbonIntensity") if isinstance(payload, dict) else None
        ci_val = float(raw_ci)
        if not math.isfinite(ci_val) or ci_val < 0.0 or ci_val > MAX_CARBON_INTENSITY_GCO2_PER_KWH:
            raise ValueError(
                f"Invalid carbonIntensity {raw_ci!r} (must be finite within 0..{MAX_CARBON_INTENSITY_GCO2_PER_KWH})."
            )
        obs_dt_raw = str(payload.get("datetime") or "").strip()
        age_hours: Optional[float] = None
        is_stale = False
        freshness = "UNKNOWN"
        if obs_dt_raw:
            parsed_dt = _parse_utc_iso(obs_dt_raw)
            if parsed_dt is None:
                return FetchResult(
                    status="UNAVAILABLE",
                    provider=provider,
                    units=units,
                    retrieved_at=retrieved_at,
                    error=f"Invalid observation timestamp returned by Electricity Maps API: {obs_dt_raw!r}.",
                )
            ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
            age_hours = round((ref_now - parsed_dt).total_seconds() / 3600.0, 2)
            is_stale = age_hours > float(max_age_hours)
            freshness = "STALE" if is_stale else "FRESH"
    except Exception as exc:
        safe_msg = str(exc).replace(token, "[REDACTED]") if token else str(exc)
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"Electricity Maps API request failed: {safe_msg}",
        )

    return FetchResult(
        status="REAL",
        provider=provider,
        units=units,
        retrieved_at=retrieved_at,
        data={
            "carbon_intensity_gco2_per_kwh": round(ci_val, 1),
            "zone": norm_zone,
            "datetime": obs_dt_raw,
            "is_estimated": bool(payload.get("isEstimated", False)),
            "age_hours": age_hours,
            "is_stale": is_stale,
            "freshness": freshness,
        },
    )


def fetch_uk_london_carbon_intensity(
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
) -> FetchResult:
    """Fetch live London regional carbon intensity from official UK NESO API (regionid=13).

    Public, unauthenticated endpoint returning carbon intensity (gCO2/kWh), UTC
    observation/forecast window, and fuel generation mix. Deduplicates and rejects
    invalid timestamps or negative/non-finite intensity values.
    """
    retrieved_at = _now_iso()
    provider = "UK NESO Regional Carbon Intensity API (UKPN London, regionid=13)"
    units = "gCO2/kWh"

    try:
        resp = http_get(UK_LONDON_REGIONAL_URL, timeout=timeout_sec)
        if getattr(resp, "status_code", 0) != 200:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error=f"HTTP {getattr(resp, 'status_code', 'unknown')} from UK NESO London API.",
            )
        payload = resp.json()
        outer = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(outer, list) or not outer or not isinstance(outer[0], dict):
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error="Invalid/empty outer data array returned by UK NESO London API.",
            )
        inner = outer[0].get("data")
        if not isinstance(inner, list) or not inner:
            return FetchResult(
                status="UNAVAILABLE",
                provider=provider,
                units=units,
                retrieved_at=retrieved_at,
                error="No regional observation slots returned by UK NESO London API.",
            )
    except Exception as exc:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"UK NESO London API request failed: {exc}",
        )

    valid_slots: List[Dict[str, Any]] = []
    seen_from = set()
    invalid_count = 0
    duplicate_count = 0
    for entry in inner:
        if not isinstance(entry, dict):
            invalid_count += 1
            continue
        raw_from = str(entry.get("from") or "").strip()
        raw_to = str(entry.get("to") or "").strip()
        dt_from = _parse_utc_iso(raw_from)
        if dt_from is None:
            invalid_count += 1
            continue
        dt_to = _parse_utc_iso(raw_to) if raw_to else None
        if dt_to is not None and dt_to <= dt_from:
            invalid_count += 1
            continue
        if dt_from in seen_from:
            duplicate_count += 1
            continue
        intensity = entry.get("intensity")
        if not isinstance(intensity, dict):
            invalid_count += 1
            continue
        is_actual = intensity.get("actual") is not None
        raw_val = intensity.get("actual") if is_actual else intensity.get("forecast")
        try:
            ci_val = float(raw_val)
        except (TypeError, ValueError):
            invalid_count += 1
            continue
        if not math.isfinite(ci_val) or ci_val < 0.0 or ci_val > 2000.0:
            invalid_count += 1
            continue
        seen_from.add(dt_from)
        gen_mix = {}
        if isinstance(entry.get("generationmix"), list):
            for item in entry["generationmix"]:
                if isinstance(item, dict) and item.get("fuel") is not None:
                    try:
                        gen_mix[str(item["fuel"])] = round(float(item.get("perc", 0.0)), 1)
                    except (TypeError, ValueError):
                        pass
        valid_slots.append(
            {
                "dt_from": dt_from,
                "observation_timestamp": raw_from,
                "window_to": raw_to,
                "carbon_intensity_gco2_per_kwh": round(ci_val, 1),
                "is_forecast": not is_actual,
                "index": str(intensity.get("index") or ""),
                "generation_mix": gen_mix,
            }
        )

    if not valid_slots:
        return FetchResult(
            status="UNAVAILABLE",
            provider=provider,
            units=units,
            retrieved_at=retrieved_at,
            error=f"No valid observations in UK NESO London response (invalid={invalid_count}).",
        )

    valid_slots.sort(key=lambda s: s["dt_from"])
    latest = valid_slots[-1]
    return FetchResult(
        status="REAL",
        provider=provider,
        units=units,
        retrieved_at=retrieved_at,
        data={
            "grid_zone": "GB-LDN",
            "carbon_intensity_gco2_per_kwh": latest["carbon_intensity_gco2_per_kwh"],
            "observation_timestamp": latest["observation_timestamp"],
            "window_to": latest["window_to"],
            "is_forecast": latest["is_forecast"],
            "index": latest["index"],
            "generation_mix": latest["generation_mix"],
            "duplicate_observations_dropped": duplicate_count,
            "invalid_observations_dropped": invalid_count,
        },
    )


def fetch_cross_cloud_carbon_comparison(
    base_regions_df: Optional[pd.DataFrame] = None,
    base_simulated_csv: Path | str = DEFAULT_SIMULATED_CSV,
    pricing_bundle: Optional[CrossCloudPricingBundle] = None,
    vcpu: int = REFERENCE_VM_VCPUS,
    memory_gb: float = float(REFERENCE_VM_MEM_GB),
    duration_hours: float = 2.0,
    max_age_hours: float = 6.0,
    electricity_maps_api_key: Optional[str] = None,
    allow_simulated_fallback: bool = True,
    save_cache: bool = True,
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
    now_utc: Optional[datetime] = None,
) -> CrossCloudCarbonBundle:
    """Compare geographical electricity-grid carbon intensity & estimated CO2e across AWS/Azure.

    Reuses ``carbon.calculator.estimate_job_metrics()`` directly (zero duplicated CO2e math).
    Explicitly distinguishes carbon intensity (gCO2/kWh), energy (kWh), and estimated
    emissions (gCO2e / kgCO2e), and flags simulated power/PUE inputs honestly.
    """
    from carbon.calculator import estimate_job_metrics

    retrieved_at = _now_iso()
    sim_df = (
        base_regions_df.copy()
        if base_regions_df is not None and not base_regions_df.empty
        else pd.read_csv(Path(base_simulated_csv))
    )
    cc_pricing = pricing_bundle or load_cached_cross_cloud_bundle()
    pricing_by_region = {r["region"]: r for r in (cc_pricing.rows if cc_pricing else [])}

    warnings: List[str] = [
        "Electricity-grid carbon intensity is geographical (shared by AWS & Azure in the same grid zone), "
        "not inherently cloud-provider-specific.",
        "Estimated energy (kWh) and CO2e rely on SIMULATED server power (W/vCPU, W/GB) and PUE assumptions "
        "from carbon/calculator.py — do not treat them as metered datacenter emissions.",
    ]
    rows: List[Dict[str, Any]] = []
    real_grid_count = 0
    stale_or_unavail_count = 0

    for region_id, gmap in GRID_ZONE_MAPPINGS.items():
        template_id = REGION_MAPPINGS[region_id].get("template_simulated_region", region_id)
        tmpl_match = sim_df[sim_df["region"] == template_id]
        if tmpl_match.empty:
            tmpl_match = sim_df[sim_df["region"] == region_id]
        if tmpl_match.empty:
            warnings.append(f"[{region_id}] Missing base simulation template for power/PUE; skipped.")
            continue
        tmpl_row = tmpl_match.iloc[0].to_dict()

        raw_ci: Any = None
        status = "UNAVAILABLE"
        units = "gCO2/kWh"
        source = "UNAVAILABLE"
        obs_ts = ""
        is_forecast: Optional[bool] = None
        gen_mix: Dict[str, float] = {}
        fallback_note = ""

        if gmap["carbon_provider_type"] == "uk_neso_london":
            res = fetch_uk_london_carbon_intensity(timeout_sec=timeout_sec, http_get=http_get)
            if res.status == "REAL":
                raw_ci = res.data["carbon_intensity_gco2_per_kwh"]
                status = "REAL"
                units = res.units
                source = res.provider
                obs_ts = str(res.data.get("observation_timestamp") or "")
                is_forecast = bool(res.data.get("is_forecast", True))
                gen_mix = dict(res.data.get("generation_mix") or {})
            else:
                # Try GB national 24h forecast as explicit secondary official feed before simulated fallback
                fb_res = fetch_uk_carbon_intensity_24h(timeout_sec=timeout_sec, http_get=http_get)
                if fb_res.status == "REAL":
                    raw_ci = fb_res.data["hourly_ci"][0]
                    status = "REAL"
                    units = fb_res.units
                    source = fb_res.provider
                    obs_ts = str(fb_res.data.get("first_slot_from") or "")
                    is_forecast = True
                    fallback_note = f"London regional API unavailable ({res.error}); used GB national NESO forecast."
                    warnings.append(f"[{region_id}] {fallback_note}")
                else:
                    fallback_note = f"UK NESO APIs unavailable: {res.error}"
                    if allow_simulated_fallback:
                        raw_ci = float(tmpl_row["carbon_intensity_gco2_per_kwh"])
                        status = "SIMULATED"
                        source = "Local simulated regions.csv"
                        warnings.append(
                            f"[{region_id}] {fallback_note}. Falling back to SIMULATED carbon intensity."
                        )
                    else:
                        warnings.append(f"[{region_id}] Carbon intensity marked UNAVAILABLE: {fallback_note}")
        else:
            em_res = fetch_electricity_maps_carbon_intensity(
                zone=gmap["grid_zone"],
                api_key=electricity_maps_api_key,
                timeout_sec=timeout_sec,
                http_get=http_get,
            )
            if em_res.status == "REAL":
                raw_ci = em_res.data["carbon_intensity_gco2_per_kwh"]
                status = "REAL"
                units = em_res.units
                source = em_res.provider
                obs_ts = str(em_res.data.get("datetime") or "")
                is_forecast = bool(em_res.data.get("is_estimated", False))
            else:
                fallback_note = em_res.error
                if allow_simulated_fallback:
                    raw_ci = float(tmpl_row["carbon_intensity_gco2_per_kwh"])
                    status = "SIMULATED"
                    source = "Local simulated regions.csv"
                    warnings.append(
                        f"[{region_id} / {gmap['grid_zone']}] Real carbon unavailable ({fallback_note}). "
                        "Using SIMULATED carbon intensity (NEVER labelled REAL)."
                    )
                else:
                    warnings.append(
                        f"[{region_id} / {gmap['grid_zone']}] Carbon intensity marked UNAVAILABLE: {fallback_note}"
                    )

        val_check = validate_carbon_observation(
            carbon_intensity=raw_ci,
            units=units,
            status=status,
            observation_timestamp=obs_ts,
            retrieved_at=retrieved_at,
            max_age_hours=max_age_hours,
            now_utc=now_utc,
        )
        eff_status = val_check["effective_status"]
        ci_val = val_check["carbon_intensity_gco2_per_kwh"]
        if eff_status == "REAL":
            real_grid_count += 1
        if eff_status == "UNAVAILABLE" or val_check["is_stale"]:
            stale_or_unavail_count += 1
        for issue in val_check["issues"]:
            warnings.append(f"[{region_id} / {gmap['grid_zone']}] {issue}")

        # Reuse carbon/calculator.py for energy (kWh) and estimated CO2e (never duplicate math!)
        est_energy_kwh: Optional[float] = None
        est_co2e_kg: Optional[float] = None
        est_co2e_g: Optional[float] = None
        if ci_val is not None:
            calc_row = dict(tmpl_row)
            calc_row["region"] = region_id
            calc_row["hour_offset"] = 0
            calc_row["carbon_intensity_gco2_per_kwh"] = ci_val
            bd = estimate_job_metrics(
                region_row=calc_row,
                vcpu_required=int(vcpu),
                memory_gb_required=float(memory_gb),
                duration_hours=float(duration_hours),
                workload_size_mb=500.0,
                data_transfer_gb=0.0,
                checkpoint_interval_hours=max(1.0, float(duration_hours)),
                pricing_tier="on_demand",
                interruption_prob_hr=0.0,
            )
            est_energy_kwh = bd.total_energy_kwh
            est_co2e_kg = bd.total_co2e_kg
            est_co2e_g = round(bd.total_co2e_kg * 1000.0, 2)

        pr = pricing_by_region.get(region_id, {})
        aws_od = pr.get("aws_ondemand_usd_hr")
        azure_od = pr.get("azure_ondemand_usd_hr")
        aws_cost_job = round(float(aws_od) * float(duration_hours), 4) if aws_od is not None else None
        azure_cost_job = round(float(azure_od) * float(duration_hours), 4) if azure_od is not None else None

        rows.append(
            {
                "region": region_id,
                "grid_zone": gmap["grid_zone"],
                "grid_name": gmap["grid_name"],
                "aws_region": gmap["aws_region"],
                "azure_region": gmap["azure_region"],
                "vm_spec": f"{vcpu} vCPU / {memory_gb:.0f} GiB Linux ({duration_hours:.1f}h)",
                "carbon_intensity_gco2_per_kwh": ci_val,
                "carbon_unit": "gCO2/kWh",
                "estimated_energy_kwh": est_energy_kwh,
                "estimated_co2e_g": est_co2e_g,
                "estimated_co2e_kg": est_co2e_kg,
                "aws_ondemand_job_cost_usd": aws_cost_job,
                "azure_ondemand_job_cost_usd": azure_cost_job,
                "status": eff_status,
                "data_freshness": val_check["freshness"],
                "age_hours": val_check["age_hours"],
                "is_stale": val_check["is_stale"],
                "is_forecast": is_forecast,
                "observation_timestamp": obs_ts,
                "retrieved_at": retrieved_at,
                "source": source,
                "power_pue_status": "SIMULATED",
                "generation_mix": gen_mix,
                "note": fallback_note,
            }
        )

    # Identify lowest-carbon vs lowest-cost region honestly
    valid_carbon = [r for r in rows if r["estimated_co2e_kg"] is not None]
    lowest_carbon_reg = (
        min(valid_carbon, key=lambda r: r["estimated_co2e_kg"])["region"] if valid_carbon else None
    )
    valid_cost = [
        r
        for r in rows
        if r["aws_ondemand_job_cost_usd"] is not None or r["azure_ondemand_job_cost_usd"] is not None
    ]
    lowest_cost_reg = (
        min(
            valid_cost,
            key=lambda r: min(
                v for v in (r["aws_ondemand_job_cost_usd"], r["azure_ondemand_job_cost_usd"]) if v is not None
            ),
        )["region"]
        if valid_cost
        else None
    )
    tradeoff_exists = bool(lowest_carbon_reg and lowest_cost_reg and lowest_carbon_reg != lowest_cost_reg)
    if tradeoff_exists:
        warnings.append(
            f"Cost vs Carbon Trade-Off: Lowest-cost region ({lowest_cost_reg}) differs from "
            f"lowest-carbon region ({lowest_carbon_reg}). Check REAL/SIMULATED provenance before deciding."
        )

    bundle = CrossCloudCarbonBundle(
        rows=rows,
        retrieved_at=retrieved_at,
        warnings=warnings,
        summary={
            "total_grids": len(rows),
            "real_carbon_grids": real_grid_count,
            "stale_or_unavailable_grids": stale_or_unavail_count,
            "lowest_carbon_region": lowest_carbon_reg,
            "lowest_cost_region": lowest_cost_reg,
            "cost_carbon_tradeoff_exists": tradeoff_exists,
            "power_pue_status": "SIMULATED",
            "duration_hours": float(duration_hours),
            "vcpu": int(vcpu),
            "memory_gb": float(memory_gb),
        },
    )

    if save_cache:
        LIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        CROSS_CLOUD_CARBON_JSON.write_text(
            json.dumps(bundle.to_dict(), indent=2), encoding="utf-8"
        )

    return bundle


def load_cached_cross_cloud_carbon_bundle(
    cache_path: Path | str = CROSS_CLOUD_CARBON_JSON,
) -> Optional[CrossCloudCarbonBundle]:
    """Load the most recently saved CrossCloudCarbonBundle snapshot."""
    path = Path(cache_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CrossCloudCarbonBundle(
            rows=list(payload.get("rows", [])),
            retrieved_at=str(payload.get("retrieved_at", "")),
            warnings=list(payload.get("warnings", [])),
            summary=dict(payload.get("summary", {})),
        )
    except Exception:
        return None


__all__ = [
    "UK_CARBON_INTENSITY_URL",
    "UK_LONDON_REGIONAL_URL",
    "ELECTRICITYMAPS_API_URL",
    "MAX_CARBON_INTENSITY_GCO2_PER_KWH",
    "SUPPORTED_ELECTRICITY_MAPS_ZONES",
    "CrossCloudCarbonBundle",
    "fetch_uk_carbon_intensity_24h",
    "fetch_uk_london_carbon_intensity",
    "fetch_electricity_maps_carbon_intensity",
    "fetch_cross_cloud_carbon_comparison",
    "load_cached_cross_cloud_carbon_bundle",
]
