"""Official public cloud reliability, incident feeds, Spot Advisor bands, and SLA metadata.

Connected Official Public Sources (NO credentials required):
1. AWS Health Dashboard Public EC2 RSS:
   https://status.aws.amazon.com/rss/ec2-{region}.rss
   Provides current public EC2 regional event status and recent feed items (NOT complete
   historical uptime records).
2. Azure Status Public RSS:
   https://rssfeed.azure.status.microsoft/en-us/status/feed/
   Provides current public Azure incident notifications (NOT complete historical uptime).
3. AWS Spot Instance Advisor Public JSON:
   https://spot-bid-advisor.s3.amazonaws.com/spot-advisor-data.json
   Provides official categorical trailing-30-day Spot interruption-frequency bands
   ('<5%', '5-10%', '10-15%', '15-20%', '>20%') and savings % for AWS EC2 instances.
   Does NOT provide exact hourly interruption probabilities, and NO equivalent
   unauthenticated public feed exists for Azure Spot eviction rates.

Transparency Distinction:
- Provider SLA commitments != observed incidents != estimated workload reliability
  != actual measured availability.
- Existing Random Forest ML interruption predictions remain labelled ``SYNTHETIC_RF_MODEL``.
- TerraCompute does NOT execute actual AWS or Azure workloads.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import json
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from data.real_data import (
    AWS_REFERENCE_INSTANCE,
    LIVE_DATA_DIR,
    REGION_MAPPINGS,
    _now_iso,
    _parse_utc_iso,
)

AWS_HEALTH_RSS_TEMPLATE = "https://status.aws.amazon.com/rss/ec2-{region}.rss"
AZURE_STATUS_RSS_URL = "https://rssfeed.azure.status.microsoft/en-us/status/feed/"
AWS_SPOT_ADVISOR_URL = "https://spot-bid-advisor.s3.amazonaws.com/spot-advisor-data.json"
RELIABILITY_CACHE_JSON = LIVE_DATA_DIR / "cloud_reliability.json"

# Minimal timezone abbreviation map for AWS RSS lastBuildDate / pubDate strings (e.g. PST/PDT)
_TZ_OFFSETS = {
    "PST": "-0800",
    "PDT": "-0700",
    "EST": "-0500",
    "EDT": "-0400",
    "UTC": "+0000",
    "GMT": "+0000",
    "Z": "+0000",
}

PROVIDER_SLA_DOCS: List[Dict[str, str]] = [
    {
        "provider": "AWS",
        "service": "Amazon EC2",
        "single_instance_sla": "99.5%",
        "multi_az_sla": "99.99% (2+ Availability Zones in same region)",
        "measured_availability_status": "UNAVAILABLE (no live workload telemetry)",
        "sla_type": "Contractual service-credit commitment (NOT workload guarantee)",
        "source_url": "https://aws.amazon.com/compute/sla/",
        "notes": "Spot instances are excluded from standard EC2 uptime SLAs.",
    },
    {
        "provider": "Azure",
        "service": "Azure Virtual Machines",
        "single_instance_sla": "99.9% (Premium/Ultra Disk), 99.5% (Std SSD), 95.0% (Std HDD)",
        "multi_az_sla": "99.99% (2+ instances across 2+ Availability Zones)",
        "measured_availability_status": "UNAVAILABLE (no live workload telemetry)",
        "sla_type": "Contractual service-credit commitment (NOT workload guarantee)",
        "source_url": "https://azure.microsoft.com/en-us/support/legal/sla/virtual-machines/",
        "notes": "Azure Spot VMs do not carry an SLA commitment.",
    },
]


@dataclass
class ReliabilityIncident:
    """Normalized public cloud service incident entry."""

    provider: str
    region: str
    service_name: str
    title: str
    description: str
    incident_status: str  # Active | Resolved | Informational
    started_at: str
    updated_at: str
    source_url: str
    retrieved_at: str
    availability_status: str = "REAL"  # REAL | SIMULATED | UNAVAILABLE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RegionalReliabilityRecord:
    """Normalized reliability, SLA, and Spot-interruption metadata per provider & region."""

    provider: str
    region_id: str
    provider_region: str
    service_name: str
    feed_status: str  # REAL | UNAVAILABLE
    service_state: str  # No Active Public Incidents | Active Incident(s) | UNAVAILABLE
    active_incidents_count: int
    feed_last_build_date: str
    source_url: str
    retrieved_at: str
    spot_interruption_band: str  # e.g. '<5%', '10-15%', '>20%', or 'UNAVAILABLE'
    spot_savings_pct: Optional[int]
    spot_data_status: str  # REAL | UNAVAILABLE
    spot_data_source: str
    ml_interruption_source: str  # Always SYNTHETIC_RF_MODEL for existing ML model
    measured_availability: str  # Explicitly UNAVAILABLE (no live cloud workload execution)
    sla_single_instance: str
    sla_multi_az: str
    sla_doc_url: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CloudReliabilityBundle:
    """Combined AWS & Azure public reliability snapshot with strict provenance."""

    records: List[Dict[str, Any]]
    incidents: List[Dict[str, Any]]
    sla_docs: List[Dict[str, str]]
    retrieved_at: str
    warnings: List[str] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def incidents_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.incidents)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieved_at": self.retrieved_at,
            "warnings": list(self.warnings),
            "summary": dict(self.summary),
            "records": list(self.records),
            "incidents": list(self.incidents),
            "sla_docs": list(self.sla_docs),
        }


def parse_rss_timestamp_utc(raw: Optional[str]) -> str:
    """Parse RFC-2822 or ISO-8601 RSS timestamp strings to ISO-8601 UTC (or '' if invalid)."""
    text = (raw or "").strip()
    if not text:
        return ""
    iso_dt = _parse_utc_iso(text)
    if iso_dt is not None:
        return iso_dt.isoformat(timespec="seconds")

    # Normalize common timezone abbreviations (e.g. AWS PST/PDT) for parsedate_to_datetime
    parts = text.split()
    if parts and parts[-1].upper() in _TZ_OFFSETS:
        parts[-1] = _TZ_OFFSETS[parts[-1].upper()]
        text = " ".join(parts)
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat(timespec="seconds")
    except Exception:
        return ""


def _infer_incident_status(title: str, description: str) -> str:
    combined = f"{title} {description}".lower()
    if any(k in combined for k in ("resolved", "restored", "operating normally", "mitigated")):
        return "Resolved"
    if any(k in combined for k in ("informational", "scheduled", "notice")):
        return "Informational"
    return "Active"


def parse_rss_status_feed(
    xml_text: str,
    provider: str,
    region: str,
    service_name: str,
    source_url: str,
    retrieved_at: str,
) -> Tuple[Optional[str], List[ReliabilityIncident], str]:
    """Parse an official AWS Health or Azure Status RSS 2.0 XML payload safely."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return None, [], f"Invalid RSS XML from {provider} ({region}): {exc}"

    channel = root.find("channel")
    if channel is None:
        return None, [], f"RSS payload from {provider} ({region}) missing <channel> element."

    last_build_raw = channel.findtext("lastBuildDate") or channel.findtext("pubDate") or ""
    last_build_utc = parse_rss_timestamp_utc(last_build_raw)

    incidents: List[ReliabilityIncident] = []
    for item in channel.findall("item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        pub_raw = item.findtext("pubDate") or ""
        pub_utc = parse_rss_timestamp_utc(pub_raw)
        if not title and not desc:
            continue
        inc_region = region
        if provider == "Azure":
            # Azure public RSS is global; tag region honestly when text doesn't isolate one
            inc_region = "global/unspecified"
        incidents.append(
            ReliabilityIncident(
                provider=provider,
                region=inc_region,
                service_name=service_name,
                title=title or "(Untitled incident)",
                description=desc[:600],
                incident_status=_infer_incident_status(title, desc),
                started_at=pub_utc,
                updated_at=pub_utc or last_build_utc,
                source_url=(item.findtext("link") or source_url).strip(),
                retrieved_at=retrieved_at,
                availability_status="REAL",
            )
        )
    return last_build_utc, incidents, ""


def fetch_aws_spot_advisor_bands(
    instance_type: str = AWS_REFERENCE_INSTANCE,
    timeout_sec: float = 15.0,
    http_get: Callable[..., Any] = requests.get,
) -> Tuple[str, Dict[str, Dict[str, Any]], str]:
    """Fetch official AWS Spot Instance Advisor interruption-frequency bands (Linux).

    Returns ``(status, {aws_region: {'band': label, 'savings_pct': s, 'instance_type': ...}}, error)``.
    Bands are categorical trailing-30-day ranges (e.g. '<5%', '10-15%', '>20%'), NOT exact
    hourly interruption probabilities.
    """
    try:
        resp = http_get(AWS_SPOT_ADVISOR_URL, timeout=timeout_sec)
        if getattr(resp, "status_code", 0) != 200:
            return "UNAVAILABLE", {}, f"HTTP {getattr(resp, 'status_code', 'unknown')} from AWS Spot Advisor JSON."
        payload = resp.json()
        ranges = payload.get("ranges") if isinstance(payload, dict) else None
        advisor = payload.get("spot_advisor") if isinstance(payload, dict) else None
        if not isinstance(ranges, list) or not isinstance(advisor, dict):
            return "UNAVAILABLE", {}, "Invalid schema returned by AWS Spot Advisor JSON."
    except Exception as exc:
        return "UNAVAILABLE", {}, f"AWS Spot Advisor request failed: {exc}"

    range_map: Dict[int, str] = {}
    for entry in ranges:
        if isinstance(entry, dict) and entry.get("index") is not None and entry.get("label"):
            range_map[int(entry["index"])] = str(entry["label"])

    out: Dict[str, Dict[str, Any]] = {}
    for mapping in REGION_MAPPINGS.values():
        aws_reg = mapping.get("aws_region", "")
        if not aws_reg:
            continue
        linux_map = advisor.get(aws_reg, {}).get("Linux", {})
        if not isinstance(linux_map, dict):
            continue
        item = linux_map.get(instance_type)
        if isinstance(item, dict) and item.get("r") is not None:
            r_idx = int(item["r"])
            label = range_map.get(r_idx)
            if label:
                out[aws_reg] = {
                    "band": label,
                    "savings_pct": int(item["s"]) if item.get("s") is not None else None,
                    "instance_type": instance_type,
                }
    if not out:
        return "UNAVAILABLE", {}, f"No Spot Advisor entries found for Linux '{instance_type}'."
    return "REAL", out, ""


def fetch_cloud_reliability_bundle(
    include_uk_region: bool = True,
    save_cache: bool = True,
    timeout_sec: float = 12.0,
    http_get: Callable[..., Any] = requests.get,
) -> CloudReliabilityBundle:
    """Fetch official public AWS & Azure status feeds + AWS Spot Advisor bands.

    Strictly distinguishes:
    - Real public feed status / active incidents (``REAL``)
    - Official AWS categorical Spot frequency bands (``REAL``) vs Azure Spot (``UNAVAILABLE``)
    - Existing ML predictions (``SYNTHETIC_RF_MODEL``)
    - Actual measured workload availability (``UNAVAILABLE``)
    """
    retrieved_at = _now_iso()
    target_regions = ["us-east-1-sim", "eu-north-1-sim", "ap-south-1-sim"]
    if include_uk_region:
        target_regions.append("uk-south-gb")

    warnings: List[str] = [
        "Public cloud status RSS feeds report current/recent major service events — they do NOT "
        "provide complete historical uptime measurements.",
        "Azure Spot VM eviction/interruption history has NO unauthenticated public API and is "
        "marked UNAVAILABLE (never copied from AWS). Existing ML risk scores remain SYNTHETIC_RF_MODEL.",
        "Provider SLA percentages are contractual service-credit thresholds, NOT guarantees of "
        "individual batch workload completion.",
    ]
    records: List[Dict[str, Any]] = []
    all_incidents: List[Dict[str, Any]] = []

    aws_sla = PROVIDER_SLA_DOCS[0]
    azure_sla = PROVIDER_SLA_DOCS[1]

    # 1. Fetch AWS Spot Advisor categorical bands once
    spot_status, spot_bands, spot_err = fetch_aws_spot_advisor_bands(
        instance_type=AWS_REFERENCE_INSTANCE,
        timeout_sec=timeout_sec,
        http_get=http_get,
    )
    if spot_status != "REAL":
        warnings.append(f"AWS Spot Instance Advisor unavailable ({spot_err}). AWS Spot bands marked UNAVAILABLE.")

    # 2. Fetch Azure global public status RSS once (shared feed across regions)
    azure_feed_status = "UNAVAILABLE"
    azure_last_build = ""
    azure_incidents: List[ReliabilityIncident] = []
    azure_err = ""
    try:
        az_resp = http_get(AZURE_STATUS_RSS_URL, timeout=timeout_sec)
        if getattr(az_resp, "status_code", 0) == 200:
            last_b, parsed_inc, parse_err = parse_rss_status_feed(
                xml_text=az_resp.text,
                provider="Azure",
                region="global/unspecified",
                service_name="Azure Services",
                source_url=AZURE_STATUS_RSS_URL,
                retrieved_at=retrieved_at,
            )
            if parse_err:
                azure_err = parse_err
            else:
                azure_feed_status = "REAL"
                azure_last_build = last_b or ""
                azure_incidents = parsed_inc
                all_incidents.extend(i.to_dict() for i in parsed_inc)
        else:
            azure_err = f"HTTP {getattr(az_resp, 'status_code', 'unknown')} from Azure Status RSS."
    except Exception as exc:
        azure_err = f"Azure Status RSS request failed: {exc}"

    if azure_feed_status != "REAL":
        warnings.append(f"Azure Status RSS unavailable ({azure_err}).")

    # 3. Fetch AWS regional EC2 Health RSS per region & assemble normalized rows
    aws_real_feeds = 0
    for region_id in target_regions:
        mapping = REGION_MAPPINGS[region_id]
        aws_reg = mapping["aws_region"]
        az_reg = mapping["azure_region"]
        aws_url = AWS_HEALTH_RSS_TEMPLATE.format(region=aws_reg)

        aws_feed_status = "UNAVAILABLE"
        aws_last_build = ""
        aws_inc_list: List[ReliabilityIncident] = []
        aws_err = ""
        try:
            resp = http_get(aws_url, timeout=timeout_sec)
            if getattr(resp, "status_code", 0) == 200:
                last_b, parsed_inc, parse_err = parse_rss_status_feed(
                    xml_text=resp.text,
                    provider="AWS",
                    region=aws_reg,
                    service_name="Amazon EC2",
                    source_url=aws_url,
                    retrieved_at=retrieved_at,
                )
                if parse_err:
                    aws_err = parse_err
                else:
                    aws_feed_status = "REAL"
                    aws_real_feeds += 1
                    aws_last_build = last_b or ""
                    aws_inc_list = parsed_inc
                    all_incidents.extend(i.to_dict() for i in parsed_inc)
            else:
                aws_err = f"HTTP {getattr(resp, 'status_code', 'unknown')} from AWS Health RSS ({aws_reg})."
        except Exception as exc:
            aws_err = f"AWS Health RSS request failed ({aws_reg}): {exc}"

        if aws_feed_status != "REAL":
            warnings.append(f"[{region_id}] AWS Health RSS unavailable ({aws_err}).")

        aws_active = sum(1 for i in aws_inc_list if i.incident_status == "Active")
        aws_state = (
            "UNAVAILABLE"
            if aws_feed_status != "REAL"
            else (f"Active Incident(s) ({aws_active})" if aws_active else "No Active Public Incidents")
        )
        band_info = spot_bands.get(aws_reg)
        records.append(
            RegionalReliabilityRecord(
                provider="AWS",
                region_id=region_id,
                provider_region=aws_reg,
                service_name="Amazon EC2",
                feed_status=aws_feed_status,
                service_state=aws_state,
                active_incidents_count=aws_active,
                feed_last_build_date=aws_last_build,
                source_url=aws_url,
                retrieved_at=retrieved_at,
                spot_interruption_band=band_info["band"] if band_info else "UNAVAILABLE",
                spot_savings_pct=band_info["savings_pct"] if band_info else None,
                spot_data_status="REAL" if band_info else "UNAVAILABLE",
                spot_data_source=(
                    f"AWS Spot Instance Advisor ({AWS_REFERENCE_INSTANCE}, Linux)"
                    if band_info
                    else "UNAVAILABLE"
                ),
                ml_interruption_source="SYNTHETIC_RF_MODEL",
                measured_availability="UNAVAILABLE",
                sla_single_instance=aws_sla["single_instance_sla"],
                sla_multi_az=aws_sla["multi_az_sla"],
                sla_doc_url=aws_sla["source_url"],
                notes=(
                    "Categorical Spot frequency band (trailing 30d), NOT exact hourly probability."
                    if band_info
                    else aws_err
                ),
            ).to_dict()
        )

        # Azure row (public RSS is global; Spot eviction rate is strictly UNAVAILABLE)
        az_active = sum(1 for i in azure_incidents if i.incident_status == "Active")
        az_state = (
            "UNAVAILABLE"
            if azure_feed_status != "REAL"
            else (f"Active Incident(s) ({az_active}, global feed)" if az_active else "No Active Public Incidents")
        )
        records.append(
            RegionalReliabilityRecord(
                provider="Azure",
                region_id=region_id,
                provider_region=az_reg,
                service_name="Azure Virtual Machines",
                feed_status=azure_feed_status,
                service_state=az_state,
                active_incidents_count=az_active,
                feed_last_build_date=azure_last_build,
                source_url=AZURE_STATUS_RSS_URL,
                retrieved_at=retrieved_at,
                spot_interruption_band="UNAVAILABLE",
                spot_savings_pct=None,
                spot_data_status="UNAVAILABLE",
                spot_data_source="UNAVAILABLE (no unauthenticated public feed)",
                ml_interruption_source="SYNTHETIC_RF_MODEL",
                measured_availability="UNAVAILABLE",
                sla_single_instance=azure_sla["single_instance_sla"],
                sla_multi_az=azure_sla["multi_az_sla"],
                sla_doc_url=azure_sla["source_url"],
                notes=(
                    "Azure public Status RSS reports global/regional major events; "
                    "Spot eviction rate is UNAVAILABLE."
                ),
            ).to_dict()
        )

    active_total = sum(1 for i in all_incidents if i["incident_status"] == "Active")
    bundle = CloudReliabilityBundle(
        records=records,
        incidents=all_incidents,
        sla_docs=PROVIDER_SLA_DOCS,
        retrieved_at=retrieved_at,
        warnings=warnings,
        summary={
            "total_regions": len(target_regions),
            "aws_real_feeds": aws_real_feeds,
            "azure_feed_status": azure_feed_status,
            "active_incidents_total": active_total,
            "total_feed_incidents": len(all_incidents),
            "aws_spot_advisor_regions": len(spot_bands),
            "azure_spot_status": "UNAVAILABLE",
            "measured_availability_status": "UNAVAILABLE",
            "ml_prediction_source": "SYNTHETIC_RF_MODEL",
        },
    )

    if save_cache:
        LIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        RELIABILITY_CACHE_JSON.write_text(
            json.dumps(bundle.to_dict(), indent=2), encoding="utf-8"
        )
    return bundle


def load_cached_reliability_bundle(
    cache_path: Path | str = RELIABILITY_CACHE_JSON,
) -> Optional[CloudReliabilityBundle]:
    """Load the most recently saved CloudReliabilityBundle snapshot."""
    path = Path(cache_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CloudReliabilityBundle(
            records=list(payload.get("records", [])),
            incidents=list(payload.get("incidents", [])),
            sla_docs=list(payload.get("sla_docs", PROVIDER_SLA_DOCS)),
            retrieved_at=str(payload.get("retrieved_at", "")),
            warnings=list(payload.get("warnings", [])),
            summary=dict(payload.get("summary", {})),
        )
    except Exception:
        return None
