"""Job specification data model and validation rules."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import re

import pandas as pd


_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _\-./:()]{1,79}$")


@dataclass
class JobSpec:
    """Represents a validated batch compute job in TerraCompute."""

    job_id: str
    job_name: str
    workload_size_records: int
    workload_size_mb: float
    estimated_duration_hours: float
    deadline_hours: int
    vcpu_required: int
    memory_gb_required: float
    checkpoint_interval_hours: float = 0.5
    data_transfer_gb: float = 0.5
    status: str = "Pending"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize JobSpec to a JSON/SQLite-friendly dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobSpec":
        """Reconstruct a JobSpec from a dictionary or database row."""
        return cls(
            job_id=str(data["job_id"]),
            job_name=str(data["job_name"]),
            workload_size_records=int(data["workload_size_records"]),
            workload_size_mb=float(data["workload_size_mb"]),
            estimated_duration_hours=float(data["estimated_duration_hours"]),
            deadline_hours=int(data["deadline_hours"]),
            vcpu_required=int(data["vcpu_required"]),
            memory_gb_required=float(data["memory_gb_required"]),
            checkpoint_interval_hours=float(data.get("checkpoint_interval_hours", 0.5)),
            data_transfer_gb=float(data.get("data_transfer_gb", 0.5)),
            status=str(data.get("status", "Pending")),
            created_at=str(
                data.get("created_at")
                or datetime.now(timezone.utc).isoformat(timespec="seconds")
            ),
            notes=str(data.get("notes") or ""),
        )


@dataclass
class ValidationResult:
    """Outcome of validating a submitted job specification."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_job_spec(
    job_name: str,
    workload_size_records: int,
    workload_size_mb: float,
    estimated_duration_hours: float,
    deadline_hours: int,
    vcpu_required: int,
    memory_gb_required: float,
    checkpoint_interval_hours: float = 0.5,
    data_transfer_gb: float = 0.5,
    regions_df: Optional[pd.DataFrame] = None,
) -> ValidationResult:
    """Validate raw job submission parameters before persistence or scheduling.

    Returns a ValidationResult with human-readable errors and non-blocking warnings.
    """
    errors: List[str] = []
    warnings: List[str] = []

    cleaned_name = (job_name or "").strip()
    if not cleaned_name:
        errors.append("Job name cannot be empty.")
    elif len(cleaned_name) < 2 or len(cleaned_name) > 80:
        errors.append("Job name must be between 2 and 80 characters.")
    elif not _SAFE_NAME_RE.match(cleaned_name):
        errors.append(
            "Job name contains unsupported characters. Use letters, numbers, spaces, or - _ . / : ( )."
        )

    if workload_size_records is None or int(workload_size_records) < 10:
        errors.append("Workload size (records) must be at least 10 records.")
    elif int(workload_size_records) > 100_000:
        errors.append("Workload size (records) exceeds local prototype cap of 100,000 records.")

    if workload_size_mb is None or float(workload_size_mb) <= 0:
        errors.append("Workload size (MB) must be greater than 0.")
    elif float(workload_size_mb) > 500_000:
        errors.append("Workload size (MB) exceeds maximum supported limit (500,000 MB).")

    if estimated_duration_hours is None or float(estimated_duration_hours) <= 0:
        errors.append("Estimated duration (hours) must be greater than 0.")
    elif float(estimated_duration_hours) > 24:
        errors.append("Estimated duration must be <= 24 hours for the 24-hour scheduling horizon.")

    if deadline_hours is None or int(deadline_hours) < 1:
        errors.append("Deadline (hours) must be an integer >= 1.")
    elif int(deadline_hours) > 24:
        errors.append("Deadline must be <= 24 hours to match the simulated 24-hour regional window.")

    if (
        estimated_duration_hours is not None
        and deadline_hours is not None
        and float(estimated_duration_hours) > 0
        and int(deadline_hours) >= 1
        and float(deadline_hours) < float(estimated_duration_hours)
    ):
        errors.append(
            f"Deadline ({deadline_hours}h) must be greater than or equal to "
            f"estimated duration ({estimated_duration_hours:.2f}h)."
        )

    if vcpu_required is None or int(vcpu_required) < 1:
        errors.append("CPU requirement (vCPU) must be at least 1.")
    elif int(vcpu_required) > 512:
        errors.append("CPU requirement exceeds prototype limit of 512 vCPUs.")

    if memory_gb_required is None or float(memory_gb_required) < 1.0:
        errors.append("Memory requirement (GB) must be at least 1.0 GB.")
    elif float(memory_gb_required) > 2048.0:
        errors.append("Memory requirement exceeds prototype limit of 2048 GB.")

    if checkpoint_interval_hours is None or float(checkpoint_interval_hours) <= 0:
        errors.append("Checkpoint interval (hours) must be greater than 0.")
    elif float(checkpoint_interval_hours) > 12.0:
        errors.append("Checkpoint interval should not exceed 12 hours.")

    if data_transfer_gb is None or float(data_transfer_gb) < 0:
        errors.append("Data transfer (GB) cannot be negative.")

    # Non-blocking operational warnings
    if (
        estimated_duration_hours is not None
        and deadline_hours is not None
        and float(estimated_duration_hours) > 0
        and float(deadline_hours) - float(estimated_duration_hours) < 0.5
        and not errors
    ):
        warnings.append(
            "Very tight deadline slack (< 0.5h): Spot interruptions or time-shifting may cause deadline misses."
        )

    if (
        checkpoint_interval_hours is not None
        and estimated_duration_hours is not None
        and float(checkpoint_interval_hours) >= float(estimated_duration_hours)
        and not errors
    ):
        warnings.append(
            "Checkpoint interval is >= estimated duration; an interruption could cause substantial lost work."
        )

    if regions_df is not None and not regions_df.empty and not errors:
        feas = validate_regional_feasibility(
            vcpu_required=int(vcpu_required),
            memory_gb_required=float(memory_gb_required),
            estimated_duration_hours=float(estimated_duration_hours),
            deadline_hours=int(deadline_hours),
            regions_df=regions_df,
        )
        errors.extend(feas.errors)
        warnings.extend(feas.warnings)

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )


def validate_regional_feasibility(
    vcpu_required: int,
    memory_gb_required: float,
    estimated_duration_hours: float,
    deadline_hours: int,
    regions_df: pd.DataFrame,
) -> ValidationResult:
    """Check whether at least one simulated regional slot satisfies capacity and deadline."""
    errors: List[str] = []
    warnings: List[str] = []

    if regions_df.empty:
        warnings.append("Regional dataset is empty; feasibility could not be checked.")
        return ValidationResult(is_valid=True, errors=errors, warnings=warnings)

    max_vcpu = int(regions_df["available_vcpu"].max())
    max_mem = float(regions_df["available_memory_gb"].max())

    if vcpu_required > max_vcpu:
        errors.append(
            f"Requested {vcpu_required} vCPUs exceeds maximum available regional capacity ({max_vcpu} vCPUs)."
        )
    if memory_gb_required > max_mem:
        errors.append(
            f"Requested {memory_gb_required:.1f} GB memory exceeds maximum available regional capacity ({max_mem:.1f} GB)."
        )

    feasible_slots = regions_df[
        (regions_df["available_vcpu"] >= vcpu_required)
        & (regions_df["available_memory_gb"] >= memory_gb_required)
        & (regions_df["hour_offset"] + estimated_duration_hours <= deadline_hours)
    ]
    if feasible_slots.empty and not errors:
        errors.append(
            "No simulated (region, hour) slot satisfies both resource capacity and deadline constraints."
        )
    elif len(feasible_slots) <= 2 and not errors:
        warnings.append(
            f"Only {len(feasible_slots)} feasible slot(s) meet capacity and deadline requirements."
        )

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)
