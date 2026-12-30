"""Job submission interface combining validation, ID generation, and storage."""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd

from database.storage import StorageBackend, get_default_storage
from jobs.manager import JobManager, generate_job_id
from jobs.validator import JobSpec, ValidationResult, validate_job_spec


def submit_job(
    job_name: str,
    workload_size_records: int,
    estimated_duration_hours: float,
    deadline_hours: int,
    vcpu_required: int,
    memory_gb_required: float,
    workload_size_mb: Optional[float] = None,
    checkpoint_interval_hours: float = 0.5,
    data_transfer_gb: float = 0.5,
    notes: str = "",
    regions_df: Optional[pd.DataFrame] = None,
    storage: Optional[StorageBackend] = None,
    job_id: Optional[str] = None,
) -> Tuple[Optional[JobSpec], ValidationResult]:
    """Validate and submit a batch job into TerraCompute.

    Returns ``(job_spec, validation_result)``. If validation fails,
    ``job_spec`` is ``None`` and ``validation_result.errors`` explains why.
    """
    if workload_size_mb is None:
        # Approximate payload footprint (~0.25 MB per telemetry batch record) if omitted.
        workload_size_mb = round(max(1.0, float(workload_size_records) * 0.25), 2)

    result = validate_job_spec(
        job_name=job_name,
        workload_size_records=workload_size_records,
        workload_size_mb=workload_size_mb,
        estimated_duration_hours=estimated_duration_hours,
        deadline_hours=deadline_hours,
        vcpu_required=vcpu_required,
        memory_gb_required=memory_gb_required,
        checkpoint_interval_hours=checkpoint_interval_hours,
        data_transfer_gb=data_transfer_gb,
        regions_df=regions_df,
    )
    if not result.is_valid:
        return None, result

    spec = JobSpec(
        job_id=job_id or generate_job_id(),
        job_name=job_name.strip(),
        workload_size_records=int(workload_size_records),
        workload_size_mb=float(workload_size_mb),
        estimated_duration_hours=float(estimated_duration_hours),
        deadline_hours=int(deadline_hours),
        vcpu_required=int(vcpu_required),
        memory_gb_required=float(memory_gb_required),
        checkpoint_interval_hours=float(checkpoint_interval_hours),
        data_transfer_gb=float(data_transfer_gb),
        status="Pending",
        notes=(notes or "").strip(),
    )

    manager = JobManager(storage=storage or get_default_storage())
    manager.create_job(spec)
    return spec, result


if __name__ == "__main__":
    created, validation = submit_job(
        job_name="CLI Sample Energy Audit",
        workload_size_records=600,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=8,
        memory_gb_required=16.0,
        checkpoint_interval_hours=0.5,
        data_transfer_gb=2.0,
        notes="Submitted via CLI test",
    )
    if validation.is_valid and created:
        print(f"Submitted job {created.job_id}: {created.job_name} [{created.status}]")
    else:
        print("Submission failed:", validation.errors)
