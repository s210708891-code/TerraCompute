"""Job ID generation and lifecycle status manager backed by storage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional, Set
import uuid

from database.storage import StorageBackend, get_default_storage
from jobs.validator import JobSpec

JOB_STATUSES = ("Pending", "Running", "Completed", "Failed")

VALID_STATUS_TRANSITIONS: Dict[str, Set[str]] = {
    "Pending": {"Pending", "Running", "Failed"},
    "Running": {"Running", "Completed", "Failed", "Pending"},
    "Completed": {"Completed"},
    "Failed": {"Failed", "Pending", "Running"},
}


def generate_job_id(prefix: str = "TC") -> str:
    """Generate a unique, human-readable job identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"{prefix}-{stamp}-{suffix}"


class JobManager:
    """Coordinates job persistence and validated lifecycle transitions."""

    def __init__(self, storage: Optional[StorageBackend] = None) -> None:
        self.storage: StorageBackend = storage or get_default_storage()

    def create_job(self, job: JobSpec) -> JobSpec:
        """Persist a newly validated job specification."""
        if job.status not in JOB_STATUSES:
            raise ValueError(f"Invalid job status '{job.status}'. Expected one of {JOB_STATUSES}.")
        self.storage.save_job(job.to_dict())
        return job

    def get_job(self, job_id: str) -> Optional[JobSpec]:
        """Fetch a single job by ID."""
        row = self.storage.get_job(job_id)
        return JobSpec.from_dict(row) if row else None

    def list_jobs(self, status: Optional[str] = None) -> List[JobSpec]:
        """Return jobs ordered newest-first, optionally filtered by status."""
        if status is not None and status not in JOB_STATUSES:
            raise ValueError(f"Unknown status filter '{status}'.")
        rows = self.storage.list_jobs(status=status)
        return [JobSpec.from_dict(row) for row in rows]

    def transition_status(
        self,
        job_id: str,
        new_status: str,
        notes: Optional[str] = None,
        allow_override: bool = False,
    ) -> JobSpec:
        """Transition a job to a new lifecycle status with transition checks."""
        if new_status not in JOB_STATUSES:
            raise ValueError(f"Invalid status '{new_status}'. Expected one of {JOB_STATUSES}.")

        existing = self.get_job(job_id)
        if existing is None:
            raise KeyError(f"Job '{job_id}' not found.")

        allowed = VALID_STATUS_TRANSITIONS.get(existing.status, set())
        if not allow_override and new_status not in allowed:
            raise ValueError(
                f"Illegal status transition for {job_id}: {existing.status} -> {new_status}."
            )

        self.storage.update_job_status(job_id, new_status, notes=notes)
        updated = self.get_job(job_id)
        assert updated is not None
        return updated

    @staticmethod
    def allowed_manual_targets(current_status: str) -> List[str]:
        """Return safe administrative status targets allowed via manual UI actions.

        ``Completed`` and ``Running`` are intentionally excluded so jobs only enter
        those states from genuine worker execution, and ``Completed`` jobs cannot
        be manually reverted back to ``Pending``.
        """
        manual_map: Dict[str, List[str]] = {
            "Pending": ["Failed"],
            "Running": ["Failed"],
            "Failed": ["Pending"],
            "Completed": [],
        }
        return list(manual_map.get(current_status, []))

    def delete_job(self, job_id: str) -> bool:
        """Delete a job record by ID."""
        return self.storage.delete_job(job_id)

    def status_counts(self) -> Dict[str, int]:
        """Count jobs grouped by lifecycle status."""
        counts = {status: 0 for status in JOB_STATUSES}
        for job in self.list_jobs():
            counts[job.status] = counts.get(job.status, 0) + 1
        return counts
