"""Job submission, validation, and lifecycle management package for TerraCompute."""

from jobs.validator import JobSpec, ValidationResult, validate_job_spec, validate_regional_feasibility
from jobs.manager import (
    JOB_STATUSES,
    VALID_STATUS_TRANSITIONS,
    generate_job_id,
    JobManager,
)
from jobs.submit import submit_job

__all__ = [
    "JobSpec",
    "ValidationResult",
    "validate_job_spec",
    "validate_regional_feasibility",
    "JOB_STATUSES",
    "VALID_STATUS_TRANSITIONS",
    "generate_job_id",
    "JobManager",
    "submit_job",
]
