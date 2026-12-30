"""Local workload execution, atomic checkpointing, and recovery package."""

from execution.checkpoint import (
    CheckpointManager,
    DEFAULT_CHECKPOINT_DIR,
    compute_payload_sha256,
    verify_checkpoint_integrity,
)
from execution.recovery import (
    InterruptionEvent,
    RecoveryPlan,
    build_recovery_plan,
    simulate_checkpoint_corruption,
    should_inject_interruption,
)
from execution.worker import (
    BatchWorker,
    ExecutionReport,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WORKLOAD_CSV,
)

__all__ = [
    "CheckpointManager",
    "DEFAULT_CHECKPOINT_DIR",
    "compute_payload_sha256",
    "verify_checkpoint_integrity",
    "InterruptionEvent",
    "RecoveryPlan",
    "build_recovery_plan",
    "simulate_checkpoint_corruption",
    "should_inject_interruption",
    "BatchWorker",
    "ExecutionReport",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_WORKLOAD_CSV",
]
