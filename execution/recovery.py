"""Controlled interruption simulation and checkpoint recovery orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import json
import random

from execution.checkpoint import CheckpointManager


@dataclass
class InterruptionEvent:
    """Audit record of a simulated or controlled worker interruption."""

    job_id: str
    chunk_index: int
    reason: str
    lost_uncommitted_chunks: int
    last_valid_chunk: int
    occurred_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryPlan:
    """Resume instructions derived from the latest integrity-checked checkpoint."""

    job_id: str
    can_resume: bool
    checkpoint_path: str
    next_chunk_index: int
    already_processed_records: int
    completed_record_ids: Set[str]
    accumulated_stats: Dict[str, Any]
    interruptions_occurred: int
    lost_chunks: int
    recovery_attempts: int
    elapsed_seconds: float
    recovery_seconds: float
    diagnostics: List[str] = field(default_factory=list)


def should_inject_interruption(
    chunk_index: int,
    interrupt_at_chunk: Optional[int] = None,
    interruption_probability_per_chunk: float = 0.0,
    already_interrupted_once: bool = False,
    rng: Optional[random.Random] = None,
) -> Optional[str]:
    """Determine whether a controlled or stochastic interruption should trigger."""
    if (
        interrupt_at_chunk is not None
        and not already_interrupted_once
        and chunk_index == int(interrupt_at_chunk)
    ):
        return f"Controlled Spot interruption injected at chunk #{chunk_index}."

    if interruption_probability_per_chunk > 0.0:
        r = (rng or random.Random()).random()
        if r < interruption_probability_per_chunk:
            return (
                f"Simulated stochastic Spot reclamation at chunk #{chunk_index} "
                f"(p={interruption_probability_per_chunk:.3f}, draw={r:.3f})."
            )
    return None


def build_recovery_plan(
    job_id: str,
    checkpoint_manager: CheckpointManager,
) -> RecoveryPlan:
    """Inspect checkpoints for ``job_id`` and construct a deduplicated resume plan."""
    payload, path, diagnostics = checkpoint_manager.load_latest_valid(job_id)
    if payload is None or path is None:
        return RecoveryPlan(
            job_id=job_id,
            can_resume=False,
            checkpoint_path="",
            next_chunk_index=0,
            already_processed_records=0,
            completed_record_ids=set(),
            accumulated_stats={},
            interruptions_occurred=0,
            lost_chunks=0,
            recovery_attempts=0,
            elapsed_seconds=0.0,
            recovery_seconds=0.0,
            diagnostics=diagnostics or ["No valid checkpoint found for this job."],
        )

    return RecoveryPlan(
        job_id=job_id,
        can_resume=True,
        checkpoint_path=str(path),
        next_chunk_index=int(payload.get("next_chunk_index", 0)),
        already_processed_records=int(payload.get("processed_records", 0)),
        completed_record_ids=set(payload.get("completed_record_ids", [])),
        accumulated_stats=dict(payload.get("accumulated_stats", {})),
        interruptions_occurred=int(payload.get("interruptions_occurred", 0)),
        lost_chunks=int(payload.get("lost_chunks", 0)),
        recovery_attempts=int(payload.get("recovery_attempts", 0)),
        elapsed_seconds=float(payload.get("elapsed_seconds", 0.0)),
        recovery_seconds=float(payload.get("recovery_seconds", 0.0)),
        diagnostics=diagnostics,
    )


def simulate_checkpoint_corruption(
    job_id: str,
    checkpoint_manager: CheckpointManager,
) -> tuple[bool, str]:
    """Corrupt the primary checkpoint JSON deliberately to test backup fallback.

    Preserves ``latest.ckpt.json.bak`` and versioned snapshots so users can verify
    that integrity validation detects tampering and restores safely.
    """
    primary = checkpoint_manager.latest_path(job_id)
    if not primary.exists():
        return False, f"No primary checkpoint found at {primary}."
    try:
        envelope = json.loads(primary.read_text(encoding="utf-8"))
        # Tamper with processed_records without updating SHA-256
        if "payload" in envelope and isinstance(envelope["payload"], dict):
            envelope["payload"]["processed_records"] = -999
        primary.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        return True, f"Injected integrity tampering into {primary.name} (backup preserved)."
    except Exception as exc:
        return False, f"Failed to corrupt primary checkpoint: {exc}"
