"""Atomic checkpoint saving, integrity verification, and backup/restore utilities.

Design Notes:
- Writes checkpoint JSON to a temporary file in the same directory, flushes buffers,
  calls ``os.fsync()``, and replaces the destination via ``os.replace()`` — preventing
  half-written/truncated checkpoints during sudden Spot termination.
- Embeds a SHA-256 digest of the canonical payload so silent corruption is detected.
- Keeps a rolling backup (``latest.ckpt.json.bak``) so recovery can fall back to the
  previous valid checkpoint if the primary file fails integrity checks.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import json
import os
import shutil
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_DIR = Path(
    os.getenv("TERRACOMPUTE_CHECKPOINT_DIR", str(PROJECT_ROOT / "artifacts" / "checkpoints"))
)


def compute_payload_sha256(payload: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of a checkpoint payload dict."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_checkpoint_integrity(envelope: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate envelope structure and payload SHA-256 checksum."""
    if not isinstance(envelope, dict):
        return False, "Checkpoint envelope is not a JSON object."
    if "payload" not in envelope or "sha256" not in envelope:
        return False, "Checkpoint missing required 'payload' or 'sha256' fields."
    payload = envelope["payload"]
    expected_hash = str(envelope["sha256"])
    actual_hash = compute_payload_sha256(payload)
    if actual_hash != expected_hash:
        return (
            False,
            f"SHA-256 mismatch: expected {expected_hash[:12]}..., got {actual_hash[:12]}...",
        )
    return True, "OK"


def _atomic_write_json(target_path: Path, data: Dict[str, Any]) -> None:
    """Atomically write JSON to ``target_path`` using fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".ckpt_", suffix=".tmp", dir=str(target_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


class CheckpointManager:
    """Manages atomic per-job checkpoints with integrity checks and backup fallback."""

    def __init__(self, base_dir: Path | str = DEFAULT_CHECKPOINT_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job_id)
        path = self.base_dir / safe_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def latest_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "latest.ckpt.json"

    def backup_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "latest.ckpt.json.bak"

    def save_checkpoint(
        self,
        job_id: str,
        next_chunk_index: int,
        total_chunks: int,
        total_records: int,
        processed_records: int,
        completed_record_ids: List[str],
        output_file: str,
        accumulated_stats: Optional[Dict[str, Any]] = None,
        interruptions_occurred: int = 0,
        lost_chunks: int = 0,
        recovery_attempts: int = 0,
        elapsed_seconds: float = 0.0,
        recovery_seconds: float = 0.0,
    ) -> Path:
        """Atomically persist a validated checkpoint and preserve the previous valid backup."""
        payload: Dict[str, Any] = {
            "schema_version": 1,
            "job_id": job_id,
            "next_chunk_index": int(next_chunk_index),
            "total_chunks": int(total_chunks),
            "total_records": int(total_records),
            "processed_records": int(processed_records),
            "progress_pct": round((processed_records / max(total_records, 1)) * 100.0, 2),
            "completed_record_ids": sorted(set(completed_record_ids)),
            "output_file": str(output_file),
            "accumulated_stats": accumulated_stats or {},
            "interruptions_occurred": int(interruptions_occurred),
            "lost_chunks": int(lost_chunks),
            "recovery_attempts": int(recovery_attempts),
            "elapsed_seconds": round(float(elapsed_seconds), 4),
            "recovery_seconds": round(float(recovery_seconds), 4),
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        envelope = {
            "sha256": compute_payload_sha256(payload),
            "payload": payload,
        }

        primary = self.latest_path(job_id)
        backup = self.backup_path(job_id)
        # Rotate existing valid primary checkpoint into backup before replacing.
        if primary.exists():
            try:
                existing = json.loads(primary.read_text(encoding="utf-8"))
                ok, _ = verify_checkpoint_integrity(existing)
                if ok:
                    shutil.copy2(primary, backup)
            except Exception:
                # Keep prior valid backup untouched if primary is already corrupt
                pass

        _atomic_write_json(primary, envelope)

        # Save lightweight versioned snapshot for auditability
        snap_path = self.job_dir(job_id) / f"chunk_{int(next_chunk_index):04d}.ckpt.json"
        _atomic_write_json(snap_path, envelope)
        return primary

    def load_latest_valid(
        self, job_id: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Path], List[str]]:
        """Load the latest valid checkpoint, falling back to backup and snapshots if needed.

        Returns ``(payload_or_none, source_path_or_none, diagnostics_list)``.
        """
        diagnostics: List[str] = []
        jdir = self.job_dir(job_id)
        candidates: List[Path] = [self.latest_path(job_id), self.backup_path(job_id)]
        snapshots = sorted(jdir.glob("chunk_*.ckpt.json"), reverse=True)
        candidates.extend(snapshots)

        seen = set()
        for path in candidates:
            if path in seen or not path.exists():
                continue
            seen.add(path)
            try:
                envelope = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                diagnostics.append(f"Corrupt/unreadable {path.name}: {exc}")
                continue
            ok, reason = verify_checkpoint_integrity(envelope)
            if ok:
                diagnostics.append(f"Loaded valid checkpoint from {path.name}.")
                return envelope["payload"], path, diagnostics
            diagnostics.append(f"Integrity check failed for {path.name}: {reason}")

        return None, None, diagnostics

    def list_job_checkpoints(self, job_id: str) -> List[Dict[str, Any]]:
        """Inspect all checkpoint files stored for a job along with integrity status."""
        jdir = self.job_dir(job_id)
        results: List[Dict[str, Any]] = []
        for path in sorted(jdir.glob("*.ckpt.json*"), reverse=True):
            try:
                env = json.loads(path.read_text(encoding="utf-8"))
                ok, reason = verify_checkpoint_integrity(env)
                payload = env.get("payload", {})
                results.append(
                    {
                        "file": path.name,
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                        "valid": ok,
                        "status": reason,
                        "next_chunk_index": payload.get("next_chunk_index"),
                        "processed_records": payload.get("processed_records"),
                        "progress_pct": payload.get("progress_pct"),
                        "saved_at": payload.get("saved_at"),
                        "sha256_prefix": str(env.get("sha256", ""))[:16],
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "file": path.name,
                        "path": str(path),
                        "size_bytes": path.stat().st_size if path.exists() else 0,
                        "valid": False,
                        "status": f"Parse error: {exc}",
                        "next_chunk_index": None,
                        "processed_records": None,
                        "progress_pct": None,
                        "saved_at": None,
                        "sha256_prefix": "",
                    }
                )
        return results

    def list_jobs_with_checkpoints(self) -> List[str]:
        """List job IDs that currently have checkpoint directories."""
        return sorted(p.name for p in self.base_dir.iterdir() if p.is_dir())

    def export_checkpoint_bytes(self, job_id: str) -> Optional[bytes]:
        """Export latest valid checkpoint envelope as downloadable JSON bytes."""
        payload, path, _ = self.load_latest_valid(job_id)
        if payload is None or path is None:
            return None
        return path.read_bytes()

    def import_checkpoint_bytes(self, job_id: str, raw_bytes: bytes) -> Tuple[bool, str]:
        """Validate and atomically import an externally backed-up checkpoint JSON."""
        try:
            envelope = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return False, f"Invalid JSON upload: {exc}"
        ok, reason = verify_checkpoint_integrity(envelope)
        if not ok:
            return False, f"Imported checkpoint rejected: {reason}"
        payload = envelope["payload"]
        if payload.get("job_id") != job_id:
            payload["job_id"] = job_id
            envelope["sha256"] = compute_payload_sha256(payload)
        _atomic_write_json(self.latest_path(job_id), envelope)
        return True, "Checkpoint validated and restored atomically."

    def clear_job_checkpoints(self, job_id: str) -> None:
        jdir = self.base_dir / "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job_id)
        if jdir.exists():
            shutil.rmtree(jdir)
