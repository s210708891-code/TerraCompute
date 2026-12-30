"""Real local Python data-processing batch worker with atomic checkpoints & recovery."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd

from database.storage import StorageBackend, get_default_storage
from execution.checkpoint import CheckpointManager
from execution.recovery import (
    InterruptionEvent,
    build_recovery_plan,
    should_inject_interruption,
)
from jobs.manager import JobManager
from jobs.validator import JobSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKLOAD_CSV = PROJECT_ROOT / "data" / "workload_data.csv"
DEFAULT_OUTPUT_DIR = Path(
    os.getenv("TERRACOMPUTE_OUTPUT_DIR", str(PROJECT_ROOT / "artifacts" / "outputs"))
)


@dataclass
class ExecutionReport:
    """Detailed outcome returned after running or resuming a batch job locally."""

    job_id: str
    status: str  # Completed | Failed
    strategy: str
    region: str
    total_records: int
    processed_records: int
    progress_pct: float
    chunks_completed: int
    total_chunks: int
    interruptions_occurred: int
    lost_chunks: int
    recovery_attempts: int
    duplicate_records_prevented: int
    elapsed_seconds: float
    recovery_seconds: float
    throughput_records_per_sec: float
    output_file: str
    summary_file: str
    output_sha256: str
    latest_checkpoint_file: str
    error_message: str
    resumed_from_checkpoint: bool
    started_at: str
    finished_at: str
    summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class BatchWorker:
    """Executes genuine tabular analytics workloads chunk-by-chunk with recovery."""

    def __init__(
        self,
        workload_csv: Path | str = DEFAULT_WORKLOAD_CSV,
        output_dir: Path | str = DEFAULT_OUTPUT_DIR,
        checkpoint_manager: Optional[CheckpointManager] = None,
        storage: Optional[StorageBackend] = None,
    ) -> None:
        self.workload_csv = Path(workload_csv)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_manager = checkpoint_manager or CheckpointManager()
        self.storage = storage or get_default_storage()
        self.job_manager = JobManager(storage=self.storage)

    def _load_job_dataset(self, total_records: int) -> pd.DataFrame:
        """Load base telemetry CSV and deterministically partition/shard to ``total_records``."""
        if not self.workload_csv.exists():
            raise FileNotFoundError(f"Workload dataset not found at {self.workload_csv}.")
        base = pd.read_csv(self.workload_csv)
        if total_records <= len(base):
            df = base.iloc[:total_records].copy()
            df["shard_id"] = 0
            return df.reset_index(drop=True)

        repeats = math.ceil(total_records / len(base))
        parts: List[pd.DataFrame] = []
        for shard in range(repeats):
            part = base.copy()
            part["record_id"] = part["record_id"].astype(str) + f"-S{shard + 1:02d}"
            part["shard_id"] = shard + 1
            parts.append(part)
        combined = pd.concat(parts, ignore_index=True).iloc[:total_records].copy()
        return combined.reset_index(drop=True)

    @staticmethod
    def _process_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
        """Real data-processing step: clean, impute, detect anomalies, compute efficiency."""
        df = chunk_df.copy()

        # 1. Impute missing telemetry values with chunk median (fallback to global realistic constants)
        kwh_median = float(df["kwh_consumed"].median()) if df["kwh_consumed"].notna().any() else 1.5
        temp_median = float(df["temperature_c"].median()) if df["temperature_c"].notna().any() else 22.0
        df["kwh_missing_imputed"] = df["kwh_consumed"].isna().astype(int)
        df["kwh_consumed"] = df["kwh_consumed"].fillna(kwh_median).astype(float)
        df["temperature_c"] = df["temperature_c"].fillna(temp_median).astype(float)

        # 2. Z-score anomaly detection on energy consumption
        mean_kwh = float(df["kwh_consumed"].mean())
        std_kwh = float(df["kwh_consumed"].std(ddof=0))
        if std_kwh > 1e-6:
            z_scores = (df["kwh_consumed"] - mean_kwh) / std_kwh
        else:
            z_scores = pd.Series(0.0, index=df.index)
        df["kwh_zscore"] = z_scores.round(4)
        df["is_anomaly"] = (z_scores.abs() >= 2.2).astype(int)

        # 3. Energy efficiency index & carbon-weighted intensity score
        util_safe = df["utilization_pct"].clip(lower=1.0)
        df["kwh_per_util_pct"] = (df["kwh_consumed"] / util_safe).round(6)
        df["thermal_stress_flag"] = (df["temperature_c"] >= 33.0).astype(int)

        # 4. Compute lightweight deterministic CRC/checksum-like numerical feature
        df["energy_mb_ratio"] = (df["kwh_consumed"] / df["data_size_mb"].clip(lower=0.1)).round(6)
        df["processed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return df

    def run_job(
        self,
        job: JobSpec,
        chunk_size: int = 100,
        checkpoint_every_chunks: int = 1,
        strategy: str = "TerraCompute",
        region: str = "local-sim",
        resume: bool = False,
        interrupt_at_chunk: Optional[int] = None,
        interruption_probability_per_chunk: float = 0.0,
        simulate_chunk_delay_sec: float = 0.0,
        random_seed: int = 42,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> ExecutionReport:
        """Execute a batch job locally with atomic checkpoints and optional interruption/resume."""
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run_t0 = time.perf_counter()
        rng = random.Random(random_seed)

        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job.job_id)
        output_csv = self.output_dir / f"{safe_id}_processed.csv"
        summary_json = self.output_dir / f"{safe_id}_summary.json"

        # Mark job Running in DB right as execution begins (allow override for explicit re-run/resume)
        try:
            self.job_manager.transition_status(job.job_id, "Running", allow_override=True)
        except KeyError:
            # Ensure standalone CLI/test runs still work cleanly
            self.storage.save_job(job.to_dict())
            self.job_manager.transition_status(job.job_id, "Running", allow_override=True)

        total_records = int(job.workload_size_records)
        chunk_size = max(10, int(chunk_size))
        checkpoint_every_chunks = max(1, int(checkpoint_every_chunks))
        df: Optional[pd.DataFrame] = None
        dataset_error: Optional[str] = None
        try:
            df = self._load_job_dataset(job.workload_size_records)
            total_records = len(df)
        except Exception as exc:
            dataset_error = f"Failed to load workload dataset: {exc}"

        total_chunks = math.ceil(total_records / chunk_size) if total_records > 0 else 0

        # Initialize or restore state from latest valid checkpoint
        start_chunk = 0
        completed_ids: set[str] = set()
        interruptions_occurred = 0
        lost_chunks = 0
        recovery_attempts = 0
        prev_elapsed = 0.0
        prev_recovery_sec = 0.0
        resumed_from_checkpoint = False
        latest_ckpt_path_str = ""
        accumulated_stats: Dict[str, Any] = {
            "anomalies_found": 0,
            "missing_imputed": 0,
            "thermal_stress_events": 0,
            "sum_kwh": 0.0,
            "sum_utilization": 0.0,
            "region_counts": {},
            "category_counts": {},
            "interruption_events": [],
        }

        if dataset_error is None:
            if resume:
                rec_t0 = time.perf_counter()
                plan = build_recovery_plan(job.job_id, self.checkpoint_manager)
                if plan.can_resume:
                    resumed_from_checkpoint = True
                    start_chunk = plan.next_chunk_index
                    completed_ids = set(plan.completed_record_ids)
                    if plan.accumulated_stats:
                        accumulated_stats.update(plan.accumulated_stats)
                    interruptions_occurred = plan.interruptions_occurred
                    lost_chunks = plan.lost_chunks
                    recovery_attempts = plan.recovery_attempts + 1
                    prev_elapsed = plan.elapsed_seconds
                    prev_recovery_sec = plan.recovery_seconds + (time.perf_counter() - rec_t0)
                    latest_ckpt_path_str = plan.checkpoint_path
                    if progress_callback:
                        progress_callback(
                            start_chunk / max(total_chunks, 1),
                            f"Resumed from valid checkpoint at chunk {start_chunk}/{total_chunks} "
                            f"({len(completed_ids)} records already committed).",
                        )
            else:
                # Fresh execution resets prior job checkpoints and output CSV
                self.checkpoint_manager.clear_job_checkpoints(job.job_id)
                if output_csv.exists():
                    output_csv.unlink()
                if summary_json.exists():
                    summary_json.unlink()

        # Track uncommitted chunks since last checkpoint to quantify exact lost work
        uncommitted_chunks = 0
        last_committed_chunk = start_chunk
        duplicate_prevented = 0
        error_message = ""
        status = "Completed"
        interrupted_once = False

        # Buffer chunks processed since last checkpoint before flushing atomically
        # (so simulated failure genuinely loses only uncommitted work!)
        pending_frames: List[pd.DataFrame] = []
        pending_ids: List[str] = []
        pending_stats = {
            "anomalies_found": 0,
            "missing_imputed": 0,
            "thermal_stress_events": 0,
            "sum_kwh": 0.0,
            "sum_utilization": 0.0,
            "region_counts": {},
            "category_counts": {},
        }

        def _flush_pending_to_disk_and_checkpoint(next_chunk_idx: int) -> Path:
            nonlocal uncommitted_chunks, last_committed_chunk, duplicate_prevented, latest_ckpt_path_str
            if pending_frames:
                batch_df = pd.concat(pending_frames, ignore_index=True)
                # Deduplicate against already committed IDs AND within batch
                before_n = len(batch_df)
                batch_df = batch_df[~batch_df["record_id"].astype(str).isin(completed_ids)]
                batch_df = batch_df.drop_duplicates(subset=["record_id"], keep="first")
                duplicate_prevented += before_n - len(batch_df)

                if not batch_df.empty:
                    write_header = not output_csv.exists()
                    batch_df.to_csv(output_csv, mode="a", header=write_header, index=False)
                    completed_ids.update(batch_df["record_id"].astype(str).tolist())

                # Merge pending stats into committed stats
                accumulated_stats["anomalies_found"] += pending_stats["anomalies_found"]
                accumulated_stats["missing_imputed"] += pending_stats["missing_imputed"]
                accumulated_stats["thermal_stress_events"] += pending_stats["thermal_stress_events"]
                accumulated_stats["sum_kwh"] += pending_stats["sum_kwh"]
                accumulated_stats["sum_utilization"] += pending_stats["sum_utilization"]
                for k, v in pending_stats["region_counts"].items():
                    accumulated_stats["region_counts"][k] = accumulated_stats["region_counts"].get(k, 0) + v
                for k, v in pending_stats["category_counts"].items():
                    accumulated_stats["category_counts"][k] = accumulated_stats["category_counts"].get(k, 0) + v

                pending_frames.clear()
                pending_ids.clear()
                for key in ("anomalies_found", "missing_imputed", "thermal_stress_events"):
                    pending_stats[key] = 0
                pending_stats["sum_kwh"] = 0.0
                pending_stats["sum_utilization"] = 0.0
                pending_stats["region_counts"] = {}
                pending_stats["category_counts"] = {}

            elapsed_total = prev_elapsed + (time.perf_counter() - run_t0)
            ckpt_path = self.checkpoint_manager.save_checkpoint(
                job_id=job.job_id,
                next_chunk_index=next_chunk_idx,
                total_chunks=total_chunks,
                total_records=total_records,
                processed_records=len(completed_ids),
                completed_record_ids=list(completed_ids),
                output_file=str(output_csv),
                accumulated_stats=accumulated_stats,
                interruptions_occurred=interruptions_occurred,
                lost_chunks=lost_chunks,
                recovery_attempts=recovery_attempts,
                elapsed_seconds=elapsed_total,
                recovery_seconds=prev_recovery_sec,
            )
            latest_ckpt_path_str = str(ckpt_path)
            last_committed_chunk = next_chunk_idx
            uncommitted_chunks = 0
            return ckpt_path

        try:
            if dataset_error is not None or df is None:
                raise RuntimeError(dataset_error or "Workload dataset could not be loaded.")
            for chunk_idx in range(start_chunk, total_chunks):
                reason = should_inject_interruption(
                    chunk_index=chunk_idx,
                    interrupt_at_chunk=interrupt_at_chunk,
                    interruption_probability_per_chunk=interruption_probability_per_chunk,
                    already_interrupted_once=interrupted_once,
                    rng=rng,
                )
                if reason is not None:
                    interrupted_once = True
                    interruptions_occurred += 1
                    lost_chunks += uncommitted_chunks
                    event = InterruptionEvent(
                        job_id=job.job_id,
                        chunk_index=chunk_idx,
                        reason=reason,
                        lost_uncommitted_chunks=uncommitted_chunks,
                        last_valid_chunk=last_committed_chunk,
                    )
                    accumulated_stats.setdefault("interruption_events", []).append(event.to_dict())

                    # Save interruption telemetry WITHOUT advancing next_chunk_index past last_committed_chunk!
                    elapsed_total = prev_elapsed + (time.perf_counter() - run_t0)
                    ckpt_path = self.checkpoint_manager.save_checkpoint(
                        job_id=job.job_id,
                        next_chunk_index=last_committed_chunk,
                        total_chunks=total_chunks,
                        total_records=total_records,
                        processed_records=len(completed_ids),
                        completed_record_ids=list(completed_ids),
                        output_file=str(output_csv),
                        accumulated_stats=accumulated_stats,
                        interruptions_occurred=interruptions_occurred,
                        lost_chunks=lost_chunks,
                        recovery_attempts=recovery_attempts,
                        elapsed_seconds=elapsed_total,
                        recovery_seconds=prev_recovery_sec,
                    )
                    latest_ckpt_path_str = str(ckpt_path)
                    status = "Failed"
                    error_message = (
                        f"{reason} Discarded {uncommitted_chunks} uncommitted chunk(s); "
                        f"safe to resume from chunk #{last_committed_chunk}."
                    )
                    break

                start_row = chunk_idx * chunk_size
                end_row = min(total_records, start_row + chunk_size)
                raw_chunk = df.iloc[start_row:end_row]

                # Skip records already processed (prevents duplicate work on resume)
                already_mask = raw_chunk["record_id"].astype(str).isin(completed_ids)
                if already_mask.any():
                    duplicate_prevented += int(already_mask.sum())
                    raw_chunk = raw_chunk[~already_mask]

                if not raw_chunk.empty:
                    processed_chunk = self._process_chunk(raw_chunk)
                    pending_frames.append(processed_chunk)
                    pending_ids.extend(processed_chunk["record_id"].astype(str).tolist())
                    pending_stats["anomalies_found"] += int(processed_chunk["is_anomaly"].sum())
                    pending_stats["missing_imputed"] += int(processed_chunk["kwh_missing_imputed"].sum())
                    pending_stats["thermal_stress_events"] += int(processed_chunk["thermal_stress_flag"].sum())
                    pending_stats["sum_kwh"] += float(processed_chunk["kwh_consumed"].sum())
                    pending_stats["sum_utilization"] += float(processed_chunk["utilization_pct"].sum())
                    for k, v in processed_chunk["region"].value_counts().to_dict().items():
                        pending_stats["region_counts"][str(k)] = pending_stats["region_counts"].get(str(k), 0) + int(v)
                    for k, v in processed_chunk["job_category"].value_counts().to_dict().items():
                        pending_stats["category_counts"][str(k)] = pending_stats["category_counts"].get(str(k), 0) + int(v)

                uncommitted_chunks += 1
                if simulate_chunk_delay_sec > 0:
                    time.sleep(simulate_chunk_delay_sec)

                is_last = chunk_idx == total_chunks - 1
                if uncommitted_chunks >= checkpoint_every_chunks or is_last:
                    _flush_pending_to_disk_and_checkpoint(next_chunk_idx=chunk_idx + 1)

                if progress_callback:
                    pct = (chunk_idx + 1) / max(total_chunks, 1)
                    progress_callback(
                        pct,
                        f"Processed chunk {chunk_idx + 1}/{total_chunks} "
                        f"({len(completed_ids)}/{total_records} records committed).",
                    )
        except Exception as exc:
            status = "Failed"
            error_message = f"Unexpected worker error: {exc}"

        elapsed_total = round(prev_elapsed + (time.perf_counter() - run_t0), 4)
        processed_count = len(completed_ids)
        if status == "Completed" and (processed_count != total_records or not output_csv.exists()):
            status = "Failed"
            error_message = (
                f"Execution verification failed: committed {processed_count}/{total_records} records "
                f"(output_exists={output_csv.exists()})."
            )
        progress_pct = round((processed_count / max(total_records, 1)) * 100.0, 2)
        throughput = round(processed_count / max(elapsed_total, 1e-4), 2)

        # Build summary artifact
        summary_data: Dict[str, Any] = {
            "job_id": job.job_id,
            "job_name": job.job_name,
            "status": status,
            "strategy": strategy,
            "region": region,
            "total_records": total_records,
            "processed_records": processed_count,
            "progress_pct": progress_pct,
            "anomalies_found": int(accumulated_stats["anomalies_found"]),
            "missing_values_imputed": int(accumulated_stats["missing_imputed"]),
            "thermal_stress_events": int(accumulated_stats["thermal_stress_events"]),
            "total_kwh_analyzed": round(float(accumulated_stats["sum_kwh"]), 4),
            "avg_utilization_pct": round(
                float(accumulated_stats["sum_utilization"]) / max(processed_count, 1), 2
            ),
            "region_counts": accumulated_stats["region_counts"],
            "category_counts": accumulated_stats["category_counts"],
            "interruptions_occurred": interruptions_occurred,
            "lost_chunks": lost_chunks,
            "recovery_attempts": recovery_attempts,
            "duplicate_records_prevented": duplicate_prevented,
            "elapsed_seconds": elapsed_total,
            "recovery_seconds": round(prev_recovery_sec, 4),
            "data_source": "SIMULATED_TELEMETRY_PROCESSED_LOCALLY",
            "interruption_events": accumulated_stats.get("interruption_events", []),
        }
        summary_json.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
        out_sha256 = _sha256_file(output_csv)

        finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.job_manager.transition_status(
            job.job_id,
            status,
            notes=error_message if status == "Failed" else f"Completed locally ({processed_count} records).",
            allow_override=True,
        )

        self.storage.save_execution_record(
            {
                "job_id": job.job_id,
                "strategy": strategy,
                "region": region,
                "status": status,
                "total_records": total_records,
                "processed_records": processed_count,
                "progress_pct": progress_pct,
                "chunks_completed": last_committed_chunk,
                "total_chunks": total_chunks,
                "interruptions_occurred": interruptions_occurred,
                "lost_chunks": lost_chunks,
                "recovery_attempts": recovery_attempts,
                "elapsed_seconds": elapsed_total,
                "recovery_seconds": round(prev_recovery_sec, 4),
                "output_file": str(output_csv) if output_csv.exists() else "",
                "summary_file": str(summary_json),
                "output_sha256": out_sha256,
                "latest_checkpoint_file": latest_ckpt_path_str,
                "duplicate_records_prevented": duplicate_prevented,
                "error_message": error_message,
                "metadata": summary_data,
                "started_at": started_at,
                "finished_at": finished_at,
            }
        )

        return ExecutionReport(
            job_id=job.job_id,
            status=status,
            strategy=strategy,
            region=region,
            total_records=total_records,
            processed_records=processed_count,
            progress_pct=progress_pct,
            chunks_completed=last_committed_chunk,
            total_chunks=total_chunks,
            interruptions_occurred=interruptions_occurred,
            lost_chunks=lost_chunks,
            recovery_attempts=recovery_attempts,
            duplicate_records_prevented=duplicate_prevented,
            elapsed_seconds=elapsed_total,
            recovery_seconds=round(prev_recovery_sec, 4),
            throughput_records_per_sec=throughput,
            output_file=str(output_csv) if output_csv.exists() else "",
            summary_file=str(summary_json),
            output_sha256=out_sha256,
            latest_checkpoint_file=latest_ckpt_path_str,
            error_message=error_message,
            resumed_from_checkpoint=resumed_from_checkpoint,
            started_at=started_at,
            finished_at=finished_at,
            summary=summary_data,
        )
