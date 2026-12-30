"""Modular storage layer for TerraCompute (SQLite now, PostgreSQL-ready interface).

Environment Variables:
- ``TERRACOMPUTE_DB_URL``: Optional database URL (``sqlite:///path/to/db`` or ``postgresql://...``).
- ``TERRACOMPUTE_DB_PATH``: Optional local SQLite file path (default: ``artifacts/terracompute.db``).

On ephemeral hosts such as Streamlit Community Cloud, set ``TERRACOMPUTE_DB_URL`` to an
external managed PostgreSQL instance once the PostgreSQL adapter is enabled, or export
snapshots regularly via ``export_all_to_json_bytes()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
import csv
import io
import json
import os
import sqlite3
import threading

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "artifacts" / "terracompute.db"


class StorageBackend(ABC):
    """Repository interface shared by SQLite and future PostgreSQL backends."""

    @abstractmethod
    def save_job(self, job: Dict[str, Any]) -> None: ...

    @abstractmethod
    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def list_jobs(self, status: Optional[str] = None) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def update_job_status(
        self, job_id: str, status: str, notes: Optional[str] = None
    ) -> None: ...

    @abstractmethod
    def delete_job(self, job_id: str) -> bool: ...

    @abstractmethod
    def save_scheduling_decision(self, decision: Dict[str, Any]) -> int: ...

    @abstractmethod
    def list_scheduling_decisions(
        self, job_id: Optional[str] = None, strategy: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def save_execution_record(self, record: Dict[str, Any]) -> int: ...

    @abstractmethod
    def list_execution_records(
        self, job_id: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def save_benchmark_run(
        self,
        run_id: str,
        seed: int,
        num_jobs: int,
        num_trials: int,
        summary_rows: List[Dict[str, Any]],
        detail_rows: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None: ...

    @abstractmethod
    def list_benchmark_runs(self) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def get_benchmark_results(
        self, run_id: str
    ) -> Dict[str, Any]: ...

    @abstractmethod
    def export_table_to_csv_bytes(self, table_name: str) -> bytes: ...

    @abstractmethod
    def export_all_to_json_bytes(self) -> bytes: ...


class SQLiteStorageBackend(StorageBackend):
    """Thread-safe SQLite implementation of StorageBackend."""

    ALLOWED_TABLES = (
        "jobs",
        "scheduling_decisions",
        "execution_history",
        "benchmark_runs",
        "benchmark_results",
        "benchmark_details",
    )

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_name TEXT NOT NULL,
                    workload_size_records INTEGER NOT NULL,
                    workload_size_mb REAL NOT NULL,
                    estimated_duration_hours REAL NOT NULL,
                    deadline_hours INTEGER NOT NULL,
                    vcpu_required INTEGER NOT NULL,
                    memory_gb_required REAL NOT NULL,
                    checkpoint_interval_hours REAL NOT NULL DEFAULT 0.5,
                    data_transfer_gb REAL NOT NULL DEFAULT 0.5,
                    status TEXT NOT NULL DEFAULT 'Pending',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS scheduling_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    region TEXT NOT NULL,
                    start_hour INTEGER NOT NULL,
                    checkpoint_interval_hours REAL NOT NULL,
                    pricing_tier TEXT NOT NULL,
                    deadline_feasible INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    base_compute_cost_usd REAL NOT NULL,
                    checkpoint_cost_usd REAL NOT NULL,
                    recovery_cost_usd REAL NOT NULL,
                    storage_cost_usd REAL NOT NULL,
                    transfer_cost_usd REAL NOT NULL,
                    estimated_energy_kwh REAL NOT NULL,
                    estimated_co2e_kg REAL NOT NULL,
                    predicted_interruption_prob REAL NOT NULL,
                    expected_interruptions REAL NOT NULL,
                    expected_lost_work_hours REAL NOT NULL,
                    expected_recovery_time_hours REAL NOT NULL,
                    expected_total_duration_hours REAL NOT NULL,
                    objective_score REAL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS execution_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    strategy TEXT DEFAULT 'TerraCompute',
                    region TEXT DEFAULT 'local-sim',
                    status TEXT NOT NULL,
                    total_records INTEGER NOT NULL,
                    processed_records INTEGER NOT NULL,
                    progress_pct REAL NOT NULL,
                    chunks_completed INTEGER NOT NULL,
                    total_chunks INTEGER NOT NULL,
                    interruptions_occurred INTEGER NOT NULL DEFAULT 0,
                    lost_chunks INTEGER NOT NULL DEFAULT 0,
                    recovery_attempts INTEGER NOT NULL DEFAULT 0,
                    elapsed_seconds REAL NOT NULL,
                    recovery_seconds REAL NOT NULL DEFAULT 0.0,
                    output_file TEXT DEFAULT '',
                    summary_file TEXT DEFAULT '',
                    output_sha256 TEXT DEFAULT '',
                    latest_checkpoint_file TEXT DEFAULT '',
                    duplicate_records_prevented INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT DEFAULT '',
                    metadata_json TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    seed INTEGER NOT NULL,
                    num_jobs INTEGER NOT NULL,
                    num_trials INTEGER NOT NULL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    total_energy_kwh REAL NOT NULL,
                    total_co2e_kg REAL NOT NULL,
                    deadline_success_rate_pct REAL NOT NULL,
                    total_interruptions REAL NOT NULL,
                    total_lost_work_hours REAL NOT NULL,
                    total_recovery_time_hours REAL NOT NULL,
                    recovery_overhead_pct REAL NOT NULL,
                    cost_saving_vs_traditional_pct REAL NOT NULL,
                    co2e_saving_vs_traditional_pct REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES benchmark_runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS benchmark_details (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    job_name TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    region TEXT NOT NULL,
                    start_hour INTEGER NOT NULL,
                    checkpoint_interval_hours REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    energy_kwh REAL NOT NULL,
                    co2e_kg REAL NOT NULL,
                    deadline_met_rate_pct REAL NOT NULL,
                    avg_interruptions REAL NOT NULL,
                    avg_lost_work_hours REAL NOT NULL,
                    avg_recovery_time_hours REAL NOT NULL,
                    recovery_overhead_pct REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES benchmark_runs(run_id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ------------------------------------------------------------------ Jobs
    def save_job(self, job: Dict[str, Any]) -> None:
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, job_name, workload_size_records, workload_size_mb,
                    estimated_duration_hours, deadline_hours, vcpu_required,
                    memory_gb_required, checkpoint_interval_hours, data_transfer_gb,
                    status, created_at, updated_at, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    job_name=excluded.job_name,
                    workload_size_records=excluded.workload_size_records,
                    workload_size_mb=excluded.workload_size_mb,
                    estimated_duration_hours=excluded.estimated_duration_hours,
                    deadline_hours=excluded.deadline_hours,
                    vcpu_required=excluded.vcpu_required,
                    memory_gb_required=excluded.memory_gb_required,
                    checkpoint_interval_hours=excluded.checkpoint_interval_hours,
                    data_transfer_gb=excluded.data_transfer_gb,
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    notes=excluded.notes
                """,
                (
                    job["job_id"],
                    job["job_name"],
                    int(job["workload_size_records"]),
                    float(job["workload_size_mb"]),
                    float(job["estimated_duration_hours"]),
                    int(job["deadline_hours"]),
                    int(job["vcpu_required"]),
                    float(job["memory_gb_required"]),
                    float(job.get("checkpoint_interval_hours", 0.5)),
                    float(job.get("data_transfer_gb", 0.5)),
                    job.get("status", "Pending"),
                    job.get("created_at", now),
                    now,
                    job.get("notes", ""),
                ),
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC, job_id DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC, job_id DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def update_job_status(
        self, job_id: str, status: str, notes: Optional[str] = None
    ) -> None:
        now = self._now_iso()
        with self._connect() as conn:
            if notes is None:
                conn.execute(
                    "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                    (status, now, job_id),
                )
            else:
                conn.execute(
                    "UPDATE jobs SET status = ?, notes = ?, updated_at = ? WHERE job_id = ?",
                    (status, notes, now, job_id),
                )

    def delete_job(self, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            return cur.rowcount > 0

    # ------------------------------------------------- Scheduling Decisions
    def save_scheduling_decision(self, decision: Dict[str, Any]) -> int:
        now = self._now_iso()
        metadata = decision.get("metadata") or {}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scheduling_decisions (
                    job_id, strategy, region, start_hour, checkpoint_interval_hours,
                    pricing_tier, deadline_feasible, estimated_cost_usd,
                    base_compute_cost_usd, checkpoint_cost_usd, recovery_cost_usd,
                    storage_cost_usd, transfer_cost_usd, estimated_energy_kwh,
                    estimated_co2e_kg, predicted_interruption_prob, expected_interruptions,
                    expected_lost_work_hours, expected_recovery_time_hours,
                    expected_total_duration_hours, objective_score, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision["job_id"],
                    decision["strategy"],
                    decision["region"],
                    int(decision["start_hour"]),
                    float(decision["checkpoint_interval_hours"]),
                    decision.get("pricing_tier", "spot"),
                    int(bool(decision.get("deadline_feasible", True))),
                    float(decision["estimated_cost_usd"]),
                    float(decision.get("base_compute_cost_usd", 0.0)),
                    float(decision.get("checkpoint_cost_usd", 0.0)),
                    float(decision.get("recovery_cost_usd", 0.0)),
                    float(decision.get("storage_cost_usd", 0.0)),
                    float(decision.get("transfer_cost_usd", 0.0)),
                    float(decision["estimated_energy_kwh"]),
                    float(decision["estimated_co2e_kg"]),
                    float(decision["predicted_interruption_prob"]),
                    float(decision.get("expected_interruptions", 0.0)),
                    float(decision.get("expected_lost_work_hours", 0.0)),
                    float(decision.get("expected_recovery_time_hours", 0.0)),
                    float(decision.get("expected_total_duration_hours", 0.0)),
                    decision.get("objective_score"),
                    json.dumps(metadata),
                    decision.get("created_at", now),
                ),
            )
            return int(cur.lastrowid)

    def list_scheduling_decisions(
        self, job_id: Optional[str] = None, strategy: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if job_id:
            clauses.append("job_id = ?")
            params.append(job_id)
        if strategy:
            clauses.append("strategy = ?")
            params.append(strategy)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM scheduling_decisions {where} ORDER BY id DESC",
                tuple(params),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["deadline_feasible"] = bool(item["deadline_feasible"])
                item["metadata"] = self._parse_metadata_json(item.get("metadata_json"))
                out.append(item)
            return out

    # ---------------------------------------------------- Execution History
    def save_execution_record(self, record: Dict[str, Any]) -> int:
        now = self._now_iso()
        metadata = record.get("metadata") or {}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO execution_history (
                    job_id, strategy, region, status, total_records, processed_records,
                    progress_pct, chunks_completed, total_chunks, interruptions_occurred,
                    lost_chunks, recovery_attempts, elapsed_seconds, recovery_seconds,
                    output_file, summary_file, output_sha256, latest_checkpoint_file,
                    duplicate_records_prevented, error_message, metadata_json,
                    started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["job_id"],
                    record.get("strategy", "TerraCompute"),
                    record.get("region", "local-sim"),
                    record["status"],
                    int(record.get("total_records", 0)),
                    int(record.get("processed_records", 0)),
                    float(record.get("progress_pct", 0.0)),
                    int(record.get("chunks_completed", 0)),
                    int(record.get("total_chunks", 0)),
                    int(record.get("interruptions_occurred", 0)),
                    int(record.get("lost_chunks", 0)),
                    int(record.get("recovery_attempts", 0)),
                    float(record.get("elapsed_seconds", 0.0)),
                    float(record.get("recovery_seconds", 0.0)),
                    str(record.get("output_file", "")),
                    str(record.get("summary_file", "")),
                    str(record.get("output_sha256", "")),
                    str(record.get("latest_checkpoint_file", "")),
                    int(record.get("duplicate_records_prevented", 0)),
                    str(record.get("error_message", "")),
                    json.dumps(metadata),
                    record.get("started_at", now),
                    record.get("finished_at", now),
                ),
            )
            return int(cur.lastrowid)

    def list_execution_records(
        self, job_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if job_id:
                rows = conn.execute(
                    "SELECT * FROM execution_history WHERE job_id = ? ORDER BY id DESC",
                    (job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM execution_history ORDER BY id DESC"
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["metadata"] = self._parse_metadata_json(item.get("metadata_json"))
                out.append(item)
            return out

    # ----------------------------------------------------------- Benchmarks
    def save_benchmark_run(
        self,
        run_id: str,
        seed: int,
        num_jobs: int,
        num_trials: int,
        summary_rows: List[Dict[str, Any]],
        detail_rows: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_runs (run_id, seed, num_jobs, num_trials, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, int(seed), int(num_jobs), int(num_trials), json.dumps(metadata or {}), now),
            )
            for row in summary_rows:
                conn.execute(
                    """
                    INSERT INTO benchmark_results (
                        run_id, strategy, total_cost_usd, total_energy_kwh, total_co2e_kg,
                        deadline_success_rate_pct, total_interruptions, total_lost_work_hours,
                        total_recovery_time_hours, recovery_overhead_pct,
                        cost_saving_vs_traditional_pct, co2e_saving_vs_traditional_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        row["strategy"],
                        float(row["total_cost_usd"]),
                        float(row["total_energy_kwh"]),
                        float(row["total_co2e_kg"]),
                        float(row["deadline_success_rate_pct"]),
                        float(row["total_interruptions"]),
                        float(row["total_lost_work_hours"]),
                        float(row["total_recovery_time_hours"]),
                        float(row["recovery_overhead_pct"]),
                        float(row.get("cost_saving_vs_traditional_pct", 0.0)),
                        float(row.get("co2e_saving_vs_traditional_pct", 0.0)),
                    ),
                )
            for d in detail_rows:
                conn.execute(
                    """
                    INSERT INTO benchmark_details (
                        run_id, job_id, job_name, strategy, region, start_hour,
                        checkpoint_interval_hours, cost_usd, energy_kwh, co2e_kg,
                        deadline_met_rate_pct, avg_interruptions, avg_lost_work_hours,
                        avg_recovery_time_hours, recovery_overhead_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        d["job_id"],
                        d["job_name"],
                        d["strategy"],
                        d["region"],
                        int(d["start_hour"]),
                        float(d["checkpoint_interval_hours"]),
                        float(d["cost_usd"]),
                        float(d["energy_kwh"]),
                        float(d["co2e_kg"]),
                        float(d["deadline_met_rate_pct"]),
                        float(d["avg_interruptions"]),
                        float(d["avg_lost_work_hours"]),
                        float(d["avg_recovery_time_hours"]),
                        float(d["recovery_overhead_pct"]),
                    ),
                )

    @staticmethod
    def _parse_metadata_json(raw: Any) -> Dict[str, Any]:
        """Safely reconstruct a metadata dictionary from JSON text or dict."""
        if isinstance(raw, dict):
            return dict(raw)
        if not raw or not isinstance(raw, str):
            return {}
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def list_benchmark_runs(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY created_at DESC"
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["metadata"] = self._parse_metadata_json(item.get("metadata_json"))
                out.append(item)
            return out

    def get_benchmark_results(self, run_id: str) -> Dict[str, Any]:
        with self._connect() as conn:
            run_row = conn.execute(
                "SELECT * FROM benchmark_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            run_dict: Optional[Dict[str, Any]] = None
            if run_row is not None:
                run_dict = dict(run_row)
                run_dict["metadata"] = self._parse_metadata_json(run_dict.get("metadata_json"))
            summary = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM benchmark_results WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            ]
            details = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM benchmark_details WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            ]
            return {
                "run": run_dict,
                "summary": summary,
                "details": details,
            }

    # -------------------------------------------------------------- Exports
    def export_table_to_csv_bytes(self, table_name: str) -> bytes:
        if table_name not in self.ALLOWED_TABLES:
            raise ValueError(f"Unsupported table '{table_name}'. Allowed: {self.ALLOWED_TABLES}")
        with self._connect() as conn:
            cursor = conn.execute(f"SELECT * FROM {table_name}")
            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(list(row))
        return buffer.getvalue().encode("utf-8")

    def export_all_to_json_bytes(self) -> bytes:
        snapshot: Dict[str, Any] = {
            "exported_at": self._now_iso(),
            "backend": "sqlite",
            "tables": {},
        }
        with self._connect() as conn:
            for table in self.ALLOWED_TABLES:
                rows = conn.execute(f"SELECT * FROM {table}").fetchall()
                snapshot["tables"][table] = [dict(r) for r in rows]
        return json.dumps(snapshot, indent=2).encode("utf-8")


def create_storage(db_url: Optional[str] = None) -> StorageBackend:
    """Factory that returns the configured storage backend.

    Supports local SQLite (default). Raises an informative error when a
    ``postgresql://`` URL is supplied until the optional PostgreSQL driver
    implementation is attached to ``StorageBackend``.
    """
    resolved = db_url or os.getenv("TERRACOMPUTE_DB_URL")
    if resolved:
        if resolved.startswith("sqlite:///"):
            return SQLiteStorageBackend(resolved.replace("sqlite:///", "", 1))
        if resolved.startswith(("postgresql://", "postgres://")):
            raise NotImplementedError(
                "PostgreSQL backend integration is prepared via the StorageBackend interface, "
                "but this prototype ships with SQLiteStorageBackend enabled by default. "
                "To connect PostgreSQL, install psycopg[binary] and implement a "
                "PostgreSQLStorageBackend subclass matching database.storage.StorageBackend."
            )
        raise ValueError(f"Unsupported TERRACOMPUTE_DB_URL scheme: {resolved}")

    env_path = os.getenv("TERRACOMPUTE_DB_PATH")
    return SQLiteStorageBackend(Path(env_path) if env_path else DEFAULT_DB_PATH)


_DEFAULT_STORAGE: Optional[StorageBackend] = None
_STORAGE_LOCK = threading.Lock()


def get_default_storage() -> StorageBackend:
    """Return a process-wide singleton storage instance."""
    global _DEFAULT_STORAGE
    with _STORAGE_LOCK:
        if _DEFAULT_STORAGE is None:
            _DEFAULT_STORAGE = create_storage()
        return _DEFAULT_STORAGE
