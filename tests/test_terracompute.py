"""Automated verification suite for TerraCompute."""

from __future__ import annotations

from pathlib import Path
import math
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from carbon.calculator import estimate_job_metrics, load_regions_data
from data.real_data import (
    AZURE_RETAIL_PRICES_URL,
    ELECTRICITYMAPS_API_URL,
    GRID_ZONE_MAPPINGS,
    UK_CARBON_INTENSITY_URL,
    UK_LONDON_REGIONAL_URL,
    detect_regional_availability_disparity,
    extract_dataset_provenance_metadata,
    fetch_aws_ec2_ondemand_price,
    fetch_azure_vm_prices,
    fetch_cross_cloud_carbon_comparison,
    fetch_cross_cloud_pricing_comparison,
    fetch_electricity_maps_carbon_intensity,
    fetch_real_regional_data,
    fetch_uk_carbon_intensity_24h,
    fetch_uk_london_carbon_intensity,
    validate_aws_pricing_result,
    validate_azure_pricing_result,
    validate_carbon_observation,
)
from data.reliability import (
    AWS_SPOT_ADVISOR_URL,
    AZURE_STATUS_RSS_URL,
    PROVIDER_SLA_DOCS,
    fetch_cloud_reliability_bundle,
    parse_rss_status_feed,
    parse_rss_timestamp_utc,
)
from database.storage import SQLiteStorageBackend
from evaluation.benchmark import (
    attach_provenance_to_export_df,
    format_benchmark_report,
    main as benchmark_cli_main,
    run_benchmark,
)
from execution.checkpoint import CheckpointManager
from execution.recovery import build_recovery_plan, simulate_checkpoint_corruption
from execution.worker import BatchWorker
from jobs.manager import JobManager
from jobs.submit import submit_job
from jobs.validator import JobSpec, validate_job_spec
from ml.predict import predict_single, score_region_slots
from ml.train import train_and_save_model
from scheduler.carbon_only import schedule_carbon_only
from scheduler.cost_only import schedule_cost_only
from scheduler.explain import (
    build_comparison_explanation_df,
    explain_benchmark_summary,
    explain_decision,
    explain_four_strategy_comparison,
)
from scheduler.optimizer import (
    OptimizerWeights,
    schedule_batch_jointly,
    schedule_terracompute,
)
from scheduler.traditional import schedule_traditional


@pytest.fixture(scope="session")
def regions_df() -> pd.DataFrame:
    return load_regions_data()


@pytest.fixture
def tmp_storage(tmp_path: Path) -> SQLiteStorageBackend:
    return SQLiteStorageBackend(tmp_path / "test_terracompute.db")


def test_job_validation_and_lifecycle(tmp_storage: SQLiteStorageBackend, regions_df: pd.DataFrame) -> None:
    # Reject invalid deadline < duration and empty name
    bad = validate_job_spec(
        job_name="",
        workload_size_records=5,
        workload_size_mb=0,
        estimated_duration_hours=4.0,
        deadline_hours=2,
        vcpu_required=0,
        memory_gb_required=0.5,
        regions_df=regions_df,
    )
    assert not bad.is_valid
    assert len(bad.errors) >= 4

    # Submit valid job
    job, res = submit_job(
        job_name="Valid ETL Job",
        workload_size_records=300,
        estimated_duration_hours=2.0,
        deadline_hours=10,
        vcpu_required=8,
        memory_gb_required=16.0,
        regions_df=regions_df,
        storage=tmp_storage,
    )
    assert res.is_valid and job is not None
    assert job.job_id.startswith("TC-")
    assert job.status == "Pending"

    mgr = JobManager(tmp_storage)
    assert mgr.transition_status(job.job_id, "Running").status == "Running"
    assert mgr.transition_status(job.job_id, "Completed").status == "Completed"
    with pytest.raises(ValueError):
        mgr.transition_status(job.job_id, "Pending")


def test_carbon_calculator_no_double_counting(regions_df: pd.DataFrame) -> None:
    row = regions_df.iloc[0]
    bd = estimate_job_metrics(
        region_row=row,
        vcpu_required=16,
        memory_gb_required=32.0,
        duration_hours=3.0,
        workload_size_mb=1024.0,
        data_transfer_gb=2.5,
        checkpoint_interval_hours=0.5,
        pricing_tier="spot",
        interruption_prob_hr=0.18,
    )
    assert math.isclose(
        bd.total_effective_hours,
        bd.base_compute_time_hours + bd.checkpoint_time_hours + bd.total_recovery_time_hours,
        abs_tol=1e-4,
    )
    assert math.isclose(
        bd.total_energy_kwh,
        bd.base_energy_kwh + bd.checkpoint_energy_kwh + bd.recovery_energy_kwh,
        abs_tol=1e-4,
    )
    assert math.isclose(
        bd.total_co2e_kg,
        bd.base_co2e_kg + bd.checkpoint_co2e_kg + bd.recovery_co2e_kg,
        abs_tol=1e-4,
    )
    assert math.isclose(
        bd.total_cost_usd,
        bd.base_compute_cost_usd
        + bd.checkpoint_cost_usd
        + bd.recovery_cost_usd
        + bd.storage_cost_usd
        + bd.transfer_cost_usd,
        abs_tol=1e-4,
    )


def test_ml_training_and_prediction(tmp_path: Path, regions_df: pd.DataFrame) -> None:
    model_path = tmp_path / "rf.joblib"
    metrics_path = tmp_path / "metrics.json"
    _, report = train_and_save_model(
        n_samples=800, seed=42, model_path=model_path, metrics_path=metrics_path
    )
    assert report["data_type"] == "SYNTHETIC_HISTORICAL_DATA"
    sm = report["selected_metrics"]
    for key in ("precision", "recall", "f1_score", "roc_auc", "brier_score", "ece"):
        assert 0.0 <= sm[key] <= 1.0
    assert sm["roc_auc"] > 0.65

    pred = predict_single(
        region="us-east-1-sim",
        hour_of_day=15,
        day_of_week=2,
        spot_to_ondemand_ratio=0.55,
        price_volatility_index=0.40,
        demand_level=0.80,
        carbon_intensity_gco2_per_kwh=380.0,
        vcpu_requested=16,
        memory_gb_requested=32.0,
        duration_hours=2.5,
        hist_interruption_rate=0.18,
        availability_score=0.94,
        model_path=model_path,
    )
    assert 0.0 < pred["hourly_interruption_prob"] < 1.0
    assert pred["job_interruption_prob"] >= pred["hourly_interruption_prob"]
    assert pred["prediction_source"] == "SYNTHETIC_RF_MODEL"

    scored = score_region_slots(regions_df, 8, 16.0, 2.0, model_path=model_path)
    assert "predicted_interruption_prob_hr" in scored.columns
    assert len(scored) == len(regions_df)


def test_all_four_schedulers_and_batch_packing(regions_df: pd.DataFrame) -> None:
    job = JobSpec(
        job_id="TC-TEST-001",
        job_name="Scheduler Verification Job",
        workload_size_records=500,
        workload_size_mb=800.0,
        estimated_duration_hours=2.0,
        deadline_hours=16,
        vcpu_required=8,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.5,
    )
    scored = score_region_slots(regions_df, 8, 16.0, 2.0)
    d_trad = schedule_traditional(job, scored)
    d_cost = schedule_cost_only(job, scored)
    d_carb = schedule_carbon_only(job, scored)
    d_tc = schedule_terracompute(
        job,
        scored,
        weights=OptimizerWeights(cost=0.35, carbon=0.35, risk=0.20, recovery=0.10),
    )

    assert d_trad.pricing_tier == "on_demand" and d_trad.start_hour == 0
    assert d_cost.pricing_tier == "spot"
    assert d_carb.region == "eu-north-1-sim"
    assert d_tc.deadline_feasible
    assert d_tc.objective_score is not None

    # Joint multi-job packing
    job2 = JobSpec(
        job_id="TC-TEST-002",
        job_name="Second Packed Job",
        workload_size_records=400,
        workload_size_mb=500.0,
        estimated_duration_hours=1.5,
        deadline_hours=12,
        vcpu_required=16,
        memory_gb_required=32.0,
    )
    packed = schedule_batch_jointly([job, job2], regions_df)
    assert len(packed) == 2


def test_worker_atomic_checkpoint_corruption_fallback_and_dedup_resume(
    tmp_path: Path, tmp_storage: SQLiteStorageBackend
) -> None:
    ckpt_mgr = CheckpointManager(tmp_path / "ckpts")
    worker = BatchWorker(
        output_dir=tmp_path / "outs",
        checkpoint_manager=ckpt_mgr,
        storage=tmp_storage,
    )
    job = JobSpec(
        job_id="TC-REC-001",
        job_name="Recovery Proof Job",
        workload_size_records=450,
        workload_size_mb=120.0,
        estimated_duration_hours=1.0,
        deadline_hours=6,
        vcpu_required=4,
        memory_gb_required=8.0,
    )
    tmp_storage.save_job(job.to_dict())

    # 1. Run with controlled interruption at chunk 3 (chunk_size=100 -> 5 chunks total)
    r1 = worker.run_job(
        job=job,
        chunk_size=100,
        checkpoint_every_chunks=1,
        interrupt_at_chunk=3,
    )
    assert r1.status == "Failed"
    assert r1.interruptions_occurred == 1
    assert r1.processed_records == 300

    # 2. Corrupt primary checkpoint and verify fallback to backup/snapshot
    ok, _ = simulate_checkpoint_corruption(job.job_id, ckpt_mgr)
    assert ok
    plan = build_recovery_plan(job.job_id, ckpt_mgr)
    assert plan.can_resume
    assert plan.next_chunk_index == 3
    assert any("failed" in d.lower() or "corrupt" in d.lower() for d in plan.diagnostics)

    # 3. Resume and confirm zero duplicates in final CSV output
    r2 = worker.run_job(job=job, chunk_size=100, checkpoint_every_chunks=1, resume=True)
    assert r2.status == "Completed"
    assert r2.resumed_from_checkpoint
    out_df = pd.read_csv(r2.output_file)
    assert len(out_df) == 450
    assert out_df["record_id"].nunique() == 450


def test_benchmark_and_exports(tmp_storage: SQLiteStorageBackend, regions_df: pd.DataFrame) -> None:
    res = run_benchmark(
        regions_df=regions_df,
        num_jobs=4,
        num_trials=5,
        seed=7,
        persist_to_storage=True,
        storage=tmp_storage,
    )
    assert len(res.summary_rows) == 4
    runs = tmp_storage.list_benchmark_runs()
    assert len(runs) == 1 and runs[0]["run_id"] == res.run_id
    csv_bytes = tmp_storage.export_table_to_csv_bytes("benchmark_results")
    assert b"TerraCompute" in csv_bytes
    json_bytes = tmp_storage.export_all_to_json_bytes()
    assert b"benchmark_runs" in json_bytes


def test_benchmark_cli_entrypoint_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = benchmark_cli_main(["--jobs", "4", "--trials", "3", "--seed", "11", "--no-save"])
    captured = capsys.readouterr()
    assert rc == 0
    for token in (
        "Traditional",
        "Cost-Only",
        "Carbon-Only",
        "TerraCompute",
        "SYNTHETIC_RF_MODEL",
        "SIMULATED",
        "Rec Overhead (%)",
    ):
        assert token in captured.out

    # Missing regions CSV returns non-zero with a clear stderr message
    missing = tmp_path / "does_not_exist.csv"
    rc_missing = benchmark_cli_main(["--regions-csv", str(missing), "--no-save"])
    err_captured = capsys.readouterr()
    assert rc_missing == 1
    assert "not found" in err_captured.err.lower()

    # Empty CSV returns non-zero cleanly
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    rc_empty = benchmark_cli_main(["--regions-csv", str(empty_csv), "--no-save"])
    err_empty = capsys.readouterr()
    assert rc_empty == 1
    assert "failed to load" in err_empty.err.lower()

    # Invalid --jobs raises argparse SystemExit(2)
    with pytest.raises(SystemExit) as exc_info:
        benchmark_cli_main(["--jobs", "0"])
    assert exc_info.value.code == 2


def test_job_status_sync_success_failure_persistence_and_manual_guards(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sync_test.db"
    storage = SQLiteStorageBackend(db_path)
    manager = JobManager(storage)
    ckpt_mgr = CheckpointManager(tmp_path / "ckpts")
    worker = BatchWorker(
        output_dir=tmp_path / "outs",
        checkpoint_manager=ckpt_mgr,
        storage=storage,
    )

    # 1. Submit job -> starts Pending
    job, res = submit_job(
        job_name="Status Sync Success Job",
        workload_size_records=250,
        estimated_duration_hours=1.0,
        deadline_hours=6,
        vcpu_required=4,
        memory_gb_required=8.0,
        storage=storage,
    )
    assert res.is_valid and job is not None
    assert manager.get_job(job.job_id).status == "Pending"

    # Verify Running status is written to SQLite while execution is active
    observed_mid_run_statuses = []

    def _check_running(_pct: float, _msg: str) -> None:
        observed_mid_run_statuses.append(manager.get_job(job.job_id).status)

    report = worker.run_job(
        job=job,
        chunk_size=100,
        checkpoint_every_chunks=1,
        progress_callback=_check_running,
    )
    assert report.status == "Completed"
    assert report.processed_records == 250
    assert Path(report.output_file).exists()
    assert observed_mid_run_statuses and all(s == "Running" for s in observed_mid_run_statuses)

    # Simulate app restart / fresh SQLite connection
    reloaded_manager = JobManager(SQLiteStorageBackend(db_path))
    reloaded_job = reloaded_manager.get_job(job.job_id)
    assert reloaded_job is not None and reloaded_job.status == "Completed"

    # Manual UI controls cannot revert Completed back to Pending or mark Pending as Completed
    assert reloaded_manager.allowed_manual_targets("Completed") == []
    assert "Completed" not in reloaded_manager.allowed_manual_targets("Pending")
    assert "Completed" not in reloaded_manager.allowed_manual_targets("Failed")
    assert "Completed" not in reloaded_manager.allowed_manual_targets("Running")
    with pytest.raises(ValueError):
        reloaded_manager.transition_status(job.job_id, "Pending", allow_override=False)

    # 2. Genuine execution failure (missing workload CSV) must persist Failed in SQLite
    fail_job, fail_res = submit_job(
        job_name="Status Sync Failure Job",
        workload_size_records=100,
        estimated_duration_hours=1.0,
        deadline_hours=6,
        vcpu_required=4,
        memory_gb_required=8.0,
        storage=storage,
    )
    assert fail_res.is_valid and fail_job is not None
    with pytest.raises(ValueError):
        manager.transition_status(fail_job.job_id, "Completed", allow_override=False)

    broken_worker = BatchWorker(
        workload_csv=tmp_path / "missing_workload.csv",
        output_dir=tmp_path / "outs",
        checkpoint_manager=ckpt_mgr,
        storage=storage,
    )
    fail_report = broken_worker.run_job(job=fail_job, chunk_size=50)
    assert fail_report.status == "Failed"
    assert reloaded_manager.get_job(fail_job.job_id).status == "Failed"
    # Failed job may be safely re-queued to Pending via manual action
    assert reloaded_manager.allowed_manual_targets("Failed") == ["Pending"]
    assert reloaded_manager.transition_status(fail_job.job_id, "Pending").status == "Pending"


class _FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        return self._payload


def test_real_data_valid_hybrid_and_scheduler_benchmark_compat(tmp_path: Path) -> None:
    def fake_get(url: str, params=None, headers=None, timeout=None):
        if url.startswith(AZURE_RETAIL_PRICES_URL):
            return _FakeResponse(
                200,
                {
                    "Items": [
                        {
                            "productName": "Virtual Machines Dsv5 Series",
                            "skuName": "Standard_D4s_v5",
                            "unitOfMeasure": "1 Hour",
                            "retailPrice": 0.20,
                            "currencyCode": "USD",
                            "effectiveStartDate": "2026-01-01T00:00:00Z",
                        },
                        {
                            "productName": "Virtual Machines Dsv5 Series",
                            "skuName": "Standard_D4s_v5 Spot",
                            "unitOfMeasure": "1 Hour",
                            "retailPrice": 0.04,
                            "currencyCode": "USD",
                            "effectiveStartDate": "2026-06-01T00:00:00Z",
                        },
                        # Windows row must be ignored
                        {
                            "productName": "Virtual Machines Dsv5 Series Windows",
                            "skuName": "Standard_D4s_v5",
                            "unitOfMeasure": "1 Hour",
                            "retailPrice": 0.40,
                            "currencyCode": "USD",
                        },
                    ]
                },
            )
        if url.startswith(UK_CARBON_INTENSITY_URL):
            return _FakeResponse(
                200,
                {
                    "data": [
                        {
                            "from": f"2026-12-29T{h // 2:02d}:{(h % 2) * 30:02d}Z",
                            "intensity": {"actual": 40.0 + (h % 6) * 5.0, "forecast": 50.0},
                        }
                        for h in range(48)
                    ]
                },
            )
        if url.startswith(ELECTRICITYMAPS_API_URL):
            assert headers and headers.get("auth-token") == "test-key"
            return _FakeResponse(
                200,
                {"carbonIntensity": 120.5, "datetime": "2026-12-29T16:00:00Z", "isEstimated": False},
            )
        return _FakeResponse(404, {})

    bundle = fetch_real_regional_data(
        include_uk_region=True,
        save_cache=False,
        electricity_maps_api_key="test-key",
        http_get=fake_get,
    )
    assert bundle.mode == "REAL_HYBRID"
    assert not bundle.warnings
    assert set(bundle.df["pricing_source"]) == {"REAL"}
    assert set(bundle.df["carbon_source"]) == {"REAL"}
    assert set(bundle.df["interruption_source"]) == {"SIMULATED"}
    assert set(bundle.df["capacity_source"]) == {"SIMULATED"}
    assert set(bundle.df["data_source"]) == {"REAL_PRICING_AND_CARBON_HYBRID"}
    # Memory is bundled in Azure VM pricing so memory_price_per_gb_hr == 0.0 (no double-counting)
    assert (bundle.df["memory_price_per_gb_hr"] == 0.0).all()
    assert math.isclose(float(bundle.df["on_demand_price_per_vcpu_hr"].iloc[0]), 0.05, abs_tol=1e-6)
    assert math.isclose(float(bundle.df["spot_price_per_vcpu_hr"].iloc[0]), 0.01, abs_tol=1e-6)

    # All 4 schedulers + benchmark must work seamlessly on hybrid real/simulated schema
    job = JobSpec(
        job_id="TC-REAL-001",
        job_name="Hybrid Real-Data Job",
        workload_size_records=400,
        workload_size_mb=500.0,
        estimated_duration_hours=2.0,
        deadline_hours=14,
        vcpu_required=8,
        memory_gb_required=16.0,
    )
    scored = score_region_slots(bundle.df, 8, 16.0, 2.0)
    for fn in (schedule_traditional, schedule_cost_only, schedule_carbon_only, schedule_terracompute):
        dec = fn(job, scored)
        assert dec.estimated_cost_usd > 0.0

    bm = run_benchmark(regions_df=bundle.df, num_jobs=3, num_trials=3, seed=5, persist_to_storage=False)
    assert len(bm.summary_rows) == 4


def test_real_data_simulated_fallback_warns_explicitly() -> None:
    def failing_get(url: str, params=None, headers=None, timeout=None):
        raise ConnectionError("network unreachable")

    bundle = fetch_real_regional_data(
        include_uk_region=True,
        save_cache=False,
        electricity_maps_api_key="",
        http_get=failing_get,
        allow_simulated_fallback=True,
    )
    assert bundle.mode == "SIMULATED_FALLBACK"
    assert len(bundle.warnings) >= 4
    assert all("SIMULATED" in w for w in bundle.warnings)
    assert set(bundle.df["pricing_source"]) == {"SIMULATED"}
    assert set(bundle.df["carbon_source"]) == {"SIMULATED"}
    assert all(bundle.df["pricing_fallback_reason"].str.contains("UNAVAILABLE"))
    assert all(bundle.df["carbon_fallback_reason"].str.contains("UNAVAILABLE"))


def test_real_data_unavailable_apis_and_missing_values() -> None:
    # Missing API key returns UNAVAILABLE
    em_no_key = fetch_electricity_maps_carbon_intensity("SE-SE3", api_key="")
    assert em_no_key.status == "UNAVAILABLE"
    assert "ELECTRICITYMAPS_API_KEY" in em_no_key.error

    # Malformed / missing / negative / non-USD Azure prices return UNAVAILABLE
    az_bad = fetch_azure_vm_prices(
        "eastus",
        http_get=lambda *a, **k: _FakeResponse(
            200,
            {"Items": [{"skuName": "Standard_D4s_v5", "unitOfMeasure": "1 Hour", "retailPrice": -1.0, "currencyCode": "USD"}]},
        ),
    )
    assert az_bad.status == "UNAVAILABLE"

    # Empty / missing values from UK NESO return UNAVAILABLE
    uk_bad = fetch_uk_carbon_intensity_24h(
        http_get=lambda *a, **k: _FakeResponse(200, {"data": [{"intensity": {"actual": None, "forecast": "bad"}}]})
    )
    assert uk_bad.status == "UNAVAILABLE"

    # When allow_simulated_fallback=False, unavailable sources are strictly marked UNAVAILABLE with NaN values
    def bad_get(*a, **k):
        return _FakeResponse(503, {})

    strict_bundle = fetch_real_regional_data(
        include_uk_region=True,
        save_cache=False,
        electricity_maps_api_key="bad-key",
        http_get=bad_get,
        allow_simulated_fallback=False,
    )
    assert set(strict_bundle.df["pricing_source"]) == {"UNAVAILABLE"}
    assert set(strict_bundle.df["carbon_source"]) == {"UNAVAILABLE"}
    assert strict_bundle.df["spot_price_per_vcpu_hr"].isna().all()
    assert strict_bundle.df["carbon_intensity_gco2_per_kwh"].isna().all()
    assert len(strict_bundle.warnings) >= 4


def test_phase2_pricing_unit_and_mapping_validation() -> None:
    az_valid = fetch_azure_vm_prices(
        "eastus",
        http_get=lambda *a, **k: _FakeResponse(
            200,
            {
                "Items": [
                    {
                        "productName": "Virtual Machines Dsv5 Series",
                        "skuName": "Standard_D4s_v5",
                        "unitOfMeasure": "1 Hour",
                        "retailPrice": 0.20,
                        "currencyCode": "USD",
                    },
                    {
                        "productName": "Virtual Machines Dsv5 Series",
                        "skuName": "Standard_D4s_v5 Spot",
                        "unitOfMeasure": "1 Hour",
                        "retailPrice": 0.04,
                        "currencyCode": "USD",
                    },
                ]
            },
        ),
    )
    ok, issues = validate_azure_pricing_result(az_valid, expected_region_id="us-east-1-sim")
    assert ok and not issues

    # Region mismatch must fail validation
    ok_mismatch, mismatch_issues = validate_azure_pricing_result(az_valid, expected_region_id="eu-north-1-sim")
    assert not ok_mismatch and any("mismatch" in msg.lower() for msg in mismatch_issues)

    # Inverted Spot > On-Demand must fail validation
    az_inverted = fetch_azure_vm_prices(
        "eastus",
        http_get=lambda *a, **k: _FakeResponse(
            200,
            {
                "Items": [
                    {"productName": "Virtual Machines Dsv5 Series", "skuName": "Standard_D4s_v5", "unitOfMeasure": "1 Hour", "retailPrice": 0.08, "currencyCode": "USD"},
                    {"productName": "Virtual Machines Dsv5 Series", "skuName": "Standard_D4s_v5 Spot", "unitOfMeasure": "1 Hour", "retailPrice": 0.12, "currencyCode": "USD"},
                ]
            },
        ),
    )
    ok_inv, inv_issues = validate_azure_pricing_result(az_inverted, expected_region_id="us-east-1-sim")
    assert not ok_inv and any("exceeds" in msg.lower() for msg in inv_issues)


def test_phase2_uk_neso_timestamp_validation_and_hourly_aggregation() -> None:
    # Out-of-order entries + 1 bad timestamp + 1 half-hour gap at hour 1
    entries = [
        {"from": "2026-12-29T00:30Z", "to": "2026-12-29T01:00Z", "intensity": {"actual": 60}},
        {"from": "2026-12-29T00:00Z", "to": "2026-12-29T00:30Z", "intensity": {"actual": 40}},
        {"from": "not-a-timestamp", "to": "2026-12-29T01:30Z", "intensity": {"actual": 99}},
        {"from": "2026-12-29T01:30Z", "to": "2026-12-29T02:00Z", "intensity": {"forecast": 80}},
    ]
    res = fetch_uk_carbon_intensity_24h(http_get=lambda *a, **k: _FakeResponse(200, {"data": entries}))
    assert res.status == "REAL"
    tv = res.data["timestamp_validation"]
    assert tv["valid_slots"] == 3
    assert tv["invalid_timestamps"] == 1
    assert tv["was_chronological"] is False
    assert tv["interval_minutes_ok"] is False
    assert tv["gap_count"] == 1
    # Hour 0 averages 40 and 60 -> 50.0; Hour 1 has 80.0
    assert res.data["hourly_ci"][0] == 50.0
    assert res.data["hourly_ci"][1] == 80.0


def test_phase2_disparity_warning_and_benchmark_provenance_metadata(tmp_path: Path) -> None:
    # Simulate mixed availability: Azure pricing REAL everywhere, UK carbon REAL, others SIMULATED
    def mixed_get(url: str, params=None, headers=None, timeout=None):
        if url.startswith(AZURE_RETAIL_PRICES_URL):
            return _FakeResponse(
                200,
                {
                    "Items": [
                        {"productName": "Virtual Machines Dsv5 Series", "skuName": "Standard_D4s_v5", "unitOfMeasure": "1 Hour", "retailPrice": 0.20, "currencyCode": "USD"},
                        {"productName": "Virtual Machines Dsv5 Series", "skuName": "Standard_D4s_v5 Spot", "unitOfMeasure": "1 Hour", "retailPrice": 0.04, "currencyCode": "USD"},
                    ]
                },
            )
        if url.startswith(UK_CARBON_INTENSITY_URL):
            return _FakeResponse(
                200,
                {
                    "data": [
                        {"from": f"2026-12-29T{h // 2:02d}:{(h % 2) * 30:02d}Z", "intensity": {"forecast": 70.0}}
                        for h in range(48)
                    ]
                },
            )
        return _FakeResponse(401, {})

    bundle = fetch_real_regional_data(
        include_uk_region=True,
        save_cache=False,
        electricity_maps_api_key="",
        http_get=mixed_get,
    )
    disparity = detect_regional_availability_disparity(bundle.df)
    assert disparity and "carbon intensity" in disparity[0].lower()

    prov = extract_dataset_provenance_metadata(bundle.df)
    assert prov["dataset_mode"] == "REAL_HYBRID"
    assert prov["retrieval_timestamp"]
    assert "REAL" in prov["pricing_source"]
    assert "REAL" in prov["carbon_source"] and "SIMULATED" in prov["carbon_source"]
    assert prov["simulated_field_count"] == 12  # 11 simulated-only + carbon (partially simulated)

    store = SQLiteStorageBackend(tmp_path / "bm_meta.db")
    bm = run_benchmark(regions_df=bundle.df, num_jobs=3, num_trials=3, seed=9, persist_to_storage=True, storage=store)
    for key in ("dataset_mode", "retrieval_timestamp", "pricing_source", "carbon_source", "simulated_field_count"):
        assert key in bm.metadata
    assert bm.metadata["availability_disparity_warnings"]

    saved_run = store.get_benchmark_results(bm.run_id)["run"]
    assert "REAL_HYBRID" in saved_run["metadata_json"]

    export_df = attach_provenance_to_export_df(pd.DataFrame(bm.summary_rows), bm.metadata)
    for col in ("dataset_mode", "retrieval_timestamp", "pricing_source", "carbon_source", "simulated_field_count"):
        assert col in export_df.columns
    assert (export_df["dataset_mode"] == "REAL_HYBRID").all()

    report_text = format_benchmark_report(bm)
    assert "REAL_HYBRID" in report_text
    assert "Simulated Fields" in report_text
    assert "WARNING" in report_text


def test_phase3_explain_four_strategies_and_objective_consistency(
    regions_df: pd.DataFrame,
) -> None:
    job = JobSpec(
        job_id="TC-EXP-001",
        job_name="Explainability Test Job",
        workload_size_records=500,
        workload_size_mb=800.0,
        estimated_duration_hours=2.0,
        deadline_hours=16,
        vcpu_required=8,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.5,
    )
    scored = score_region_slots(regions_df, 8, 16.0, 2.0)
    decs = [
        schedule_traditional(job, scored),
        schedule_cost_only(job, scored),
        schedule_carbon_only(job, scored),
        schedule_terracompute(job, scored),
    ]
    explanations = explain_four_strategy_comparison(decs, regions_df=scored)
    assert len(explanations) == 4

    for dec, ex in zip(decs, explanations):
        assert ex.strategy == dec.strategy
        assert ex.region == dec.region
        assert ex.start_hour == dec.start_hour
        assert math.isclose(ex.estimated_cost_usd, dec.estimated_cost_usd, abs_tol=1e-6)
        assert math.isclose(ex.estimated_energy_kwh, dec.estimated_energy_kwh, abs_tol=1e-6)
        assert math.isclose(ex.estimated_co2e_kg, dec.estimated_co2e_kg, abs_tol=1e-6)
        assert ex.deadline_feasible == dec.deadline_feasible
        # Legacy data/regions.csv must always report SIMULATED provenance (never REAL)
        assert ex.provenance["pricing_source"] == "SIMULATED"
        assert ex.provenance["carbon_source"] == "SIMULATED"
        assert ex.provenance_warnings

    tc_dec, tc_ex = decs[3], explanations[3]
    assert tc_ex.objective_components["rows"]
    assert math.isclose(
        tc_ex.objective_components["weighted_sum_check"],
        tc_dec.objective_score,
        abs_tol=1e-3,
    )
    # Trade-off notes must be present and honest for every strategy
    comp_df = build_comparison_explanation_df(explanations)
    assert list(comp_df["Strategy"]) == ["Traditional", "Cost-Only", "Carbon-Only", "TerraCompute"]
    assert "Explanation" in comp_df.columns
    assert "Cost ($)" in comp_df.columns and "Energy (kWh)" in comp_df.columns and "CO2e (kg)" in comp_df.columns


def test_phase3_provenance_missing_metrics_and_benchmark_explanations(
    regions_df: pd.DataFrame,
) -> None:
    # Missing/NaN metrics and absent regions_df must degrade honestly to UNAVAILABLE
    incomplete_dec = {
        "strategy": "Cost-Only",
        "region": "unknown-region",
        "start_hour": 3,
        "checkpoint_interval_hours": 1.0,
        "pricing_tier": "spot",
        "estimated_cost_usd": float("nan"),
        "estimated_energy_kwh": None,
        "estimated_co2e_kg": float("nan"),
        "deadline_feasible": False,
        "predicted_interruption_prob": None,
        "expected_lost_work_hours": None,
        "expected_recovery_time_hours": None,
        "recovery_overhead_pct": None,
        "objective_score": None,
        "metadata": {},
    }
    ex = explain_decision(incomplete_dec, all_decisions=None, regions_df=None)
    assert ex.estimated_cost_usd is None
    assert ex.estimated_energy_kwh is None
    assert ex.estimated_co2e_kg is None
    assert ex.provenance["pricing_source"] == "UNAVAILABLE"
    assert ex.provenance["carbon_source"] == "UNAVAILABLE"
    assert "UNAVAILABLE" in ex.main_reason
    assert any("UNAVAILABLE" in w for w in ex.provenance_warnings)

    # Benchmark explanation rows stay aligned with actual benchmark outputs
    bm = run_benchmark(regions_df=regions_df, num_jobs=3, num_trials=4, seed=13, persist_to_storage=False)
    bm_ex = explain_benchmark_summary(bm.summary_rows, metadata=bm.metadata, detail_rows=bm.detail_rows)
    assert len(bm_ex) == 4
    assert [r["Strategy"] for r in bm_ex] == [r["strategy"] for r in bm.summary_rows]
    for src_row, ex_row in zip(bm.summary_rows, bm_ex):
        assert f"{src_row['total_cost_usd']:.4f}" == ex_row["Cost ($)"]
        assert f"{src_row['total_energy_kwh']:.4f}" == ex_row["Energy (kWh)"]
        assert f"{src_row['total_co2e_kg']:.4f}" == ex_row["CO2e (kg)"]
        assert ex_row["Dataset Mode"] == bm.metadata["dataset_mode"]
        assert ex_row["Selected Region(s)"] != "See per-job details"


def test_phase4_aws_pricing_parsing_validation_and_region_mapping() -> None:
    def fake_aws_get(url: str, timeout=None):
        return _FakeResponse(
            200,
            {
                "regions": {
                    "US East (N. Virginia)": {
                        # SQL add-on must be excluded even though cheaper/same instance
                        "m6i xlarge US East N. Virginia Linux SQL Std": {
                            "Instance Type": "m6i.xlarge",
                            "vCPU": "4",
                            "Memory": "16 GiB",
                            "Operating System": "Linux",
                            "price": "0.1000000000",
                        },
                        "m6i xlarge US East N. Virginia Linux": {
                            "Instance Type": "m6i.xlarge",
                            "vCPU": "4",
                            "Memory": "16 GiB",
                            "Operating System": "Linux",
                            "price": "0.1920000000",
                        },
                    }
                }
            },
        )

    res = fetch_aws_ec2_ondemand_price(
        aws_region="us-east-1",
        aws_location="US East (N. Virginia)",
        http_get=fake_aws_get,
    )
    assert res.status == "REAL"
    assert res.data["instance_type"] == "m6i.xlarge"
    assert res.data["vcpu_count"] == 4
    assert res.data["memory_gib"] == 16.0
    assert res.data["operating_system"] == "Linux"
    assert math.isclose(res.data["on_demand_vm_hr"], 0.192, abs_tol=1e-6)
    assert math.isclose(res.data["on_demand_price_per_vcpu_hr"], 0.048, abs_tol=1e-6)
    assert res.data["currency"] == "USD"
    assert res.data["pricing_unit"] == "USD/hr"
    # AWS Spot MUST stay UNAVAILABLE (never fabricated)
    assert res.data["spot_vm_hr"] is None
    assert res.data["spot_price_status"] == "UNAVAILABLE"

    ok, issues = validate_aws_pricing_result(res, expected_region_id="us-east-1-sim")
    assert ok and not issues

    # Region mapping mismatch must fail validation
    ok_bad, bad_issues = validate_aws_pricing_result(res, expected_region_id="eu-north-1-sim")
    assert not ok_bad and any("mismatch" in i.lower() for i in bad_issues)


def test_phase4_cross_cloud_spec_matching_missing_fields_and_no_leakage() -> None:
    # 1. Valid equivalent 4 vCPU / 16 GiB match across AWS & Azure
    def eq_get(url: str, params=None, headers=None, timeout=None):
        if "prices.azure.com" in url:
            return _FakeResponse(
                200,
                {
                    "Items": [
                        {"productName": "Virtual Machines Dsv5 Series", "skuName": "Standard_D4s_v5", "unitOfMeasure": "1 Hour", "retailPrice": 0.192, "currencyCode": "USD"},
                        {"productName": "Virtual Machines Dsv5 Series", "skuName": "Standard_D4s_v5 Spot", "unitOfMeasure": "1 Hour", "retailPrice": 0.040, "currencyCode": "USD"},
                    ]
                },
            )
        if "b0.p.awsstatic.com" in url:
            return _FakeResponse(
                200,
                {
                    "regions": {
                        "only": {
                            "m6i xlarge Linux": {
                                "Instance Type": "m6i.xlarge",
                                "vCPU": "4",
                                "Memory": "16 GiB",
                                "Operating System": "Linux",
                                "price": "0.1800000000",
                            }
                        }
                    }
                },
            )
        return _FakeResponse(404, {})

    cc_ok = fetch_cross_cloud_pricing_comparison(include_uk_region=True, save_cache=False, http_get=eq_get)
    assert cc_ok.summary["aws_real_ondemand_regions"] == 4
    assert cc_ok.summary["azure_real_ondemand_regions"] == 4
    assert cc_ok.summary["equivalent_spec_regions"] == 4
    assert cc_ok.summary["aws_spot_status"] == "UNAVAILABLE"
    for row in cc_ok.rows:
        assert row["spec_equivalent"] is True
        assert row["cheaper_ondemand_provider"] == "AWS"
        assert row["aws_spot_usd_hr"] is None
        assert row["aws_spot_status"] == "UNAVAILABLE"
        assert row["currency"] == "USD" and row["pricing_unit"] == "USD/hr"

    # 2. Spec mismatch must be flagged INCOMPARABLE_SPECS (never treated as equivalent)
    def mismatch_get(url: str, params=None, headers=None, timeout=None):
        if "prices.azure.com" in url:
            return eq_get(url)
        if "b0.p.awsstatic.com" in url:
            return _FakeResponse(
                200,
                {
                    "regions": {
                        "only": {
                            "m6i xlarge Linux": {
                                "Instance Type": "m6i.xlarge",
                                "vCPU": "8",
                                "Memory": "32 GiB",
                                "Operating System": "Linux",
                                "price": "0.3840000000",
                            }
                        }
                    }
                },
            )
        return _FakeResponse(404, {})

    cc_mismatch = fetch_cross_cloud_pricing_comparison(include_uk_region=False, save_cache=False, http_get=mismatch_get)
    assert cc_mismatch.summary["equivalent_spec_regions"] == 0
    assert all(r["spec_equivalent"] is False for r in cc_mismatch.rows)
    assert all(r["cheaper_ondemand_provider"] == "INCOMPARABLE_SPECS" for r in cc_mismatch.rows)
    assert any("SPEC MISMATCH" in w for w in cc_mismatch.warnings)

    # 3. Missing AWS pricing must NEVER inherit Azure values
    def aws_down_get(url: str, params=None, headers=None, timeout=None):
        if "prices.azure.com" in url:
            return eq_get(url)
        return _FakeResponse(503, {})

    cc_missing = fetch_cross_cloud_pricing_comparison(include_uk_region=False, save_cache=False, http_get=aws_down_get)
    for row in cc_missing.rows:
        assert row["azure_pricing_status"] == "REAL"
        assert row["aws_pricing_status"] == "UNAVAILABLE"
        assert row["aws_ondemand_usd_hr"] is None
        assert row["aws_spot_usd_hr"] is None
        assert row["cheaper_ondemand_provider"] == "UNAVAILABLE"


def test_phase5_uk_london_carbon_parsing_duplicates_and_validation() -> None:
    def fake_london_get(url: str, timeout=None):
        assert url == UK_LONDON_REGIONAL_URL
        return _FakeResponse(
            200,
            {
                "data": [
                    {
                        "regionid": 13,
                        "shortname": "London",
                        "data": [
                            {
                                "from": "2026-12-30T08:00Z",
                                "to": "2026-12-30T08:30Z",
                                "intensity": {"forecast": 92.0, "index": "moderate"},
                                "generationmix": [{"fuel": "gas", "perc": 20.0}, {"fuel": "nuclear", "perc": 15.0}],
                            },
                            # Duplicate timestamp must be dropped
                            {
                                "from": "2026-12-30T08:00Z",
                                "to": "2026-12-30T08:30Z",
                                "intensity": {"forecast": 999.0, "index": "very high"},
                            },
                            # Invalid negative value must be dropped
                            {
                                "from": "2026-12-30T08:30Z",
                                "to": "2026-12-30T09:00Z",
                                "intensity": {"forecast": -10.0},
                            },
                            # Bad timestamp must be dropped
                            {
                                "from": "bad-ts",
                                "to": "2026-12-30T09:30Z",
                                "intensity": {"forecast": 50.0},
                            },
                        ],
                    }
                ]
            },
        )

    res = fetch_uk_london_carbon_intensity(http_get=fake_london_get)
    assert res.status == "REAL"
    assert res.data["grid_zone"] == "GB-LDN"
    assert res.data["carbon_intensity_gco2_per_kwh"] == 92.0
    assert res.data["duplicate_observations_dropped"] == 1
    assert res.data["invalid_observations_dropped"] == 2
    assert res.data["generation_mix"]["nuclear"] == 15.0

    # Grid-zone mapping must separate cloud region names from grid zone identifiers
    assert GRID_ZONE_MAPPINGS["uk-south-gb"]["aws_region"] == "eu-west-2"
    assert GRID_ZONE_MAPPINGS["uk-south-gb"]["azure_region"] == "uksouth"
    assert GRID_ZONE_MAPPINGS["uk-south-gb"]["grid_zone"] == "GB-LDN"


def test_phase5_stale_detection_units_missing_and_co2e_calculator_reuse() -> None:
    from datetime import datetime, timezone

    now_ref = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    fresh = validate_carbon_observation(
        carbon_intensity=85.0,
        units="gCO2/kWh",
        status="REAL",
        observation_timestamp="2026-12-30T11:00Z",
        retrieved_at="2026-12-30T12:00:00+00:00",
        max_age_hours=6.0,
        now_utc=now_ref,
    )
    assert fresh["valid"] is True and fresh["is_stale"] is False and fresh["freshness"] == "Fresh"

    stale = validate_carbon_observation(
        carbon_intensity=85.0,
        units="gCO2/kWh",
        status="REAL",
        observation_timestamp="2026-12-29T12:00Z",
        retrieved_at="2026-12-30T12:00:00+00:00",
        max_age_hours=6.0,
        now_utc=now_ref,
    )
    assert stale["is_stale"] is True and "Stale" in stale["freshness"]

    bad_unit = validate_carbon_observation(
        carbon_intensity=85.0,
        units="lb/MWh",
        status="REAL",
        observation_timestamp="2026-12-30T11:00Z",
        retrieved_at="2026-12-30T12:00:00+00:00",
    )
    assert bad_unit["effective_status"] == "UNAVAILABLE"

    # Cross-cloud carbon comparison with missing Electricity Maps key:
    # - UK returns REAL (mocked London API)
    # - Other 3 zones MUST NOT retain REAL label when unavailable
    def fake_get(url: str, params=None, headers=None, timeout=None):
        if url == UK_LONDON_REGIONAL_URL:
            return _FakeResponse(
                200,
                {
                    "data": [
                        {
                            "regionid": 13,
                            "data": [
                                {
                                    "from": "2026-12-30T11:30Z",
                                    "to": "2026-12-30T12:00Z",
                                    "intensity": {"actual": 80.0, "forecast": 82.0},
                                }
                            ],
                        }
                    ]
                },
            )
        return _FakeResponse(401, {})

    strict_bundle = fetch_cross_cloud_carbon_comparison(
        electricity_maps_api_key="",
        allow_simulated_fallback=False,
        save_cache=False,
        http_get=fake_get,
        now_utc=now_ref,
    )
    by_reg = {r["region"]: r for r in strict_bundle.rows}
    assert by_reg["uk-south-gb"]["status"] == "REAL"
    assert by_reg["uk-south-gb"]["power_pue_status"] == "SIMULATED"
    uk_row = by_reg["uk-south-gb"]
    assert math.isclose(
        uk_row["estimated_co2e_kg"],
        uk_row["estimated_energy_kwh"] * (uk_row["carbon_intensity_gco2_per_kwh"] / 1000.0),
        abs_tol=1e-5,
    )
    assert math.isclose(uk_row["estimated_co2e_g"], uk_row["estimated_co2e_kg"] * 1000.0, abs_tol=1e-2)
    for reg_id in ("us-east-1-sim", "eu-north-1-sim", "ap-south-1-sim"):
        assert by_reg[reg_id]["status"] == "UNAVAILABLE"
        assert by_reg[reg_id]["carbon_intensity_gco2_per_kwh"] is None
        assert by_reg[reg_id]["estimated_co2e_kg"] is None


class _FakeTextResponse:
    def __init__(self, status_code: int, text: str = "", json_payload: object = None) -> None:
        self.status_code = status_code
        self.text = text
        self._json = json_payload

    def json(self) -> object:
        return self._json


def test_phase6_rss_parsing_timestamps_and_malformed_xml() -> None:
    assert parse_rss_timestamp_utc("Wed, 30 Dec 2026 01:10:22 PST") == "2026-12-30T09:10:22+00:00"
    assert parse_rss_timestamp_utc("Wed, 30 Dec 2026 09:10:00 Z") == "2026-12-30T09:10:00+00:00"
    assert parse_rss_timestamp_utc("not-a-date") == ""

    aws_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <title>EC2 Status</title>
      <lastBuildDate>Wed, 30 Dec 2026 01:10:22 PST</lastBuildDate>
      <item>
        <title>Increased EC2 API Error Rates</title>
        <description>We are investigating increased error rates in us-east-1.</description>
        <pubDate>Wed, 30 Dec 2026 00:45:00 PST</pubDate>
        <link>https://status.aws.amazon.com/</link>
      </item>
      <item>
        <title>Service Issue Resolved</title>
        <description>The service is operating normally.</description>
        <pubDate>Tue, 29 Dec 2026 22:00:00 PST</pubDate>
      </item>
    </channel></rss>"""
    last_b, incidents, err = parse_rss_status_feed(
        xml_text=aws_xml,
        provider="AWS",
        region="us-east-1",
        service_name="Amazon EC2",
        source_url="https://status.aws.amazon.com/rss/ec2-us-east-1.rss",
        retrieved_at="2026-12-30T09:12:00+00:00",
    )
    assert err == ""
    assert last_b == "2026-12-30T09:10:22+00:00"
    assert len(incidents) == 2
    assert incidents[0].incident_status == "Active"
    assert incidents[0].started_at == "2026-12-30T08:45:00+00:00"
    assert incidents[1].incident_status == "Resolved"
    assert incidents[0].availability_status == "REAL"

    # Malformed XML returns clear error instead of crashing
    _, bad_inc, bad_err = parse_rss_status_feed("<broken", "Azure", "global", "VMs", "url", "now")
    assert bad_inc == [] and "Invalid RSS XML" in bad_err


def test_phase6_reliability_bundle_spot_advisor_unavailable_azure_and_sla() -> None:
    empty_rss = (
        '<?xml version="1.0"?><rss version="2.0"><channel>'
        "<lastBuildDate>Wed, 30 Dec 2026 09:00:00 Z</lastBuildDate>"
        "</channel></rss>"
    )
    advisor_json = {
        "ranges": [
            {"index": 0, "label": "<5%"},
            {"index": 2, "label": "10-15%"},
            {"index": 4, "label": ">20%"},
        ],
        "spot_advisor": {
            "us-east-1": {"Linux": {"m6i.xlarge": {"s": 59, "r": 4}}},
            "eu-north-1": {"Linux": {"m6i.xlarge": {"s": 52, "r": 0}}},
            "ap-south-1": {"Linux": {"m6i.xlarge": {"s": 65, "r": 2}}},
            "eu-west-2": {"Linux": {"m6i.xlarge": {"s": 68, "r": 4}}},
        },
    }

    def fake_get(url: str, timeout=None):
        if url == AWS_SPOT_ADVISOR_URL:
            return _FakeTextResponse(200, json_payload=advisor_json)
        if url == AZURE_STATUS_RSS_URL or "status.aws.amazon.com/rss/" in url:
            return _FakeTextResponse(200, text=empty_rss)
        return _FakeTextResponse(404)

    bundle = fetch_cloud_reliability_bundle(include_uk_region=True, save_cache=False, http_get=fake_get)
    assert bundle.summary["aws_real_feeds"] == 4
    assert bundle.summary["azure_feed_status"] == "REAL"
    assert bundle.summary["azure_spot_status"] == "UNAVAILABLE"
    assert bundle.summary["measured_availability_status"] == "UNAVAILABLE"

    aws_rows = [r for r in bundle.records if r["provider"] == "AWS"]
    az_rows = [r for r in bundle.records if r["provider"] == "Azure"]
    assert len(aws_rows) == 4 and len(az_rows) == 4
    assert all(r["spot_data_status"] == "REAL" for r in aws_rows)
    assert all(r["spot_data_status"] == "UNAVAILABLE" and r["spot_interruption_band"] == "UNAVAILABLE" for r in az_rows)
    assert all(r["ml_interruption_source"] == "SYNTHETIC_RF_MODEL" for r in bundle.records)
    assert all(r["measured_availability"] == "UNAVAILABLE" for r in bundle.records)

    # SLA source attribution check
    sla_urls = {d["provider"]: d["source_url"] for d in PROVIDER_SLA_DOCS}
    assert "aws.amazon.com/compute/sla" in sla_urls["AWS"]
    assert "azure.microsoft.com" in sla_urls["Azure"]

    # Feed failure must mark feed_status UNAVAILABLE (never REAL)
    down_bundle = fetch_cloud_reliability_bundle(
        include_uk_region=False,
        save_cache=False,
        http_get=lambda *a, **k: _FakeTextResponse(503, text="down"),
    )
    assert all(r["feed_status"] == "UNAVAILABLE" for r in down_bundle.records)
    assert all(r["spot_data_status"] == "UNAVAILABLE" for r in down_bundle.records)


def test_phase7_cpsat_invalid_unavailable_and_no_candidate_guards() -> None:
    regions_df = load_regions_data()
    job = JobSpec(
        job_id="TC-P7-001",
        job_name="Invalid Value Guard Job",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
    )

    # Corrupt one region with NaN, inf, and UNAVAILABLE markers; valid regions remain
    mixed_df = regions_df.copy()
    bad_mask = mixed_df["region"] == "us-east-1-sim"
    mixed_df.loc[bad_mask, "spot_price_per_vcpu_hr"] = float("nan")
    mixed_df.loc[bad_mask, "on_demand_price_per_vcpu_hr"] = float("inf")
    mixed_df.loc[bad_mask, "carbon_intensity_gco2_per_kwh"] = None
    mixed_df.loc[bad_mask, "pricing_source"] = "UNAVAILABLE"

    dec = schedule_terracompute(job, mixed_df, use_ml_predictions=False)
    assert dec.region != "us-east-1-sim"
    assert math.isfinite(dec.estimated_cost_usd)
    assert math.isfinite(dec.estimated_co2e_kg)
    assert math.isfinite(dec.objective_score)
    assert dec.metadata["excluded_invalid_slots_count"] > 0
    assert "us-east-1-sim" in dec.metadata["excluded_regions"]

    # Joint batch packing must also filter invalid slots safely
    joint_decs = schedule_batch_jointly([job], mixed_df)
    assert len(joint_decs) == 1
    assert joint_decs[0].region != "us-east-1-sim"
    assert math.isfinite(joint_decs[0].estimated_cost_usd)

    # When ALL slots are invalid/UNAVAILABLE, raise ValueError instead of fabricating values
    all_bad = regions_df.copy()
    all_bad["spot_price_per_vcpu_hr"] = float("nan")
    all_bad["pricing_source"] = "UNAVAILABLE"
    with pytest.raises(ValueError, match="No valid scheduling candidates"):
        schedule_terracompute(job, all_bad, use_ml_predictions=False)
    with pytest.raises(ValueError, match="No valid joint scheduling candidates"):
        schedule_batch_jointly([job], all_bad)

    # Empty DataFrame must fail explicitly
    with pytest.raises(ValueError, match="empty"):
        schedule_terracompute(job, regions_df.iloc[0:0], use_ml_predictions=False)


def test_phase7_explain_missing_nan_fallback_reasons() -> None:
    regions_df = load_regions_data().copy()
    regions_df["pricing_source"] = "REAL"
    regions_df["carbon_source"] = "REAL"
    regions_df["pricing_fallback_reason"] = float("nan")
    regions_df["carbon_fallback_reason"] = pd.NA
    regions_df["retrieved_at"] = float("nan")
    # One explicit valid fallback message should still surface cleanly
    regions_df.loc[regions_df["region"] == "eu-north-1-sim", "carbon_fallback_reason"] = (
        "API key missing; used simulated baseline"
    )

    job = JobSpec(
        job_id="TC-P7-EXP",
        job_name="Explain NaN Job",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
    )
    dec_clean = schedule_traditional(job, regions_df, default_region="us-east-1-sim")
    ex_clean = explain_decision(dec_clean, regions_df=regions_df)
    assert all(": nan" not in w.lower() and ": <na>" not in w.lower() for w in ex_clean.provenance_warnings)
    assert ex_clean.provenance["retrieved_at"] == ""

    dec_fb = schedule_traditional(job, regions_df, default_region="eu-north-1-sim")
    ex_fb = explain_decision(dec_fb, regions_df=regions_df)
    assert any("API key missing; used simulated baseline" in w for w in ex_fb.provenance_warnings)


def test_phase7_benchmark_metadata_and_decision_provenance_storage(tmp_path: Path) -> None:
    store = SQLiteStorageBackend(tmp_path / "phase7.db")

    # 1. Valid benchmark metadata round-trip
    meta = {
        "dataset_mode": "REAL_HYBRID",
        "pricing_source": "REAL (Azure)",
        "carbon_source": "REAL/SIMULATED",
        "retrieval_timestamp": "2026-12-30T09:00:00+00:00",
        "simulated_field_count": 12,
    }
    store.save_benchmark_run(
        run_id="BM-VALID-META",
        seed=7,
        num_jobs=2,
        num_trials=2,
        summary_rows=[
            {
                "strategy": "Traditional",
                "total_cost_usd": 1.0,
                "total_energy_kwh": 0.5,
                "total_co2e_kg": 0.2,
                "deadline_success_rate_pct": 100.0,
                "total_interruptions": 0.0,
                "total_lost_work_hours": 0.0,
                "total_recovery_time_hours": 0.0,
                "recovery_overhead_pct": 0.0,
            }
        ],
        detail_rows=[],
        metadata=meta,
    )
    loaded_valid = store.get_benchmark_results("BM-VALID-META")
    assert loaded_valid["run"]["metadata"] == meta
    assert store.list_benchmark_runs()[0]["metadata"] == meta

    # 2. Backward compatibility: invalid, empty, and non-dict JSON metadata in existing rows
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO benchmark_runs (run_id, seed, num_jobs, num_trials, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("BM-BAD-JSON", 1, 1, 1, "{corrupt json", "2026-12-29T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO benchmark_runs (run_id, seed, num_jobs, num_trials, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("BM-EMPTY-JSON", 1, 1, 1, "", "2026-12-29T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO benchmark_runs (run_id, seed, num_jobs, num_trials, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("BM-LIST-JSON", 1, 1, 1, "[1, 2, 3]", "2026-12-29T00:00:00+00:00"),
        )

    assert store.get_benchmark_results("BM-BAD-JSON")["run"]["metadata"] == {}
    assert store.get_benchmark_results("BM-EMPTY-JSON")["run"]["metadata"] == {}
    assert store.get_benchmark_results("BM-LIST-JSON")["run"]["metadata"] == {}
    assert store.get_benchmark_results("BM-DOES-NOT-EXIST")["run"] is None

    # 3. Scheduling decision provenance persistence across strategies + legacy record compat
    job, val_res = submit_job(
        job_name="Provenance Persist Job",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
        storage=store,
    )
    assert val_res.is_valid and job is not None
    regions_df = load_regions_data()
    scored_df = score_region_slots(regions_df, 4, 16.0, 2.0)
    decs = [
        schedule_traditional(job, scored_df),
        schedule_cost_only(job, scored_df),
        schedule_carbon_only(job, scored_df),
        schedule_terracompute(job, scored_df, use_ml_predictions=True),
    ]
    ds_prov = extract_dataset_provenance_metadata(regions_df)
    for dec, ex in zip(decs, explain_four_strategy_comparison(decs, regions_df=regions_df)):
        dd = dec.to_dict()
        dd["metadata"] = {
            **dict(dd.get("metadata") or {}),
            "dataset_mode": ds_prov["dataset_mode"],
            "pricing_source": ex.provenance["pricing_source"],
            "carbon_source": ex.provenance["carbon_source"],
            "retrieval_timestamp": ex.provenance["retrieved_at"] or ds_prov["retrieval_timestamp"],
            "simulated_field_count": int(ds_prov["simulated_field_count"]),
            "unavailable_fields": list(ds_prov["unavailable_fields"]),
            "provenance_warnings": list(ex.provenance_warnings),
        }
        store.save_scheduling_decision(dd)

    saved_decs = store.list_scheduling_decisions(job_id=job.job_id)
    assert len(saved_decs) == 4
    for row in saved_decs:
        m = row["metadata"]
        assert m["dataset_mode"] == "SIMULATED"
        assert m["pricing_source"] == "SIMULATED"
        assert m["carbon_source"] == "SIMULATED"
        assert "simulated_field_count" in m
        assert "unavailable_fields" in m
        assert isinstance(m["provenance_warnings"], list)

    # Legacy row with NULL metadata_json still loads cleanly
    with store._connect() as conn:
        conn.execute(
            """
            INSERT INTO scheduling_decisions (
                job_id, strategy, region, start_hour, checkpoint_interval_hours,
                pricing_tier, deadline_feasible, estimated_cost_usd,
                base_compute_cost_usd, checkpoint_cost_usd, recovery_cost_usd,
                storage_cost_usd, transfer_cost_usd, estimated_energy_kwh,
                estimated_co2e_kg, predicted_interruption_prob,
                expected_interruptions, expected_lost_work_hours,
                expected_recovery_time_hours, expected_total_duration_hours,
                objective_score, metadata_json, created_at
            ) VALUES (
                ?, 'Traditional', 'us-east-1-sim', 0, 1.0,
                'on_demand', 1, 1.0,
                0.8, 0.05, 0.0,
                0.05, 0.1, 0.5,
                0.2, 0.0,
                0.0, 0.0,
                0.0, 2.0,
                NULL, NULL, '2026-12-29T00:00:00+00:00'
            )
            """,
            (job.job_id,),
        )
    all_decs = store.list_scheduling_decisions(job_id=job.job_id)
    assert len(all_decs) == 5
    assert any(d["metadata"] == {} for d in all_decs)


def test_baseline_schedulers_invalid_data_safety_and_explainability() -> None:
    regions_df = load_regions_data()
    job = JobSpec(
        job_id="TC-BASE-SAFE",
        job_name="Baseline Safety Job",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
    )

    # 1. Valid-input baseline outputs have zero excluded slots and finite metrics
    trad_ok = schedule_traditional(job, regions_df)
    cost_ok = schedule_cost_only(job, regions_df)
    carb_ok = schedule_carbon_only(job, regions_df)
    for dec in (trad_ok, cost_ok, carb_ok):
        assert dec.metadata["excluded_invalid_slots_count"] == 0
        assert math.isfinite(dec.estimated_cost_usd)
        assert math.isfinite(dec.estimated_energy_kwh)
        assert math.isfinite(dec.estimated_co2e_kg)
    ex_valid = explain_decision(trad_ok, regions_df=regions_df)
    assert all("Excluded" not in w for w in ex_valid.provenance_warnings)

    # 2. Traditional: default region UNAVAILABLE / NaN -> falls back cleanly to valid hour-0 slot
    trad_df = regions_df.copy()
    us_mask = trad_df["region"] == "us-east-1-sim"
    trad_df.loc[us_mask, "on_demand_price_per_vcpu_hr"] = float("nan")
    trad_df.loc[us_mask, "pricing_source"] = "UNAVAILABLE"
    trad_fb = schedule_traditional(job, trad_df, default_region="us-east-1-sim")
    assert trad_fb.region != "us-east-1-sim"
    assert trad_fb.start_hour == 0
    assert trad_fb.metadata["default_region_excluded"] is True
    assert trad_fb.metadata["excluded_invalid_slots_count"] > 0
    assert "us-east-1-sim" in trad_fb.metadata["excluded_regions"]
    assert math.isfinite(trad_fb.estimated_cost_usd)
    assert math.isfinite(trad_fb.estimated_co2e_kg)

    # Explainability reports excluded candidates honestly
    ex_fb = explain_decision(trad_fb, regions_df=trad_df)
    assert any("Excluded" in w and "us-east-1-sim" in w for w in ex_fb.provenance_warnings)

    # 3. Cost-Only: missing/+inf prices & invalid interruption probability excluded
    cost_df = regions_df.copy()
    ap_mask = cost_df["region"] == "ap-south-1-sim"
    cost_df.loc[ap_mask, "spot_price_per_vcpu_hr"] = None
    cost_df.loc[cost_df["region"] == "eu-north-1-sim", "egress_price_per_gb"] = float("inf")
    cost_df.loc[cost_df["region"] == "eu-north-1-sim", "spot_interruption_rate_hist"] = 1.5
    cost_safe = schedule_cost_only(job, cost_df)
    assert cost_safe.region == "us-east-1-sim"
    assert cost_safe.metadata["excluded_invalid_slots_count"] > 0
    assert "ap-south-1-sim" in cost_safe.metadata["excluded_regions"]
    assert "eu-north-1-sim" in cost_safe.metadata["excluded_regions"]
    assert math.isfinite(cost_safe.estimated_cost_usd)

    # 4. Carbon-Only: UNAVAILABLE carbon, negative power, -inf, invalid PUE excluded
    carb_df = regions_df.copy()
    eu_mask = carb_df["region"] == "eu-north-1-sim"
    carb_df.loc[eu_mask, "carbon_source"] = "UNAVAILABLE"
    carb_df.loc[eu_mask, "carbon_intensity_gco2_per_kwh"] = float("nan")
    carb_df.loc[carb_df["region"] == "ap-south-1-sim", "pue"] = 0.0
    carb_df.loc[carb_df["region"] == "ap-south-1-sim", "power_watts_per_vcpu"] = float("-inf")
    carb_safe = schedule_carbon_only(job, carb_df)
    assert carb_safe.region == "us-east-1-sim"
    assert carb_safe.metadata["excluded_invalid_slots_count"] > 0
    assert "eu-north-1-sim" in carb_safe.metadata["excluded_regions"]
    assert "ap-south-1-sim" in carb_safe.metadata["excluded_regions"]
    assert math.isfinite(carb_safe.estimated_co2e_kg)
    ex_carb = explain_decision(carb_safe, regions_df=carb_df)
    assert any("Excluded" in w and "eu-north-1-sim" in w for w in ex_carb.provenance_warnings)

    # 5. All candidates invalid or empty DataFrame -> explicit ValueError across all 3 baselines
    all_bad = regions_df.copy()
    all_bad["pue"] = -1.0
    all_bad["carbon_intensity_gco2_per_kwh"] = float("nan")
    for fn in (schedule_traditional, schedule_cost_only, schedule_carbon_only):
        with pytest.raises(ValueError, match="No valid scheduling candidates"):
            fn(job, all_bad)
        with pytest.raises(ValueError, match="empty"):
            fn(job, regions_df.iloc[0:0])


def test_joint_batch_packing_ui_error_handling_and_valid_run(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    db_path = str(tmp_path / "joint_ui.db")
    store = SQLiteStorageBackend(db_path)
    submit_job(
        job_name="Joint UI Pending Job 1",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
        storage=store,
    )
    submit_job(
        job_name="Joint UI Pending Job 2",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=1.5,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
        storage=store,
    )

    def _run_joint_page(proj_root: str, db_file: str, invalid_mode: bool) -> None:
        import sys

        if proj_root not in sys.path:
            sys.path.insert(0, proj_root)

        import app as tc_app
        from carbon.calculator import load_regions_data as _load_regions
        from database.storage import SQLiteStorageBackend as _Store
        from jobs.manager import JobManager as _JM

        s = _Store(db_file)
        jm = _JM(s)
        df = _load_regions()
        if invalid_mode:
            df = df.copy()
            df["spot_price_per_vcpu_hr"] = float("nan")
            df["pricing_source"] = "UNAVAILABLE"
        tc_app.render_scheduling_comparison(s, jm, df)

    # 1. All candidates invalid -> clear st.error(), no exception, no partial success table
    at_bad = AppTest.from_function(
        _run_joint_page, args=(str(PROJECT_ROOT), db_path, True), default_timeout=30
    ).run()
    assert not at_bad.exception
    joint_btn_bad = next(b for b in at_bad.button if "Joint Batch Packing" in b.label)
    joint_btn_bad.click().run()
    assert not at_bad.exception
    assert len(at_bad.error) >= 1
    assert "no valid scheduling candidates" in at_bad.error[0].value.lower()
    assert "regional dataset" in at_bad.error[0].value.lower()
    assert len(at_bad.success) == 0
    assert "last_comparison_decisions" not in at_bad.session_state

    # 2. Normal valid regional data -> solves packing cleanly and renders results table
    at_ok = AppTest.from_function(
        _run_joint_page, args=(str(PROJECT_ROOT), db_path, False), default_timeout=30
    ).run()
    assert not at_ok.exception
    joint_btn_ok = next(b for b in at_ok.button if "Joint Batch Packing" in b.label)
    joint_btn_ok.click().run()
    assert not at_ok.exception
    assert len(at_ok.error) == 0
    assert len(at_ok.success) == 1
    assert "solved shared-capacity packing for 2 pending jobs" in at_ok.success[0].value.lower()
    assert len(at_ok.dataframe) == 1
    assert len(at_ok.dataframe[0].value) == 2


def test_traditional_ondemand_without_spot_fields_and_benchmark_completeness(tmp_path: Path) -> None:
    from carbon.calculator import calculate_realized_run_metrics
    from scheduler import _validate_slot_row, filter_valid_slots

    regions_df = load_regions_data()
    job = JobSpec(
        job_id="TC-OD-ONLY",
        job_name="On-Demand Only Job",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
    )

    # 1. Invalid pricing_tier argument fails explicitly
    with pytest.raises(ValueError, match="pricing_tier"):
        _validate_slot_row(regions_df.iloc[0], pricing_tier="reserved")
    with pytest.raises(ValueError, match="pricing_tier"):
        filter_valid_slots(regions_df, pricing_tier="reserved")

    # 2. Spot-only fields missing / NaN: Traditional succeeds cleanly with zero fabricated values
    od_only_df = regions_df.copy()
    od_only_df["spot_price_per_vcpu_hr"] = float("nan")
    od_only_df["spot_interruption_rate_hist"] = float("nan")
    od_only_df["predicted_interruption_prob_hr"] = float("nan")
    trad_expected = schedule_traditional(job, regions_df)
    trad_od = schedule_traditional(job, od_only_df)
    assert trad_od.region == trad_expected.region
    assert trad_od.start_hour == trad_expected.start_hour
    assert trad_od.pricing_tier == "on_demand"
    assert trad_od.predicted_interruption_prob == 0.0
    assert trad_od.estimated_cost_usd == trad_expected.estimated_cost_usd
    assert trad_od.estimated_energy_kwh == trad_expected.estimated_energy_kwh
    assert trad_od.estimated_co2e_kg == trad_expected.estimated_co2e_kg
    assert trad_od.metadata["excluded_invalid_slots_count"] == 0
    # Verify source DataFrame was NOT mutated (missing Spot values not replaced with 0)
    assert od_only_df["spot_price_per_vcpu_hr"].isna().all()
    assert od_only_df["spot_interruption_rate_hist"].isna().all()

    # Also succeeds when Spot columns are dropped entirely
    dropped_df = regions_df.drop(columns=["spot_price_per_vcpu_hr", "spot_interruption_rate_hist"])
    trad_dropped = schedule_traditional(job, dropped_df)
    assert trad_dropped.estimated_cost_usd == trad_expected.estimated_cost_usd
    assert trad_dropped.predicted_interruption_prob == 0.0

    # 3. Traditional still rejects invalid On-Demand pricing, UNAVAILABLE sources, carbon, PUE, power
    for col, bad_val in (
        ("on_demand_price_per_vcpu_hr", float("nan")),
        ("on_demand_pricing_source", "UNAVAILABLE"),
        ("carbon_source", "UNAVAILABLE"),
        ("data_source", "UNAVAILABLE"),
        ("carbon_intensity_gco2_per_kwh", -10.0),
        ("pue", 0.0),
        ("power_watts_per_vcpu", float("inf")),
    ):
        bad_df = regions_df.copy()
        bad_df[col] = bad_val
        with pytest.raises(ValueError, match="No valid scheduling candidates"):
            schedule_traditional(job, bad_df)

    # Legacy DataFrame without tier-specific columns still rejects pricing_source == UNAVAILABLE
    legacy_unavail_df = regions_df.drop(columns=["on_demand_pricing_source", "spot_pricing_source"]).copy()
    legacy_unavail_df["pricing_source"] = "UNAVAILABLE"
    with pytest.raises(ValueError, match="No valid scheduling candidates"):
        schedule_traditional(job, legacy_unavail_df)

    # 4. Cost-Only, Carbon-Only, and TerraCompute retain strict Spot validation
    for fn in (schedule_cost_only, schedule_carbon_only, schedule_terracompute):
        with pytest.raises(ValueError, match="No valid scheduling candidates"):
            if fn is schedule_terracompute:
                fn(job, od_only_df, use_ml_predictions=False)
            else:
                fn(job, od_only_df)

    # 5. calculate_realized_run_metrics: On-Demand works without Spot history & reports 0.0
    sample_row = regions_df.iloc[0].to_dict()
    spot_row = dict(sample_row)
    od_row_missing = {k: v for k, v in sample_row.items() if k != "spot_interruption_rate_hist"}
    od_row_nan = {**sample_row, "spot_interruption_rate_hist": float("nan")}

    realized_od_missing = calculate_realized_run_metrics(
        region_row=od_row_missing,
        vcpu_required=4,
        memory_gb_required=16.0,
        base_duration_hours=2.0,
        workload_size_mb=200.0,
        data_transfer_gb=1.0,
        checkpoint_interval_hours=1.0,
        pricing_tier="on_demand",
        interruptions_count=0,
        realized_lost_work_hours=0.0,
        realized_recovery_restart_hours=0.0,
    )
    realized_od_nan = calculate_realized_run_metrics(
        region_row=od_row_nan,
        vcpu_required=4,
        memory_gb_required=16.0,
        base_duration_hours=2.0,
        workload_size_mb=200.0,
        data_transfer_gb=1.0,
        checkpoint_interval_hours=1.0,
        pricing_tier="on_demand",
        interruptions_count=0,
        realized_lost_work_hours=0.0,
        realized_recovery_restart_hours=0.0,
    )
    assert realized_od_missing.interruption_prob_hr == 0.0
    assert realized_od_nan.interruption_prob_hr == 0.0
    assert math.isfinite(realized_od_missing.total_cost_usd)

    # Spot realized metrics unchanged
    realized_spot = calculate_realized_run_metrics(
        region_row=spot_row,
        vcpu_required=4,
        memory_gb_required=16.0,
        base_duration_hours=2.0,
        workload_size_mb=200.0,
        data_transfer_gb=1.0,
        checkpoint_interval_hours=1.0,
        pricing_tier="spot",
        interruptions_count=1,
        realized_lost_work_hours=0.25,
        realized_recovery_restart_hours=0.05,
    )
    assert realized_spot.interruption_prob_hr == round(float(spot_row["spot_interruption_rate_hist"]), 6)

    # 6. Incomplete Spot dataset aborts 4-strategy benchmark explicitly without persisting partial rows
    bm_store = SQLiteStorageBackend(tmp_path / "bm_incomplete.db")
    incomplete_bm_df = regions_df.copy()
    incomplete_bm_df["spot_price_per_vcpu_hr"] = float("nan")
    with pytest.raises(ValueError, match="no partial comparison was produced or persisted"):
        run_benchmark(
            regions_df=incomplete_bm_df,
            jobs=[job],
            num_trials=2,
            seed=42,
            persist_to_storage=True,
            storage=bm_store,
        )
    assert bm_store.list_benchmark_runs() == []


def test_stage1_tier_pricing_provenance_defaults_and_compat(tmp_path: Path) -> None:
    from data.provenance import _attach_simulated_provenance_defaults

    expected_tier_cols = {
        "on_demand_pricing_source",
        "spot_pricing_source",
        "on_demand_pricing_provider",
        "spot_pricing_provider",
        "on_demand_pricing_fallback_reason",
        "spot_pricing_fallback_reason",
    }

    # 1. Legacy data/regions.csv without pricing_source -> all 6 fields default consistently
    sim_df = load_regions_data()
    assert expected_tier_cols.issubset(sim_df.columns)
    assert set(sim_df["pricing_source"]) == {"SIMULATED"}
    assert set(sim_df["on_demand_pricing_source"]) == {"SIMULATED"}
    assert set(sim_df["spot_pricing_source"]) == {"SIMULATED"}
    assert set(sim_df["on_demand_pricing_provider"]) == {"Local simulated regions.csv"}
    assert set(sim_df["spot_pricing_provider"]) == {"Local simulated regions.csv"}
    assert set(sim_df["on_demand_pricing_fallback_reason"]) == {""}
    assert set(sim_df["spot_pricing_fallback_reason"]) == {""}

    # _attach_simulated_provenance_defaults matches on raw CSV without pricing_source
    raw_legacy = pd.read_csv(PROJECT_ROOT / "data" / "regions.csv")
    attached_legacy = _attach_simulated_provenance_defaults(raw_legacy, "2026-12-30T13:00:00+00:00")
    assert expected_tier_cols.issubset(attached_legacy.columns)
    assert set(attached_legacy["on_demand_pricing_source"]) == {"SIMULATED"}
    assert set(attached_legacy["spot_pricing_source"]) == {"SIMULATED"}

    # 2. Legacy live CSV with REAL pricing_source (and missing provider/fallback columns)
    live_real_csv = tmp_path / "live_real.csv"
    real_src_df = raw_legacy.copy()
    real_src_df["pricing_source"] = "REAL"
    real_src_df.to_csv(live_real_csv, index=False)
    loaded_real = load_regions_data(live_real_csv)
    assert set(loaded_real["pricing_source"]) == {"REAL"}
    assert set(loaded_real["on_demand_pricing_source"]) == {"REAL"}
    assert set(loaded_real["spot_pricing_source"]) == {"REAL"}
    assert set(loaded_real["on_demand_pricing_provider"]) == {"Local simulated regions.csv"}
    assert set(loaded_real["spot_pricing_provider"]) == {"Local simulated regions.csv"}
    assert set(loaded_real["on_demand_pricing_fallback_reason"]) == {""}
    assert set(loaded_real["spot_pricing_fallback_reason"]) == {""}

    # 3. Legacy live CSV with UNAVAILABLE pricing_source + shared provider/reason
    live_unavail_csv = tmp_path / "live_unavail.csv"
    unavail_df = raw_legacy.copy()
    unavail_df["pricing_source"] = "UNAVAILABLE"
    unavail_df["pricing_provider"] = "Azure Retail Prices API"
    unavail_df["pricing_fallback_reason"] = "HTTP 503"
    unavail_df.to_csv(live_unavail_csv, index=False)
    loaded_unavail = load_regions_data(live_unavail_csv)
    assert set(loaded_unavail["pricing_source"]) == {"UNAVAILABLE"}
    assert set(loaded_unavail["on_demand_pricing_source"]) == {"UNAVAILABLE"}
    assert set(loaded_unavail["spot_pricing_source"]) == {"UNAVAILABLE"}
    assert set(loaded_unavail["on_demand_pricing_provider"]) == {"Azure Retail Prices API"}
    assert set(loaded_unavail["spot_pricing_provider"]) == {"Azure Retail Prices API"}
    assert set(loaded_unavail["on_demand_pricing_fallback_reason"]) == {"HTTP 503"}
    assert set(loaded_unavail["spot_pricing_fallback_reason"]) == {"HTTP 503"}

    # 4. Dataset already containing separate tier-specific provenance is never overwritten
    split_csv = tmp_path / "split_tiers.csv"
    split_df = raw_legacy.copy()
    split_df["pricing_source"] = "REAL"
    split_df["on_demand_pricing_source"] = "REAL"
    split_df["spot_pricing_source"] = "UNAVAILABLE"
    split_df["on_demand_pricing_provider"] = "AWS Public EC2 Pricing"
    split_df["spot_pricing_provider"] = "UNAVAILABLE"
    split_df["on_demand_pricing_fallback_reason"] = ""
    split_df["spot_pricing_fallback_reason"] = "No public Spot pricing API"
    split_df.to_csv(split_csv, index=False)

    loaded_split = load_regions_data(split_csv)
    reattached = _attach_simulated_provenance_defaults(loaded_split, "2026-12-30T14:00:00+00:00")
    reattached_twice = _attach_simulated_provenance_defaults(reattached, "2026-12-30T15:00:00+00:00")
    for frame in (loaded_split, reattached, reattached_twice):
        assert set(frame["pricing_source"]) == {"REAL"}  # unchanged legacy column
        assert set(frame["on_demand_pricing_source"]) == {"REAL"}
        assert set(frame["spot_pricing_source"]) == {"UNAVAILABLE"}
        assert set(frame["on_demand_pricing_provider"]) == {"AWS Public EC2 Pricing"}
        assert set(frame["spot_pricing_provider"]) == {"UNAVAILABLE"}
        assert set(frame["spot_pricing_fallback_reason"]) == {"No public Spot pricing API"}


def test_stage2_independent_azure_pricing_validation_and_provenance() -> None:
    from data.provenance import FetchResult
    from data.validation import validate_azure_pricing_tiers

    def _make_az(od_vm, od_vcpu, sp_vm, sp_vcpu, arm="eastus", currency="USD", units="USD/vCPU-hr (memory bundled in VM rate)"):
        return FetchResult(
            status="REAL",
            provider=f"Azure Retail Prices API (Standard_D4s_v5, Linux, {arm})",
            units=units,
            retrieved_at="2026-12-30T13:15:00+00:00",
            data={
                "on_demand_vm_hr": od_vm,
                "on_demand_price_per_vcpu_hr": od_vcpu,
                "spot_vm_hr": sp_vm,
                "spot_price_per_vcpu_hr": sp_vcpu,
                "currency": currency,
            },
        )

    # 1. Both valid
    res_both = _make_az(0.192, 0.048, 0.04, 0.01)
    tv_both = validate_azure_pricing_tiers(res_both, "us-east-1-sim")
    assert tv_both["on_demand_ok"] is True and tv_both["spot_ok"] is True
    assert validate_azure_pricing_result(res_both, "us-east-1-sim")[0] is True

    # 2. On-Demand valid, Spot missing -> OD valid, Spot invalid (legacy strict validator stays False)
    res_od_only = _make_az(0.192, 0.048, None, None)
    tv_od = validate_azure_pricing_tiers(res_od_only, "us-east-1-sim")
    assert tv_od["on_demand_ok"] is True and tv_od["spot_ok"] is False
    assert validate_azure_pricing_result(res_od_only, "us-east-1-sim")[0] is False

    # 3. Spot valid, On-Demand missing -> Spot valid, OD invalid
    res_sp_only = _make_az(None, None, 0.04, 0.01)
    tv_sp = validate_azure_pricing_tiers(res_sp_only, "us-east-1-sim")
    assert tv_sp["on_demand_ok"] is False and tv_sp["spot_ok"] is True
    assert validate_azure_pricing_result(res_sp_only, "us-east-1-sim")[0] is False

    # 4. Both missing -> both invalid
    res_none = _make_az(None, None, None, None)
    tv_none = validate_azure_pricing_tiers(res_none, "us-east-1-sim")
    assert tv_none["on_demand_ok"] is False and tv_none["spot_ok"] is False

    # 5. Negative, zero, NaN, inf, bool, and malformed values rejected cleanly without crashing
    for bad in (-0.1, 0.0, float("nan"), float("inf"), True, "not-a-number"):
        tv_bad_sp = validate_azure_pricing_tiers(_make_az(0.192, 0.048, bad, bad), "us-east-1-sim")
        assert tv_bad_sp["on_demand_ok"] is True
        assert tv_bad_sp["spot_ok"] is False
        tv_bad_od = validate_azure_pricing_tiers(_make_az(bad, bad, 0.04, 0.01), "us-east-1-sim")
        assert tv_bad_od["on_demand_ok"] is False
        assert tv_bad_od["spot_ok"] is True

    # 6. Region mismatch, currency mismatch, unit mismatch reject both tiers
    assert validate_azure_pricing_tiers(res_both, "eu-north-1-sim")["common_ok"] is False
    assert validate_azure_pricing_tiers(_make_az(0.192, 0.048, 0.04, 0.01, currency="EUR"), "us-east-1-sim")["on_demand_ok"] is False
    assert validate_azure_pricing_tiers(_make_az(0.192, 0.048, 0.04, 0.01, units="EUR/hr"), "us-east-1-sim")["spot_ok"] is False

    # Anomalous Spot > On-Demand invalidates Spot only while keeping valid On-Demand
    tv_anom = validate_azure_pricing_tiers(_make_az(0.192, 0.048, 0.24, 0.06), "us-east-1-sim")
    assert tv_anom["on_demand_ok"] is True and tv_anom["spot_ok"] is False
    assert any("Anomalous" in m for m in tv_anom["spot_issues"])

    # 7. fetch_real_regional_data with On-Demand-only Azure items (strict UNAVAILABLE & simulated fallback)
    def fake_od_only_get(url: str, params=None, headers=None, timeout=None):
        if url == AZURE_RETAIL_PRICES_URL:
            f = (params or {}).get("$filter", "")
            for arm in ("eastus", "swedencentral", "centralindia"):
                if f"armRegionName eq '{arm}'" in f:
                    return _FakeTextResponse(
                        200,
                        json_payload={
                            "Items": [
                                {
                                    "productName": "Virtual Machines Dsv5 Series",
                                    "skuName": "Standard_D4s_v5",
                                    "unitOfMeasure": "1 Hour",
                                    "retailPrice": 0.192,
                                    "currencyCode": "USD",
                                }
                            ]
                        },
                    )
        return _FakeTextResponse(503, json_payload={})

    bundle_strict = fetch_real_regional_data(
        include_uk_region=False,
        save_cache=False,
        allow_simulated_fallback=False,
        http_get=fake_od_only_get,
    )
    assert set(bundle_strict.df["on_demand_pricing_source"]) == {"REAL"}
    assert set(bundle_strict.df["spot_pricing_source"]) == {"UNAVAILABLE"}
    assert set(bundle_strict.df["pricing_source"]) == {"PARTIAL_REAL"}
    assert (bundle_strict.df["on_demand_price_per_vcpu_hr"] == 0.048).all()
    assert bundle_strict.df["spot_price_per_vcpu_hr"].isna().all()
    assert bundle_strict.df["spot_pricing_fallback_reason"].str.len().gt(0).all()

    bundle_fb = fetch_real_regional_data(
        include_uk_region=False,
        save_cache=False,
        allow_simulated_fallback=True,
        http_get=fake_od_only_get,
    )
    assert set(bundle_fb.df["on_demand_pricing_source"]) == {"REAL"}
    assert set(bundle_fb.df["spot_pricing_source"]) == {"SIMULATED"}
    assert set(bundle_fb.df["pricing_source"]) == {"PARTIAL_REAL"}
    assert (bundle_fb.df["on_demand_price_per_vcpu_hr"] == 0.048).all()
    assert bundle_fb.df["spot_price_per_vcpu_hr"].notna().all()
    assert bundle_fb.df["spot_pricing_fallback_reason"].str.contains("UNAVAILABLE").all()
    assert (bundle_fb.df["memory_price_per_gb_hr"] > 0.0).all()  # RAM kept for simulated Spot fallback


def test_stage3_tier_aware_validation_partial_real_and_provenance(tmp_path: Path) -> None:
    from data.provenance import (
        build_field_provenance_rows,
        derive_pricing_source,
        resolve_tier_pricing_source,
    )

    # 1. Exact symmetric truth table for derive_pricing_source()
    expected_rules = {
        ("REAL", "REAL"): "REAL",
        ("SIMULATED", "SIMULATED"): "SIMULATED",
        ("UNAVAILABLE", "UNAVAILABLE"): "UNAVAILABLE",
        ("REAL", "SIMULATED"): "PARTIAL_REAL",
        ("SIMULATED", "REAL"): "PARTIAL_REAL",
        ("REAL", "UNAVAILABLE"): "PARTIAL_REAL",
        ("UNAVAILABLE", "REAL"): "PARTIAL_REAL",
        ("SIMULATED", "UNAVAILABLE"): "UNAVAILABLE",
        ("UNAVAILABLE", "SIMULATED"): "UNAVAILABLE",
    }
    for (od, sp), expected in expected_rules.items():
        assert derive_pricing_source(od, sp) == expected

    regions_df = load_regions_data()
    job = JobSpec(
        job_id="TC-STG3",
        job_name="Stage 3 Tier Test",
        workload_size_records=400,
        workload_size_mb=200.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
    )

    # 2. Traditional works when On-Demand is REAL and Spot is UNAVAILABLE; rejects OD UNAVAILABLE
    od_real_sp_unavail = regions_df.copy()
    od_real_sp_unavail["on_demand_pricing_source"] = "REAL"
    od_real_sp_unavail["spot_pricing_source"] = "UNAVAILABLE"
    od_real_sp_unavail["pricing_source"] = "PARTIAL_REAL"
    od_real_sp_unavail["spot_price_per_vcpu_hr"] = float("nan")
    od_real_sp_unavail["spot_interruption_rate_hist"] = float("nan")
    trad_res = schedule_traditional(job, od_real_sp_unavail)
    assert trad_res.pricing_tier == "on_demand"
    assert trad_res.predicted_interruption_prob == 0.0
    assert math.isfinite(trad_res.estimated_cost_usd)
    ex_trad = explain_decision(trad_res, regions_df=od_real_sp_unavail)
    assert ex_trad.provenance["on_demand_pricing_source"] == "REAL"
    assert ex_trad.provenance["spot_pricing_source"] == "UNAVAILABLE"
    assert ex_trad.provenance["pricing_source"] == "PARTIAL_REAL"
    assert any("mixed" in w.lower() for w in ex_trad.provenance_warnings)

    for fn in (schedule_cost_only, schedule_carbon_only, schedule_terracompute):
        with pytest.raises(ValueError, match="No valid scheduling candidates"):
            if fn is schedule_terracompute:
                fn(job, od_real_sp_unavail, use_ml_predictions=False)
            else:
                fn(job, od_real_sp_unavail)

    # 3. Spot strategies work when Spot is REAL and On-Demand is UNAVAILABLE; Traditional rejects it
    sp_real_od_unavail = regions_df.copy()
    sp_real_od_unavail["on_demand_pricing_source"] = "UNAVAILABLE"
    sp_real_od_unavail["spot_pricing_source"] = "REAL"
    sp_real_od_unavail["pricing_source"] = "PARTIAL_REAL"
    sp_real_od_unavail["on_demand_price_per_vcpu_hr"] = float("nan")
    with pytest.raises(ValueError, match="No valid scheduling candidates"):
        schedule_traditional(job, sp_real_od_unavail)
    c_dec = schedule_cost_only(job, sp_real_od_unavail)
    g_dec = schedule_carbon_only(job, sp_real_od_unavail)
    t_dec = schedule_terracompute(job, sp_real_od_unavail, use_ml_predictions=False)
    for d in (c_dec, g_dec, t_dec):
        assert math.isfinite(d.estimated_cost_usd)
        ex_s = explain_decision(d, regions_df=sp_real_od_unavail)
        assert ex_s.provenance["spot_pricing_source"] == "REAL"
        assert ex_s.provenance["on_demand_pricing_source"] == "UNAVAILABLE"
        assert ex_s.provenance["pricing_source"] == "PARTIAL_REAL"

    # 4. Equivalent valid datasets with vs without tier columns yield identical CP-SAT objective
    legacy_df = regions_df.drop(
        columns=[
            "on_demand_pricing_source",
            "spot_pricing_source",
            "on_demand_pricing_provider",
            "spot_pricing_provider",
            "on_demand_pricing_fallback_reason",
            "spot_pricing_fallback_reason",
        ]
    )
    assert resolve_tier_pricing_source(legacy_df.iloc[0], "on_demand") == "SIMULATED"
    t_with_tier = schedule_terracompute(job, regions_df, use_ml_predictions=False)
    t_legacy = schedule_terracompute(job, legacy_df, use_ml_predictions=False)
    assert t_with_tier.region == t_legacy.region
    assert t_with_tier.start_hour == t_legacy.start_hour
    assert t_with_tier.objective_score == t_legacy.objective_score

    # 5. Provenance counts (no double-counting), field rows, unavailable fields & disparity detection
    prov_sim = extract_dataset_provenance_metadata(regions_df)
    assert prov_sim["simulated_field_count"] == 15
    assert prov_sim["unavailable_fields"] == []

    od_real_sp_sim = regions_df.copy()
    od_real_sp_sim["on_demand_pricing_source"] = "REAL"
    od_real_sp_sim["spot_pricing_source"] = "SIMULATED"
    od_real_sp_sim["on_demand_pricing_provider"] = "Azure OD"
    od_real_sp_sim["spot_pricing_provider"] = "Local simulated regions.csv"
    prov_mixed = extract_dataset_provenance_metadata(od_real_sp_sim)
    assert prov_mixed["dataset_mode"] == "REAL_HYBRID"
    assert prov_mixed["simulated_field_count"] == 14  # 11 core + spot + mem + carbon
    assert "PARTIAL_REAL" in prov_mixed["pricing_source"]
    assert "REAL" in prov_mixed["on_demand_pricing_source"]
    assert "SIMULATED" in prov_mixed["spot_pricing_source"]

    prov_unavail = extract_dataset_provenance_metadata(od_real_sp_unavail)
    assert any(f.endswith(":spot_pricing") for f in prov_unavail["unavailable_fields"])
    assert not any(f.endswith(":on_demand_pricing") for f in prov_unavail["unavailable_fields"])
    f_rows = build_field_provenance_rows(od_real_sp_unavail)
    groups = {r["field_group"] for r in f_rows}
    assert "Cloud VM Pricing (On-Demand)" in groups
    assert "Cloud VM Pricing (Spot)" in groups

    # Disparity detected independently on Spot tier even when On-Demand is uniform REAL
    disp_df = regions_df.copy()
    disp_df["on_demand_pricing_source"] = "REAL"
    disp_df["spot_pricing_source"] = "REAL"
    disp_df.loc[disp_df["region"] == "ap-south-1-sim", "spot_pricing_source"] = "SIMULATED"
    disp_warns = detect_regional_availability_disparity(disp_df)
    assert any("Spot cloud pricing" in w for w in disp_warns)
    assert not any("On-Demand cloud pricing" in w for w in disp_warns)

    # 6. Benchmark metadata, CSV export, CLI report, and legacy benchmark metadata compat
    bm = run_benchmark(
        regions_df=od_real_sp_sim,
        jobs=[job],
        num_trials=2,
        seed=42,
        persist_to_storage=False,
    )
    assert "PARTIAL_REAL" in bm.metadata["pricing_source"]
    assert "REAL" in bm.metadata["on_demand_pricing_source"]
    assert "SIMULATED" in bm.metadata["spot_pricing_source"]
    export_df = attach_provenance_to_export_df(pd.DataFrame(bm.summary_rows), bm.metadata)
    assert "on_demand_pricing_source" in export_df.columns
    assert "spot_pricing_source" in export_df.columns
    assert export_df["pricing_source"].str.contains("PARTIAL_REAL").all()
    cli_txt = format_benchmark_report(bm, saved_to_storage=False)
    assert "On-Demand Price :" in cli_txt and "Spot Price      :" in cli_txt

    # Legacy metadata without tier keys still renders cleanly
    legacy_meta = {"dataset_mode": "SIMULATED", "pricing_source": "SIMULATED", "carbon_source": "SIMULATED"}
    legacy_exp = attach_provenance_to_export_df(pd.DataFrame(bm.summary_rows), legacy_meta)
    assert (legacy_exp["on_demand_pricing_source"] == "SIMULATED").all()
    assert (legacy_exp["spot_pricing_source"] == "SIMULATED").all()
    legacy_bm_ex = explain_benchmark_summary(bm.summary_rows, metadata=legacy_meta)
    assert all("On-Demand Prov." in r and "Spot Prov." in r for r in legacy_bm_ex)


def test_stage5_carbon_validation_tariff_provenance_and_energy_transparency(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from data.carbon_intensity import (
        fetch_electricity_maps_carbon_intensity,
        fetch_uk_carbon_intensity_24h,
    )
    from data.electricity_tariff import (
        estimate_electricity_cost_from_tariff,
        fetch_electricity_tariff_bundle,
        fetch_se3_wholesale_spot_tariff,
        load_cached_electricity_tariff_bundle,
        validate_electricity_tariff,
    )

    ref_now = datetime(2026, 12, 30, 17, 15, tzinfo=timezone.utc)

    # 1. UK NESO 24h: rejects >2000 gCO2/kWh outlier & detects stale forecast window
    uk_payload = {
        "data": [
            {
                "from": "2026-12-30T08:00Z",
                "to": "2026-12-30T08:30Z",
                "intensity": {"forecast": 120, "actual": 115},
            },
            {
                "from": "2026-12-30T08:30Z",
                "to": "2026-12-30T09:00Z",
                "intensity": {"forecast": 5000, "actual": None},  # outlier > 2000
            },
        ]
    }
    res_uk = fetch_uk_carbon_intensity_24h(
        http_get=lambda url, timeout=None: _FakeTextResponse(200, json_payload=uk_payload),
        max_age_hours=6.0,
        now_utc=ref_now,
    )
    assert res_uk.status == "REAL"
    assert res_uk.data["hourly_ci"][0] == 115.0
    assert res_uk.data["timestamp_validation"]["invalid_values"] == 1
    assert res_uk.data["timestamp_validation"]["is_stale"] is True
    assert res_uk.data["timestamp_validation"]["freshness"] == "STALE"

    # 2. Electricity Maps: unsupported zone, missing key, HTTP 401/403 (no token leak!), invalid ts, valid parse
    res_bad_zone = fetch_electricity_maps_carbon_intensity(zone="XX-INVALID", api_key="secret-tok-123")
    assert res_bad_zone.status == "UNAVAILABLE"
    assert "Unsupported" in res_bad_zone.error

    res_no_key = fetch_electricity_maps_carbon_intensity(zone="SE-SE3", api_key="")
    assert res_no_key.status == "UNAVAILABLE"
    assert "ELECTRICITYMAPS_API_KEY" in res_no_key.error

    secret_token = "SUPER_SECRET_KEY_ABC"
    res_401 = fetch_electricity_maps_carbon_intensity(
        zone="SE-SE3",
        api_key=secret_token,
        http_get=lambda url, params=None, headers=None, timeout=None: _FakeTextResponse(401, json_payload={}),
    )
    assert res_401.status == "UNAVAILABLE"
    assert "401" in res_401.error and "authentication" in res_401.error.lower()
    assert secret_token not in res_401.error

    res_bad_exc = fetch_electricity_maps_carbon_intensity(
        zone="SE-SE3",
        api_key=secret_token,
        http_get=lambda url, params=None, headers=None, timeout=None: (_ for _ in ()).throw(
            RuntimeError(f"leak attempt {secret_token}")
        ),
    )
    assert res_bad_exc.status == "UNAVAILABLE"
    assert secret_token not in res_bad_exc.error
    assert "[REDACTED]" in res_bad_exc.error

    res_bad_ts = fetch_electricity_maps_carbon_intensity(
        zone="SE-SE3",
        api_key=secret_token,
        http_get=lambda url, params=None, headers=None, timeout=None: _FakeTextResponse(
            200, json_payload={"carbonIntensity": 42.5, "datetime": "not-a-timestamp"}
        ),
    )
    assert res_bad_ts.status == "UNAVAILABLE"
    assert "Invalid observation timestamp" in res_bad_ts.error

    res_bad_ci = fetch_electricity_maps_carbon_intensity(
        zone="SE-SE3",
        api_key=secret_token,
        http_get=lambda url, params=None, headers=None, timeout=None: _FakeTextResponse(
            200, json_payload={"carbonIntensity": 9999.0, "datetime": "2026-12-30T17:00:00Z"}
        ),
    )
    assert res_bad_ci.status == "UNAVAILABLE"

    res_em_ok = fetch_electricity_maps_carbon_intensity(
        zone="se-se3",
        api_key=secret_token,
        http_get=lambda url, params=None, headers=None, timeout=None: _FakeTextResponse(
            200,
            json_payload={
                "carbonIntensity": 38.4,
                "datetime": "2026-12-30T16:45:00Z",
                "isEstimated": False,
            },
        ),
        max_age_hours=6.0,
        now_utc=ref_now,
    )
    assert res_em_ok.status == "REAL"
    assert res_em_ok.data["zone"] == "SE-SE3"
    assert res_em_ok.data["carbon_intensity_gco2_per_kwh"] == 38.4
    assert res_em_ok.data["freshness"] == "FRESH"
    assert res_em_ok.data["is_stale"] is False

    # 3. Tariff validation rules (currency/unit mismatch, non-finite, stale, wholesale != industrial)
    tv_ok = validate_electricity_tariff(
        price_per_kwh=0.055,
        currency="EUR",
        units="EUR/kWh",
        tariff_type="WHOLESALE_SPOT",
        status="REAL",
        valid_from="2026-12-30T16:00:00Z",
        valid_to="2026-12-30T17:00:00Z",
        now_utc=ref_now,
    )
    assert tv_ok["effective_status"] == "REAL"
    assert tv_ok["is_industrial_datacenter_tariff"] is False
    assert tv_ok["freshness"] == "FRESH"

    # Unit/currency mismatch downgrades REAL -> UNAVAILABLE (no false REAL provenance!)
    tv_mismatch = validate_electricity_tariff(
        price_per_kwh=0.055,
        currency="EUR",
        units="USD/kWh",
        tariff_type="WHOLESALE_SPOT",
        status="REAL",
    )
    assert tv_mismatch["effective_status"] == "UNAVAILABLE"
    assert tv_mismatch["price_per_kwh"] is None

    for bad_price in (-0.01, float("nan"), float("inf"), "abc", True, None):
        tv_bad = validate_electricity_tariff(
            price_per_kwh=bad_price,
            currency="EUR",
            units="EUR/kWh",
            tariff_type="INDUSTRIAL_TARIFF",
            status="REAL",
        )
        assert tv_bad["effective_status"] == "UNAVAILABLE"

    tv_stale = validate_electricity_tariff(
        price_per_kwh=0.05,
        currency="EUR",
        units="EUR/kWh",
        tariff_type="WHOLESALE_SPOT",
        status="REAL",
        valid_from="2026-12-20T10:00:00Z",
        valid_to="2026-12-20T11:00:00Z",
        max_age_hours=36.0,
        now_utc=ref_now,
    )
    assert tv_stale["is_stale"] is True
    assert tv_stale["freshness"] == "STALE"

    # 4. SE3 wholesale spot fetcher & full bundle (mocked HTTP, no network dependency)
    se3_payload = [
        {
            "SEK_per_kWh": 0.62,
            "EUR_per_kWh": 0.055,
            "EXR": 11.27,
            "time_start": "2026-12-30T18:00:00+01:00",
            "time_end": "2026-12-30T19:00:00+01:00",
        }
    ]
    bundle = fetch_electricity_tariff_bundle(
        http_get=lambda url, timeout=None: _FakeTextResponse(200, json_payload=se3_payload),
        save_cache=False,
        now_utc=ref_now,
    )
    assert bundle.summary["real_industrial_tariff_regions"] == 0
    assert bundle.summary["real_wholesale_spot_regions"] == 1
    assert bundle.summary["unavailable_regions"] == 3
    by_reg = {r["region"]: r for r in bundle.rows}
    assert by_reg["eu-north-1-sim"]["status"] == "REAL"
    assert by_reg["eu-north-1-sim"]["tariff_type"] == "WHOLESALE_SPOT"
    assert by_reg["eu-north-1-sim"]["is_industrial_datacenter_tariff"] is False
    assert by_reg["eu-north-1-sim"]["currency"] == "EUR"
    assert by_reg["eu-north-1-sim"]["secondary_currency"] == "SEK"
    for unavail_reg in ("us-east-1-sim", "ap-south-1-sim", "uk-south-gb"):
        assert by_reg[unavail_reg]["status"] == "UNAVAILABLE"
        assert by_reg[unavail_reg]["price_per_kwh"] is None
        assert by_reg[unavail_reg]["fallback_reason"]

    # SE3 failure degrades cleanly to UNAVAILABLE
    se3_fail = fetch_se3_wholesale_spot_tariff(
        target_date_utc=ref_now,
        http_get=lambda url, timeout=None: _FakeTextResponse(503, json_payload={}),
    )
    assert se3_fail["status"] == "UNAVAILABLE"
    assert "503" in se3_fail["fallback_reason"]

    # Corrupt/missing tariff cache loads cleanly as None
    assert load_cached_electricity_tariff_bundle(tmp_path / "does_not_exist.json") is None

    # 5. Tariff-based electricity cost helper keeps original currency and rejects UNAVAILABLE
    ind_cost = estimate_electricity_cost_from_tariff(0.5, by_reg["eu-north-1-sim"])
    assert ind_cost is not None
    assert ind_cost["currency"] == "EUR"
    assert ind_cost["tariff_type"] == "WHOLESALE_SPOT"
    assert math.isclose(ind_cost["estimated_electricity_cost"], 0.5 * 0.055, rel_tol=1e-5)
    assert estimate_electricity_cost_from_tariff(0.5, by_reg["us-east-1-sim"]) is None
    assert estimate_electricity_cost_from_tariff(float("nan"), by_reg["eu-north-1-sim"]) is None

    # 6. Energy calculation transparency: IT + PUE overhead == total_energy_kwh (both functions)
    regions_df = load_regions_data()
    sample_row = regions_df.iloc[0].to_dict()
    est_bd = estimate_job_metrics(
        region_row=sample_row,
        vcpu_required=4,
        memory_gb_required=16.0,
        duration_hours=2.0,
        workload_size_mb=500.0,
        data_transfer_gb=1.0,
        checkpoint_interval_hours=1.0,
        pricing_tier="spot",
    )
    assert est_bd.it_power_kw > 0.0
    assert est_bd.pue >= 1.0
    assert math.isclose(
        est_bd.it_workload_energy_kwh + est_bd.pue_overhead_energy_kwh,
        est_bd.total_energy_kwh,
        abs_tol=1e-4,
    )
    from carbon.calculator import calculate_realized_run_metrics

    realized_bd = calculate_realized_run_metrics(
        region_row=sample_row,
        vcpu_required=4,
        memory_gb_required=16.0,
        base_duration_hours=2.0,
        workload_size_mb=500.0,
        data_transfer_gb=1.0,
        checkpoint_interval_hours=1.0,
        pricing_tier="on_demand",
        interruptions_count=0,
        realized_lost_work_hours=0.0,
        realized_recovery_restart_hours=0.0,
    )
    assert math.isclose(
        realized_bd.it_workload_energy_kwh + realized_bd.pue_overhead_energy_kwh,
        realized_bd.total_energy_kwh,
        abs_tol=1e-4,
    )
    assert math.isclose(realized_bd.total_energy_kwh, realized_bd.it_workload_energy_kwh * realized_bd.pue, abs_tol=1e-4)

    # 7. All four schedulers remain fully compatible with updated regional dataset & breakdown
    job = JobSpec(
        job_id="TC-STG5",
        job_name="Stage 5 Scheduler Check",
        workload_size_records=200,
        workload_size_mb=100.0,
        estimated_duration_hours=2.0,
        deadline_hours=12,
        vcpu_required=4,
        memory_gb_required=16.0,
        checkpoint_interval_hours=1.0,
        data_transfer_gb=1.0,
    )
    for dec in (
        schedule_traditional(job, regions_df),
        schedule_cost_only(job, regions_df),
        schedule_carbon_only(job, regions_df),
        schedule_terracompute(job, regions_df, use_ml_predictions=False),
    ):
        assert math.isfinite(dec.estimated_energy_kwh) and dec.estimated_energy_kwh > 0.0
        assert math.isfinite(dec.estimated_co2e_kg) and dec.estimated_co2e_kg >= 0.0


def test_optimization_weights_savings_labels_and_strategy_highlights() -> None:
    from evaluation.metrics import (
        compute_savings_pct,
        compute_strategy_highlights,
        format_savings_label,
    )

    # 1. Exact formula sign & safe guards against div-by-zero / non-finite
    assert compute_savings_pct(100.0, 60.0) == 40.0
    assert compute_savings_pct(100.0, 125.0) == -25.0
    assert compute_savings_pct(0.0, 50.0) == 0.0
    assert compute_savings_pct(float("nan"), 50.0) == 0.0
    assert compute_savings_pct(100.0, float("inf")) == 0.0

    assert format_savings_label(37.92, "TerraCompute") == "37.92% saved vs Traditional"
    assert format_savings_label(-12.5, "Cost-Only") == "12.50% higher than Traditional"
    assert format_savings_label(0.0, "Traditional") == "Baseline (0.00%)"

    # 2. OptimizerWeights safe normalization (negative / zero-sum)
    zero_w = OptimizerWeights(cost=0.0, carbon=0.0, risk=0.0, recovery=0.0).normalized()
    assert math.isclose(sum(zero_w.values()), 1.0, abs_tol=1e-9)
    neg_w = OptimizerWeights(cost=-1.0, carbon=2.0, risk=0.0, recovery=0.0).normalized()
    assert neg_w["cost"] == 0.0 and math.isclose(neg_w["carbon"], 1.0, abs_tol=1e-9)

    # 3. Dynamic highlights edge cases & non-hardcoded winner selection
    assert compute_strategy_highlights([]) == {}
    sample_rows = [
        {"strategy": "Traditional", "total_cost_usd": 40.0, "total_co2e_kg": 3.0, "deadline_success_rate_pct": 100.0, "recovery_overhead_pct": 2.0},
        {"strategy": "Cost-Only", "total_cost_usd": 20.0, "total_co2e_kg": 6.0, "deadline_success_rate_pct": 100.0, "recovery_overhead_pct": 14.0},
        {"strategy": "Carbon-Only", "total_cost_usd": 26.0, "total_co2e_kg": 0.2, "deadline_success_rate_pct": 95.0, "recovery_overhead_pct": 7.0},
        {"strategy": "TerraCompute", "total_cost_usd": 24.0, "total_co2e_kg": 0.25, "deadline_success_rate_pct": 100.0, "recovery_overhead_pct": 6.0},
    ]
    hl = compute_strategy_highlights(sample_rows)
    assert hl["best_cost"]["strategy"] == "Cost-Only"
    assert hl["best_carbon"]["strategy"] == "Carbon-Only"
    assert hl["best_overall"]["strategy"] == "TerraCompute"

    # 4. Reproducible full benchmark with optimized default weights
    regions_df = load_regions_data()
    bm1 = run_benchmark(regions_df, num_jobs=12, num_trials=20, seed=42, persist_to_storage=False)
    bm2 = run_benchmark(regions_df, num_jobs=12, num_trials=20, seed=42, persist_to_storage=False)
    tc1 = next(r for r in bm1.summary_rows if r["strategy"] == "TerraCompute")
    tc2 = next(r for r in bm2.summary_rows if r["strategy"] == "TerraCompute")
    assert tc1 == tc2  # exact reproducibility
    assert tc1["cost_saving_vs_traditional_pct"] > 30.0
    assert tc1["co2e_saving_vs_traditional_pct"] > 90.0
    assert tc1["deadline_success_rate_pct"] >= 99.0

