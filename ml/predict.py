"""Inference utilities for Spot interruption probability estimation.

All predictions produced here come from the local Random Forest model trained on
SYNTHETIC historical records and are explicitly flagged as synthetic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import json
import math

import joblib
import pandas as pd

from ml.train import (
    CATEGORICAL_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    train_and_save_model,
)

_MODEL_CACHE: Optional[Dict[str, Any]] = None


def load_model_artifact(
    model_path: Path = MODEL_PATH,
    auto_train: bool = True,
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Load the saved Random Forest artifact, optionally auto-training if missing."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None and not force_reload and model_path == MODEL_PATH:
        return _MODEL_CACHE

    if not model_path.exists():
        if not auto_train:
            raise FileNotFoundError(
                f"Trained ML model not found at {model_path}. Run `python -m ml.train` first."
            )
        train_and_save_model(model_path=model_path)

    artifact = joblib.load(model_path)
    if model_path == MODEL_PATH:
        _MODEL_CACHE = artifact
    return artifact


def load_model_metrics(
    metrics_path: Path = METRICS_PATH,
    auto_train: bool = True,
) -> Dict[str, Any]:
    """Load evaluation metrics JSON for the trained Random Forest model."""
    if not metrics_path.exists():
        if not auto_train:
            raise FileNotFoundError(f"Model metrics not found at {metrics_path}.")
        train_and_save_model(metrics_path=metrics_path)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def classify_risk_level(prob: float) -> str:
    """Map an hourly or job interruption probability to a readable risk band."""
    if prob < 0.12:
        return "Low"
    if prob < 0.28:
        return "Medium"
    return "High"


def predict_single(
    region: str,
    hour_of_day: int,
    day_of_week: int,
    spot_to_ondemand_ratio: float,
    price_volatility_index: float,
    demand_level: float,
    carbon_intensity_gco2_per_kwh: float,
    vcpu_requested: int,
    memory_gb_requested: float,
    duration_hours: float,
    hist_interruption_rate: float,
    availability_score: float,
    model_path: Path = MODEL_PATH,
) -> Dict[str, Any]:
    """Predict hourly and job-level Spot interruption probability for one job profile."""
    artifact = load_model_artifact(model_path=model_path, auto_train=True)
    model = artifact["model"]

    row = pd.DataFrame(
        [
            {
                "region": str(region),
                "hour_of_day": int(hour_of_day),
                "day_of_week": int(day_of_week),
                "spot_to_ondemand_ratio": float(spot_to_ondemand_ratio),
                "price_volatility_index": float(price_volatility_index),
                "demand_level": float(demand_level),
                "carbon_intensity_gco2_per_kwh": float(carbon_intensity_gco2_per_kwh),
                "vcpu_requested": int(vcpu_requested),
                "memory_gb_requested": float(memory_gb_requested),
                "duration_hours": float(duration_hours),
                "hist_interruption_rate": float(hist_interruption_rate),
                "availability_score": float(availability_score),
            }
        ]
    )[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    p_hr = float(model.predict_proba(row)[0, 1])
    p_hr = min(max(p_hr, 0.001), 0.995)
    lam = -math.log(1.0 - p_hr)
    expected_interruptions = lam * float(duration_hours)
    p_job = 1.0 - math.exp(-expected_interruptions)

    return {
        "hourly_interruption_prob": round(p_hr, 4),
        "job_interruption_prob": round(p_job, 4),
        "expected_interruptions": round(expected_interruptions, 4),
        "risk_level_hourly": classify_risk_level(p_hr),
        "risk_level_job": classify_risk_level(p_job),
        "model_variant": artifact.get("selected_variant", "random_forest"),
        "prediction_source": "SYNTHETIC_RF_MODEL",
        "disclaimer": (
            "Predicted from a Random Forest model trained on synthetic data — "
            "not a live cloud-provider forecast."
        ),
    }


def score_region_slots(
    regions_df: pd.DataFrame,
    vcpu_required: int,
    memory_gb_required: float,
    duration_hours: float,
    day_of_week: int = 2,
    model_path: Path = MODEL_PATH,
) -> pd.DataFrame:
    """Batch-score all (region, hour_offset) candidate slots for a given job."""
    artifact = load_model_artifact(model_path=model_path, auto_train=True)
    model = artifact["model"]

    scored = regions_df.copy()
    features_df = pd.DataFrame(
        {
            "region": scored["region"].astype(str),
            "hour_of_day": scored["hour_of_day"].astype(int),
            "day_of_week": int(day_of_week),
            "spot_to_ondemand_ratio": (
                scored["spot_price_per_vcpu_hr"] / scored["on_demand_price_per_vcpu_hr"]
            ).clip(0.05, 1.0),
            "price_volatility_index": scored["price_volatility_index"].astype(float),
            "demand_level": scored["demand_level"].astype(float),
            "carbon_intensity_gco2_per_kwh": scored["carbon_intensity_gco2_per_kwh"].astype(float),
            "vcpu_requested": int(vcpu_required),
            "memory_gb_requested": float(memory_gb_required),
            "duration_hours": float(duration_hours),
            "hist_interruption_rate": scored["spot_interruption_rate_hist"].astype(float),
            "availability_score": scored["availability_score"].astype(float),
        }
    )[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    probs = model.predict_proba(features_df)[:, 1].clip(0.001, 0.995)
    lam = -pd.Series(probs, index=scored.index).apply(lambda p: math.log(1.0 - p))
    exp_int = lam * float(duration_hours)
    p_job = exp_int.apply(lambda l: 1.0 - math.exp(-l))

    scored["predicted_interruption_prob_hr"] = probs.round(4)
    scored["expected_interruptions"] = exp_int.round(4)
    scored["predicted_interruption_prob_job"] = p_job.round(4)
    scored["risk_level"] = scored["predicted_interruption_prob_hr"].apply(classify_risk_level)
    scored["prediction_source"] = "SYNTHETIC_RF_MODEL"
    return scored
