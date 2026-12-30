"""Machine learning package for Spot interruption probability estimation."""

from typing import Any

_TRAIN_EXPORTS = frozenset(
    {
        "train_and_save_model",
        "generate_synthetic_interruption_data",
        "NUMERIC_FEATURES",
        "CATEGORICAL_FEATURES",
        "MODEL_PATH",
        "METRICS_PATH",
        "SYNTHETIC_DATA_PATH",
    }
)

_PREDICT_EXPORTS = frozenset(
    {
        "load_model_artifact",
        "load_model_metrics",
        "predict_single",
        "score_region_slots",
        "classify_risk_level",
    }
)

__all__ = [
    "train_and_save_model",
    "generate_synthetic_interruption_data",
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "MODEL_PATH",
    "METRICS_PATH",
    "SYNTHETIC_DATA_PATH",
    "load_model_artifact",
    "load_model_metrics",
    "predict_single",
    "score_region_slots",
    "classify_risk_level",
]


def __getattr__(name: str) -> Any:
    if name in _TRAIN_EXPORTS:
        from ml import train

        return getattr(train, name)
    if name in _PREDICT_EXPORTS:
        from ml import predict

        return getattr(predict, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

