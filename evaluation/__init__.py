
"""Evaluation metrics and multi-strategy benchmark suite for TerraCompute."""

from evaluation.metrics import (
    STRATEGY_ORDER,
    compute_savings_pct,
    summarize_strategy_metrics,
    build_comparison_dataframe,
)

__all__ = [
    "STRATEGY_ORDER",
    "compute_savings_pct",
    "summarize_strategy_metrics",
    "build_comparison_dataframe",
    "BenchmarkResult",
    "generate_benchmark_jobs",
    "run_benchmark",
]


def __getattr__(name):
    if name in {
        "BenchmarkResult",
        "generate_benchmark_jobs",
        "run_benchmark",
    }:
        from evaluation import benchmark

        return getattr(benchmark, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
