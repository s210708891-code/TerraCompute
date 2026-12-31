"""TerraCompute – Carbon- and Spot-Price-Aware Batch Workload Orchestrator.

Modern Green FinOps Streamlit dashboard connecting all TerraCompute subsystems:
job management, simulated regional telemetry, synthetic-data Random Forest ML
prediction, four scheduling strategies (including Google OR-Tools CP-SAT),
real local batch execution with atomic checkpoint/recovery, benchmarking, and
SQLite persistence with CSV/JSON exports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from carbon.calculator import estimate_job_metrics, load_regions_data
from data.electricity_tariff import (
    estimate_electricity_cost_from_tariff,
    fetch_electricity_tariff_bundle,
    load_cached_electricity_tariff_bundle,
)
from data.real_data import (
    RegionalDatasetBundle,
    build_field_provenance_rows,
    detect_regional_availability_disparity,
    extract_dataset_provenance_metadata,
    fetch_cross_cloud_carbon_comparison,
    fetch_cross_cloud_pricing_comparison,
    fetch_real_regional_data,
    load_cached_cross_cloud_bundle,
    load_cached_cross_cloud_carbon_bundle,
    load_cached_live_bundle,
)
from database.storage import get_default_storage
from evaluation.benchmark import attach_provenance_to_export_df, run_benchmark
from evaluation.metrics import (
    STRATEGY_ORDER,
    build_comparison_dataframe,
    compute_strategy_highlights,
    format_savings_label,
)
from execution.checkpoint import CheckpointManager
from execution.recovery import build_recovery_plan, simulate_checkpoint_corruption
from execution.worker import BatchWorker
from jobs.manager import JOB_STATUSES, JobManager
from jobs.submit import submit_job
from ml.predict import load_model_metrics, predict_single, score_region_slots
from ml.train import MODEL_PATH, train_and_save_model
from scheduler.carbon_only import schedule_carbon_only
from scheduler.cost_only import schedule_cost_only
from scheduler.explain import (
    build_comparison_explanation_df,
    explain_benchmark_summary,
    explain_four_strategy_comparison,
)
from scheduler.optimizer import (
    OptimizerWeights,
    schedule_batch_jointly,
    schedule_terracompute,
)
from scheduler.traditional import schedule_traditional

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

# -----------------------------------------------------------------------------
# Page Config & Theme CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TerraCompute · Green FinOps Orchestrator",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
)

TERRACOMPUTE_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="38" height="38" aria-label="TerraCompute Logo">'
    '<defs><linearGradient id="tcLogoGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#0d9488"/>'
    '</linearGradient></defs>'
    '<rect width="40" height="40" rx="10" fill="url(#tcLogoGrad)"/>'
    '<path d="M12 24.5c0-3.6 2.9-6.5 6.5-6.5 0.6 0 1.2 0.1 1.7 0.2C21.3 15.2 24 13 27.3 13c1.6 0 3.1 0.6 4.2 1.5-2.1 4.8-5.9 9.5-11.5 11.5-2.6 0.9-5.4 0.7-7.4-0.3-0.4-0.4-0.6-0.8-0.6-1.2z" fill="#ffffff" fill-opacity="0.96"/>'
    '<path d="M11 28.5c4.8-1.4 9.5-4.3 13.7-8.7" stroke="#064e3b" stroke-width="2" stroke-linecap="round" fill="none"/>'
    '<circle cx="29.5" cy="26.5" r="2.2" fill="#ccfbf1"/>'
    '</svg>'
)


def _render_html(html: str) -> None:
    """Render raw HTML without leading indentation so Markdown never parses it as a code block."""
    compact = "".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    }

    /* Hide Streamlit chrome, GitHub/Fork buttons, footer & default menus */
    #MainMenu,
    footer,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="manage-app-button"],
    [data-testid="stHeaderActionElements"],
    .stDeployButton,
    a[href*="github.com"],
    button[kind="headerNoPadding"] {
        display: none !important;
        visibility: hidden !important;
    }
    /* Keep minimal header region transparent so sidebar toggle remains usable */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.25rem !important;
        border-bottom: none !important;
    }
    /* Preserve sidebar expand/collapse button cleanly */
    [data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
    }

    /* Global App Canvas */
    .stApp {
        background: #f4f7f6;
        color: #0f172a;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2.8rem;
        max-width: 1380px;
    }

    /* Standalone Dark Forest Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #071916 0%, #0b2420 60%, #091d1a 100%) !important;
        border-right: 1px solid #134e4a;
    }
    section[data-testid="stSidebar"] * {
        color: #e2f5f1;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(45, 212, 191, 0.18) !important;
        margin: 0.75rem 0 !important;
    }
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #99f6e4 !important;
        font-size: 0.78rem !important;
    }
    /* Sidebar Radio Navigation Pills */
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 0.42rem 0.65rem;
        margin-bottom: 0.18rem;
        transition: background 0.15s ease, border-color 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(20, 184, 166, 0.12);
        border-color: rgba(45, 212, 191, 0.28);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.24) 0%, rgba(13, 148, 136, 0.18) 100%);
        border: 1px solid rgba(52, 211, 153, 0.48);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #ecfdf5 !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(45, 212, 191, 0.18);
        border-radius: 8px;
        padding: 0.45rem 0.65rem;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
        color: #f0fdfa !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, #0d9488 0%, #059669 100%);
        color: #ffffff !important;
        border: 1px solid rgba(110, 231, 183, 0.35);
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.84rem;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: linear-gradient(135deg, #0f766e 0%, #047857 100%);
        border-color: #6ee7b7;
    }
    section[data-testid="stSidebar"] [data-testid="stAlert"],
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"],
    section[data-testid="stSidebar"] div[role="alert"],
    section[data-testid="stSidebar"] div[data-baseweb="notification"] {
        background: rgba(180, 83, 9, 0.28) !important;
        border: 1px solid rgba(251, 191, 36, 0.55) !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stAlert"] > div,
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] > div {
        background: transparent !important;
    }
    section[data-testid="stSidebar"] [data-testid="stAlert"] *,
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] *,
    section[data-testid="stSidebar"] div[role="alert"] *,
    section[data-testid="stSidebar"] div[data-baseweb="notification"] * {
        color: #fef3c7 !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        line-height: 1.4 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stAlertContentWarning"] *,
    section[data-testid="stSidebar"] [data-testid="stAlertContentWarning"] p {
        color: #fef3c7 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stAlertContentInfo"] *,
    section[data-testid="stSidebar"] [data-testid="stAlertContentSuccess"] * {
        color: #ecfdf5 !important;
    }
    section[data-testid="stSidebar"] div[role="alert"] svg,
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] svg {
        fill: #fde68a !important;
        color: #fde68a !important;
    }
    .tc-side-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.25rem 0.1rem 0.1rem 0.1rem;
    }
    .tc-side-title {
        font-size: 1.22rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f0fdfa;
        line-height: 1.15;
    }
    .tc-side-sub {
        font-size: 0.70rem;
        font-weight: 500;
        color: #5eead4;
        letter-spacing: 0.02em;
        margin-top: 0.12rem;
    }
    .tc-side-section {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #5eead4;
        margin: 0.2rem 0 0.35rem 0.15rem;
    }

    /* Product Hero Header */
    .tc-hero {
        background: linear-gradient(125deg, #052e27 0%, #064e3b 45%, #0f766e 88%, #0d9488 100%);
        color: #f8fafc;
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.05rem;
        border: 1px solid rgba(45, 212, 191, 0.25);
        box-shadow: 0 10px 28px rgba(6, 78, 59, 0.16);
    }
    .tc-hero-compact {
        padding: 1.05rem 1.5rem;
    }
    .tc-hero-row {
        display: flex;
        align-items: center;
        gap: 0.9rem;
    }
    .tc-hero-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #5eead4;
        margin-bottom: 0.12rem;
    }
    .tc-hero h1 {
        margin: 0;
        font-size: 1.72rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #ffffff;
        line-height: 1.15;
    }
    .tc-hero-compact h1 {
        font-size: 1.48rem;
    }
    .tc-hero p {
        margin: 0.35rem 0 0 0;
        color: #d1fae5;
        font-size: 0.93rem;
        line-height: 1.42;
    }
    .tc-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.75rem;
    }
    .tc-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        letter-spacing: 0.025em;
    }
    .badge-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }
    .badge-real {
        background: rgba(16, 185, 129, 0.18);
        color: #a7f3d0;
        border: 1px solid rgba(52, 211, 153, 0.42);
    }
    .badge-real .badge-dot { background: #34d399; }
    .badge-sim {
        background: rgba(245, 158, 11, 0.18);
        color: #fde68a;
        border: 1px solid rgba(251, 191, 36, 0.42);
    }
    .badge-sim .badge-dot { background: #fbbf24; }
    .badge-ml {
        background: rgba(56, 189, 248, 0.18);
        color: #bae6fd;
        border: 1px solid rgba(125, 211, 252, 0.40);
    }
    .badge-ml .badge-dot { background: #38bdf8; }

    /* Three Core Value Pillars Strip */
    .tc-pillars {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.05rem;
    }
    .tc-pillar {
        background: #ffffff;
        border: 1px solid #d7e3e0;
        border-radius: 10px;
        padding: 0.68rem 1rem;
        display: flex;
        align-items: center;
        gap: 0.65rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .tc-pillar-icon {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.98rem;
        flex-shrink: 0;
    }
    .tc-pillar-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #064e3b;
        line-height: 1.2;
    }
    .tc-pillar-desc {
        font-size: 0.73rem;
        color: #64748b;
        margin-top: 0.08rem;
    }

    /* Elevated KPI & Highlight Cards */
    .tc-card {
        background: #ffffff;
        border: 1px solid #dbe4e2;
        border-top: 3px solid #0f766e;
        border-radius: 11px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .tc-card-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #64748b;
        letter-spacing: 0.05em;
    }
    .tc-card-val {
        font-size: 1.58rem;
        font-weight: 800;
        color: #0f172a;
        margin-top: 0.18rem;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }
    .tc-card-sub {
        font-size: 0.78rem;
        font-weight: 500;
        color: #475569;
        margin-top: 0.18rem;
    }

    /* Native Streamlit Metrics / Dataframes / Buttons Polish */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dbe4e2;
        border-radius: 10px;
        padding: 0.7rem 0.95rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
        color: #0f172a;
        font-weight: 700;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #dbe4e2;
        border-radius: 10px;
        overflow: hidden;
        background: #ffffff;
    }
    div[data-testid="stPlotlyChart"] {
        background: #ffffff;
        border: 1px solid #dbe4e2;
        border-radius: 12px;
        padding: 0.35rem 0.5rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button {
        background: linear-gradient(135deg, #065f46 0%, #0f766e 100%) !important;
        border: none !important;
        color: #ffffff !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #064e3b 0%, #0d9488 100%) !important;
    }
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px !important;
        border: 1px solid #cbd5e1;
        font-weight: 600;
    }
    h2, h3 {
        color: #064e3b !important;
        letter-spacing: -0.015em;
    }
    .tc-disclaimer {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        color: #78350f;
        padding: 0.72rem 1rem;
        border-radius: 8px;
        font-size: 0.85rem;
        margin-bottom: 0.95rem;
    }
    .tc-formula {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #0f766e;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.84rem;
        color: #0f172a;
        margin-bottom: 0.8rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

STRATEGY_COLORS = {
    "Traditional": "#64748b",
    "Cost-Only": "#d97706",
    "Carbon-Only": "#0284c7",
    "TerraCompute": "#059669",
}

REGION_COLORS = {
    "eu-north-1-sim": "#059669",
    "us-east-1-sim": "#0284c7",
    "ap-south-1-sim": "#d97706",
    "uk-south-gb": "#0f766e",
}


def apply_cloud_theme(fig: go.Figure, height: int = 340, showlegend: bool = True) -> go.Figure:
    """Apply a clean, executive Green FinOps Plotly theme across all charts."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        showlegend=showlegend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12, color="#1e293b"),
        title=dict(font=dict(size=13.5, color="#064e3b"), x=0.01, xanchor="left"),
        margin=dict(l=20, r=20, t=46, b=26),
        xaxis=dict(showgrid=False, linecolor="#cbd5e1", zeroline=False, tickfont=dict(color="#475569")),
        yaxis=dict(gridcolor="#eef2f1", linecolor="#cbd5e1", zeroline=False, tickfont=dict(color="#475569")),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.30,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#334155"),
        ),
        hoverlabel=dict(bgcolor="#052e27", font_color="#f0fdfa", bordercolor="#0d9488"),
    )
    return fig


# -----------------------------------------------------------------------------
# Helpers & Cached Loaders
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_regions_df() -> pd.DataFrame:
    return load_regions_data(DATA_DIR / "regions.csv")


def get_services():
    storage = get_default_storage()
    manager = JobManager(storage=storage)
    ckpt_mgr = CheckpointManager()
    worker = BatchWorker(checkpoint_manager=ckpt_mgr, storage=storage)
    return storage, manager, ckpt_mgr, worker


def ensure_sample_jobs(manager: JobManager, regions_df: pd.DataFrame) -> None:
    """Seed two starter batch jobs only when the DB is brand-new and empty."""
    if manager.list_jobs():
        return
    samples = [
        dict(
            job_name="Daily Smart-Grid ETL Batch",
            workload_size_records=600,
            workload_size_mb=950.0,
            estimated_duration_hours=2.0,
            deadline_hours=12,
            vcpu_required=8,
            memory_gb_required=16.0,
            checkpoint_interval_hours=0.5,
            data_transfer_gb=1.8,
            notes="Starter sample job (simulated workload profile)",
        ),
        dict(
            job_name="Evening Telemetry Anomaly Scan",
            workload_size_records=1200,
            workload_size_mb=2200.0,
            estimated_duration_hours=3.0,
            deadline_hours=18,
            vcpu_required=16,
            memory_gb_required=48.0,
            checkpoint_interval_hours=1.0,
            data_transfer_gb=3.5,
            notes="Starter sample job (high flexibility for carbon/spot shifting)",
        ),
    ]
    for s in samples:
        submit_job(**s, regions_df=regions_df, storage=manager.storage)


def kpi_card(label: str, value: str, subtitle: str = "", accent: str = "#0f766e") -> str:
    return (
        f'<div class="tc-card" style="border-top-color:{accent};">'
        f'<div class="tc-card-label">{label}</div>'
        f'<div class="tc-card-val">{value}</div>'
        f'<div class="tc-card-sub">{subtitle}</div>'
        f"</div>"
    )


def _simulated_bundle(regions_df: pd.DataFrame) -> RegionalDatasetBundle:
    return RegionalDatasetBundle(
        df=regions_df,
        mode="SIMULATED",
        retrieved_at="",
        warnings=[],
        field_provenance=build_field_provenance_rows(regions_df),
        source_summary={
            "real_pricing_regions": [],
            "real_carbon_regions": [],
            "unavailable_sources": [],
            "total_regions": int(regions_df["region"].nunique()) if not regions_df.empty else 0,
            "total_rows": int(len(regions_df)),
        },
    )


def hero_header(title: str, subtitle: str, primary: bool = False) -> None:
    mode = st.session_state.get("active_data_mode", "SIMULATED")
    if mode == "REAL_HYBRID":
        data_badge = '<span class="tc-badge badge-real"><span class="badge-dot"></span>Hybrid Data · Live Pricing / UK CO₂e</span>'
    elif mode == "SIMULATED_FALLBACK":
        data_badge = '<span class="tc-badge badge-sim"><span class="badge-dot"></span>Simulated Fallback · API Unavailable</span>'
    else:
        data_badge = '<span class="tc-badge badge-sim"><span class="badge-dot"></span>Simulated Regional Cloud Data</span>'

    if primary:
        _render_html(
            f"""
            <div class="tc-hero">
                <div class="tc-hero-row">
                    {TERRACOMPUTE_LOGO_SVG}
                    <div>
                        <div class="tc-hero-kicker">Green FinOps Orchestrator</div>
                        <h1>{title}</h1>
                    </div>
                </div>
                <p>{subtitle}</p>
                <div class="tc-badges">
                    <span class="tc-badge badge-real"><span class="badge-dot"></span>Local Execution · CP-SAT · Atomic Checkpoints</span>
                    {data_badge}
                    <span class="tc-badge badge-ml"><span class="badge-dot"></span>Synthetic-Data Random Forest ML</span>
                </div>
            </div>
            <div class="tc-pillars">
                <div class="tc-pillar">
                    <div class="tc-pillar-icon" style="background:#e0f2fe;color:#0369a1;">$</div>
                    <div>
                        <div class="tc-pillar-title">Reduce Cloud Cost</div>
                        <div class="tc-pillar-desc">Spot-price-aware placement &amp; checkpoint sizing</div>
                    </div>
                </div>
                <div class="tc-pillar">
                    <div class="tc-pillar-icon" style="background:#dcfce7;color:#15803d;">CO₂</div>
                    <div>
                        <div class="tc-pillar-title">Reduce Carbon Emissions</div>
                        <div class="tc-pillar-desc">Grid-intensity shifting across low-carbon windows</div>
                    </div>
                </div>
                <div class="tc-pillar">
                    <div class="tc-pillar-icon" style="background:#ccfbf1;color:#0f766e;">✓</div>
                    <div>
                        <div class="tc-pillar-title">Improve Workload Reliability</div>
                        <div class="tc-pillar-desc">ML risk guards, SLA feasibility &amp; SHA-256 recovery</div>
                    </div>
                </div>
            </div>
            """
        )
    else:
        _render_html(
            f"""
            <div class="tc-hero tc-hero-compact">
                <div class="tc-hero-row">
                    {TERRACOMPUTE_LOGO_SVG}
                    <div>
                        <div class="tc-hero-kicker">TerraCompute · Green FinOps Orchestrator</div>
                        <h1>{title}</h1>
                    </div>
                </div>
                <p>{subtitle}</p>
                <div class="tc-badges">
                    <span class="tc-badge badge-real"><span class="badge-dot"></span>Local Execution · CP-SAT · Atomic Checkpoints</span>
                    {data_badge}
                    <span class="tc-badge badge-ml"><span class="badge-dot"></span>Synthetic-Data Random Forest ML</span>
                </div>
            </div>
            """
        )


def main() -> None:
    storage, manager, ckpt_mgr, worker = get_services()
    sim_regions_df = cached_regions_df()
    ensure_sample_jobs(manager, sim_regions_df)

    cached_live = load_cached_live_bundle()
    has_live_cache = cached_live is not None

    # Standalone Product Sidebar Navigation
    with st.sidebar:
        _render_html(
            f"""
            <div class="tc-side-brand">
                {TERRACOMPUTE_LOGO_SVG}
                <div>
                    <div class="tc-side-title">TerraCompute</div>
                    <div class="tc-side-sub">Carbon- &amp; Spot-Price-Aware Orchestrator</div>
                </div>
            </div>
            """
        )
        st.divider()
        st.markdown('<div class="tc-side-section">Navigation</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Job Submission",
                "Regional Resource Monitoring",
                "ML Interruption Prediction",
                "Scheduling Comparison",
                "Workload Execution Monitoring",
                "Checkpoint & Recovery",
                "Benchmark Analytics",
                "Reports & Deployment",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown('<div class="tc-side-section">Regional Data Source</div>', unsafe_allow_html=True)
        source_options = [
            "Real-World Hybrid (Live APIs + Fallback)",
            "Simulated Baseline (data/regions.csv)",
        ]
        default_source_idx = 0 if (has_live_cache or "live_region_bundle" in st.session_state) else 1
        data_mode_choice = st.radio(
            "Data Source Mode",
            source_options,
            index=default_source_idx,
            label_visibility="collapsed",
        )
        if st.button("Refresh Live Public Data", width="stretch"):
            with st.spinner("Querying Azure Retail Prices API & UK NESO Carbon Intensity API..."):
                fetched = fetch_real_regional_data(include_uk_region=True, save_cache=True)
                st.session_state["live_region_bundle"] = fetched
            st.rerun()

        if data_mode_choice.startswith("Real-World"):
            active_bundle = st.session_state.get("live_region_bundle") or cached_live
            if active_bundle is None:
                st.warning("No cached live snapshot yet. Click **Refresh Live Public Data**; showing SIMULATED baseline.")
                active_bundle = _simulated_bundle(sim_regions_df)
        else:
            active_bundle = _simulated_bundle(sim_regions_df)

        st.session_state["active_data_mode"] = active_bundle.mode
        st.session_state["active_region_bundle"] = active_bundle
        regions_df = active_bundle.df

        real_p = len(active_bundle.source_summary.get("real_pricing_regions", []))
        real_c = len(active_bundle.source_summary.get("real_carbon_regions", []))
        if active_bundle.mode == "REAL_HYBRID":
            st.caption(f"Live pricing: **{real_p}** reg · Live CO₂e: **{real_c}** reg")
            if active_bundle.warnings:
                st.warning(f"{len(active_bundle.warnings)} fallback warning(s) active — see Regional Resource Monitoring.")
        elif active_bundle.mode == "SIMULATED_FALLBACK":
            st.warning("Live APIs unavailable — explicit SIMULATED fallback active.")
        else:
            st.caption("Active dataset: `data/regions.csv` (SIMULATED).")

        st.divider()
        counts = manager.status_counts()
        st.markdown('<div class="tc-side-section">Job Queue Snapshot</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Pending", counts["Pending"])
        c2.metric("Running", counts["Running"])
        c3, c4 = st.columns(2)
        c3.metric("Completed", counts["Completed"])
        c4.metric("Failed", counts["Failed"])
        st.divider()
        st.caption(
            "Interrup­tion rates, capacities & ML training data are **SIMULATED / SYNTHETIC**. "
            "Azure pricing & UK NESO CO₂e support verified **REAL** public APIs."
        )

    # Route pages (exact 9-section order preserved)
    if page == "Overview":
        render_overview(storage, manager, ckpt_mgr, regions_df)
    elif page == "Job Submission":
        render_job_submission(manager, regions_df)
    elif page == "Regional Resource Monitoring":
        render_regional_monitoring(active_bundle)
    elif page == "ML Interruption Prediction":
        render_ml_prediction(regions_df)
    elif page == "Scheduling Comparison":
        render_scheduling_comparison(storage, manager, regions_df)
    elif page == "Workload Execution Monitoring":
        render_execution_monitoring(storage, manager, worker, regions_df)
    elif page == "Checkpoint & Recovery":
        render_checkpoint_recovery(storage, manager, ckpt_mgr, worker)
    elif page == "Benchmark Analytics":
        render_benchmark_analytics(storage, manager, regions_df)
    elif page == "Reports & Deployment":
        render_reports_and_deployment(storage, regions_df)


# -----------------------------------------------------------------------------
# 1. Overview
# -----------------------------------------------------------------------------
def render_overview(storage, manager: JobManager, ckpt_mgr: CheckpointManager, regions_df: pd.DataFrame) -> None:
    hero_header(
        "TerraCompute",
        "Balance cloud cost, carbon intensity, Spot interruption risk, and checkpoint recovery overhead.",
        primary=True,
    )

    jobs = manager.list_jobs()
    decisions = storage.list_scheduling_decisions()
    executions = storage.list_execution_records()
    bench_runs = storage.list_benchmark_runs()
    ckpt_jobs = ckpt_mgr.list_jobs_with_checkpoints()

    latest_bench_data = storage.get_benchmark_results(bench_runs[0]["run_id"]) if bench_runs else None
    latest_sdf = (
        build_comparison_dataframe(latest_bench_data["summary"])
        if latest_bench_data and latest_bench_data.get("summary")
        else pd.DataFrame()
    )

    if not latest_sdf.empty and "TerraCompute" in set(latest_sdf["strategy"]):
        tc = latest_sdf[latest_sdf["strategy"] == "TerraCompute"].iloc[0]
        latest_run = latest_bench_data["run"]
        latest_meta = latest_run.get("metadata") or {}
        latest_mode = latest_meta.get("dataset_mode", "LEGACY_SIMULATED")
        st.caption(
            f"Latest benchmark metrics from SQLite run **`{latest_run['run_id']}`** "
            f"(`jobs={latest_run['num_jobs']}`, `trials={latest_run['num_trials']}`, `seed={latest_run['seed']}`, "
            f"`mode={latest_mode}`) — synthetic ML interruption trials; no real cloud workload execution."
        )
        cost_save_pct = float(tc["cost_saving_vs_traditional_pct"])
        co2_save_pct = float(tc["co2e_saving_vs_traditional_pct"])
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            kpi_card(
                "Total Cost (TerraCompute)",
                f"${tc['total_cost_usd']:.2f}",
                format_savings_label(cost_save_pct, "TerraCompute"),
                "#059669" if cost_save_pct >= 0 else "#dc2626",
            ),
            unsafe_allow_html=True,
        )
        m2.markdown(
            kpi_card(
                "Total Energy (TerraCompute)",
                f"{tc['total_energy_kwh']:.2f} kWh",
                f"Recovery overhead: {tc['recovery_overhead_pct']:.2f}%",
                "#0284c7",
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(
            kpi_card(
                "Total CO₂e (TerraCompute)",
                f"{tc['total_co2e_kg']:.3f} kg",
                format_savings_label(co2_save_pct, "TerraCompute"),
                "#0f766e" if co2_save_pct >= 0 else "#dc2626",
            ),
            unsafe_allow_html=True,
        )
        m4.markdown(
            kpi_card(
                "SLA / Deadline Success",
                f"{tc['deadline_success_rate_pct']:.1f}%",
                f"{tc['total_interruptions']:.2f} avg interruptions",
                "#d97706",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.info(
            "No persisted benchmark run found yet. Open **Benchmark Analytics** or run "
            "`python -m evaluation.benchmark` to populate live Cost, Energy, CO₂e, and SLA metrics."
        )

    # Compact operational snapshot row
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Registered Jobs", len(jobs), f"{sum(1 for j in jobs if j.status == 'Completed')} completed")
    o2.metric("Saved Schedules", len(decisions))
    o3.metric("Local Executions", len(executions), f"{len(ckpt_jobs)} checkpointed")
    o4.metric("Benchmark Runs", len(bench_runs))

    if not latest_sdf.empty:
        st.subheader("Four-Strategy Performance Snapshot (Latest Run)")
        ov_hl = compute_strategy_highlights(latest_bench_data["summary"])
        if ov_hl:
            h1, h2, h3 = st.columns(3)
            bc = ov_hl["best_cost"]
            bg = ov_hl["best_carbon"]
            bo = ov_hl["best_overall"]
            h1.markdown(
                kpi_card(
                    "Best Cost Strategy",
                    str(bc["strategy"]),
                    f"${bc['total_cost_usd']:.2f} ({format_savings_label(bc['cost_saving_vs_traditional_pct'], bc['strategy'])})",
                    "#0284c7",
                ),
                unsafe_allow_html=True,
            )
            h2.markdown(
                kpi_card(
                    "Best Carbon Strategy",
                    str(bg["strategy"]),
                    f"{bg['total_co2e_kg']:.3f} kg ({format_savings_label(bg['co2e_saving_vs_traditional_pct'], bg['strategy'])})",
                    "#059669",
                ),
                unsafe_allow_html=True,
            )
            h3.markdown(
                kpi_card(
                    "Best Overall Strategy",
                    str(bo["strategy"]),
                    f"{bo['deadline_success_rate_pct']:.1f}% SLA · Composite {ov_hl['best_overall_score']:.3f}",
                    "#0f766e",
                ),
                unsafe_allow_html=True,
            )

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_ov_cost = px.bar(
                latest_sdf,
                x="strategy",
                y="total_cost_usd",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".2f",
                title="Total Cost Comparison (USD) — Lower is Better",
                labels={"strategy": "Strategy", "total_cost_usd": "Total Cost ($)"},
            )
            apply_cloud_theme(fig_ov_cost, height=310, showlegend=False)
            st.plotly_chart(fig_ov_cost, width="stretch")

        with ch2:
            fig_ov_co2 = px.bar(
                latest_sdf,
                x="strategy",
                y="total_co2e_kg",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".3f",
                title="Total CO₂e Emissions (kg) — Lower is Better",
                labels={"strategy": "Strategy", "total_co2e_kg": "Total CO₂e (kg)"},
            )
            apply_cloud_theme(fig_ov_co2, height=310, showlegend=False)
            st.plotly_chart(fig_ov_co2, width="stretch")

        st.dataframe(latest_sdf, width="stretch", hide_index=True)

    st.subheader("System Architecture & Transparency Matrix")
    active_mode = st.session_state.get("active_data_mode", "SIMULATED")
    region_nature = (
        "Hybrid: Real Azure Pricing & UK NESO CO₂e + Simulated Capacity/Risk"
        if active_mode == "REAL_HYBRID"
        else ("Simulated Fallback (APIs Unavailable)" if active_mode == "SIMULATED_FALLBACK" else "Simulated")
    )
    region_source_label = (
        "data/real_data.py (Azure + UK NESO + optional Electricity Maps)"
        if active_mode == "REAL_HYBRID"
        else "data/regions.csv (3 regions × 24h)"
    )

    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        arch_rows = [
            ("Job Submission & Validation", "jobs/submit.py · validator.py · manager.py", "Genuine"),
            ("Regional Prices, Grid Carbon & Capacity", region_source_label, region_nature),
            ("Energy / CO₂e / Non-Double-Counted Cost", "carbon/calculator.py", "Genuine Analytical Model"),
            ("Spot Interruption Classifier (Random Forest)", "ml/train.py · ml/predict.py", "Synthetic Training Data"),
            ("4 Schedulers incl. OR-Tools CP-SAT", "scheduler/*.py", "Genuine Optimization"),
            ("Local Data-Processing Worker", "execution/worker.py · workload_data.csv", "Genuine Local Execution"),
            ("Atomic Checkpoint & SHA-256 Recovery", "execution/checkpoint.py · recovery.py", "Genuine Atomic File I/O"),
            ("SQLite Persistence (PostgreSQL-ready)", "database/storage.py", "Genuine Local DB"),
        ]
        st.dataframe(
            pd.DataFrame(arch_rows, columns=["Capability", "Module / Source", "Execution Nature"]),
            width="stretch",
            hide_index=True,
        )

    with col_right:
        avg_reg = (
            regions_df.groupby("region", as_index=False)
            .agg(
                avg_spot_price=("spot_price_per_vcpu_hr", "mean"),
                avg_carbon=("carbon_intensity_gco2_per_kwh", "mean"),
                avg_int_rate=("spot_interruption_rate_hist", "mean"),
            )
        )
        scatter_prefix = "Regional Landscape (Hybrid)" if active_mode == "REAL_HYBRID" else "Simulated Regions"
        fig = px.scatter(
            avg_reg,
            x="avg_carbon",
            y="avg_spot_price",
            size="avg_int_rate",
            color="region",
            text="region",
            size_max=48,
            title=f"{scatter_prefix}: Avg Carbon vs Spot Price (bubble = risk)",
            labels={
                "avg_carbon": "Avg Carbon Intensity (gCO₂/kWh)",
                "avg_spot_price": "Avg Spot Price ($/vCPU-hr)",
            },
            color_discrete_map=REGION_COLORS,
        )
        fig.update_traces(textposition="top center")
        apply_cloud_theme(fig, height=320, showlegend=False)
        st.plotly_chart(fig, width="stretch")


# -----------------------------------------------------------------------------
# 2. Job Submission
# -----------------------------------------------------------------------------
def render_job_submission(manager: JobManager, regions_df: pd.DataFrame) -> None:
    hero_header(
        "Job Submission & Lifecycle Manager",
        "Submit validated batch workloads, generate unique job IDs, and track Pending / Running / Completed / Failed states.",
    )

    with st.form("submit_job_form", clear_on_submit=False):
        st.markdown("### New Batch Job Specification")
        c1, c2, c3 = st.columns(3)
        job_name = c1.text_input("Job Name", value="Grid Carbon Analytics Batch")
        workload_records = c2.number_input("Workload Size (Records)", min_value=10, max_value=100000, value=800, step=100)
        workload_mb = c3.number_input("Payload Size (MB)", min_value=1.0, max_value=500000.0, value=1200.0, step=50.0)

        c4, c5, c6 = st.columns(3)
        est_duration = c4.number_input("Estimated Duration (hours)", min_value=0.25, max_value=24.0, value=2.5, step=0.25)
        deadline_h = c5.number_input("Deadline (hours from now)", min_value=1, max_value=24, value=14, step=1)
        data_transfer_gb = c6.number_input("Estimated Egress Transfer (GB)", min_value=0.0, max_value=5000.0, value=2.0, step=0.5)

        c7, c8, c9 = st.columns(3)
        vcpu = c7.number_input("CPU Required (vCPU)", min_value=1, max_value=512, value=8, step=1)
        mem_gb = c8.number_input("Memory Required (GB)", min_value=1.0, max_value=2048.0, value=16.0, step=1.0)
        ckpt_int = c9.selectbox("Default Checkpoint Interval (hours)", [0.25, 0.5, 1.0, 1.5, 2.0, 4.0], index=1)

        notes = st.text_input("Notes (optional)", placeholder="e.g., Nightly analytics pipeline with flexible SLA")
        submitted = st.form_submit_button("Validate & Submit Job", type="primary", width="stretch")

    if submitted:
        job_spec, res = submit_job(
            job_name=job_name,
            workload_size_records=int(workload_records),
            workload_size_mb=float(workload_mb),
            estimated_duration_hours=float(est_duration),
            deadline_hours=int(deadline_h),
            vcpu_required=int(vcpu),
            memory_gb_required=float(mem_gb),
            checkpoint_interval_hours=float(ckpt_int),
            data_transfer_gb=float(data_transfer_gb),
            notes=notes,
            regions_df=regions_df,
            storage=manager.storage,
        )
        if not res.is_valid:
            for err in res.errors:
                st.error(err)
        else:
            st.success(f"Job submitted: **{job_spec.job_id}** — {job_spec.job_name} (`{job_spec.status}`)")
            for warn in res.warnings:
                st.warning(warn)

    st.divider()
    st.subheader("Registered Job Queue & Status Monitor")
    counts = manager.status_counts()
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Pending", counts["Pending"])
    sc2.metric("Running", counts["Running"])
    sc3.metric("Completed", counts["Completed"])
    sc4.metric("Failed", counts["Failed"])

    if sum(counts.values()) > 0:
        status_df = pd.DataFrame(
            [{"Status": k, "Jobs": v} for k, v in counts.items()]
        )
        fig_status = px.bar(
            status_df,
            x="Jobs",
            y="Status",
            orientation="h",
            color="Status",
            color_discrete_map={
                "Pending": "#0284c7",
                "Running": "#d97706",
                "Completed": "#059669",
                "Failed": "#dc2626",
            },
            title="Live Queue Status Distribution",
            text="Jobs",
        )
        apply_cloud_theme(fig_status, height=220, showlegend=False)
        st.plotly_chart(fig_status, width="stretch")

    status_filter = st.selectbox("Filter by status", ["All", *JOB_STATUSES])
    jobs = manager.list_jobs(status=None if status_filter == "All" else status_filter)
    if not jobs:
        st.info("No jobs match the selected filter.")
        return

    df_jobs = pd.DataFrame([j.to_dict() for j in jobs])
    cols = [
        "job_id", "job_name", "status", "workload_size_records", "workload_size_mb",
        "estimated_duration_hours", "deadline_hours", "vcpu_required", "memory_gb_required",
        "checkpoint_interval_hours", "data_transfer_gb", "created_at",
    ]
    st.dataframe(df_jobs[cols], width="stretch", hide_index=True)

    st.markdown("#### Quick Status Management")
    st.caption(
        "Jobs transition to **Running** and **Completed** strictly via actual local execution. "
        "Manual controls only allow safe administrative actions (canceling/failing active jobs or re-queuing failed jobs)."
    )
    job_by_id = {j.job_id: j for j in jobs}
    m1, m2, m3, m4 = st.columns([2, 1.3, 1, 1])
    selected_id = m1.selectbox("Select Job ID", list(job_by_id.keys()))
    selected_job = job_by_id[selected_id]
    allowed_targets = manager.allowed_manual_targets(selected_job.status)
    if allowed_targets:
        new_status = m2.selectbox("Target Status", allowed_targets)
        if m3.button("Update Status", width="stretch"):
            try:
                manager.transition_status(selected_id, new_status, allow_override=False)
                st.success(f"Updated {selected_id} to {new_status}.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    else:
        m2.selectbox("Target Status", [f"{selected_job.status} (Locked)"], disabled=True)
        m3.button("Update Status", width="stretch", disabled=True)
    if m4.button("Delete Job", width="stretch"):
        manager.delete_job(selected_id)
        st.warning(f"Deleted job {selected_id}.")
        st.rerun()


# -----------------------------------------------------------------------------
# 3. Regional Resource Monitoring
# -----------------------------------------------------------------------------
def render_regional_monitoring(bundle: RegionalDatasetBundle) -> None:
    regions_df = bundle.df
    hero_header(
        "Regional Resource Monitoring & Data Provenance",
        "Inspect cloud Spot pricing, grid carbon intensity, interruption risk, capacity, and explicit REAL / SIMULATED / UNAVAILABLE provenance.",
    )

    if bundle.mode == "REAL_HYBRID":
        real_p = bundle.source_summary.get("real_pricing_regions", [])
        real_c = bundle.source_summary.get("real_carbon_regions", [])
        st.success(
            f"**ACTIVE MODE: `REAL_HYBRID`** (retrieved `{bundle.retrieved_at}`) — "
            f"Live pricing: **{len(real_p)} region(s)** (`Azure Retail Prices API`) · "
            f"Live carbon intensity: **{len(real_c)} region(s)** (`UK NESO` / `Electricity Maps`). "
            "Capacity, demand, interruption rates, and storage/egress/wattage remain explicitly **SIMULATED**."
        )
    elif bundle.mode == "SIMULATED_FALLBACK":
        st.warning(
            f"**ACTIVE MODE: `SIMULATED_FALLBACK`** (attempted `{bundle.retrieved_at}`) — "
            "External live APIs were unavailable; explicitly displaying simulated values from `data/regions.csv`."
        )
    else:
        st.markdown(
            '<div class="tc-disclaimer"><strong>SIMULATED DATASET:</strong> Values currently come from '
            '<code>data/regions.csv</code> (<code>data_source = SIMULATED</code>). '
            'Switch to <strong>Real-World Hybrid</strong> in the sidebar or click <em>Fetch / Refresh Live Public Data</em> '
            'to retrieve live Azure VM pricing and UK NESO grid carbon intensity.</div>',
            unsafe_allow_html=True,
        )

    if bundle.warnings:
        with st.expander(f"⚠️ Fallback & Unavailable Source Warnings ({len(bundle.warnings)})", expanded=True):
            for warn in bundle.warnings:
                st.warning(warn)

    st.subheader("Data-Source Transparency & Field Provenance")
    prov_rows = bundle.field_provenance or build_field_provenance_rows(regions_df)
    if prov_rows:
        prov_df = pd.DataFrame(prov_rows)
        pc1, pc2, pc3 = st.columns(3)
        pc1.metric("REAL Field Groups", int((prov_df["status"] == "REAL").sum()))
        pc2.metric("SIMULATED Field Groups", int((prov_df["status"] == "SIMULATED").sum()))
        pc3.metric("UNAVAILABLE Field Groups", int((prov_df["status"] == "UNAVAILABLE").sum()))

        st.dataframe(prov_df, width="stretch", hide_index=True)
        st.caption(
            "Optional live carbon intensity for US (`US-MIDA-PJM`), Sweden (`SE-SE3`), and India (`IN-WE`) "
            "supports the **Electricity Maps API v3** via the `ELECTRICITYMAPS_API_KEY` environment variable. "
            "No credentials are stored in source code."
        )

    st.divider()
    selected_regions = st.multiselect(
        "Select Regions",
        options=sorted(regions_df["region"].unique().tolist()),
        default=sorted(regions_df["region"].unique().tolist()),
    )
    fdf = regions_df[regions_df["region"].isin(selected_regions)]
    if fdf.empty:
        st.warning("Select at least one region.")
        return

    disparity_warns = detect_regional_availability_disparity(fdf)
    for d_warn in disparity_warns:
        st.warning(f"📊 **Cross-Region Comparison Notice:** {d_warn}")

    grp_first = fdf.groupby("region", sort=True).first()
    sp_col = "spot_pricing_source" if "spot_pricing_source" in grp_first else "pricing_source"
    od_col = "on_demand_pricing_source" if "on_demand_pricing_source" in grp_first else "pricing_source"
    p_counts = grp_first[sp_col].value_counts().to_dict() if sp_col in grp_first else {"SIMULATED": len(grp_first)}
    od_counts = grp_first[od_col].value_counts().to_dict() if od_col in grp_first else {"SIMULATED": len(grp_first)}
    c_counts = grp_first["carbon_source"].value_counts().to_dict() if "carbon_source" in grp_first else {"SIMULATED": len(grp_first)}
    p_label = ", ".join(f"{k}:{v}" for k, v in sorted(p_counts.items()))
    od_label = ", ".join(f"{k}:{v}" for k, v in sorted(od_counts.items()))
    c_label = ", ".join(f"{k}:{v}" for k, v in sorted(c_counts.items()))
    st.caption(f"**Pricing Provenance:** On-Demand `[{od_label}]` · Spot `[{p_label}]` · Carbon `[{c_label}]`")

    c1, c2 = st.columns(2)
    with c1:
        fig_price = px.line(
            fdf,
            x="hour_offset",
            y="spot_price_per_vcpu_hr",
            color="region",
            color_discrete_map=REGION_COLORS,
            markers=True,
            title=f"Hourly Spot Price ($/vCPU-hr) [Spot: {p_label}]",
            labels={"hour_offset": "Hour Offset", "spot_price_per_vcpu_hr": "Spot Price ($/vCPU-hr)"},
        )
        apply_cloud_theme(fig_price, height=340)
        fig_price.update_layout(hovermode="x unified")
        st.plotly_chart(fig_price, width="stretch")

    with c2:
        fig_ci = px.line(
            fdf,
            x="hour_offset",
            y="carbon_intensity_gco2_per_kwh",
            color="region",
            color_discrete_map=REGION_COLORS,
            markers=True,
            title=f"Hourly Carbon Intensity (gCO₂/kWh) [{c_label}]",
            labels={"hour_offset": "Hour Offset", "carbon_intensity_gco2_per_kwh": "gCO₂ / kWh"},
        )
        apply_cloud_theme(fig_ci, height=340)
        fig_ci.update_layout(hovermode="x unified")
        st.plotly_chart(fig_ci, width="stretch")

    # 24-hour Regional Carbon Intensity Heatmap for quick green-window spotting
    ci_pivot = fdf.pivot_table(
        index="region",
        columns="hour_offset",
        values="carbon_intensity_gco2_per_kwh",
        aggfunc="mean",
    )
    fig_ci_hm = px.imshow(
        ci_pivot,
        aspect="auto",
        color_continuous_scale="RdYlGn_r",
        title="24-Hour Grid Carbon Intensity Heatmap (gCO₂/kWh — Simulated; greener = cleaner)",
        labels={"x": "Hour Offset (h)", "y": "Region", "color": "gCO₂/kWh"},
    )
    apply_cloud_theme(fig_ci_hm, height=240, showlegend=False)
    st.plotly_chart(fig_ci_hm, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig_int = px.area(
            fdf,
            x="hour_offset",
            y="spot_interruption_rate_hist",
            color="region",
            color_discrete_map=REGION_COLORS,
            title="Historical Spot Interruption Rate (per hour) — Simulated",
            labels={"hour_offset": "Hour Offset", "spot_interruption_rate_hist": "Interruption Probability / hr"},
        )
        apply_cloud_theme(fig_int, height=320)
        fig_int.update_layout(hovermode="x unified")
        st.plotly_chart(fig_int, width="stretch")

    with c4:
        fig_cap = px.bar(
            fdf,
            x="hour_offset",
            y="available_vcpu",
            color="region",
            color_discrete_map=REGION_COLORS,
            barmode="group",
            title="Available vCPU Capacity by Hour — Simulated",
            labels={"hour_offset": "Hour Offset", "available_vcpu": "Available vCPUs"},
        )
        apply_cloud_theme(fig_cap, height=320)
        st.plotly_chart(fig_cap, width="stretch")

    with st.expander("View Active Regional Dataset Table", expanded=False):
        st.dataframe(fdf, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Phase 4: Cross-Cloud Pricing Comparison (AWS vs Azure)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Cross-Cloud Pricing Comparison (AWS vs Azure — Linux 4 vCPU / 16 GiB)")
    cc_top_l, cc_top_r = st.columns([3, 1])
    with cc_top_l:
        st.caption(
            "Pricing comparison only using official public feeds (**AWS `meteredUnitMaps`** & "
            "**Azure Retail Prices API**). **No credentials required.** TerraCompute executes "
            "batch jobs locally and does **not** provision or run workloads on AWS or Azure."
        )
    with cc_top_r:
        if st.button("Fetch / Refresh AWS vs Azure Pricing", width="stretch"):
            with st.spinner("Querying official AWS & Azure public Linux pricing feeds..."):
                st.session_state["cross_cloud_bundle"] = fetch_cross_cloud_pricing_comparison(
                    include_uk_region=True, save_cache=True
                )
            st.rerun()

    cc_bundle = st.session_state.get("cross_cloud_bundle") or load_cached_cross_cloud_bundle()
    if cc_bundle is None or not cc_bundle.rows:
        st.info(
            "No cached AWS vs Azure pricing snapshot found yet. Click "
            "**Fetch / Refresh AWS vs Azure Pricing** above to retrieve live public hourly rates."
        )
    else:
        cc_df = cc_bundle.to_dataframe()
        s = cc_bundle.summary
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("AWS On-Demand (REAL)", f"{s.get('aws_real_ondemand_regions', 0)} / {s.get('total_regions', 0)} regions")
        cm2.metric("Azure On-Demand (REAL)", f"{s.get('azure_real_ondemand_regions', 0)} / {s.get('total_regions', 0)} regions")
        cm3.metric("Equivalent Spec Matches", f"{s.get('equivalent_spec_regions', 0)} / {s.get('total_regions', 0)} regions")
        cm4.metric("AWS Spot Pricing", str(s.get("aws_spot_status", "UNAVAILABLE")))

        st.caption(f"Snapshot retrieved at: **`{cc_bundle.retrieved_at}`** · Currency: **`USD`** · Unit: **`USD/hr`** · OS: **`Linux`**")
        for cc_warn in cc_bundle.warnings:
            st.warning(cc_warn)

        # Grouped bar chart comparing AWS On-Demand vs Azure On-Demand vs Azure Spot
        chart_rows: List[Dict[str, Any]] = []
        for _, r in cc_df.iterrows():
            reg_lbl = f"{r['region']} ({r['aws_region']} / {r['azure_region']})"
            if pd.notna(r.get("aws_ondemand_usd_hr")):
                chart_rows.append({"Region": reg_lbl, "Tier": "AWS On-Demand (REAL)", "USD/hr": float(r["aws_ondemand_usd_hr"])})
            if pd.notna(r.get("azure_ondemand_usd_hr")):
                chart_rows.append({"Region": reg_lbl, "Tier": "Azure On-Demand (REAL)", "USD/hr": float(r["azure_ondemand_usd_hr"])})
            if pd.notna(r.get("azure_spot_usd_hr")):
                chart_rows.append({"Region": reg_lbl, "Tier": "Azure Spot (REAL)", "USD/hr": float(r["azure_spot_usd_hr"])})
        if chart_rows:
            fig_cc = px.bar(
                pd.DataFrame(chart_rows),
                x="Region",
                y="USD/hr",
                color="Tier",
                barmode="group",
                text_auto=".4f",
                title="AWS vs Azure Hourly VM Pricing (USD/hr, Linux 4 vCPU / 16 GiB; AWS Spot = UNAVAILABLE)",
                color_discrete_map={
                    "AWS On-Demand (REAL)": "#d97706",
                    "Azure On-Demand (REAL)": "#0284c7",
                    "Azure Spot (REAL)": "#059669",
                },
            )
            apply_cloud_theme(fig_cc, height=360)
            st.plotly_chart(fig_cc, width="stretch")

        cc_display_cols = [
            "region",
            "aws_region",
            "aws_instance_type",
            "aws_vcpu",
            "aws_memory_gib",
            "aws_ondemand_usd_hr",
            "aws_spot_status",
            "aws_pricing_status",
            "azure_region",
            "azure_sku",
            "azure_vcpu",
            "azure_memory_gib",
            "azure_ondemand_usd_hr",
            "azure_spot_usd_hr",
            "azure_pricing_status",
            "spec_equivalent",
            "cheaper_ondemand_provider",
            "currency",
            "pricing_unit",
            "operating_system",
            "retrieved_at",
        ]
        avail_cols = [c for c in cc_display_cols if c in cc_df.columns]
        st.dataframe(cc_df[avail_cols], width="stretch", hide_index=True)

        st.download_button(
            "Download Cross-Cloud Pricing Comparison CSV",
            data=cc_df.to_csv(index=False).encode("utf-8"),
            file_name="aws_vs_azure_pricing_comparison.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # Phase 5: Cross-Cloud Carbon Intelligence & Environmental Comparison
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Cross-Cloud Carbon Intelligence & Environmental Comparison")
    st.info(
        "**Key Distinction:** Electricity-grid carbon intensity (**gCO₂/kWh**) is **geographical** "
        "(shared by AWS and Azure regions in the same grid zone), **not** specific to AWS or Azure. "
        "Estimated **energy (kWh)** and **CO₂e (g/kg)** reuse `carbon/calculator.py` with **SIMULATED** "
        "server wattage and PUE assumptions — not metered datacenter emissions."
    )

    ci_c1, ci_c2 = st.columns([2.2, 1])
    ci_dur = ci_c1.slider("Reference Workload Duration (hours, 4 vCPU / 16 GiB Linux)", 0.5, 12.0, 2.0, 0.5, key="cc_carbon_dur")
    with ci_c2:
        st.write("")
        if st.button("Fetch / Refresh Cross-Cloud Carbon Data", width="stretch"):
            with st.spinner("Querying UK NESO London API & optional Electricity Maps API..."):
                st.session_state["cross_cloud_carbon_bundle"] = fetch_cross_cloud_carbon_comparison(
                    base_regions_df=cached_regions_df(),
                    pricing_bundle=cc_bundle,
                    duration_hours=float(ci_dur),
                    save_cache=True,
                )
            st.rerun()

    carb_bundle = st.session_state.get("cross_cloud_carbon_bundle") or load_cached_cross_cloud_carbon_bundle()
    if carb_bundle is None or not carb_bundle.rows:
        st.info(
            "No cached cross-cloud carbon snapshot yet. Click "
            "**Fetch / Refresh Cross-Cloud Carbon Data** above to retrieve live grid carbon data."
        )
    else:
        carb_df = carb_bundle.to_dataframe()
        cs = carb_bundle.summary
        km1, km2, km3, km4 = st.columns(4)
        km1.metric("REAL Carbon Grids", f"{cs.get('real_carbon_grids', 0)} / {cs.get('total_grids', 0)}")
        km2.metric("Stale / Unavailable Grids", str(cs.get("stale_or_unavailable_grids", 0)))
        km3.metric("Lowest-Carbon Region", str(cs.get("lowest_carbon_region") or "UNAVAILABLE"))
        km4.metric("Lowest-Cost Region", str(cs.get("lowest_cost_region") or "UNAVAILABLE"))

        if cs.get("cost_carbon_tradeoff_exists"):
            st.warning(
                f"⚖️ **Cost vs Carbon Divergence:** Lowest-cost region (`{cs.get('lowest_cost_region')}`) "
                f"differs from lowest-carbon region (`{cs.get('lowest_carbon_region')}`). "
                "Verify `REAL` vs `SIMULATED` status in the table below before comparing."
            )

        for w_msg in carb_bundle.warnings:
            st.warning(w_msg)

        carb_df["label"] = carb_df.apply(
            lambda r: f"{r['grid_zone']} ({r['aws_region']} / {r['azure_region']})", axis=1
        )
        status_colors = {
            "REAL": "#059669",
            "SIMULATED": "#d97706",
            "UNAVAILABLE": "#dc2626",
        }
        g1, g2 = st.columns(2)
        with g1:
            fig_gc = px.bar(
                carb_df,
                x="label",
                y="carbon_intensity_gco2_per_kwh",
                color="status",
                color_discrete_map=status_colors,
                text_auto=".1f",
                title="Grid Carbon Intensity (gCO₂/kWh — Geographical Grid Zone)",
                labels={"label": "Grid Zone (AWS / Azure)", "carbon_intensity_gco2_per_kwh": "gCO₂ / kWh"},
            )
            apply_cloud_theme(fig_gc, height=340)
            st.plotly_chart(fig_gc, width="stretch")

        with g2:
            fig_em = px.bar(
                carb_df,
                x="label",
                y="estimated_co2e_kg",
                color="status",
                color_discrete_map=status_colors,
                text_auto=".4f",
                title=f"Estimated CO₂e (kgCO₂e, {cs.get('duration_hours', 2.0):.1f}h; Power/PUE = SIMULATED)",
                labels={"label": "Grid Zone (AWS / Azure)", "estimated_co2e_kg": "Estimated kgCO₂e"},
            )
            apply_cloud_theme(fig_em, height=340)
            st.plotly_chart(fig_em, width="stretch")

        # Cost vs Carbon Trade-Off Scatter across AWS & Azure On-Demand points
        scatter_pts: List[Dict[str, Any]] = []
        for _, r in carb_df.iterrows():
            if pd.notna(r.get("estimated_co2e_kg")):
                if pd.notna(r.get("aws_ondemand_job_cost_usd")):
                    scatter_pts.append(
                        {
                            "Provider": "AWS On-Demand",
                            "Label": f"AWS {r['aws_region']} ({r['status']})",
                            "CO2e (kg)": float(r["estimated_co2e_kg"]),
                            "Cost ($)": float(r["aws_ondemand_job_cost_usd"]),
                            "Carbon Status": str(r["status"]),
                        }
                    )
                if pd.notna(r.get("azure_ondemand_job_cost_usd")):
                    scatter_pts.append(
                        {
                            "Provider": "Azure On-Demand",
                            "Label": f"Azure {r['azure_region']} ({r['status']})",
                            "CO2e (kg)": float(r["estimated_co2e_kg"]),
                            "Cost ($)": float(r["azure_ondemand_job_cost_usd"]),
                            "Carbon Status": str(r["status"]),
                        }
                    )
        if scatter_pts:
            fig_trade = px.scatter(
                pd.DataFrame(scatter_pts),
                x="CO2e (kg)",
                y="Cost ($)",
                color="Provider",
                symbol="Carbon Status",
                text="Label",
                title="AWS vs Azure Cost vs Estimated CO₂e Trade-Off (lower-left is better)",
                color_discrete_map={"AWS On-Demand": "#d97706", "Azure On-Demand": "#0284c7"},
            )
            fig_trade.update_traces(textposition="top center", marker=dict(size=12))
            apply_cloud_theme(fig_trade, height=360)
            st.plotly_chart(fig_trade, width="stretch")

        carb_cols = [
            "region",
            "grid_zone",
            "aws_region",
            "azure_region",
            "carbon_intensity_gco2_per_kwh",
            "carbon_unit",
            "estimated_energy_kwh",
            "estimated_co2e_g",
            "estimated_co2e_kg",
            "aws_ondemand_job_cost_usd",
            "azure_ondemand_job_cost_usd",
            "status",
            "data_freshness",
            "age_hours",
            "observation_timestamp",
            "retrieved_at",
            "source",
            "power_pue_status",
        ]
        avail_carb_cols = [c for c in carb_cols if c in carb_df.columns]
        st.dataframe(carb_df[avail_carb_cols], width="stretch", hide_index=True)

        st.download_button(
            "Download Cross-Cloud Carbon Intelligence CSV",
            data=carb_df[avail_carb_cols].to_csv(index=False).encode("utf-8"),
            file_name="cross_cloud_carbon_intelligence.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # Stage 5: Electricity Energy & Tariff Transparency
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Electricity Energy & Tariff Transparency (Estimated vs Metered)")
    st.info(
        "**Strict Distinction:** **Estimated IT workload energy** (pre-PUE `SIMULATED` power model) + "
        "**PUE-based facility overhead** (`SIMULATED` PUE) ≠ **Metered data-centre electricity consumption** "
        "(`UNAVAILABLE`). **Electricity tariffs** (regional grid rates, e.g. `WHOLESALE_SPOT` in `EUR/kWh` & `SEK/kWh`) "
        "are strictly separate from **AWS/Azure VM pricing** (`USD/hr`) and are **NOT** industrial data-centre contracts."
    )

    et_l, et_r = st.columns([3, 1])
    with et_l:
        st.caption(
            "Public electricity tariff status across active regions (**NO credentials required**). "
            "Only **Sweden `SE-SE3`** exposes an unauthenticated live **day-ahead wholesale spot** API "
            "(`elprisetjustnu.se`). Industrial data-centre tariffs for `US-MIDA-PJM`, `IN-WE`, and `GB` are "
            "honestly marked **`UNAVAILABLE`** (zero fabricated prices)."
        )
    with et_r:
        if st.button("Fetch / Refresh Electricity Tariff Data", width="stretch"):
            with st.spinner("Querying public electricity tariff sources (SE3 wholesale spot)..."):
                st.session_state["electricity_tariff_bundle"] = fetch_electricity_tariff_bundle(
                    save_cache=True
                )
            st.rerun()

    tariff_bundle = (
        st.session_state.get("electricity_tariff_bundle")
        or load_cached_electricity_tariff_bundle()
    )
    tariff_by_region = (
        {r["region"]: r for r in tariff_bundle.rows} if tariff_bundle is not None else {}
    )

    # Reference workload energy decomposition (4 vCPU / 16 GiB / 2h) reusing carbon/calculator.py
    energy_rows: List[Dict[str, Any]] = []
    for reg_name, reg_grp in regions_df.groupby("region", sort=True):
        sample_row = reg_grp.sort_values("hour_offset").iloc[0].to_dict()
        bd = estimate_job_metrics(
            region_row=sample_row,
            vcpu_required=4,
            memory_gb_required=16.0,
            duration_hours=2.0,
            workload_size_mb=500.0,
            data_transfer_gb=0.0,
            checkpoint_interval_hours=2.0,
            pricing_tier="on_demand",
            interruption_prob_hr=0.0,
        )
        t_rec = tariff_by_region.get(str(reg_name), {})
        t_status = str(t_rec.get("status") or "UNAVAILABLE")
        t_type = str(t_rec.get("tariff_type") or "INDUSTRIAL_TARIFF")
        t_price = t_rec.get("price_per_kwh")
        t_units = str(t_rec.get("units") or "")
        t_display = f"{t_price:.5f} {t_units}" if t_status == "REAL" and t_price is not None else "UNAVAILABLE"
        sec_price = t_rec.get("secondary_price_per_kwh")
        sec_units = str(t_rec.get("secondary_units") or "")
        if t_status == "REAL" and sec_price is not None and sec_units:
            t_display = f"{t_display} ({sec_price:.5f} {sec_units})"

        ind_cost = estimate_electricity_cost_from_tariff(bd.total_energy_kwh, t_rec) if t_rec else None
        ind_cost_str = (
            f"{ind_cost['estimated_electricity_cost']:.5f} {ind_cost['currency']} ({t_type})"
            if ind_cost is not None
            else "UNAVAILABLE"
        )
        energy_rows.append(
            {
                "region": str(reg_name),
                "carbon_intensity_gco2_kwh": bd.carbon_intensity_gco2_per_kwh,
                "carbon_status": str(sample_row.get("carbon_source", "SIMULATED")),
                "estimated_it_energy_kwh": bd.it_workload_energy_kwh,
                "pue_assumed": bd.pue,
                "pue_overhead_energy_kwh": bd.pue_overhead_energy_kwh,
                "total_est_facility_energy_kwh": bd.total_energy_kwh,
                "energy_model_status": "SIMULATED_ESTIMATE",
                "calculated_co2e_kg": bd.total_co2e_kg,
                "electricity_tariff": t_display,
                "tariff_type": t_type,
                "tariff_status": t_status,
                "indicative_electricity_cost": ind_cost_str,
                "tariff_retrieved_at": str(t_rec.get("retrieved_at") or ""),
                "tariff_provider": str(t_rec.get("provider") or "UNAVAILABLE"),
                "tariff_fallback_reason": str(t_rec.get("fallback_reason") or ""),
            }
        )

    if energy_rows:
        e_df = pd.DataFrame(energy_rows)
        st.caption(
            "**Reference Estimate Basis:** 4 vCPU / 16 GiB Linux workload, 2.0h runtime (reusing `carbon/calculator.py`). "
            "Server wattage (`W/vCPU`, `W/GB`) and PUE are **SIMULATED** assumptions; metered cloud electricity is **UNAVAILABLE**."
        )
        st.dataframe(e_df, width="stretch", hide_index=True)

        if tariff_bundle is not None:
            ts = tariff_bundle.summary
            tm1, tm2, tm3 = st.columns(3)
            tm1.metric("Industrial Tariffs (REAL)", f"{ts.get('real_industrial_tariff_regions', 0)} / {ts.get('total_regions', 0)}")
            tm2.metric("Wholesale Spot Feeds (REAL)", f"{ts.get('real_wholesale_spot_regions', 0)} / {ts.get('total_regions', 0)}")
            tm3.metric("Unavailable Tariff Regions", f"{ts.get('unavailable_regions', 0)} / {ts.get('total_regions', 0)}")
            for tw in tariff_bundle.warnings:
                st.warning(tw)
        else:
            st.caption(
                "No cached electricity tariff snapshot yet. Click **Fetch / Refresh Electricity Tariff Data** "
                "above to retrieve Sweden `SE-SE3` day-ahead wholesale spot rates."
            )

        fig_energy = px.bar(
            e_df,
            x="region",
            y=["estimated_it_energy_kwh", "pue_overhead_energy_kwh"],
            barmode="stack",
            title="Estimated Facility Energy Split (kWh, 4 vCPU / 16 GiB / 2h — Pre-PUE IT + PUE Overhead; SIMULATED)",
            labels={"value": "Estimated Energy (kWh)", "variable": "Component", "region": "Region"},
            color_discrete_map={
                "estimated_it_energy_kwh": "#0284c7",
                "pue_overhead_energy_kwh": "#94a3b8",
            },
        )
        apply_cloud_theme(fig_energy, height=300)
        st.plotly_chart(fig_energy, width="stretch")


# -----------------------------------------------------------------------------
# 4. ML Interruption Prediction
# -----------------------------------------------------------------------------
def render_ml_prediction(regions_df: pd.DataFrame) -> None:
    hero_header(
        "ML Spot Interruption Prediction",
        "Scikit-learn Random Forest classifier with calibration, ROC-AUC, precision/recall/F1, and interactive risk inference.",
    )
    st.markdown(
        '<div class="tc-disclaimer"><strong>SYNTHETIC ML DATA:</strong> This Random Forest model is trained on '
        'reproducible <em>synthetic</em> historical interruption samples (<code>SYNTHETIC_HISTORICAL_DATA</code>). '
        'Predictions MUST NOT be presented as live AWS/GCP/Azure Spot termination forecasts.</div>',
        unsafe_allow_html=True,
    )

    top_l, top_r = st.columns([3, 1])
    with top_r:
        if st.button("Re-train Random Forest Model", type="primary", width="stretch"):
            with st.spinner("Generating synthetic data and training Random Forest + calibration..."):
                train_and_save_model(seed=42)
            st.success("Model retrained and saved successfully.")
            st.rerun()

    metrics = load_model_metrics(auto_train=True)
    sm = metrics["selected_metrics"]
    with top_l:
        st.caption(
            f"Selected Variant: **`{metrics['selected_variant']}`** · "
            f"Trained at: `{metrics['trained_at']}` · "
            f"Samples: `{metrics['n_samples']}` (train `{metrics['train_samples']}` / test `{metrics['test_samples']}`) · "
            f"Positive rate: `{metrics['positive_rate']*100:.1f}%`"
        )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Precision", f"{sm['precision']:.3f}")
    m2.metric("Recall", f"{sm['recall']:.3f}")
    m3.metric("F1-Score", f"{sm['f1_score']:.3f}")
    m4.metric("ROC-AUC", f"{sm['roc_auc']:.3f}")
    m5.metric("Brier Score", f"{sm['brier_score']:.4f}")
    m6.metric("ECE", f"{sm['ece']:.4f}")

    # Raw vs Calibrated comparison table
    raw_m = metrics["raw_rf_metrics"]
    cal_m = metrics["calibrated_rf_metrics"]
    comp_df = pd.DataFrame(
        [
            {"Variant": "Raw Random Forest", **{k: raw_m[k] for k in ("precision", "recall", "f1_score", "roc_auc", "brier_score", "ece")}},
            {"Variant": "Calibrated Random Forest (Sigmoid)", **{k: cal_m[k] for k in ("precision", "recall", "f1_score", "roc_auc", "brier_score", "ece")}},
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        roc = sm["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"RF (AUC={sm['roc_auc']:.3f})", line=dict(color="#059669", width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#94a3b8", dash="dash")))
        fig_roc.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR")
        apply_cloud_theme(fig_roc, height=320)
        st.plotly_chart(fig_roc, width="stretch")

    with c2:
        cal = sm["calibration_curve"]
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=cal["mean_predicted_prob"], y=cal["fraction_of_positives"], mode="lines+markers", name="Selected RF", line=dict(color="#0284c7", width=2.5)))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(color="#94a3b8", dash="dash")))
        fig_cal.update_layout(title="Reliability / Calibration Curve", xaxis_title="Mean Predicted Prob", yaxis_title="Observed Frequency")
        apply_cloud_theme(fig_cal, height=320)
        st.plotly_chart(fig_cal, width="stretch")

    with c3:
        cm = sm["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred: Safe", "Pred: Interrupt"],
                y=["Actual: Safe", "Actual: Interrupt"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Teal",
                showscale=False,
            )
        )
        fig_cm.update_layout(title="Confusion Matrix (thr=0.50)")
        apply_cloud_theme(fig_cm, height=320, showlegend=False)
        st.plotly_chart(fig_cm, width="stretch")

    imp_df = pd.DataFrame(metrics["feature_importances"]).head(12).iloc[::-1]
    fig_imp = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        title="Top Random Forest Feature Importances",
        color_discrete_sequence=["#0f766e"],
    )
    apply_cloud_theme(fig_imp, height=340, showlegend=False)
    st.plotly_chart(fig_imp, width="stretch")

    st.divider()
    st.subheader("24-Hour Regional Interruption Risk Heatmap (SYNTHETIC_RF_MODEL)")
    hm1, hm2, hm3 = st.columns(3)
    hm_vcpu = hm1.selectbox("Profile vCPU", [4, 8, 16, 32], index=1, key="ml_hm_vcpu")
    hm_mem = hm2.selectbox("Profile Memory (GB)", [8.0, 16.0, 32.0, 64.0], index=1, key="ml_hm_mem")
    hm_dur = hm3.slider("Profile Duration (h)", 0.5, 8.0, 2.5, 0.5, key="ml_hm_dur")

    scored_map = score_region_slots(
        regions_df=regions_df,
        vcpu_required=int(hm_vcpu),
        memory_gb_required=float(hm_mem),
        duration_hours=float(hm_dur),
    )
    risk_pivot = scored_map.pivot_table(
        index="region",
        columns="hour_offset",
        values="predicted_interruption_prob_hr",
        aggfunc="mean",
    ) * 100.0
    fig_risk_hm = px.imshow(
        risk_pivot,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Predicted Hourly Spot Interruption Probability (%) — Synthetic RF Model",
        labels={"x": "Hour Offset (h)", "y": "Region", "color": "Risk (%)"},
    )
    apply_cloud_theme(fig_risk_hm, height=250, showlegend=False)
    st.plotly_chart(fig_risk_hm, width="stretch")
    st.caption(
        "Risk heatmap computed live via `ml.predict.score_region_slots()` using the local "
        "Random Forest model trained on synthetic historical records — not live cloud-provider forecasts."
    )

    st.divider()
    st.subheader("Interactive Spot Interruption Risk Predictor (Synthetic Model)")
    p1, p2, p3, p4 = st.columns(4)
    region = p1.selectbox("Region", sorted(regions_df["region"].unique().tolist()))
    hour = p2.slider("Hour of Day", 0, 23, 14)
    dow = p3.selectbox("Day of Week", [0, 1, 2, 3, 4, 5, 6], format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d], index=2)
    duration = p4.slider("Job Duration (hours)", 0.5, 12.0, 2.5, 0.5)

    p5, p6, p7, p8 = st.columns(4)
    vcpu = p5.selectbox("vCPU Requested", [2, 4, 8, 16, 32, 48, 64], index=2)
    mem = p6.number_input("Memory Requested (GB)", 2.0, 256.0, 16.0, 2.0)
    slot_ref = regions_df[(regions_df["region"] == region) & (regions_df["hour_offset"] == hour)].iloc[0]
    sp_ref = pd.to_numeric(slot_ref.get("spot_price_per_vcpu_hr"), errors="coerce")
    od_ref = pd.to_numeric(slot_ref.get("on_demand_price_per_vcpu_hr"), errors="coerce")
    if pd.notna(sp_ref) and pd.notna(od_ref) and float(od_ref) > 0.0:
        default_ratio = min(0.95, max(0.18, float(round(float(sp_ref) / float(od_ref), 2))))
    else:
        default_ratio = 0.35
    spot_ratio = p7.slider(
        "Spot / On-Demand Price Ratio",
        0.18,
        0.95,
        default_ratio,
    )
    demand = p8.slider("Regional Demand Level", 0.10, 0.99, float(slot_ref["demand_level"]))

    if st.button("Predict Interruption Probability", width="stretch"):
        pred = predict_single(
            region=region,
            hour_of_day=hour,
            day_of_week=dow,
            spot_to_ondemand_ratio=spot_ratio,
            price_volatility_index=float(slot_ref["price_volatility_index"]),
            demand_level=demand,
            carbon_intensity_gco2_per_kwh=float(slot_ref["carbon_intensity_gco2_per_kwh"]),
            vcpu_requested=int(vcpu),
            memory_gb_requested=float(mem),
            duration_hours=float(duration),
            hist_interruption_rate=float(slot_ref["spot_interruption_rate_hist"]),
            availability_score=float(slot_ref["availability_score"]),
        )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Hourly Probability", f"{pred['hourly_interruption_prob']*100:.1f}%", pred["risk_level_hourly"])
        r2.metric(f"Job-Level Prob ({duration}h)", f"{pred['job_interruption_prob']*100:.1f}%", pred["risk_level_job"])
        r3.metric("Expected Interruptions", f"{pred['expected_interruptions']:.3f}")
        r4.metric("Source Flag", "SYNTHETIC RF")
        st.caption(pred["disclaimer"])


# -----------------------------------------------------------------------------
# 5. Scheduling Comparison
# -----------------------------------------------------------------------------
def render_scheduling_comparison(storage, manager: JobManager, regions_df: pd.DataFrame) -> None:
    hero_header(
        "Four-Strategy Scheduling Comparison",
        "Compare Traditional, Cost-Only, Carbon-Only, and Google OR-Tools CP-SAT TerraCompute on the same batch job.",
    )
    jobs = manager.list_jobs()
    if not jobs:
        st.info("Submit at least one job first in the Job Submission tab.")
        return

    job_map = {f"{j.job_id} — {j.job_name} ({j.vcpu_required} vCPU, {j.estimated_duration_hours}h, SLA {j.deadline_hours}h)": j for j in jobs}
    selected_label = st.selectbox("Select Job to Schedule", list(job_map.keys()))
    job = job_map[selected_label]

    st.markdown("#### TerraCompute CP-SAT Objective Weights (automatically normalized)")
    st.markdown(
        '<div class="tc-formula">'
        'min Σ x<sub>r,t,c</sub> · ( w<sub>cost</sub>·Ĉ<sub>r,t,c</sub> + '
        'w<sub>carbon</sub>·Ĝ<sub>r,t,c</sub> + w<sub>risk</sub>·R̂<sub>r,t,c</sub> + '
        'w<sub>rec</sub>·Ô<sub>r,t,c</sub> ) &nbsp;&nbsp;|&nbsp;&nbsp; '
        's.t. Σx=1, CPU/Mem capacity, t + T<sub>eff</sub> ≤ deadline'
        '</div>',
        unsafe_allow_html=True,
    )
    def_w = OptimizerWeights()
    wc1, wc2, wc3, wc4 = st.columns(4)
    w_cost = wc1.slider("Cost Weight", 0.0, 1.0, float(def_w.cost), 0.02)
    w_carbon = wc2.slider("Carbon (CO₂e) Weight", 0.0, 1.0, float(def_w.carbon), 0.02)
    w_risk = wc3.slider("Interruption Risk Weight", 0.0, 1.0, float(def_w.risk), 0.02)
    w_rec = wc4.slider("Recovery Overhead Weight", 0.0, 1.0, float(def_w.recovery), 0.02)

    weights = OptimizerWeights(cost=w_cost, carbon=w_carbon, risk=w_risk, recovery=w_rec)

    b1, b2 = st.columns([2, 1])
    run_compare = b1.button("Run All 4 Schedulers & Save Decisions", type="primary", width="stretch")
    run_joint = b2.button("Run CP-SAT Joint Batch Packing (All Pending)", width="stretch")

    if run_compare:
        with st.spinner("Scoring slots with ML model and solving OR-Tools CP-SAT..."):
            scored_df = score_region_slots(
                regions_df=regions_df,
                vcpu_required=job.vcpu_required,
                memory_gb_required=job.memory_gb_required,
                duration_hours=job.estimated_duration_hours,
            )
            try:
                decisions = [
                    schedule_traditional(job, scored_df),
                    schedule_cost_only(job, scored_df),
                    schedule_carbon_only(job, scored_df),
                    schedule_terracompute(job, scored_df, weights=weights, use_ml_predictions=True),
                ]
            except ValueError as exc:
                st.error(f"Scheduling failed because no valid candidate remained: {exc}")
                return
            ds_prov = extract_dataset_provenance_metadata(regions_df)
            explanations_for_save = explain_four_strategy_comparison(decisions, regions_df=regions_df)
            saved_dicts: List[Dict[str, Any]] = []
            for dec, ex in zip(decisions, explanations_for_save):
                dec_dict = dec.to_dict()
                dec_meta = dict(dec_dict.get("metadata") or {})
                dec_meta.update(
                    {
                        "dataset_mode": ds_prov["dataset_mode"],
                        "pricing_source": ex.provenance.get("pricing_source", ds_prov["pricing_source"]),
                        "on_demand_pricing_source": ex.provenance.get(
                            "on_demand_pricing_source", ds_prov["on_demand_pricing_source"]
                        ),
                        "spot_pricing_source": ex.provenance.get(
                            "spot_pricing_source", ds_prov["spot_pricing_source"]
                        ),
                        "carbon_source": ex.provenance.get("carbon_source", ds_prov["carbon_source"]),
                        "retrieval_timestamp": ex.provenance.get("retrieved_at") or ds_prov["retrieval_timestamp"],
                        "simulated_field_count": int(ds_prov["simulated_field_count"]),
                        "unavailable_fields": list(ds_prov["unavailable_fields"]),
                        "provenance_warnings": list(ex.provenance_warnings),
                    }
                )
                dec_dict["metadata"] = dec_meta
                storage.save_scheduling_decision(dec_dict)
                saved_dicts.append(dec_dict)
            st.session_state["last_comparison_decisions"] = saved_dicts
            st.session_state["last_comparison_job"] = job.to_dict()

    if "last_comparison_decisions" in st.session_state:
        decs = st.session_state["last_comparison_decisions"]
        df = pd.DataFrame(decs)
        tc_row = df[df["strategy"] == "TerraCompute"].iloc[0]
        trad_row = df[df["strategy"] == "Traditional"].iloc[0]

        cost_delta = ((trad_row["estimated_cost_usd"] - tc_row["estimated_cost_usd"]) / max(trad_row["estimated_cost_usd"], 1e-9)) * 100.0
        co2_delta = ((trad_row["estimated_co2e_kg"] - tc_row["estimated_co2e_kg"]) / max(trad_row["estimated_co2e_kg"], 1e-9)) * 100.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("TerraCompute Region", tc_row["region"], f"Start hour +{int(tc_row['start_hour'])}h")
        k2.metric("Optimal Checkpoint", f"{tc_row['checkpoint_interval_hours']:.2f} h", tc_row["metadata"].get("solver_status", ""))
        k3.metric("Est. Cost vs Traditional", f"${tc_row['estimated_cost_usd']:.4f}", f"{cost_delta:+.1f}% saved")
        k4.metric("Est. CO₂e vs Traditional", f"{tc_row['estimated_co2e_kg']:.4f} kg", f"{co2_delta:+.1f}% reduced")

        display_cols = [
            "strategy", "region", "start_hour", "checkpoint_interval_hours", "pricing_tier",
            "deadline_feasible", "estimated_cost_usd", "estimated_energy_kwh", "estimated_co2e_kg",
            "predicted_interruption_prob", "expected_lost_work_hours", "expected_recovery_time_hours",
            "recovery_overhead_pct", "objective_score",
        ]
        st.dataframe(df[display_cols], width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            cost_melt = df.melt(
                id_vars=["strategy"],
                value_vars=[
                    "base_compute_cost_usd",
                    "checkpoint_cost_usd",
                    "recovery_cost_usd",
                    "storage_cost_usd",
                    "transfer_cost_usd",
                ],
                var_name="Cost Component",
                value_name="USD",
            )
            fig_cost = px.bar(
                cost_melt,
                x="strategy",
                y="USD",
                color="Cost Component",
                title="Non-Double-Counted Cost Breakdown (USD)",
                barmode="stack",
            )
            apply_cloud_theme(fig_cost, height=340)
            st.plotly_chart(fig_cost, width="stretch")

        with c2:
            fig_co2 = px.bar(
                df,
                x="strategy",
                y="estimated_co2e_kg",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".4f",
                title="Estimated Total CO₂e Emissions (kg CO₂e)",
            )
            apply_cloud_theme(fig_co2, height=340, showlegend=False)
            st.plotly_chart(fig_co2, width="stretch")

        # Regional Scheduling Timeline + Normalized Multi-Objective Radar
        t1, t2 = st.columns([1.3, 1])
        with t1:
            last_job = st.session_state.get("last_comparison_job", {})
            deadline_val = float(last_job.get("deadline_hours", job.deadline_hours))
            fig_tl = go.Figure()
            for _, row in df.iterrows():
                strat = str(row["strategy"])
                start_h = float(row["start_hour"])
                dur_h = float(row["expected_total_duration_hours"])
                fig_tl.add_trace(
                    go.Bar(
                        y=[strat],
                        x=[dur_h],
                        base=[start_h],
                        orientation="h",
                        name=strat,
                        marker_color=STRATEGY_COLORS.get(strat, "#0f766e"),
                        text=[f"{row['region']} (+{int(start_h)}h, {dur_h:.2f}h)"],
                        textposition="auto",
                        hovertemplate=(
                            f"<b>{strat}</b><br>"
                            f"Region: {row['region']}<br>"
                            f"Start: +{start_h:.1f}h<br>"
                            f"Effective Duration: {dur_h:.2f}h<br>"
                            f"Finish: +{start_h + dur_h:.2f}h<br>"
                            f"Checkpoint: {row['checkpoint_interval_hours']:.2f}h<extra></extra>"
                        ),
                    )
                )
            fig_tl.add_vline(
                x=deadline_val,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"SLA Deadline ({deadline_val:.0f}h)",
                annotation_position="top right",
            )
            fig_tl.update_layout(
                title="24-Hour Regional Placement & Execution Window",
                xaxis_title="Hour Offset (h)",
                yaxis_title="",
                barmode="overlay",
                xaxis_range=[0, max(24.0, deadline_val + 1.0)],
            )
            apply_cloud_theme(fig_tl, height=340, showlegend=False)
            st.plotly_chart(fig_tl, width="stretch")

        with t2:
            radar_cols = [
                ("Cost", "estimated_cost_usd"),
                ("Energy", "estimated_energy_kwh"),
                ("CO₂e", "estimated_co2e_kg"),
                ("Risk", "predicted_interruption_prob"),
                ("Rec. Overhead", "recovery_overhead_pct"),
            ]
            fig_radar = go.Figure()
            labels_r = [lbl for lbl, _ in radar_cols] + [radar_cols[0][0]]
            max_vals = {col: max(float(df[col].max()), 1e-9) for _, col in radar_cols}
            for _, row in df.iterrows():
                strat = str(row["strategy"])
                vals = [float(row[col]) / max_vals[col] for _, col in radar_cols]
                vals.append(vals[0])
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals,
                        theta=labels_r,
                        fill="toself",
                        opacity=0.65 if strat == "TerraCompute" else 0.30,
                        name=strat,
                        line=dict(color=STRATEGY_COLORS.get(strat, "#0f766e"), width=2.5 if strat == "TerraCompute" else 1.5),
                    )
                )
            fig_radar.update_layout(
                title="Normalized Trade-Off Radar (closer to center = better)",
                polar=dict(radialaxis=dict(visible=True, range=[0, 1.05])),
            )
            apply_cloud_theme(fig_radar, height=340, showlegend=True)
            st.plotly_chart(fig_radar, width="stretch")

        # ------------------------------------------------------------------
        # Phase 3: Explainable Scheduling Decisions & Data Provenance
        # ------------------------------------------------------------------
        st.divider()
        st.subheader("Explainable Scheduling Decisions")
        explanations = explain_four_strategy_comparison(decs, regions_df=regions_df)
        ex_df = build_comparison_explanation_df(explanations)
        st.dataframe(ex_df, width="stretch", hide_index=True)

        # TerraCompute Multi-Objective Actual Component Breakdown
        tc_ex = next((e for e in explanations if e.strategy == "TerraCompute"), None)
        if tc_ex and tc_ex.objective_components.get("rows"):
            comp_rows = tc_ex.objective_components["rows"]
            comp_df = pd.DataFrame(comp_rows)
            mo1, mo2 = st.columns([1.15, 1])
            with mo1:
                fig_contrib = px.bar(
                    comp_df,
                    x="weighted_contribution",
                    y="component",
                    orientation="h",
                    color="component",
                    text_auto=".4f",
                    title=(
                        f"TerraCompute Weighted Objective Contributions "
                        f"(sum={tc_ex.objective_components['weighted_sum_check']:.4f}, "
                        f"solver={tc_ex.objective_components['solver_status']})"
                    ),
                    labels={"weighted_contribution": "Weight × Normalized Score", "component": ""},
                )
                apply_cloud_theme(fig_contrib, height=280, showlegend=False)
                st.plotly_chart(fig_contrib, width="stretch")
            with mo2:
                st.dataframe(comp_df, width="stretch", hide_index=True)
                st.caption(tc_ex.objective_components["energy_note"])
                if tc_ex.objective_components.get("relaxed_guardrail_fallback"):
                    st.warning(
                        "TerraCompute relaxed the hourly risk guardrail to keep a feasible candidate."
                    )

        # Per-Strategy Detail Cards with Provenance & Warnings
        for ex in explanations:
            prov = ex.provenance
            od_p = prov.get("on_demand_pricing_source", prov.get("pricing_source", "UNAVAILABLE"))
            sp_p = prov.get("spot_pricing_source", prov.get("pricing_source", "UNAVAILABLE"))
            if ex.pricing_tier == "on_demand":
                pricing_badge = f"On-Demand Pricing: {od_p}"
            else:
                pricing_badge = f"Spot Pricing: {sp_p}"
            if od_p != sp_p:
                pricing_badge += f" (Summary: {prov.get('pricing_source', 'PARTIAL_REAL')})"
            title_line = (
                f"{ex.strategy} — {ex.region} (+{ex.start_hour}h) | "
                f"{pricing_badge} · "
                f"Carbon: {prov.get('carbon_source', 'UNAVAILABLE')} · "
                f"Risk: {prov.get('interruption_source', 'SIMULATED')}"
            )
            with st.expander(title_line, expanded=(ex.strategy == "TerraCompute")):
                em1, em2, em3, em4 = st.columns(4)
                em1.metric("Est. Cost", f"${ex.estimated_cost_usd:.4f}" if ex.estimated_cost_usd is not None else "UNAVAILABLE")
                em2.metric("Est. Energy", f"{ex.estimated_energy_kwh:.4f} kWh" if ex.estimated_energy_kwh is not None else "UNAVAILABLE")
                em3.metric("Est. CO₂e", f"{ex.estimated_co2e_kg:.4f} kg" if ex.estimated_co2e_kg is not None else "UNAVAILABLE")
                em4.metric(
                    "SLA / Risk",
                    "Feasible" if ex.deadline_feasible else "Miss Risk",
                    f"{ex.predicted_interruption_prob * 100:.1f}% int. prob" if ex.predicted_interruption_prob is not None else "UNAVAILABLE",
                )
                st.markdown(f"**Main Reason:** {ex.main_reason}")
                st.markdown(f"**Trade-Off Analysis:** {ex.trade_off_note}")
                if ex.provenance_warnings:
                    for pw in ex.provenance_warnings:
                        st.warning(pw)

        with st.expander("Inspect TerraCompute CP-SAT Solver Assumptions & Normalized Components", expanded=False):
            st.json(tc_row["metadata"])

    if run_joint:
        pending = manager.list_jobs(status="Pending")
        if not pending:
            st.warning("No Pending jobs available for joint batch packing.")
        else:
            try:
                with st.spinner(f"Solving global CP-SAT packing across {len(pending)} pending job(s)..."):
                    joint_decs = schedule_batch_jointly(pending[:10], regions_df, weights=weights)
            except ValueError as exc:
                st.error(
                    "Joint batch packing could not run because no valid scheduling candidates "
                    "are available. Please check the active regional dataset for missing or "
                    f"UNAVAILABLE values. Details: {exc}"
                )
            else:
                st.success(f"Solved shared-capacity packing for {len(joint_decs)} pending jobs.")
                jdf = pd.DataFrame([d.to_dict() for d in joint_decs])[
                    ["job_id", "region", "start_hour", "checkpoint_interval_hours", "estimated_cost_usd", "estimated_co2e_kg", "deadline_feasible"]
                ]
                st.dataframe(jdf, width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# 6. Workload Execution Monitoring
# -----------------------------------------------------------------------------
def render_execution_monitoring(storage, manager: JobManager, worker: BatchWorker, regions_df: pd.DataFrame) -> None:
    hero_header(
        "Workload Execution Monitoring",
        "Execute genuine local Python data-processing jobs on data/workload_data.csv with atomic checkpoints and real output files.",
    )
    jobs = manager.list_jobs()
    if not jobs:
        st.info("Submit a job first in the Job Submission tab.")
        return

    job_map = {f"{j.job_id} — {j.job_name} [{j.status}] ({j.workload_size_records} records)": j for j in jobs}
    selected = st.selectbox("Select Job to Execute Locally", list(job_map.keys()))
    job = job_map[selected]

    c1, c2, c3, c4 = st.columns(4)
    chunk_size = int(c1.selectbox("Chunk Size (records)", [50, 100, 200, 250], index=1))
    ckpt_every = int(c2.number_input("Checkpoint Every N Chunks", min_value=1, max_value=10, value=1))
    sim_delay = float(c3.slider("Per-chunk UI Pacing Delay (s)", 0.0, 0.5, 0.05, 0.05))
    inject_int = c4.checkbox("Simulate Controlled Interruption?", value=False)

    interrupt_chunk = None
    total_chunks_est = max(1, (job.workload_size_records + chunk_size - 1) // chunk_size)
    if inject_int:
        interrupt_chunk = int(
            st.slider(
                "Inject Spot Interruption at Chunk Index",
                min_value=1,
                max_value=max(1, total_chunks_est - 1),
                value=max(1, total_chunks_est // 2),
            )
        )
        st.caption(
            "When triggered, any uncommitted chunks since the last atomic checkpoint are discarded, "
            "the job becomes `Failed`, and you can safely resume it from the **Checkpoint & Recovery** tab "
            "with zero duplicate records."
        )

    b1, b2 = st.columns(2)
    run_fresh = b1.button("Start Fresh Local Execution", type="primary", width="stretch")
    run_resume = b2.button("Resume Latest Valid Checkpoint", width="stretch")

    if run_fresh or run_resume:
        progress_bar = st.progress(0.0, text="Initializing local batch worker...")
        status_text = st.empty()

        def _cb(pct: float, msg: str) -> None:
            progress_bar.progress(min(max(pct, 0.0), 1.0), text=msg)
            status_text.caption(msg)

        report = worker.run_job(
            job=job,
            chunk_size=chunk_size,
            checkpoint_every_chunks=ckpt_every,
            strategy="TerraCompute",
            region="local-sim",
            resume=run_resume,
            interrupt_at_chunk=interrupt_chunk if run_fresh else None,
            simulate_chunk_delay_sec=sim_delay,
            progress_callback=_cb,
        )
        st.session_state["last_exec_report"] = report.to_dict()
        if report.status == "Completed":
            st.session_state["last_exec_flash"] = (
                "success",
                f"Job **{report.job_id}** completed: {report.processed_records}/{report.total_records} records "
                f"in {report.elapsed_seconds:.3f}s ({report.throughput_records_per_sec:.0f} rec/s).",
            )
        else:
            st.session_state["last_exec_flash"] = (
                "error",
                f"Job **{report.job_id}** failed/interrupted: {report.error_message}",
            )
        st.rerun()

    flash = st.session_state.pop("last_exec_flash", None)
    if flash:
        level, msg = flash
        if level == "success":
            st.success(msg)
        else:
            st.error(msg)

    if "last_exec_report" in st.session_state:
        rep = st.session_state["last_exec_report"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Status", rep["status"])
        m2.metric("Progress", f"{rep['progress_pct']:.1f}%")
        m3.metric("Records Processed", f"{rep['processed_records']} / {rep['total_records']}")
        m4.metric("Lost Chunks", str(rep["lost_chunks"]))
        m5.metric("Duplicates Prevented", str(rep["duplicate_records_prevented"]))

        out_path = Path(rep["output_file"]) if rep["output_file"] else None
        if out_path and out_path.exists():
            st.markdown(f"**Generated Output File:** `{out_path}` (SHA-256: `{rep['output_sha256'][:16]}...`)")
            preview_df = pd.read_csv(out_path, nrows=25)
            st.dataframe(preview_df, width="stretch", hide_index=True)
            st.download_button(
                "Download Processed Output CSV",
                data=out_path.read_bytes(),
                file_name=out_path.name,
                mime="text/csv",
            )

    st.divider()
    st.subheader("Execution History (SQLite)")
    hist = storage.list_execution_records()
    if hist:
        hdf = pd.DataFrame(hist)[
            [
                "id", "job_id", "status", "processed_records", "total_records",
                "progress_pct", "interruptions_occurred", "lost_chunks", "recovery_attempts",
                "duplicate_records_prevented", "elapsed_seconds", "recovery_seconds", "finished_at",
            ]
        ]
        st.dataframe(hdf, width="stretch", hide_index=True)
    else:
        st.info("No executions recorded yet.")


# -----------------------------------------------------------------------------
# 7. Checkpoint & Recovery
# -----------------------------------------------------------------------------
def render_checkpoint_recovery(storage, manager: JobManager, ckpt_mgr: CheckpointManager, worker: BatchWorker) -> None:
    hero_header(
        "Atomic Checkpoint & Recovery Console",
        "Verify SHA-256 integrity, simulate primary checkpoint corruption, test backup fallback, and resume jobs without duplicate work.",
    )
    ckpt_jobs = ckpt_mgr.list_jobs_with_checkpoints()
    if not ckpt_jobs:
        st.info(
            "No checkpoints created yet. Go to **Workload Execution Monitoring**, run a job "
            "(optionally with *Simulate Controlled Interruption* checked), then return here."
        )
        return

    selected_id = st.selectbox("Select Job with Checkpoints", ckpt_jobs)
    plan = build_recovery_plan(selected_id, ckpt_mgr)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Can Resume?", "YES" if plan.can_resume else "NO")
    c2.metric("Next Chunk Index", str(plan.next_chunk_index))
    c3.metric("Committed Records", str(plan.already_processed_records))
    c4.metric("Interruptions / Lost Chunks", f"{plan.interruptions_occurred} / {plan.lost_chunks}")

    for msg in plan.diagnostics:
        if "Corrupt" in msg or "failed" in msg:
            st.warning(msg)
        else:
            st.success(msg)

    recovery_flash = st.session_state.pop("last_recovery_flash", None)
    if recovery_flash:
        r_level, r_msg = recovery_flash
        if r_level == "success":
            st.success(r_msg)
        elif r_level == "warning":
            st.warning(r_msg)
        else:
            st.error(r_msg)

    a1, a2, a3 = st.columns(3)
    if a1.button("Resume Job from Latest Valid Checkpoint", type="primary", width="stretch"):
        job = manager.get_job(selected_id)
        if job is None:
            st.session_state["last_recovery_flash"] = ("error", f"Job '{selected_id}' is no longer in the jobs table.")
        else:
            rep = worker.run_job(job=job, resume=True, chunk_size=100, checkpoint_every_chunks=1)
            if rep.status == "Completed":
                # Verify duplicate record_ids inside output CSV dynamically
                out_df = pd.read_csv(rep.output_file) if rep.output_file and Path(rep.output_file).exists() else pd.DataFrame()
                unique_ids = int(out_df["record_id"].nunique()) if not out_df.empty else 0
                dup_ids = len(out_df) - unique_ids
                st.session_state["last_recovery_flash"] = (
                    "success",
                    f"Resumed & Completed `{rep.job_id}`: {len(out_df)} total rows, "
                    f"**{unique_ids} unique record_ids** ({dup_ids} duplicates), "
                    f"prevented {rep.duplicate_records_prevented} duplicate rewrite(s).",
                )
            else:
                st.session_state["last_recovery_flash"] = ("error", rep.error_message)
            st.rerun()

    if a2.button("Simulate Primary Checkpoint Corruption", width="stretch"):
        ok, msg = simulate_checkpoint_corruption(selected_id, ckpt_mgr)
        st.session_state["last_recovery_flash"] = ("warning" if ok else "error", msg)
        st.rerun()

    ckpt_bytes = ckpt_mgr.export_checkpoint_bytes(selected_id)
    if ckpt_bytes:
        a3.download_button(
            "Export Checkpoint JSON Backup",
            data=ckpt_bytes,
            file_name=f"{selected_id}_latest.ckpt.json",
            mime="application/json",
            width="stretch",
        )

    st.subheader("Checkpoint Files & SHA-256 Verification")
    files = ckpt_mgr.list_job_checkpoints(selected_id)
    if files:
        st.dataframe(pd.DataFrame(files), width="stretch", hide_index=True)

    with st.expander("Restore Checkpoint from External JSON Backup (Ephemeral Host Persistence)", expanded=False):
        uploaded = st.file_uploader("Upload exported `.ckpt.json` file", type=["json"])
        if uploaded is not None and st.button("Validate & Import Checkpoint"):
            ok, msg = ckpt_mgr.import_checkpoint_bytes(selected_id, uploaded.read())
            if ok:
                st.success(msg)
            else:
                st.error(msg)


# -----------------------------------------------------------------------------
# 8. Benchmark Analytics
# -----------------------------------------------------------------------------
def render_benchmark_analytics(storage, manager: JobManager, regions_df: pd.DataFrame) -> None:
    hero_header(
        "Benchmark Analytics (4 Strategies)",
        "Paired Monte Carlo evaluation comparing Traditional, Cost-Only, Carbon-Only, and TerraCompute on identical workloads.",
    )
    active_mode = st.session_state.get("active_data_mode", "SIMULATED")
    st.markdown(
        f'<div class="tc-disclaimer"><strong>DATA &amp; SYNTHETIC ML NOTICE:</strong> '
        f'Active regional dataset mode is <code>{active_mode}</code> (see <em>Regional Resource Monitoring</em> for '
        'field-level <code>REAL</code> / <code>SIMULATED</code> / <code>UNAVAILABLE</code> provenance). '
        'Spot interruption estimates come from <code>SYNTHETIC_RF_MODEL</code>, and interruption events '
        'are simulated discrete-event Poisson trials. All metrics are computed dynamically — never hardcoded.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    source = c1.selectbox("Workload Source", ["Generated Suite (Reproducible)", "My Registered Jobs"])
    num_jobs = int(c2.slider("Number of Jobs", 4, 24, 12, 2))
    num_trials = int(c3.slider("Trials per Job (Monte Carlo)", 5, 50, 20, 5))
    seed = int(c4.number_input("Random Seed", min_value=0, max_value=99999, value=42))

    def_w = OptimizerWeights()
    wc1, wc2, wc3, wc4 = st.columns(4)
    w_cost = wc1.slider("BM Cost Weight", 0.0, 1.0, float(def_w.cost), 0.02)
    w_carbon = wc2.slider("BM Carbon Weight", 0.0, 1.0, float(def_w.carbon), 0.02)
    w_risk = wc3.slider("BM Risk Weight", 0.0, 1.0, float(def_w.risk), 0.02)
    w_rec = wc4.slider("BM Recovery Weight", 0.0, 1.0, float(def_w.recovery), 0.02)

    if st.button("Run Reproducible Benchmark", type="primary", width="stretch"):
        custom_jobs = manager.list_jobs() if source == "My Registered Jobs" else None
        if source == "My Registered Jobs" and not custom_jobs:
            st.error("Your job queue is empty. Submit jobs first or choose Generated Suite.")
        else:
            with st.spinner("Running 4 schedulers + discrete-event Spot interruption trials..."):
                result = run_benchmark(
                    regions_df=regions_df,
                    jobs=custom_jobs,
                    num_jobs=num_jobs,
                    num_trials=num_trials,
                    seed=seed,
                    weights=OptimizerWeights(cost=w_cost, carbon=w_carbon, risk=w_risk, recovery=w_rec),
                    persist_to_storage=True,
                    storage=storage,
                )
            st.success(f"Benchmark `{result.run_id}` completed and persisted to SQLite.")
            st.session_state["selected_bench_id"] = result.run_id

    runs = storage.list_benchmark_runs()
    if not runs:
        st.info("No benchmark runs yet. Click **Run Reproducible Benchmark** above to generate real experimental results.")
        return

    run_ids = [r["run_id"] for r in runs]
    default_idx = run_ids.index(st.session_state["selected_bench_id"]) if st.session_state.get("selected_bench_id") in run_ids else 0
    selected_run_id = st.selectbox("Inspect Saved Benchmark Run", run_ids, index=default_idx)
    data = storage.get_benchmark_results(selected_run_id)
    parsed_meta = (data.get("run") or {}).get("metadata") or {}
    sdf = build_comparison_dataframe(data["summary"])
    ddf = pd.DataFrame(data["details"])

    if not sdf.empty:
        # Run Data-Source Metadata Transparency Strip
        pm1, pm2, pm3 = st.columns(3)
        pm1.metric("Dataset Mode", str(parsed_meta.get("dataset_mode", "SIMULATED")))
        pm2.metric("Retrieved At", str(parsed_meta.get("retrieval_timestamp") or "Local CSV"))
        pm3.metric("Simulated Field Count", str(parsed_meta.get("simulated_field_count", 15)))
        legacy_p_meta = parsed_meta.get("pricing_source", "SIMULATED")
        st.caption(
            f"**Pricing Summary:** `{legacy_p_meta}`  \n"
            f"**On-Demand Pricing Source:** `{parsed_meta.get('on_demand_pricing_source', legacy_p_meta)}`  \n"
            f"**Spot Pricing Source:** `{parsed_meta.get('spot_pricing_source', legacy_p_meta)}`  \n"
            f"**Carbon Source:** `{parsed_meta.get('carbon_source', 'SIMULATED')}`"
        )
        for d_warn in parsed_meta.get("availability_disparity_warnings", []):
            st.warning(f"📊 {d_warn}")

        highlights = compute_strategy_highlights(data["summary"])
        if highlights:
            h1, h2, h3 = st.columns(3)
            bc = highlights["best_cost"]
            bg = highlights["best_carbon"]
            bo = highlights["best_overall"]
            h1.markdown(
                kpi_card(
                    "Best Cost Strategy",
                    str(bc["strategy"]),
                    f"${bc['total_cost_usd']:.2f} ({format_savings_label(bc['cost_saving_vs_traditional_pct'], bc['strategy'])})",
                    "#0284c7",
                ),
                unsafe_allow_html=True,
            )
            h2.markdown(
                kpi_card(
                    "Best Carbon Strategy",
                    str(bg["strategy"]),
                    f"{bg['total_co2e_kg']:.3f} kg ({format_savings_label(bg['co2e_saving_vs_traditional_pct'], bg['strategy'])})",
                    "#059669",
                ),
                unsafe_allow_html=True,
            )
            h3.markdown(
                kpi_card(
                    "Best Overall Strategy",
                    str(bo["strategy"]),
                    f"{bo['deadline_success_rate_pct']:.1f}% SLA · Score {highlights['best_overall_score']:.3f} (lower is better)",
                    "#0f766e",
                ),
                unsafe_allow_html=True,
            )

        tc = sdf[sdf["strategy"] == "TerraCompute"].iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "TerraCompute Cost Savings",
            f"${tc['total_cost_usd']:.2f}",
            format_savings_label(tc["cost_saving_vs_traditional_pct"], "TerraCompute"),
        )
        k2.metric(
            "TerraCompute Carbon Savings",
            f"{tc['total_co2e_kg']:.3f} kg",
            format_savings_label(tc["co2e_saving_vs_traditional_pct"], "TerraCompute"),
        )
        k3.metric("Deadline Success Rate", f"{tc['deadline_success_rate_pct']:.1f}%", f"{tc['total_interruptions']:.2f} avg ints")
        k4.metric("Recovery Overhead", f"{tc['recovery_overhead_pct']:.2f}%", f"{tc['total_lost_work_hours']:.3f}h lost")

        st.dataframe(sdf, width="stretch", hide_index=True)

        bm_explanations = explain_benchmark_summary(
            data["summary"], metadata=parsed_meta, detail_rows=data["details"]
        )
        if bm_explanations:
            st.subheader("Benchmark Decision Explanations")
            st.dataframe(pd.DataFrame(bm_explanations), width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        with p1:
            fig_pareto = px.scatter(
                sdf,
                x="total_co2e_kg",
                y="total_cost_usd",
                color="strategy",
                size="deadline_success_rate_pct",
                text="strategy",
                color_discrete_map=STRATEGY_COLORS,
                size_max=40,
                title="Cost vs CO₂e Trade-Off (lower-left is better)",
                labels={"total_co2e_kg": "Total CO₂e (kg)", "total_cost_usd": "Total Cost (USD)"},
            )
            fig_pareto.update_traces(textposition="top center")
            apply_cloud_theme(fig_pareto, height=350, showlegend=False)
            st.plotly_chart(fig_pareto, width="stretch")

        with p2:
            fig_bm_cost = px.bar(
                sdf,
                x="strategy",
                y="total_cost_usd",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".2f",
                title="Total Cost Comparison (USD)",
                labels={"total_cost_usd": "Total Cost ($)"},
            )
            apply_cloud_theme(fig_bm_cost, height=350, showlegend=False)
            st.plotly_chart(fig_bm_cost, width="stretch")

        p3, p4 = st.columns(2)
        with p3:
            fig_energy = px.bar(
                sdf,
                x="strategy",
                y="total_energy_kwh",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".2f",
                title="Total Energy Consumption (kWh)",
            )
            apply_cloud_theme(fig_energy, height=320, showlegend=False)
            st.plotly_chart(fig_energy, width="stretch")

        with p4:
            fig_sla = px.bar(
                sdf,
                x="strategy",
                y="deadline_success_rate_pct",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".1f",
                title="Deadline Success Rate (%)",
            )
            fig_sla.update_layout(yaxis_range=[0, 108])
            apply_cloud_theme(fig_sla, height=320, showlegend=False)
            st.plotly_chart(fig_sla, width="stretch")

        rec_melt = sdf.melt(
            id_vars=["strategy"],
            value_vars=["total_lost_work_hours", "total_recovery_time_hours"],
            var_name="Metric",
            value_name="Hours",
        )
        fig_rec = px.bar(
            rec_melt,
            x="strategy",
            y="Hours",
            color="Metric",
            barmode="group",
            title="Total Lost Work vs Recovery Time (hours)",
        )
        apply_cloud_theme(fig_rec, height=310)
        st.plotly_chart(fig_rec, width="stretch")

        with st.expander("Per-Job Benchmark Breakdown", expanded=False):
            st.dataframe(ddf, width="stretch", hide_index=True)

        export_sdf = attach_provenance_to_export_df(sdf, parsed_meta)
        export_ddf = attach_provenance_to_export_df(ddf, parsed_meta)
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "Download Benchmark Summary CSV",
            data=export_sdf.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_run_id}_summary.csv",
            mime="text/csv",
            width="stretch",
        )
        dl2.download_button(
            "Download Per-Job Benchmark Details CSV",
            data=export_ddf.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_run_id}_details.csv",
            mime="text/csv",
            width="stretch",
        )
        dl3.download_button(
            "Download Run Provenance Metadata (.json)",
            data=json.dumps({"run_id": selected_run_id, **parsed_meta}, indent=2).encode("utf-8"),
            file_name=f"{selected_run_id}_metadata.json",
            mime="application/json",
            width="stretch",
        )


# -----------------------------------------------------------------------------
# 9. Reports & Deployment
# -----------------------------------------------------------------------------
def render_reports_and_deployment(storage, regions_df: pd.DataFrame) -> None:
    hero_header(
        "Downloadable Reports & Deployment Readiness",
        "Export CSV/JSON snapshots from SQLite so essential data never depends on ephemeral cloud hosting storage.",
    )

    st.subheader("CSV & JSON Data Exports")
    tables = [
        ("jobs", "Registered Jobs"),
        ("scheduling_decisions", "Scheduling Decisions"),
        ("execution_history", "Execution History"),
        ("benchmark_runs", "Benchmark Run Metadata"),
        ("benchmark_results", "Benchmark Summary Results"),
        ("benchmark_details", "Benchmark Per-Job Details"),
    ]
    cols = st.columns(3)
    for idx, (tbl, label) in enumerate(tables):
        csv_bytes = storage.export_table_to_csv_bytes(tbl)
        cols[idx % 3].download_button(
            f"Download {label} (.csv)",
            data=csv_bytes,
            file_name=f"terracompute_{tbl}.csv",
            mime="text/csv",
            width="stretch",
        )

    active_mode = st.session_state.get("active_data_mode", "SIMULATED")
    ds_filename = "regions_hybrid.csv" if active_mode == "REAL_HYBRID" else "regions_simulated.csv"
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download Full SQLite Database Snapshot (.json)",
        data=storage.export_all_to_json_bytes(),
        file_name="terracompute_full_snapshot.json",
        mime="application/json",
        type="primary",
        width="stretch",
    )
    c2.download_button(
        f"Download Active Regional Dataset ({active_mode}) (.csv)",
        data=regions_df.to_csv(index=False).encode("utf-8"),
        file_name=ds_filename,
        mime="text/csv",
        width="stretch",
    )


if __name__ == "__main__":
    main()
