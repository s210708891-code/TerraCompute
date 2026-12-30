# TerraCompute — Carbon- and Spot-Price-Aware Batch Workload Orchestrator

**TerraCompute** is a **real-data-informed, simulation-based cloud workload scheduler** and executable **Green FinOps** prototype. It orchestrates batch data-processing workloads while balancing:

- **Total FinOps cost** (compute, checkpointing, recovery, storage, and egress transfer — with strict non-double-counting)
- **Estimated energy consumption (`kWh`) & CO₂e emissions (`kg`)** (separating pre-PUE IT workload energy from PUE facility overhead)
- **ML-predicted Spot interruption probability** (Scikit-learn Random Forest with sigmoid probability calibration)
- **Checkpoint frequency, expected lost work, and recovery overhead**
- **Deadline and capacity feasibility** (via **Google OR-Tools CP-SAT**)
- **Transparent decision explainability & field-level data provenance** (`REAL` / `SIMULATED` / `PARTIAL_REAL` / `UNAVAILABLE`)

> **Honest Scope Disclaimer:** TerraCompute executes batch data-processing workloads **locally** in Python — it does **not** provision or execute workloads on AWS or Azure, and it does **not** measure real cloud data-centre electricity meters. Public cloud pricing, UK grid carbon intensity, Sweden wholesale spot electricity prices, and public service-health/Spot Advisor feeds are genuinely retrieved where available; remaining capacities, server wattage, PUE, interruption rates, and ML training samples are honestly labelled **SIMULATED / SYNTHETIC**.

---

## Architecture & Project Structure

```text
TerraCompute/
├── app.py                        # Streamlit Green FinOps dashboard (9 pages)
├── requirements.txt              # Python dependencies (incl. requests, ortools, scikit-learn)
├── README.md                     # Documentation, provenance matrix, and deployment guide
├── .gitignore                    # Excludes venv, secrets, local DB, and generated artifacts
├── .streamlit/
│   └── config.toml               # Headless server config, XSRF protection, theme defaults
├── data/
│   ├── __init__.py               # Package-level public exports
│   ├── regions.csv               # Base simulated regional dataset (3 regions × 24h)
│   ├── workload_data.csv         # 1,200 simulated telemetry records for local batch processing
│   ├── provenance.py             # Shared provenance schema, PARTIAL_REAL rules & disparity checks
│   ├── validation.py             # Timestamp, currency, unit & independent tier validation
│   ├── azure_pricing.py          # Azure Retail Prices API integration (Linux Standard_D4s_v5)
│   ├── aws_pricing.py            # AWS public EC2 On-Demand pricing & cross-cloud comparison
│   ├── carbon_intensity.py       # UK NESO (GB/London) & optional Electricity Maps v3 API
│   ├── electricity_tariff.py     # Sweden SE3 wholesale spot tariff & UNAVAILABLE industrial tracking
│   ├── reliability.py            # AWS Health RSS, Azure Status RSS & AWS Spot Advisor JSON
│   └── real_data.py              # Hybrid regional dataset orchestrator & backward-compatible facade
├── jobs/
│   ├── validator.py              # JobSpec dataclass & strict input validation
│   ├── manager.py                # Job ID generation & Pending/Running/Completed/Failed lifecycle
│   └── submit.py                 # Validated job submission API + CLI smoke test
├── carbon/
│   └── calculator.py             # Non-double-counted IT/PUE energy, CO₂e & cost accounting
├── ml/
│   ├── __init__.py               # Lazy __getattr__ exports (clean `python -m ml.train` CLI)
│   ├── train.py                  # Reproducible synthetic-data Random Forest + calibration pipeline
│   └── predict.py                # Single & batch regional Spot interruption risk inference
├── scheduler/
│   ├── __init__.py               # Shared ScheduleDecision & tier-aware slot validation
│   ├── traditional.py            # Immediate On-Demand home-region baseline
│   ├── cost_only.py              # Greedy nominal Spot cost minimizer
│   ├── carbon_only.py            # Greedy grid carbon-intensity minimizer
│   ├── optimizer.py              # Google OR-Tools CP-SAT combined optimizer + joint batch packing
│   └── explain.py                # Output-derived scheduling explanations & provenance audit
├── execution/
│   ├── checkpoint.py             # Atomic fsync + os.replace checkpoints with SHA-256 & backup
│   ├── recovery.py               # Controlled interruption simulation & integrity fallback plan
│   └── worker.py                 # Real local chunked data-processing worker with CSV/JSON outputs
├── evaluation/
│   ├── metrics.py                # Aggregation & relative savings vs Traditional baseline
│   └── benchmark.py              # Reproducible multi-job Monte Carlo paired benchmark runner + CLI
├── database/
│   └── storage.py                # Thread-safe SQLite backend (PostgreSQL-ready StorageBackend ABC)
└── tests/
    └── test_terracompute.py      # 32 automated unit & integration tests (pytest)
```

---

## Four Scheduling Strategies

All four strategies share strict common field validation (`scheduler/__init__.py`) while validating pricing tiers independently (`on_demand_pricing_source` for Traditional; `spot_pricing_source` for Spot strategies):

1. **Traditional (Baseline):** Immediate home-region **On-Demand** placement (`pricing_tier="on_demand"`, interruption probability `0.0`). Does not require Spot pricing or Spot interruption history.
2. **Cost-Only:** Greedy selection minimizing nominal **Spot** total cost (compute + storage + transfer + expected recovery).
3. **Carbon-Only:** Greedy selection minimizing grid **carbon intensity** (`gCO₂/kWh`) / total estimated CO₂e using **Spot** execution.
4. **TerraCompute Optimizer (OR-Tools CP-SAT):** Joint binary optimization over `(region, start_hour, checkpoint_interval)` balancing normalized cost, carbon, ML interruption risk, and recovery overhead subject to deadline and capacity feasibility. Default weights: `cost=0.25`, `carbon=0.52`, `risk=0.15`, `recovery=0.08`.

---

## Main Dashboard Pages (9 Views)

1. **Overview:** Latest benchmark KPIs (cost, energy, CO₂e, SLA success), four-strategy snapshot charts, system transparency matrix, and regional landscape scatter.
2. **Job Submission:** Validated batch job creation, unique ID generation, and SQLite-backed lifecycle tracking (`Pending` / `Running` / `Completed` / `Failed`).
3. **Regional Resource Monitoring:** Hourly price/carbon/risk/capacity charts, field-level `REAL` / `SIMULATED` / `UNAVAILABLE` provenance table, **Cross-Cloud Pricing Comparison (AWS vs Azure)**, **Cross-Cloud Carbon Intelligence**, **Electricity Energy & Tariff Transparency (Estimated vs Metered)**, and **Cloud Reliability Intelligence**.
4. **ML Interruption Prediction:** Synthetic Random Forest training/metrics (precision, recall, F1, ROC-AUC, Brier score, ECE) and interactive what-if interruption-risk scoring.
5. **Scheduling Comparison:** Side-by-side four-strategy placement, CP-SAT joint batch packing (with invalid-candidate `ValueError` guard), objective score breakdowns, explainable decision tables, and provenance persistence.
6. **Workload Execution Monitoring:** Real local Pandas/NumPy data-processing execution synced directly with SQLite job statuses (`Running` → `Completed` / `Failed`), generating processed CSV & summary JSON outputs.
7. **Checkpoint & Recovery:** Atomic SHA-256 checkpoint browsing, controlled interruption simulation, primary corruption fallback to backup, and zero-duplicate resumption.
8. **Benchmark Analytics:** Reproducible paired discrete-event Poisson Monte Carlo runner comparing all four strategies with Plotly charts, metadata provenance, and saved history.
9. **Reports & Deployment:** Downloadable CSV reports, full JSON database snapshot export, and deployment readiness guidance.

---

## Local Installation & Launch

Run from inside the `TerraCompute/` root directory (Python **3.11** or **3.12** recommended):

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Pre-train the synthetic-data Random Forest model
python -m ml.train

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

On first launch, TerraCompute automatically creates `artifacts/` subdirectories safely, initializes SQLite (`artifacts/terracompute.db`), trains the ML model if absent (adds a short one-time cold-start delay), and seeds two starter jobs only when the database is empty.

---

## Optional Environment Variables

**No API keys or cloud credentials are required** for local execution or public deployment. All external variables are optional:

| Variable | Purpose | Required? |
| --- | --- | --- |
| `ELECTRICITYMAPS_API_KEY` | Enables live carbon intensity queries from Electricity Maps API v3 for `US-MIDA-PJM`, `SE-SE3`, and `IN-WE`. Falls back transparently to `SIMULATED` when unset or invalid. | Optional |
| `TERRACOMPUTE_DB_PATH` | Custom SQLite file path (default: `artifacts/terracompute.db`). | Optional |
| `TERRACOMPUTE_DB_URL` | `sqlite:///...` database URL (future-ready hook for `postgresql://...`). | Optional |
| `TERRACOMPUTE_CHECKPOINT_DIR` | Persistent directory for `.ckpt.json` checkpoint bundles. | Optional |
| `TERRACOMPUTE_OUTPUT_DIR` | Persistent directory for processed CSV/JSON outputs. | Optional |

Never commit `.env` or `.streamlit/secrets.toml` — both are excluded by `.gitignore`.

---

## Data Provenance: `REAL` vs `SIMULATED` vs `UNAVAILABLE`

| Metric / Feed | Status | Source & Notes |
| --- | --- | --- |
| Azure Linux VM On-Demand & Spot pricing (`Standard_D4s_v5`) | **`REAL`** (when fetched) | Azure Retail Prices API (unauthenticated, validated independently per tier; `PARTIAL_REAL` when only one tier is real) |
| AWS EC2 Linux On-Demand pricing (`m6i.xlarge`) | **`REAL`** (cross-cloud comparison) | AWS public pricing feed (unauthenticated; NOT merged into scheduling `regions_live.csv`) |
| AWS Spot VM pricing | **`UNAVAILABLE`** | No reliable unauthenticated public Spot pricing feed (never fabricated) |
| Great Britain / London carbon intensity (`GB-LDN`) | **`REAL`** (when fetched) | UK NESO Carbon Intensity API (unauthenticated, 30-min intervals aggregated to hourly) |
| `US-MIDA-PJM`, `SE-SE3`, `IN-WE` carbon intensity | **`REAL` with key / `SIMULATED` fallback** | Electricity Maps API v3 when `ELECTRICITYMAPS_API_KEY` is configured |
| Sweden `SE-SE3` electricity price | **`REAL` (`WHOLESALE_SPOT`)** | `elprisetjustnu.se` (`EUR/kWh` & `SEK/kWh`); excludes grid fees/taxes/industrial contracts; NOT converted to USD |
| `US-MIDA-PJM`, `IN-WE`, `GB-LDN` industrial electricity tariffs | **`UNAVAILABLE`** | No unauthenticated live industrial data-centre tariff API available |
| AWS Health EC2 RSS, Azure Status RSS, AWS Spot Advisor bands | **`REAL`** (public snapshots) | Public feeds; NOT complete historical uptime or measured workload availability |
| Azure Spot eviction history & measured workload uptime | **`UNAVAILABLE`** | No unauthenticated public API; TerraCompute runs locally |
| Regional capacity, demand, storage/egress, wattage, PUE, Spot interruption rate | **`SIMULATED`** | Local dataset in `data/regions.csv` |
| ML Spot interruption training dataset | **`SYNTHETIC`** | Reproducibly generated in `ml/train.py` (`seed=42`) |
| IT workload energy (`kWh`) & PUE facility overhead (`kWh`) | **`SIMULATED_ESTIMATE`** | Analytical model in `carbon/calculator.py`, NOT metered data-centre consumption |

---

## Testing & Benchmark Verification

```bash
# Run full automated test suite (32 tests)
pytest -v

# Run deterministic multi-strategy benchmark CLI (without modifying SQLite)
python -m evaluation.benchmark --no-save --jobs 6 --trials 5 --seed 42

# Additional CLI checks
python -m ml.train
python -m jobs.submit
```

### Benchmark Methodology & Limitations
- Paired discrete-event **Poisson Monte Carlo** trials execute all four strategies against identical jobs, capacities, and random seeds.
- Metrics reported: total estimated cost (`USD`), energy (`kWh`), CO₂e (`kg`), SLA/deadline success rate (`%`), interruption events, lost work (`h`), and recovery overhead (`%`).
- **Limitation:** Benchmark outcomes are **simulation-based** estimates driven by `data/regions.csv` (or fetched hybrid snapshot), synthetic ML interruption probabilities, and modelled power/PUE assumptions. Do not interpret them as real-world cloud billing savings or metered carbon reductions.

---

## Free Public Deployment (GitHub + Streamlit Community Cloud)

> **Note:** Local `.git/` is not initialized in the workspace until you create a Git repository. Review `git status` before pushing to verify `artifacts/`, `.env`, and `.streamlit/secrets.toml` are ignored.

```bash
# 1. Initialize Git and commit source files (artifacts/ and secrets are ignored by .gitignore)
git init
git add .
git commit -m "Initial TerraCompute deployment"

# 2. Push to GitHub
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```

3. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
4. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
5. *(Optional)* Add `ELECTRICITYMAPS_API_KEY` under **Advanced settings → Secrets** — leave blank to run with zero credentials.
6. Click **Deploy**.

### Free-Hosting Limitations & Persistence Strategy
- **Ephemeral filesystem:** Streamlit Community Cloud containers sleep when idle and reset `artifacts/terracompute.db`, checkpoints, and CSV outputs on restart/redeploy.
- **Built-in mitigation:** Use **Reports & Deployment** to export CSV tables or JSON DB snapshots, and **Checkpoint & Recovery** to inspect/recover `.ckpt.json` files.
- **Cold start:** Because `artifacts/ml/interruption_model.joblib` (~29 MB) is gitignored, a fresh deployment trains the synthetic Random Forest automatically on first boot.
- **Production upgrade path:** Implement a `PostgreSQLStorageBackend` subclass of `database.storage.StorageBackend` backed by managed PostgreSQL (`TERRACOMPUTE_DB_URL`), move checkpoints to object storage (e.g., S3), and wire real AWS Batch/EC2 execution and metered telemetry.
