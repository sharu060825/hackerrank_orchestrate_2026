# HackerRank Orchestrate (December 2026) — Marketing Budget Allocation Agent

A hybrid AI decision agent built for the **HackerRank Orchestrate December 2026 Challenge** (*"Are the Campaigns Working?"*) to allocate campaign budgets across eligible ads and placements while strictly enforcing temporal evidence cutoffs (`<= as_of`), spending caps, A/B test rules, and secondary risk guardrails.

- **Competition Result:** `#1,524 / 4,459` (top ~34%)
- **Whole-Agent Evaluation (500 Scored Cases):** `493 PASS` · `7 PASS_WITH_WARNINGS` · `0 FAIL`
- **Run Cost:** `$0.00` on Gemini Free Tier (`3,204,927` total tokens across 500 cases; `~$3.25` / `$0.0065` per request at Standard Paid Tier rates)

---

## Key Capabilities & Domain Rules Enforced

- **Strict Temporal Cutoff Isolation (`<= as_of`):** Every SQLite query and evidence lookup opens databases read-only (`?mode=ro`) and filters strictly to records reported on or before each request's `as_of` date, preventing post-cutoff data leakage.
- **Historical Spend vs. Forward Cap Separation:** Distinguishes past `delivery_report.spend_usd` from forward-looking spending caps (`scope.max_spend_usd` and active vs. upcoming `ad_limits`), avoiding under-allocation or double-counting.
- **Hard Secondary Metric Guardrails:** Evaluates secondary quality/risk metrics (`secondary_limit_pct` / `secondary_operator`, such as uninstall, rejection, return, or failure rates) from `secondary_reports.sqlite` up to `as_of`. Candidates that fail or remain pending on the secondary limit are disqualified from receiving spend.
- **Objective-Driven Prioritization:** Supports all three request objectives — `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` — while accounting for scope eligibility, forward caps, completed vs. proposed A/B tests, and creative/video segment evidence.
- **Deterministic Validation, Citation Grounding & Repair Loop:** Enforces exact budget reconciliation (`allocated + unallocated == budget_usd`), cap adherence, eligibility, secondary limit compliance (`validate_plan`), and cutoff-valid citation grounding (`enrich_evidence_refs`, stripping invalid draft IDs and backfilling missing granular record IDs) — triggering targeted repair retries on rule violations.
- **Resumable Batch Execution & LF CSV Export:** Runs concurrent inference across all 500 scored requests with fsync'd JSONL checkpointing (`checkpoint_scored.jsonl`), automatic model fallback, and validated UTF-8 LF `output.csv` output.

---

## System Architecture

```text
dataset/ (marketing_requests.csv, campaign_briefs/, 8 SQLite DBs)
                            │
                            ▼
        ┌─────────────────────────────────────────┐
        │ 1. Cutoff-Safe Retrieval & Baseline     │  code/tools.py
        │    - Read-only SQLite filtered <= as_of │  - Separates historical spend vs forward caps
        └───────────────────┬─────────────────────┘  - Computes confirmed/pending & secondary checks
                            │
                            ▼
        ┌─────────────────────────────────────────┐
        │ 2. Per-Case LLM Synthesis               │  code/agent.py
        │    - SYSTEM_INSTRUCTION + Pydantic plan │  - Chain: gemini-4-hydrogen -> gemini-4-neon
        │    - Structured JSON + fallback routing │           -> gemini-4-carbon -> gemini-3.5-flash-lite
        └───────────────────┬─────────────────────┘
                            │
                            ▼
        ┌─────────────────────────────────────────┐
        │ 3. Deterministic Guardrails & Repair    │  code/agent.py
        │   - enrich_evidence_refs, validate_plan │  - Budget math, caps, eligibility, guardrails
        └───────────────────┬─────────────────────┘  - Cutoff citation catalog + targeted retry loop
                            │
                            ▼
        ┌─────────────────────────────────────────┐
        │ 4. Checkpointed Batch Runner & Audit    │  code/main.py -> output.csv
        │    - Concurrent JSONL resume & eval     │  code/evaluation/main.py -> evaluation.md
        └─────────────────────────────────────────┘
```

### Layer Breakdown

1. **Deterministic Retrieval & Cutoff Layer (`code/tools.py`)**
   - Queries all 8 read-only SQLite evidence databases (`case_scopes.sqlite`, `ad_limits.sqlite`, `ads.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`) plus `campaign_briefs/` strictly filtered to `<= as_of`.
   - Separates active (`effective_on <= as_of`) from upcoming (`effective_on > as_of`) ad limits, tracks latest reconciled/pending snapshots, and computes deterministic baseline metrics and secondary guardrail compliance.

2. **Per-Case LLM Reasoning Layer (`code/agent.py`)**
   - Holds `SYSTEM_INSTRUCTION`, Pydantic `CampaignPlan` schemas, prompt evidence packaging, and deterministic forward-cap baseline computation (`compute_baseline_allocation`).
   - Routes through the configured fallback chain `gemini-4-hydrogen -> gemini-4-neon -> gemini-4-carbon -> gemini-3.5-flash-lite` (on Free Tier, `gemini-4-hydrogen` handled 23 requests before hitting daily quota and `gemini-3.5-flash-lite` completed the remaining 477).
   - Produces all required structured fields:
     - `allocations_json` and `unallocated_budget_usd`
     - `decision_metrics_json`
     - `creative_recommendations_json`
     - `comparisons_json`
     - `evidence_refs_json` and `rationale`

3. **Guardrail Validation, Citation Grounding & Repair Loop (`code/agent.py`)**
   - `enrich_evidence_refs` checks every draft `source_id` against the cutoff-valid catalog (removing 7 invalid/typo draft IDs and backfilling 518 missing granular IDs across the 500-case run for `0` post-cutoff leaks).
   - `validate_plan` deterministically verifies budget reconciliation (`allocated + unallocated == budget_usd`), client-only eligibility, forward caps, active `ad_limits`, confirmed/passing metrics, and citation integrity, feeding exact rule violations back into targeted repair retries.

4. **Checkpointed Batch Pipeline & Whole-Agent Evaluator (`code/main.py`, `code/evaluation/main.py`)**
   - Runs concurrent inference with incremental fsync'd JSONL checkpointing so interrupted runs resume cleanly with zero lost progress.
   - Independently audits every row across **Evidence**, **Reasoning**, and **Decision**, generating [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md) and [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md).

---

## Evaluation Results (500 Scored Cases)

| Dimension / Status | PASS | PASS_WITH_WARNINGS / WARN | FAIL | Total |
| :--- | ---: | ---: | ---: | ---: |
| **Overall Verdict** | `493` | `7` | `0` | `500` |
| **Evidence** (brief, cutoff `<= as_of`, citations, trace match) | `500` | `0` | `0` | `500` |
| **Reasoning** (metrics, A/B analysis/proposals, creative refs) | `493` | `7` | `0` | `500` |
| **Decision** (eligibility, budget, caps, limits, guardrails) | `500` | `0` | `0` | `500` |

### Breakdown of the 7 Non-Blocking Warnings
- **4 cases** (`case_376`, `case_394`, `case_454`, `case_541`): Proposed-test `available_for_test_usd` reported total budget instead of `unallocated_budget_usd` (`0`).
- **2 cases** (`case_355`, `case_449`): Minor `0.03` pooled metric rounding drift (no impact on status, guardrail, or allocation).
- **1 case** (`case_192`): Creative video timestamp start boundary offset (`00:32.4–00:34.6` vs. `00:33.01–00:34.61` on valid `video-segment_562`).

See [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md) for all 500 per-case verdicts and [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md) for the full token, latency, and cost breakdown.

---

## Repository Structure

```text
.
├── code/
│   ├── agent.py                        # Per-case LLM plan generation, prompts, fallback routing & guardrails
│   ├── tools.py                        # Read-only <= as_of SQLite retrieval & metric helpers
│   ├── main.py                         # Concurrent batch runner with JSONL checkpointing & output.csv export
│   ├── README.md                       # Detailed CLI flags, architecture, and reproducibility notes
│   ├── requirements.txt                # Python dependencies
│   ├── .env.example                    # Environment variable template (no credentials)
│   └── evaluation/
│       ├── main.py                     # Deterministic whole-agent evaluator (Evidence, Reasoning, Decision)
│       ├── evaluation.md               # 500-case audit report and per-case verdicts
│       ├── usage_report.md             # Model routing, latency, token & cost telemetry
│       └── scored_traces.jsonl         # Sanitized 500-case execution traces
├── .gitignore
└── README.md
```

---

## Setup & Execution

> **Note:** The `dataset/` directory (SQLite databases, campaign briefs, and `marketing_requests.csv`) is provided by the HackerRank Orchestrate challenge package and is excluded from Git via `.gitignore`. Place `dataset/` at the repository root alongside `code/` to run locally.

1. **Install dependencies (Python 3.11+):**
   ```bash
   pip install -r code/requirements.txt
   ```

2. **Configure environment variables:**
   Copy `code/.env.example` to `.env` at the repository root (never commit `.env` to Git):
   ```bash
   cp code/.env.example .env
   ```
   Set your API key inside `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   ```

3. **Smoke-test a single case (no API call required for `--dry-run`):**
   ```bash
   python code/agent.py --case-id case_01 --dry-run
   ```

4. **Run full 500-case batch inference and whole-agent evaluation (from the repository root):**
   ```bash
   python code/main.py --source scored --output output.csv
   python code/evaluation/main.py --source scored
   ```

For additional CLI options (`--source sample`, `--limit`, `--case-ids`, `--workers`, `--with-media`, `--thinking-level`), see [`code/README.md`](code/README.md).
