# HackerRank Orchestrate (December 2026) — Marketing Budget Allocation Agent

A hybrid AI decision agent built for the **HackerRank Orchestrate December 2026 Challenge** to allocate campaign budgets across eligible ads and placements while strictly enforcing temporal evidence cutoffs (`<= as_of`), spending caps, and secondary metric guardrails.

---

## Key Capabilities & Domain Rules Enforced

- **Strict Temporal Cutoff Isolation (`<= as_of`):** Every SQLite query and evidence lookup filters strictly to records available on or before each request's `as_of` date, preventing post-cutoff data leakage.
- **Historical Spend vs. Forward Cap Separation:** Distinguishes past `delivery_report.spend_usd` from forward-looking budget caps (`scope.max_spend_usd` and `ad_limits`), avoiding accidental under-allocation or double-counting.
- **Hard Secondary Metric Guardrails:** Evaluates secondary quality/risk metrics (`secondary_limit_pct` / `secondary_operator`, such as uninstall, rejection, late fulfillment, or return rates) from `secondary_reports.sqlite` up to `as_of`. Candidates that violate the secondary limit are disqualified from receiving budget (`meets_limit: false`).
- **Objective-Driven Prioritization:** Supports both `cost_per_outcome` and `max_confirmed_outcomes` requests while accounting for scope eligibility, ad/placement caps, completed vs. proposed A/B tests, and creative/qualitative evidence.
- **Deterministic Validation & Repair Loop:** Checks exact budget math (`allocated + unallocated == budget_usd`), cap adherence, eligibility, `source_id` grounding, and secondary limit compliance before accepting an output—re-prompting with explicit error feedback when a violation occurs.
- **Resumable Batch Execution & LF CSV Export:** Runs concurrent inference across all 500 cases with JSONL checkpointing (`checkpoint_scored.jsonl`) and writes clean LF-formatted `output.csv`.

---

## System Architecture

```text
marketing_requests.csv + SQLite Evidence DBs (<= as_of)
                        │
                        ▼
        ┌───────────────────────────────┐
        │ 1. Cutoff-Safe Retrieval      │  tools.py
        │    & Baseline Metrics         │  - Filters rows/reports <= as_of
        └───────────────┬───────────────┘  - Separates historical spend vs caps
                        │                  - Computes baseline & secondary checks
                        ▼
        ┌───────────────────────────────┐
        │ 2. Per-Case LLM Synthesis     │  agent.py / prompts.py
        │    (gemini-3.5-flash-lite)    │  - Primary: gemini-3.5-flash-lite
        │    + Fallback (gemini-4-      │  - Fallback: gemini-4-hydrogen
        │     hydrogen)                 │  - Outputs structured JSON plan
        └───────────────┬───────────────┘
                        │
                        ▼
        ┌───────────────────────────────┐
        │ 3. Deterministic Guardrail &  │  validate_plan
        │    Repair Loop                │  - Budget sum, caps, eligibility,
        └───────────────┬───────────────┘    secondary metric & citation checks
                        │                  - Targeted retry on violations
                        ▼
        ┌───────────────────────────────┐
        │ 4. Checkpointed Batch Runner  │  main.py -> output.csv
        │    & Whole-Agent Evaluator    │  evaluation/main.py
        └───────────────────────────────┘
```

### Layer Breakdown

1. **Deterministic Retrieval & Cutoff Layer (`tools.py`)**
   - Queries evidence databases (`delivery_reports`, `secondary_reports`, `case_scopes`, `ad_limits`, `creative_assets`, `ab_tests`) strictly filtered to `<= as_of`.
   - Separates historical delivery spend from forward spend caps and computes baseline metrics and guardrail status (`meets_limit`) per candidate.

2. **Per-Case LLM Reasoning Layer (`agent.py`, `prompts.py`)**
   - Packages scoped `<= as_of` evidence for a single `case_id` and routes to `gemini-3.5-flash-lite` (falling back to `gemini-4-hydrogen` on transient rate limits/errors).
   - Produces structured fields:
     - `allocations_json` and `unallocated_budget_usd`
     - `decision_metrics_json`
     - `creative_recommendations_json`
     - `comparisons_json`
     - `evidence_refs_json` and `rationale`

3. **Guardrail Validation & Repair Loop (`validate_plan`)**
   - Deterministically validates budget reconciliation (`allocated + unallocated == budget_usd`), eligibility, spending caps, citation validity, and secondary metric thresholds.
   - Feeds exact rule violations back into a repair attempt before writing results.

4. **Checkpointed Batch Pipeline & Evaluation (`main.py`, `evaluation/main.py`)**
   - Processes requests concurrently with resumable JSONL checkpointing so interrupted runs can resume without losing progress.
   - Audits generated predictions across **Evidence**, **Reasoning**, and **Decision** dimensions.

---

## Evaluation Results (500 Scored Cases)

| Metric / Audit Status | Count / Value | Notes |
| :--- | :--- | :--- |
| **Total Cases Evaluated** | `500 / 500` | Full scored dataset coverage |
| **PASS** | `493` | Passed all evidence, reasoning, and decision checks |
| **PASS_WITH_WARNINGS** | `7` | Passed core validation with non-blocking warnings |
| **FAIL** | `0` | Zero validation failures across all 500 rows |

### Breakdown of the 7 Non-Blocking Warnings
- **4 cases:** Proposed-test `available_for_test_usd` mismatches.
- **2 cases:** Minor `0.03` pooled rounding drift.
- **1 case:** Video timestamp mismatch.

---

## Repository Structure

```text
.
├── code/
│   ├── agent.py                 # Per-case LLM plan generation, fallback routing & validate_plan repair loop
│   ├── tools.py                 # Cutoff-enforced (<= as_of) SQLite queries & baseline metric helpers
│   ├── main.py                  # Concurrent batch runner with JSONL checkpointing & output.csv export
│   ├── prompts.py               # System and user prompt templates
│   ├── requirements.txt         # Python dependencies
│   └── evaluation/
│       ├── main.py              # Deterministic whole-agent evaluator (Evidence, Reasoning, Decision)
│       ├── evaluation.md        # Evaluation methodology, debugging notes & 500-case audit summary
│       └── usage_report.md      # Model routing, fallback & token/throughput notes
├── .gitignore
└── README.md
```

---

## Setup & Execution

1. **Install dependencies:**
   ```bash
   pip install -r code/requirements.txt
   ```

2. **Set environment variables:**
   Create a `.env` file in `code/` (never commit `.env` to Git):
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   ```

3. **Run batch inference and evaluation:**
   ```bash
   cd code
   python main.py --dataset ../dataset/scored --output ../output.csv
   python evaluation/main.py --dataset ../dataset/scored --predictions ../output.csv
   ```

---
