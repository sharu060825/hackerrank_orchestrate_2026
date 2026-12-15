# Campaign Budget Allocation Agent & Evaluator

Solution for **HackerRank Orchestrate · December 2026 ("Are the Campaigns Working?")**.

## Package Contents

When extracted into `code/` inside the challenge repository (next to `dataset/`):

- `tools.py` -- Read-only SQLite/CSV/brief evidence retrieval tools enforcing strict `<= as_of` temporal cutoffs across all 8 databases (`case_scopes.sqlite`, `ad_limits.sqlite`, `ads.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`) and `dataset/campaign_briefs/`.
- `agent.py` -- Single-case LLM strategist using the Google `google-genai` Interactions API (`SYSTEM_INSTRUCTION`, Pydantic structured output `CampaignPlan`, inline multimodal media support, JSON repair + validation retry, deterministic citation enrichment, forward-cap baseline computation, and transient HTTP retry/fallback routing).
- `main.py` -- Fast, resumable concurrent batch runner generating repository-root `output.csv` (500 scored rows in exact `dataset/marketing_requests.csv` order, UTF-8, LF line endings, compact single-line JSON) with incremental JSONL checkpointing and per-row validation.
- `evaluation/main.py` -- Deterministic whole-agent evaluator reviewing Evidence, Reasoning, and Decision across all 500 scored cases and generating the evaluation report, token/cost usage report, and sanitized trace file.
- `evaluation/evaluation.md` -- Whole-agent evaluation report with one verdict per scored `case_id` (500/500).
- `evaluation/usage_report.md` -- Token usage and cost analysis for the final 500-request run that generated `output.csv`.
- `evaluation/scored_traces.jsonl` -- Sanitized execution traces for all 500 scored cases in exact `dataset/marketing_requests.csv` order.
- `requirements.txt` -- Python package dependencies.
- `.env.example` -- Runtime environment variable template (no credentials).

## Setup

Requires **Python 3.11+** and the challenge kickoff `dataset/` directory at the repository root alongside `code/`.

```bash
# 1. Extract code.zip into code/ at the challenge repo root (if starting from the archive)
#    so the layout is:
#      <repo-root>/dataset/
#      <repo-root>/code/main.py
#      <repo-root>/code/agent.py
#      <repo-root>/code/tools.py
#      <repo-root>/code/evaluation/main.py

# 2. Create a virtual environment and install dependencies
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r code/requirements.txt

# 3. Configure your Gemini API key (never commit .env)
cp code/.env.example .env
# Edit .env and set GEMINI_API_KEY=<your key>
```

Tested dependency versions: `google-genai==3.6.1`, `pydantic==2.13.4`, `python-dotenv==1.2.1`.

## Commands

### 1. Reproduce `output.csv` (Full 500-Case Scored Run)

From the repository root (single command):

```bash
python code/main.py
```

Key options:
- `--source scored` (default, 500 rows from `dataset/marketing_requests.csv`), `--source sample` (37 rows), or `--source all` (537 rows).
- `--workers 3` (default concurrent worker threads, rate-limit safe).
- `--thinking-level low` (default in batch mode; supports `minimal`, `low`, `medium`, `high`, `xhigh`).
- `--no-media` (default in batch mode for throughput) or `--with-media` (attaches inline creative images/videos).
- `--limit N` (smoke-test first `N` cases) and `--case-ids case_01,case_02` (targeted run).
- `--model` / `--fallback-model` / `--timeout` / `--no-resume` (override defaults or ignore saved JSONL checkpoints under `code/.checkpoints/`).

### 2. Run the Agent on a Single Case

```bash
# Inspect the cutoff-filtered bundle without calling the API:
python code/agent.py --case-id case_01 --dry-run

# Run a single case live and print structured JSON:
python code/agent.py --case-id case_01 --no-media --thinking-level low
```

### 3. Run the Whole-Agent Evaluator

From the repository root (reads `output.csv`, `dataset/`, and scored traces, and regenerates `evaluation/evaluation.md` and `evaluation/usage_report.md`):

```bash
python code/evaluation/main.py
```

If running from an unpacked `code.zip` directory outside `code/`, pass explicit paths:

```bash
python evaluation/main.py \
  --dataset-dir /path/to/dataset \
  --output-csv /path/to/output.csv \
  --traces evaluation/scored_traces.jsonl \
  --no-write-traces
```

To run the evaluator directly against the 37 worked reference plans (`dataset/sample_output.csv`):

```bash
python code/evaluation/main.py --source sample --out-dir /tmp/sample_eval
```

## Architecture & Decision Design

### Cutoff-Safe Evidence Retrieval (`tools.py`)
Every query opens SQLite files strictly read-only (`?mode=ro` + `PRAGMA query_only = ON`) and enforces `<= as_of` cutoffs:
- `outcome_reports.sqlite` and `secondary_reports.sqlite`: keep only rows with `reported_on <= as_of`, selecting the latest snapshot (`is_latest_as_of`) and marking reports whose `settles_on > as_of` as `pending` (`null` metric value, never assumed passing).
- `ad_limits.sqlite`: separates active `effective_ad_limits` (`effective_on <= as_of`) from `upcoming_ad_limits` (`effective_on > as_of`) so future cap increases are never spent today.
- `case_scopes.sqlite`: distinguishes eligible client scopes, ineligible scopes, and peer benchmark scopes, and treats `scope.max_spend_usd` and active `ad_limits.max_spend_usd` as forward additional-spend caps (never subtracting past `delivery_report.spend_usd`).

### How the Agent Uses A/B Comparisons
- **Completed comparisons (`ab_tests.sqlite`)**: `tools.get_ab_tests` retrieves completed comparisons whose deliveries and arms are visible by `as_of`. The agent reports every visible completed comparison as `status: "analyzed"` in `comparisons_json` with its exact `comparison_id`, `arms`, `varied`, `held_fixed`, and both arms' primary and secondary outcomes. Single creative elements are credited only when all other dimensions (audience, placement, offer, CTA, destination) were held fixed; otherwise the result is interpreted as a full-ad comparison.
- **Proposed follow-up tests**: When the request asks for a test, when a creative edit (e.g., timestamped video cut from `video_segment_metrics.sqlite` or copy change) is warranted, or when pending/insufficient evidence blocks immediate rollout, the agent proposes a `status: "proposed"` test (`comparison_id: null`) specifying `arms`, `varied`, `held_fixed`, and a concrete `decision_rule` tied to both the primary objective and secondary limit. When the request provides test pricing or a result deadline, the agent computes `estimated_cost_usd` (both arms plus any one-time creative/setup fees), compares it against `available_for_test_usd` (`unallocated_budget_usd` left after rollout allocations alone), and reports `fits_budget` / `fits_deadline`.

### How the Evaluator Reviews Decisions (`evaluation/main.py`)
For each scored `case_id`, the evaluator independently reloads the cutoff-filtered bundle from `dataset/` and inspects both `output.csv` and `evaluation/scored_traces.jsonl` across three dimensions:
1. **Evidence**: Verifies brief retrieval, zero post-cutoff or hallucinated `source_id`s, zero duplicates, 100% coverage of required individual record IDs (`case_id`, eligible `scope_id`s, active/upcoming `ad-limit_*`s, completed `ab-test_*`s, `outcome-report_*`, `secondary-report_*`, key `delivery_*`, and cited `video-segment_*` / `ad_*` IDs), and exact alignment between the scored trace and `output.csv`.
2. **Reasoning**: Recomputes single-delivery and pooled multi-delivery metrics from SQLite to check `decision_metrics_json` accuracy, `null`-vs-`0` conventions, and secondary-limit flags; verifies every cutoff-visible completed A/B test is analyzed; checks proposed A/B design completeness and test-budget feasibility math (`available_for_test_usd` vs `unallocated_budget_usd` and `fits_budget`); and validates creative variant IDs, citation IDs, and video timestamp ranges.
3. **Decision**: Runs full `validate_row_for_csv` / `validate_plan` checks for JSON contract integrity, budget reconciliation (`allocated + unallocated == budget_usd`), client-only eligible scopes, forward scope caps, active `ad_limits`, confirmed primary and limit-clearing secondary metrics on every funded placement, and baseline alignment.

Each case receives an explicit verdict (`PASS`, `PASS_WITH_WARNINGS`, or `FAIL`) with its reason and per-step diagnostic breakdown in `evaluation/evaluation.md`.

## Costs, Model Fallback, and Nondeterminism

- **Actual run telemetry**: See [`evaluation/usage_report.md`](evaluation/usage_report.md) for the exact per-model and overall token counts, call counts, Free Tier billed cost (`$0.00`), and equivalent Standard Paid Tier cost estimate (`~$3.25` total / `~$0.0065` per request across 500 scored requests).
- **Fallback routing**: The default model chain is `gemini-4-hydrogen -> gemini-4-neon -> gemini-4-carbon -> gemini-3.5-flash-lite`. On a Paid Tier key, `gemini-4-hydrogen` handles all requests unless transient `HTTP 503/429` or timeout failures occur. On a Free Tier key (used for the submitted run), `gemini-4-hydrogen` completes up to its daily quota (23 cases), `gemini-4-neon` and `gemini-4-carbon` skip immediately on `HTTP 429 (limit: 0)` with zero token spend, and `gemini-3.5-flash-lite` completes the remainder (477 cases).
- **Reproducibility & nondeterminism**:
  - **Deterministic layers**: SQLite evidence retrieval (`tools.py`), forward-cap baseline calculation (`compute_baseline_allocation`), citation catalog validation/backfill (`enrich_evidence_refs`), and hard constraint validation (`validate_plan`) are 100% deterministic.
  - **Stochastic layers**: LLM narrative phrasing (`rationale`, `detail`, proposed test wording), tie-breaking among identical primary metrics, and which fallback model handles a given case under live API quota/503 conditions can vary across runs. Re-running `python code/main.py` with the same model tier will satisfy all deterministic budget, cap, eligibility, guardrail, and cutoff-citation invariants while producing minor wording/formatting differences in free-text fields.
