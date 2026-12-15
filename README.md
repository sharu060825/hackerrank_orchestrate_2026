# HackerRank Orchestrate (December 2026) - Marketing Budget Allocation Agent
A hybrid AI decision agent built for the HackerRank Orchestrate December 2026 Challenge that allocates marketing budgets across eligible ads and placements while enforcing temporal cutoffs (`<= as_of`), spending caps, and secondary metric guardrails.
## Architecture & Guardrails
- **Cutoff-Safe Retrieval (`code/tools.py`):** Queries SQLite evidence (`delivery_reports`, `secondary_reports`, `case_scopes`, `ad_limits`, `creative_assets`, `ab_tests`) strictly for `<= as_of`, separating historical spend from forward caps and evaluating `meets_limit`.
- **LLM Synthesis (`code/agent.py`, `code/prompts.py`):** Uses `gemini-3.5-flash-lite` with `gemini-4-hydrogen` fallback to output structured allocations, unallocated budget, metrics, creative recommendations, comparisons, citations, and rationale.
- **Validation & Repair Loop (`validate_plan`):** Checks budget reconciliation, eligibility, caps, secondary metric guardrails, and citations, retrying with explicit violation feedback when needed.
- **Batch Execution & Evaluation (`code/main.py`, `code/evaluation/main.py`):** Runs checkpointed batch inference to `output.csv` and audits Evidence, Reasoning, and Decision across 500 cases.
## 500-Case Evaluation Summary
- **Total Cases:** 500 / 500
- **PASS:** 493
- **PASS_WITH_WARNINGS:** 7 (4 proposed-test `available_for_test_usd` mismatches, 2 minor `0.03` pooled rounding drifts, 1 video timestamp mismatch)
- **FAIL:** 0
## Repository Structure
- `code/agent.py`, `code/tools.py`, `code/main.py`, `code/prompts.py`, `code/requirements.txt`
- `code/evaluation/main.py`, `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md`
- `.gitignore`, `README.md`
## Author
Sharika S ([@sharu060825](https://github.com/sharu060825))
