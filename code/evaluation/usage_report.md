# Token Usage and Cost Analysis

Generated: `2026-12-13T14:38:12+05:30` | Final scored run window: `2026-12-13T12:24:05+05:30 to 2026-12-13T13:37:24+05:30` | Requests in run: **500** (`dataset/marketing_requests.csv`)

This report covers the exact final full-dataset run (`500` scored requests) that produced the submitted `output.csv`. All token counts are aggregated directly from the Gemini Interactions API `usage` payloads recorded in `evaluation/scored_traces.jsonl`.

## Overall Totals (500 Scored Requests)

| Metric | Value |
| --- | ---: |
| **Provider** | Google Gemini API (`google-genai` Interactions API) |
| **Scored Requests Completed** | 500 |
| **Successful Model Calls** | 500 |
| **Total HTTP Call Attempts** (incl. transient 429/503 retries & Free Tier skips) | 2,924 (500 succeeded, 2,424 failed/skipped with 0 tokens) |
| **Total Input Tokens** | 2,430,284 |
| **Total Output Tokens** (excluding thinking) | 744,179 |
| **Total Thinking Tokens** (billed at output rate) | 30,464 |
| **Total Billable Output + Thinking Tokens** | 774,643 |
| **Total Tokens** | 3,204,927 |
| **Average Input Tokens / Request** (`/ 500`) | 4,860.57 |
| **Average Output + Thinking Tokens / Request** (`/ 500`) | 1,549.29 |
| **Average Total Tokens / Request** (`/ 500`) | 6,409.85 |
| **Estimated Total Cost (Standard Paid Tier Rates)** | $3.2474 |
| **Estimated Cost / Request (Standard Paid Tier Rates, `/ 500`)** | $0.006495 |
| **Actual Billed Cost (Google AI Studio Free Tier)** | $0.0000 ($0.000000 / request) |

## Per-Model Breakdown

Fallback chain configured in `code/agent.py`: `gemini-4-hydrogen` -> `gemini-4-neon` -> `gemini-4-carbon` -> `gemini-3.5-flash-lite` (`--thinking-level low`, `--no-media`, compact lossless bundle). Because the run used a Free Tier API key, `gemini-4-hydrogen` hit its 20 RPD / 5 RPM Free Tier quota after 23 completed requests, `gemini-4-neon` and `gemini-4-carbon` returned instant Free Tier `HTTP 429 (limit: 0)` skips consuming zero tokens, and `gemini-3.5-flash-lite` completed the remaining 477 requests.

| Provider | Model | Succeeded Calls | Failed / Skipped HTTP Calls | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Avg Tokens / Succeeded Call | Paid Tier Est. Total Cost (USD) | Paid Tier Est. Cost / Run Req (`/ 500`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.5-flash-lite` | 477 | 28 | 2,247,077 | 702,276 | 0 | 2,949,353 | 6,183.13 | $2.4298 | $0.004860 |
| Google Gemini API | `gemini-4-hydrogen` | 23 | 1,442 | 183,207 | 41,903 | 30,464 | 255,574 | 11,111.91 | $0.8176 | $0.001635 |
| Google Gemini API | `gemini-4-carbon` | 0 | 477 | 0 | 0 | 0 | 0 | 0.00 | $0.0000 | $0.000000 |
| Google Gemini API | `gemini-4-neon` | 0 | 477 | 0 | 0 | 0 | 0 | 0.00 | $0.0000 | $0.000000 |
| **All Models** | **TOTAL** | **500** | **2,424** | **2,430,284** | **744,179** | **30,464** | **3,204,927** | **6,409.85** | **$3.2474** | **$0.006495** |

## Published Pricing Basis

Standard Paid Tier rates from official Google Gemini Developer API pricing documentation (USD per 1,000,000 tokens; thinking tokens are billed at the output rate):

| Model | Free Tier | Paid Tier Input (per 1M) | Paid Tier Output incl. Thinking (per 1M) | Notes |
| --- | --- | ---: | ---: | --- |
| `gemini-3.5-flash-lite` | Free of charge | $0.30 | $2.50 | Standard Paid Tier ($0.30 input / $2.50 output incl. thinking); Free Tier available. |
| `gemini-4-hydrogen` | Free of charge | $1.50 | $7.50 | Standard Paid Tier ($1.50 input / $7.50 output incl. thinking); Free Tier available (20 RPD / 5 RPM). |
| `gemini-4-carbon` | Not available (`limit: 0`) | $4.00 | $20.00 | Paid Tier only ($4.00 input / $20.00 output incl. thinking, effective Dec 1, 2026); skipped on Free Tier (HTTP 429 limit: 0). |
| `gemini-4-neon` | Not available (`limit: 0`) | $3.00 | $15.00 | Paid Tier only ($3.00 input / $15.00 output incl. thinking); skipped on Free Tier (HTTP 429 limit: 0). |

## Execution Reliability & Latency Summary

- **Plan-level attempts**: `500` total across `500` scored cases (`1.00` attempt/case; `0` JSON repair events, `0` validation-repair retries).
- **Per-case end-to-end latency** (including fallback/backoff wait): min `10.4s`, median `20.6s`, p95 `23.3s`, max `56.4s`.
- **Successful single-call latency (`gemini-3.5-flash-lite`)**: median `3.99s` over `477` calls.
- **Successful single-call latency (`gemini-4-hydrogen`)**: median `12.66s` over `23` calls.
- **Checkpoint resume note**: `67` pre-resume transient `HTTP 503`/`429` exhaustion events across `35` cases occurred before model output generation (consuming `0` tokens) and were recovered automatically via incremental JSONL checkpoint resume.
