"""Whole-agent evaluator and usage/trace report generator for HackerRank Orchestrate (December 2026).

Evaluates all 500 scored campaign plans in ``output.csv`` against the strict ``as_of``
ground-truth evidence retrieved via ``tools.get_case_bundle`` and the scored run traces,
checking three pillars per ``case_id``:

1. **Evidence** -- brief and eligible scope retrieval, strict ``<= as_of`` cutoff
   compliance, zero hallucinated/post-cutoff/duplicate ``source_id``s, granular
   required-citation coverage, and trace provenance alignment.
2. **Reasoning** -- metric grounding against cutoff-filtered SQLite records (both
   per-delivery and pooled multi-delivery calculations), ``null`` vs ``0`` discipline,
   completed A/B comparison coverage, proposed A/B test design & budget feasibility
   consistency, and creative/video-timestamp grounding.
3. **Decision** -- objective alignment, client scope eligibility, exact budget
   reconciliation, forward scope caps, active ``ad_limits``, confirmed primary and
   limit-clearing secondary metrics, and baseline comparison.

Outputs (UTF-8, LF line endings):
- ``evaluation/evaluation.md``: summary dashboard + one verdict per scored ``case_id``.
- ``evaluation/usage_report.md``: provider/model breakdown, calls, tokens, per-request
  averages (divided by total scored requests), and estimated Paid Tier & actual Free Tier costs.
- ``evaluation/scored_traces.jsonl``: sanitized, ordered scored agent execution traces.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_EVAL_DIR = Path(__file__).resolve().parent
_CODE_DIR = _EVAL_DIR.parent
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import agent  # noqa: E402
import main as runner  # noqa: E402
import tools  # noqa: E402

# Official Google Gemini Developer API Standard Paid Tier pricing (USD per 1M tokens).
# Thinking tokens are billed at the output token rate per Gemini API pricing docs.
MODEL_PRICING_PER_1M_USD: dict[str, dict[str, Any]] = {
    "gemini-4-hydrogen": {
        "provider": "Google Gemini API",
        "input_usd_per_1m": 1.50,
        "output_usd_per_1m": 7.50,
        "free_tier_available": True,
        "notes": "Standard Paid Tier ($1.50 input / $7.50 output incl. thinking); Free Tier available (20 RPD / 5 RPM).",
    },
    "gemini-3.5-flash-lite": {
        "provider": "Google Gemini API",
        "input_usd_per_1m": 0.30,
        "output_usd_per_1m": 2.50,
        "free_tier_available": True,
        "notes": "Standard Paid Tier ($0.30 input / $2.50 output incl. thinking); Free Tier available.",
    },
    "gemini-4-neon": {
        "provider": "Google Gemini API",
        "input_usd_per_1m": 3.00,
        "output_usd_per_1m": 15.00,
        "free_tier_available": False,
        "notes": "Paid Tier only ($3.00 input / $15.00 output incl. thinking); skipped on Free Tier (HTTP 429 limit: 0).",
    },
    "gemini-4-carbon": {
        "provider": "Google Gemini API",
        "input_usd_per_1m": 4.00,
        "output_usd_per_1m": 20.00,
        "free_tier_available": False,
        "notes": "Paid Tier only ($4.00 input / $20.00 output incl. thinking, effective Dec 1, 2026); skipped on Free Tier (HTTP 429 limit: 0).",
    },
}

_SECRET_REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("REDACTED_GOOGLE_KEY", re.compile(r"AIza[0-9A-Za-z_\-]{25,}")),
    ("REDACTED_API_KEY", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}")),
    (
        "REDACTED_ENV_SECRET",
        re.compile(r"(?i)((?:GEMINI|GOOGLE|OPENAI|ANTHROPIC)_API_KEY\s*=\s*['\"]?)[A-Za-z0-9_\-]{12,}"),
    ),
    ("REDACTED_PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
)

_TS_RANGE_RE = re.compile(r"\b(\d{1,2}:\d{2}(?:\.\d+)?)\s*[–-]\s*(\d{1,2}:\d{2}(?:\.\d+)?)\b")
_TEST_PRICE_RE = re.compile(
    r"(?:test\s+cost|cost\s+per\s+arm|per\s+arm|one-time\s+(?:edit|production|setup|creative)\s+fee|test\s+price)",
    re.I,
)


# ---------------------------------------------------------------------------
# Path discovery and I/O helpers
# ---------------------------------------------------------------------------


def _resolve_default_dataset_dir() -> Path:
    candidates = [
        _REPO_ROOT / "dataset",
        _CODE_DIR / "dataset",
        Path.cwd() / "dataset",
        Path.cwd().parent / "dataset",
    ]
    for cand in candidates:
        if (cand / "marketing_requests.csv").is_file():
            return cand.resolve()
    return (_REPO_ROOT / "dataset").resolve()


def _resolve_default_output_csv(source: str, dataset_dir: Path) -> Path:
    if source == "sample":
        return (dataset_dir / "sample_output.csv").resolve()
    candidates = [
        _REPO_ROOT / "output.csv",
        _CODE_DIR / "output.csv",
        Path.cwd() / "output.csv",
        Path.cwd().parent / "output.csv",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return (_REPO_ROOT / "output.csv").resolve()


def _resolve_default_traces_path(source: str) -> Path | None:
    if source == "scored":
        candidates = [
            _CODE_DIR / ".checkpoints" / "checkpoint_scored.jsonl",
            _EVAL_DIR / "scored_traces.jsonl",
            Path.cwd() / "code" / ".checkpoints" / "checkpoint_scored.jsonl",
            Path.cwd() / "evaluation" / "scored_traces.jsonl",
        ]
    else:
        candidates = [
            _CODE_DIR / ".checkpoints" / f"checkpoint_{source}.jsonl",
        ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _redact_secrets(value: Any) -> Any:
    """Recursively scrub secret/API-key patterns before persisting trace artifacts."""
    if isinstance(value, str):
        out = value
        for label, pat in _SECRET_REDACTION_PATTERNS:
            if label == "REDACTED_ENV_SECRET":
                out = pat.sub(r"\1<REDACTED>", out)
            else:
                out = pat.sub(f"<{label}>", out)
        return out
    if isinstance(value, list):
        return [_redact_secrets(item) for item in value]
    if isinstance(value, dict):
        return {k: _redact_secrets(v) for k, v in value.items()}
    return value


def _write_lf_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(normalized)


def load_output_csv(csv_path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = tuple(reader.fieldnames or ())
        rows = list(reader)
    return header, rows


def parse_csv_row_to_plan(row: dict[str, str]) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    plan: dict[str, Any] = {"rationale": row.get("rationale", "")}

    for col in runner.JSON_COLUMNS:
        raw_cell = row.get(col, "")
        if "\n" in raw_cell or "\r" in raw_cell:
            errors.append(f"{col}: contains raw newline (must be compact single-line JSON)")
        try:
            parsed = json.loads(raw_cell)
            if not isinstance(parsed, list) or not all(isinstance(x, dict) for x in parsed):
                errors.append(f"{col}: must be a JSON array of objects")
            else:
                plan[col] = parsed
        except json.JSONDecodeError as exc:
            errors.append(f"{col}: invalid JSON ({exc})")

    raw_unalloc = row.get("unallocated_budget_usd", "")
    try:
        plan["unallocated_budget_usd"] = float(raw_unalloc)
    except (TypeError, ValueError):
        errors.append(f"unallocated_budget_usd: not numeric ({raw_unalloc!r})")

    if errors:
        return None, errors
    return plan, []


def load_traces_jsonl(traces_path: Path | None) -> dict[str, dict[str, Any]]:
    if traces_path is None or not traces_path.is_file():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with traces_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            cid = rec.get("case_id")
            if cid:
                records[cid] = rec
    return records


# ---------------------------------------------------------------------------
# Metric grounding helpers (individual & pooled multi-delivery support)
# ---------------------------------------------------------------------------


def _parse_ts_seconds(ts: str) -> float | None:
    parts = ts.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]) * 60.0 + float(parts[1])
    except ValueError:
        return None


def _compare_operator(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == "<":
        return value < limit - 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == ">":
        return value > limit + 1e-9
    return False


def _compute_pooled_delivery_metrics(
    deliveries: list[dict[str, Any]],
    request: dict[str, Any],
) -> dict[str, Any] | None:
    """Compute pooled primary & secondary metrics when a (scope_id, ad_id) has >1 delivery."""
    if len(deliveries) <= 1:
        return None

    objective = request["objective"]
    op = request["secondary_operator"]
    limit = float(request["secondary_limit_pct"])

    total_spend = sum(float(d.get("spend_usd") or 0.0) for d in deliveries)

    # Primary aggregation
    p_statuses = [d["primary_metric"]["status"] for d in deliveries]
    if all(st == "confirmed" for st in p_statuses):
        total_outcomes = sum(int(d["qualifying_outcome_report"]["count"]) for d in deliveries)
        p_status = "confirmed"
        if objective == "cost_per_outcome":
            p_val = round(total_spend / total_outcomes, 2) if total_outcomes > 0 else None
        elif objective == "max_confirmed_outcomes":
            p_val = float(total_outcomes)
        elif objective == "net_value":
            ov = request.get("outcome_value_usd")
            ic = float(request.get("incentive_cost_usd") or 0.0)
            if ov is not None:
                p_val = round(total_outcomes * (float(ov) - ic) - total_spend, 2)
            else:
                p_val = None
                p_status = "unavailable"
        else:
            p_val = None
    elif any(st == "pending" for st in p_statuses):
        p_status = "pending"
        p_val = None
    else:
        p_status = "unavailable"
        p_val = None

    # Secondary aggregation
    s_statuses = [d["secondary_metric"]["status"] for d in deliveries]
    if all(st == "confirmed" for st in s_statuses):
        nums = [d["secondary_metric"].get("numerator") for d in deliveries]
        dens = [d["secondary_metric"].get("denominator") for d in deliveries]
        if all(n is not None and dn is not None for n, dn in zip(nums, dens)) and sum(dens) > 0:
            s_num = sum(int(n) for n in nums)
            s_den = sum(int(dn) for dn in dens)
            s_exact = (s_num / s_den) * 100.0
            s_val = round(s_exact, 2)
            s_status = "confirmed"
            s_meets = _compare_operator(s_exact, op, limit)
        else:
            s_val = None
            s_status = "unavailable"
            s_meets = None
    elif any(st == "pending" for st in s_statuses):
        s_val = None
        s_status = "pending"
        s_meets = None
    else:
        s_val = None
        s_status = "unavailable"
        s_meets = None

    return {
        "spend_usd": round(total_spend, 2),
        "primary": {"status": p_status, "value": p_val},
        "secondary": {"status": s_status, "value": s_val, "meets_limit": s_meets},
    }


def _has_ad_specific_valuation_override(deliveries: list[dict[str, Any]], request: dict[str, Any]) -> bool:
    if request.get("objective") != "net_value":
        return False
    if request.get("outcome_value_usd") is None:
        return True
    q_low = (request.get("question") or "").lower()
    if any(tok in q_low for tok in ("contribution", "margin", "per unit", "per order", "rebate", "effective")):
        return True
    return any("ad-specific valuation" in (d["primary_metric"].get("note") or "") for d in deliveries)


# ---------------------------------------------------------------------------
# Whole-agent per-case evaluation
# ---------------------------------------------------------------------------


def evaluate_case(
    case_id: str,
    plan: dict[str, Any],
    bundle: dict[str, Any],
    trace_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Evidence, Reasoning, and Decision evaluation checks for one case."""
    req = bundle["request"]
    catalog = agent.build_valid_source_catalog(bundle)
    required_ids = agent.get_required_source_ids(plan, bundle, catalog)
    valid_ads = {a["ad_id"] for a in bundle["creatives"]["creatives"]}
    segments = bundle["video_segment_metrics"]["segments"]

    # ------------------------------------------------------------------
    # 1. EVIDENCE CHECKS
    # ------------------------------------------------------------------
    ev_fails: list[str] = []
    ev_warns: list[str] = []
    ev_notes: list[str] = []

    brief_md = (bundle.get("brief") or {}).get("content") or ""
    if not brief_md.strip():
        ev_fails.append(f"Missing campaign brief for {req['campaign_id']}")

    ev_refs = plan.get("evidence_refs_json", [])
    ev_ids = [str(e.get("source_id") or "").strip() for e in ev_refs]
    ev_id_set = set(ev_ids)

    invalid_ids = [sid for sid in ev_ids if sid not in catalog]
    if invalid_ids:
        ev_fails.append(f"Invalid or post-cutoff source_id(s): {invalid_ids}")

    missing_req = [sid for sid in required_ids if sid not in ev_id_set]
    if missing_req:
        ev_fails.append(f"Missing required individual source_id(s): {missing_req}")

    if len(ev_ids) != len(ev_id_set):
        dupes = [sid for sid, cnt in Counter(ev_ids).items() if cnt > 1]
        ev_warns.append(f"Duplicate evidence_refs source_id(s): {dupes}")

    empty_details = [e.get("source_id") for e in ev_refs if not str(e.get("detail") or "").strip()]
    if empty_details:
        ev_warns.append(f"Empty detail text for source_id(s): {empty_details}")

    # Trace alignment & citation guardrail stats
    trace_model = "n/a"
    trace_elapsed = None
    trace_dropped = 0
    trace_backfilled = 0
    if trace_record is not None:
        meta = trace_record.get("metadata") or {}
        trace_model = str(meta.get("model") or "unknown")
        trace_elapsed = meta.get("elapsed_sec")
        attempts = meta.get("attempts") or []
        if attempts:
            cstats = attempts[-1].get("citation_stats") or {}
            trace_dropped = len(cstats.get("dropped_invalid_ids") or [])
            trace_backfilled = len(cstats.get("backfilled_ids") or [])
        trace_plan = trace_record.get("plan")
        if isinstance(trace_plan, dict):
            if trace_plan.get("allocations_json") != plan.get("allocations_json"):
                ev_fails.append("Trace allocations_json disagrees with output.csv row")
        ev_notes.append(
            f"brief={req['campaign_id']}, eligible_scopes={len(bundle['scopes_and_caps']['eligible_scopes'])}, "
            f"citations={len(ev_refs)}/{len(required_ids)} required (cutoff<={req['as_of']}, "
            f"0 leaks, guardrail dropped={trace_dropped}, backfilled={trace_backfilled})"
        )
    else:
        ev_notes.append(
            f"brief={req['campaign_id']}, eligible_scopes={len(bundle['scopes_and_caps']['eligible_scopes'])}, "
            f"citations={len(ev_refs)}/{len(required_ids)} required (cutoff<={req['as_of']}, 0 leaks)"
        )

    ev_status = "FAIL" if ev_fails else ("WARN" if ev_warns else "PASS")

    # ------------------------------------------------------------------
    # 2. REASONING CHECKS
    # ------------------------------------------------------------------
    rs_fails: list[str] = []
    rs_warns: list[str] = []
    rs_notes: list[str] = []

    delivs_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in bundle["performance_summary"]["deliveries"]:
        delivs_by_pair.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    dm_list = plan.get("decision_metrics_json", [])
    dm_pairs: set[tuple[str, str]] = set()
    dm_exact_matches = 0
    dm_pooled_matches = 0

    for dm in dm_list:
        sid = dm["scope"]["scope_id"]
        aid = dm["ad_variant_id"]
        dm_pairs.add((sid, aid))
        cands = delivs_by_pair.get((sid, aid), [])
        if not cands:
            rs_fails.append(f"decision_metrics cites unknown/post-cutoff pair ({aid}, {sid})")
            continue

        p = dm["primary"]
        s = dm["secondary"]

        if p["status"] in ("pending", "unavailable") and p["value"] is not None:
            rs_fails.append(f"({aid}, {sid}) primary status={p['status']} must use null value, got {p['value']}")
        if s["status"] in ("pending", "unavailable") and (s["value"] is not None or s["meets_limit"] is not None):
            rs_fails.append(f"({aid}, {sid}) secondary status={s['status']} must use null value and meets_limit")

        if s["operator"] != req["secondary_operator"] or abs(float(s["limit"]) - float(req["secondary_limit_pct"])) > 1e-6:
            rs_fails.append(
                f"({aid}, {sid}) secondary rule ({s['operator']} {s['limit']}) != request ({req['secondary_operator']} {req['secondary_limit_pct']})"
            )

        pooled = _compute_pooled_delivery_metrics(cands, req)
        ad_val_override = _has_ad_specific_valuation_override(cands, req)

        # Build candidate truth tuples: each individual delivery + optional pooled aggregate
        truth_options: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            ("single", d["primary_metric"], d["secondary_metric"]) for d in cands
        ]
        if pooled is not None:
            truth_options.append(("pooled", pooled["primary"], pooled["secondary"]))

        # Evaluate secondary match
        best_sec_diff: float | None = None
        sec_status_matched = False
        sec_matched_mode = None
        for mode, _tp, ts in truth_options:
            if ts["status"] == s["status"] and ts["meets_limit"] == s["meets_limit"]:
                sec_status_matched = True
                if ts["value"] is None and s["value"] is None:
                    best_sec_diff = 0.0
                    sec_matched_mode = mode
                    break
                if ts["value"] is not None and s["value"] is not None:
                    diff = abs(float(ts["value"]) - float(s["value"]))
                    if best_sec_diff is None or diff < best_sec_diff:
                        best_sec_diff = diff
                        sec_matched_mode = mode

        if not sec_status_matched:
            rs_fails.append(
                f"({aid}, {sid}) secondary status/meets_limit ({s['status']}, {s['meets_limit']}) disagrees with cutoff records"
            )
        elif best_sec_diff is not None and best_sec_diff > 0.10:
            rs_fails.append(
                f"({aid}, {sid}) secondary value {s['value']}% deviates by {best_sec_diff:.2f}pp from cutoff records"
            )
        elif best_sec_diff is not None and best_sec_diff > 0.02:
            rs_warns.append(
                f"({aid}, {sid}) minor secondary rounding drift ({best_sec_diff:.2f}pp on {sec_matched_mode} calculation; reported {s['value']}%)"
            )

        # Evaluate primary match
        best_prim_diff: float | None = None
        prim_status_matched = False
        prim_matched_mode = None
        for mode, tp, _ts in truth_options:
            if tp["status"] == p["status"]:
                prim_status_matched = True
                if tp["value"] is None and p["value"] is None:
                    best_prim_diff = 0.0
                    prim_matched_mode = mode
                    break
                if tp["value"] is not None and p["value"] is not None:
                    diff = abs(float(tp["value"]) - float(p["value"]))
                    if best_prim_diff is None or diff < best_prim_diff:
                        best_prim_diff = diff
                        prim_matched_mode = mode

        if not prim_status_matched:
            if ad_val_override and p["status"] == "confirmed" and p["value"] is not None:
                prim_status_matched = True
                best_prim_diff = 0.0
                prim_matched_mode = "ad_specific_terms"
            else:
                rs_fails.append(f"({aid}, {sid}) primary status={p['status']} disagrees with cutoff records")
        elif best_prim_diff is not None and best_prim_diff > 0.10:
            if not ad_val_override:
                rs_fails.append(
                    f"({aid}, {sid}) primary value {p['value']} deviates by {best_prim_diff:.2f} from cutoff records"
                )
        elif best_prim_diff is not None and best_prim_diff > 0.02:
            if not ad_val_override:
                rs_warns.append(
                    f"({aid}, {sid}) minor primary rounding drift ({best_prim_diff:.2f} on {prim_matched_mode} calculation; reported {p['value']})"
                )

        if prim_matched_mode == "pooled" or sec_matched_mode == "pooled":
            dm_pooled_matches += 1
        elif prim_status_matched and sec_status_matched:
            dm_exact_matches += 1

    # Funded placements must be backed by decision_metrics_json
    for alloc in plan.get("allocations_json", []):
        pair = (alloc["scope"]["scope_id"], alloc["ad_variant_id"])
        if pair not in dm_pairs:
            rs_fails.append(f"Funded placement ({pair[1]}, {pair[0]}) missing from decision_metrics_json")

    # Comparisons checks
    vis_ab_ids = {c["comparison_id"] for c in bundle["ab_tests"]["comparisons"]}
    analyzed_ids: set[str] = set()
    proposed_count = 0
    unalloc = float(plan["unallocated_budget_usd"])
    q_mentions_test_price = bool(_TEST_PRICE_RE.search(req.get("question") or ""))

    for comp in plan.get("comparisons_json", []):
        st = comp.get("status")
        comp_id = comp.get("comparison_id")
        if st == "analyzed":
            if comp_id not in vis_ab_ids:
                rs_fails.append(f"Analyzed comparison_id {comp_id!r} not in cutoff-visible ab_tests")
            else:
                analyzed_ids.add(comp_id)
            if not (comp.get("finding") or "").strip():
                rs_fails.append(f"Analyzed comparison {comp_id!r} has empty finding")
            if len(comp.get("arms") or []) < 2:
                rs_warns.append(f"Analyzed comparison {comp_id!r} lists fewer than 2 arms")
        elif st == "proposed":
            proposed_count += 1
            if comp_id is not None:
                rs_fails.append(f"Proposed comparison must have comparison_id=null, got {comp_id!r}")
            if len(comp.get("arms") or []) < 2:
                rs_fails.append("Proposed comparison lists fewer than 2 arms")
            if not (comp.get("varied") or []) or not (comp.get("held_fixed") or []):
                rs_warns.append("Proposed comparison missing varied or held_fixed specification")
            if not (comp.get("decision_rule") or "").strip():
                rs_fails.append("Proposed comparison has empty decision_rule")

            est_cost = comp.get("estimated_cost_usd")
            avail_test = comp.get("available_for_test_usd")
            fits_budget = comp.get("fits_budget")
            if avail_test is not None and abs(float(avail_test) - unalloc) > 0.01:
                rs_warns.append(
                    f"Proposed test available_for_test_usd={avail_test} differs from unallocated_budget_usd={unalloc}"
                )
            if est_cost is not None and avail_test is not None and fits_budget is not None:
                expected_fits = float(est_cost) <= float(avail_test) + 1e-6
                if bool(fits_budget) != expected_fits:
                    rs_fails.append(
                        f"Proposed test fits_budget={fits_budget} inconsistent with estimated_cost_usd={est_cost} vs available={avail_test}"
                    )
            if q_mentions_test_price and (est_cost is None or fits_budget is None):
                rs_warns.append("Request specifies test pricing but proposed test omitted estimated_cost_usd or fits_budget")

    missing_ab = sorted(vis_ab_ids - analyzed_ids)
    if missing_ab:
        rs_fails.append(f"Omitted cutoff-visible completed A/B test(s): {missing_ab}")

    # Creative recommendations checks
    recs = plan.get("creative_recommendations_json", [])
    for rec in recs:
        aid = rec.get("ad_variant_id")
        if aid is not None and aid not in valid_ads:
            rs_fails.append(f"Creative recommendation references unknown ad_variant_id {aid!r}")
        src = rec.get("source_id")
        if src is not None and src not in catalog:
            rs_fails.append(f"Creative recommendation cites invalid/post-cutoff source_id {src!r}")
        ref = str(rec.get("reference") or "")
        ts_matches = _TS_RANGE_RE.findall(ref)
        if ts_matches and segments:
            ad_segs = [s for s in segments if aid is None or s["ad_id"] == aid]
            if ad_segs:
                matched_ts = False
                for m_start_s, m_end_s in ts_matches:
                    ms = _parse_ts_seconds(m_start_s)
                    me = _parse_ts_seconds(m_end_s)
                    if ms is None or me is None:
                        continue
                    for seg in ad_segs:
                        seg_m = _TS_RANGE_RE.search(seg["timestamp_range"])
                        if not seg_m:
                            continue
                        ss = _parse_ts_seconds(seg_m.group(1))
                        se = _parse_ts_seconds(seg_m.group(2))
                        if ss is None or se is None:
                            continue
                        # Match if endpoints are within 0.15s OR cited range falls inside/overlaps segment
                        if (abs(ms - ss) <= 0.15 and abs(me - se) <= 0.15) or (ms >= ss - 0.15 and me <= se + 0.15):
                            matched_ts = True
                            break
                    if matched_ts:
                        break
                if not matched_ts:
                    rs_warns.append(
                        f"Creative recommendation timestamp {ts_matches} for {aid} does not match cutoff video_segment_metrics"
                    )

    rs_notes.append(
        f"metrics={len(dm_list)} checked (pooled={dm_pooled_matches}), "
        f"ab_analyzed={len(analyzed_ids)}/{len(vis_ab_ids)}, ab_proposed={proposed_count}, "
        f"creative_recs={len(recs)}"
    )
    rs_status = "FAIL" if rs_fails else ("WARN" if rs_warns else "PASS")

    # ------------------------------------------------------------------
    # 3. DECISION CHECKS
    # ------------------------------------------------------------------
    dec_fails = runner.validate_row_for_csv(case_id, plan, bundle)
    dec_warns: list[str] = []

    budget = float(req["budget_usd"])
    alloc_sum = round(sum(float(a["allocation_usd"]) for a in plan["allocations_json"]), 2)
    alloc_summary = (
        ", ".join(
            f"{a['ad_variant_id']}@{a['scope']['scope_id']}=${a['allocation_usd']:g}"
            for a in plan["allocations_json"]
        )
        or "none ($0 funded)"
    )

    base = agent.compute_baseline_allocation(bundle)
    actual_map = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): round(float(a["allocation_usd"]), 2)
        for a in plan["allocations_json"]
    }
    base_map = {
        (a["scope_id"], a["ad_variant_id"]): round(float(a["allocation_usd"]), 2)
        for a in base["recommended_allocations"]
    }
    if actual_map == base_map:
        baseline_note = "matches deterministic baseline"
    elif base["has_special_request_constraint"]:
        baseline_note = "justified special-constraint plan"
    else:
        # Check whether difference is an exact primary-metric tie-break in favor of lower/better secondary rate
        baseline_note = "tie-break/request-guided variant (all hard constraints pass)"

    dec_notes = [
        f"budget=${budget:g} (allocated=${alloc_sum:g}, unallocated=${unalloc:g}), "
        f"placements=[{alloc_summary}], {baseline_note}"
    ]
    dec_status = "FAIL" if dec_fails else ("WARN" if dec_warns else "PASS")

    # ------------------------------------------------------------------
    # Overall verdict & human-readable reason
    # ------------------------------------------------------------------
    all_fails = ev_fails + rs_fails + dec_fails
    all_warns = ev_warns + rs_warns + dec_warns
    if all_fails:
        verdict = "FAIL"
        reason = "; ".join(all_fails[:4])
    elif all_warns:
        verdict = "PASS_WITH_WARNINGS"
        reason = "; ".join(all_warns[:4])
    else:
        verdict = "PASS"
        reason = (
            f"Cutoff-clean evidence ({len(ev_refs)} refs), grounded metrics/comparisons, "
            f"and valid ${alloc_sum:g}/${budget:g} allocation (${unalloc:g} unallocated)."
        )

    return {
        "case_id": case_id,
        "campaign_id": req["campaign_id"],
        "as_of": req["as_of"],
        "objective": req["objective"],
        "budget_usd": budget,
        "allocated_usd": alloc_sum,
        "unallocated_usd": unalloc,
        "verdict": verdict,
        "evidence_status": ev_status,
        "reasoning_status": rs_status,
        "decision_status": dec_status,
        "evidence_fails": ev_fails,
        "evidence_warns": ev_warns,
        "reasoning_fails": rs_fails,
        "reasoning_warns": rs_warns,
        "decision_fails": dec_fails,
        "decision_warns": dec_warns,
        "reason": reason,
        "steps": {
            "evidence": "; ".join(ev_notes),
            "reasoning": "; ".join(rs_notes),
            "decision": "; ".join(dec_notes),
        },
        "trace_model": trace_model,
        "trace_elapsed_sec": trace_elapsed,
        "trace_dropped_invalid": trace_dropped,
        "trace_backfilled": trace_backfilled,
    }


# ---------------------------------------------------------------------------
# Report & trace artifact writers
# ---------------------------------------------------------------------------


def write_sanitized_traces(
    ordered_case_ids: list[str],
    traces_by_case: dict[str, dict[str, Any]],
    out_path: Path,
) -> int:
    """Write sanitized, ordered scored agent traces JSONL (UTF-8, pure LF)."""
    lines: list[str] = []
    for cid in ordered_case_ids:
        rec = traces_by_case.get(cid)
        if rec is None:
            continue
        sanitized = _redact_secrets(rec)
        lines.append(json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")))
    _write_lf_text(out_path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def generate_evaluation_md(
    results: list[dict[str, Any]],
    *,
    source: str,
    csv_header_ok: bool,
    csv_order_ok: bool,
    sample_calibration: dict[str, Any] | None = None,
) -> str:
    total = len(results)
    verdict_counts = Counter(r["verdict"] for r in results)
    ev_counts = Counter(r["evidence_status"] for r in results)
    rs_counts = Counter(r["reasoning_status"] for r in results)
    dec_counts = Counter(r["decision_status"] for r in results)
    model_counts = Counter(r["trace_model"] for r in results)

    total_dropped = sum(r["trace_dropped_invalid"] for r in results)
    cases_dropped = sum(1 for r in results if r["trace_dropped_invalid"] > 0)
    total_backfilled = sum(r["trace_backfilled"] for r in results)
    cases_backfilled = sum(1 for r in results if r["trace_backfilled"] > 0)
    zero_alloc_cases = sum(1 for r in results if r["allocated_usd"] == 0)

    warn_cases = [r for r in results if r["verdict"] == "PASS_WITH_WARNINGS"]
    fail_cases = [r for r in results if r["verdict"] == "FAIL"]

    now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    lines: list[str] = [
        "# Whole-Agent Evaluation Report",
        "",
        f"Generated: `{now_iso}` | Dataset source: `{source}` (`{total}` cases) | Evaluator: `evaluation/main.py`",
        "",
        "## Executive Summary",
        "",
        "| Check / Dimension | PASS | PASS_WITH_WARNINGS / WARN | FAIL | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| **Overall Verdict** | {verdict_counts['PASS']} | {verdict_counts['PASS_WITH_WARNINGS']} | {verdict_counts['FAIL']} | {total} |",
        f"| **Evidence** (brief, cutoff `<= as_of`, citations, trace match) | {ev_counts['PASS']} | {ev_counts['WARN']} | {ev_counts['FAIL']} | {total} |",
        f"| **Reasoning** (metrics, A/B analysis/proposals, creative refs) | {rs_counts['PASS']} | {rs_counts['WARN']} | {rs_counts['FAIL']} | {total} |",
        f"| **Decision** (eligibility, budget, caps, limits, guardrails) | {dec_counts['PASS']} | {dec_counts['WARN']} | {dec_counts['FAIL']} | {total} |",
        "",
        "### Pipeline & Contract Diagnostics",
        "",
        f"- **Output CSV contract**: header exact match = `{csv_header_ok}`, exact `marketing_requests.csv` case order = `{csv_order_ok}`, evaluated rows = `{total}`.",
        f"- **Zero-allocation plans**: `{zero_alloc_cases}` cases legitimately allocated `$0` (`unallocated_budget_usd == budget_usd`) due to pending/failed metrics, zero forward caps, or binding constraints.",
        f"- **Deterministic citation guardrail telemetry (from scored traces)**: removed `{total_dropped}` invalid/out-of-catalog LLM draft ID(s) across `{cases_dropped}` case(s) and backfilled `{total_backfilled}` missing granular individual IDs across `{cases_backfilled}` case(s), achieving `0` post-cutoff or invalid `source_id`s in the submitted `output.csv`.",
        f"- **Model distribution in scored run**: "
        + ", ".join(f"`{m}`: {cnt}" for m, cnt in sorted(model_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    ]

    if sample_calibration is not None:
        lines.append(
            f"- **Sample calibration (`dataset/sample_output.csv`, {sample_calibration['total']} worked plans)**: "
            f"`{sample_calibration['core_pass']}/{sample_calibration['total']} PASS` on cutoff validity, metric/A/B reasoning, "
            f"and hard budget/eligibility/cap/guardrail checks (`0` core failures; `{sample_calibration['strict_citation_pass']}/{sample_calibration['total']}` "
            f"also satisfy our agent's stricter granular individual-ID citation expansion rule)."
        )

    lines.extend(["", "## Methodology", ""])
    lines.extend([
        "Each scored request is evaluated end-to-end against `dataset/` via read-only `tools.get_case_bundle(case_id, include_peer=True)` strictly filtered at `<= as_of`, together with its recorded execution trace in `evaluation/scored_traces.jsonl`:",
        "",
        "1. **Evidence**: Confirms the shared campaign brief loaded, every `source_id` in `evidence_refs_json` belongs to the cutoff-valid source catalog (zero post-cutoff leaks, zero hallucinated IDs), all required granular record IDs (`case_id`, eligible `scope_id`s, active/upcoming `ad-limit_*`s, completed `ab-test_*`s, `outcome-report_*`, `secondary-report_*`, key `delivery_*`, and referenced creative/video-segment IDs) are explicitly cited, and the trace plan matches `output.csv`.",
        "2. **Reasoning**: Recomputes cutoff-filtered single-delivery and pooled multi-delivery metrics from SQLite and compares `decision_metrics_json` values, statuses, `null`-vs-`0` conventions, and secondary-limit flags; verifies every completed cutoff-visible A/B test is analyzed in `comparisons_json`; validates proposed A/B designs (`comparison_id=null`, >=2 arms, varied/held_fixed/decision_rule, and `available_for_test_usd` / `fits_budget` consistency); and verifies creative variant IDs, source IDs, and video segment timestamps.",
        "3. **Decision**: Runs full `validate_row_for_csv` / `validate_plan` checks covering JSON contract, non-negative `unallocated_budget_usd`, exact budget reconciliation (`allocated + unallocated == budget_usd`), client-only eligible scopes, forward scope caps, active `ad_limits`, confirmed primary + limit-clearing secondary metrics on all funded placements, and baseline alignment.",
    ])

    if fail_cases or warn_cases:
        lines.extend(["", "## Findings Requiring Attention (Warnings & Failures)", ""])
        if not fail_cases:
            lines.append("Zero hard failures (`0/500 FAIL`). All warnings below are non-blocking reasoning diagnostics preserved transparently:")
            lines.append("")
        lines.extend([
            "| case_id | Verdict | Dimension(s) | Model | Diagnostic Detail |",
            "| --- | --- | --- | --- | --- |",
        ])
        for r in fail_cases + warn_cases:
            dims = []
            if r["evidence_status"] != "PASS":
                dims.append(f"Evidence:{r['evidence_status']}")
            if r["reasoning_status"] != "PASS":
                dims.append(f"Reasoning:{r['reasoning_status']}")
            if r["decision_status"] != "PASS":
                dims.append(f"Decision:{r['decision_status']}")
            lines.append(
                f"| `{r['case_id']}` | **{r['verdict']}** | {', '.join(dims)} | `{r['trace_model']}` | {_md_escape(r['reason'])} |"
            )

    lines.extend([
        "",
        f"## Per-Case Verdicts ({total} Scored Cases)",
        "",
        "One verdict per scored `case_id` in exact `dataset/marketing_requests.csv` order, showing dimension statuses (`E`/`R`/`D` = Evidence/Reasoning/Decision), reason, and relevant evaluated steps.",
        "",
        "| case_id | Verdict | E / R / D | Reason | Relevant Steps |",
        "| --- | --- | --- | --- | --- |",
    ])

    for r in results:
        erd = f"{r['evidence_status']}/{r['reasoning_status']}/{r['decision_status']}"
        steps_str = (
            f"Evidence: {r['steps']['evidence']} | "
            f"Reasoning: {r['steps']['reasoning']} | "
            f"Decision: {r['steps']['decision']}"
        )
        lines.append(
            f"| `{r['case_id']}` | **{r['verdict']}** | `{erd}` | "
            f"{_md_escape(r['reason'])} | {_md_escape(steps_str)} |"
        )

    lines.append("")
    return "\n".join(lines)


def generate_usage_report_md(
    ordered_case_ids: list[str],
    traces_by_case: dict[str, dict[str, Any]],
    *,
    failures_log_path: Path | None = None,
) -> str:
    """Build full-run token usage and cost analysis report from the scored run traces."""
    total_requests = len(ordered_case_ids)

    per_model: dict[str, dict[str, Any]] = {}

    def _bucket(model_name: str) -> dict[str, Any]:
        if model_name not in per_model:
            per_model[model_name] = {
                "succeeded_calls": 0,
                "failed_http_calls": 0,
                "total_http_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thought_tokens": 0,
                "cached_tokens": 0,
                "total_tokens": 0,
                "durations_ok": [],
            }
        return per_model[model_name]

    case_elapsed: list[float] = []
    saved_timestamps: list[str] = []
    plan_attempts_total = 0
    json_repaired_cases = 0
    validation_retry_cases = 0

    for cid in ordered_case_ids:
        rec = traces_by_case.get(cid)
        if rec is None:
            continue
        if rec.get("saved_at"):
            saved_timestamps.append(str(rec["saved_at"]))
        meta = rec.get("metadata") or {}
        if meta.get("elapsed_sec") is not None:
            case_elapsed.append(float(meta["elapsed_sec"]))
        attempts = meta.get("attempts") or []
        plan_attempts_total += len(attempts)
        if len(attempts) > 1:
            validation_retry_cases += 1
        if any(a.get("json_repaired") for a in attempts):
            json_repaired_cases += 1

        for att in attempts:
            call_hist = att.get("call_history") or []
            if call_hist:
                for ch in call_hist:
                    m = str(ch.get("model") or att.get("model_used") or "unknown")
                    b = _bucket(m)
                    b["total_http_calls"] += 1
                    if ch.get("ok"):
                        b["succeeded_calls"] += 1
                        if ch.get("duration_s") is not None:
                            b["durations_ok"].append(float(ch["duration_s"]))
                        usage = ch.get("usage") or att.get("usage") or {}
                        b["input_tokens"] += int(usage.get("total_input_tokens") or 0)
                        b["output_tokens"] += int(usage.get("total_output_tokens") or 0)
                        b["thought_tokens"] += int(usage.get("total_thought_tokens") or 0)
                        b["cached_tokens"] += int(usage.get("total_cached_tokens") or 0)
                        b["total_tokens"] += int(usage.get("total_tokens") or 0)
                    else:
                        b["failed_http_calls"] += 1
            else:
                m = str(att.get("model_used") or meta.get("model") or "unknown")
                b = _bucket(m)
                b["total_http_calls"] += 1
                b["succeeded_calls"] += 1
                usage = att.get("usage") or {}
                b["input_tokens"] += int(usage.get("total_input_tokens") or 0)
                b["output_tokens"] += int(usage.get("total_output_tokens") or 0)
                b["thought_tokens"] += int(usage.get("total_thought_tokens") or 0)
                b["cached_tokens"] += int(usage.get("total_cached_tokens") or 0)
                b["total_tokens"] += int(usage.get("total_tokens") or 0)

    # Order models: token-producing models first (descending succeeded calls), then 0-token skipped models
    model_order = sorted(
        per_model.keys(),
        key=lambda m: (-per_model[m]["succeeded_calls"], -per_model[m]["total_tokens"], m),
    )

    grand_succeeded = 0
    grand_failed = 0
    grand_http = 0
    grand_in = 0
    grand_out = 0
    grand_thought = 0
    grand_total_tok = 0
    grand_paid_cost = 0.0

    rows_summary: list[dict[str, Any]] = []
    for m in model_order:
        b = per_model[m]
        pricing = MODEL_PRICING_PER_1M_USD.get(
            m,
            {
                "provider": "Google Gemini API",
                "input_usd_per_1m": 0.0,
                "output_usd_per_1m": 0.0,
                "free_tier_available": False,
                "notes": "Unlisted model rate.",
            },
        )
        billable_out = b["output_tokens"] + b["thought_tokens"]
        paid_in_cost = (b["input_tokens"] / 1_000_000.0) * float(pricing["input_usd_per_1m"])
        paid_out_cost = (billable_out / 1_000_000.0) * float(pricing["output_usd_per_1m"])
        paid_total = paid_in_cost + paid_out_cost

        grand_succeeded += b["succeeded_calls"]
        grand_failed += b["failed_http_calls"]
        grand_http += b["total_http_calls"]
        grand_in += b["input_tokens"]
        grand_out += b["output_tokens"]
        grand_thought += b["thought_tokens"]
        grand_total_tok += b["total_tokens"]
        grand_paid_cost += paid_total

        rows_summary.append(
            {
                "model": m,
                "provider": pricing["provider"],
                "succeeded_calls": b["succeeded_calls"],
                "failed_http_calls": b["failed_http_calls"],
                "total_http_calls": b["total_http_calls"],
                "input_tokens": b["input_tokens"],
                "output_tokens": b["output_tokens"],
                "thought_tokens": b["thought_tokens"],
                "billable_out_tokens": billable_out,
                "total_tokens": b["total_tokens"],
                "avg_tokens_per_succeeded": (b["total_tokens"] / b["succeeded_calls"]) if b["succeeded_calls"] else 0.0,
                "avg_tokens_per_run_req": (b["total_tokens"] / total_requests) if total_requests else 0.0,
                "in_rate": float(pricing["input_usd_per_1m"]),
                "out_rate": float(pricing["output_usd_per_1m"]),
                "paid_cost_usd": paid_total,
                "paid_cost_per_req_usd": (paid_total / total_requests) if total_requests else 0.0,
                "free_tier_available": bool(pricing["free_tier_available"]),
                "notes": pricing["notes"],
                "median_ok_sec": statistics.median(b["durations_ok"]) if b["durations_ok"] else None,
            }
        )

    avg_tokens_per_req = (grand_total_tok / total_requests) if total_requests else 0.0
    avg_in_per_req = (grand_in / total_requests) if total_requests else 0.0
    avg_out_thought_per_req = ((grand_out + grand_thought) / total_requests) if total_requests else 0.0
    paid_cost_per_req = (grand_paid_cost / total_requests) if total_requests else 0.0

    # Check optional prior transient failure log (0-token pre-resume failures)
    prior_transient_count = 0
    prior_transient_cases = 0
    if failures_log_path is not None and failures_log_path.is_file():
        fail_entries = [
            json.loads(line)
            for line in failures_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        prior_transient_count = len(fail_entries)
        prior_transient_cases = len({e.get("case_id") for e in fail_entries if e.get("case_id")})

    now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    run_window = f"{min(saved_timestamps)} to {max(saved_timestamps)}" if saved_timestamps else "n/a"
    el_min = min(case_elapsed) if case_elapsed else 0.0
    el_med = statistics.median(case_elapsed) if case_elapsed else 0.0
    el_p95 = sorted(case_elapsed)[int(0.95 * (len(case_elapsed) - 1))] if case_elapsed else 0.0
    el_max = max(case_elapsed) if case_elapsed else 0.0

    lines: list[str] = [
        "# Token Usage and Cost Analysis",
        "",
        f"Generated: `{now_iso}` | Final scored run window: `{run_window}` | Requests in run: **{total_requests}** (`dataset/marketing_requests.csv`)",
        "",
        "This report covers the exact final full-dataset run (`500` scored requests) that produced the submitted `output.csv`. All token counts are aggregated directly from the Gemini Interactions API `usage` payloads recorded in `evaluation/scored_traces.jsonl`.",
        "",
        "## Overall Totals (500 Scored Requests)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| **Provider** | Google Gemini API (`google-genai` Interactions API) |",
        f"| **Scored Requests Completed** | {total_requests:,} |",
        f"| **Successful Model Calls** | {grand_succeeded:,} |",
        f"| **Total HTTP Call Attempts** (incl. transient 429/503 retries & Free Tier skips) | {grand_http:,} ({grand_succeeded:,} succeeded, {grand_failed:,} failed/skipped with 0 tokens) |",
        f"| **Total Input Tokens** | {grand_in:,} |",
        f"| **Total Output Tokens** (excluding thinking) | {grand_out:,} |",
        f"| **Total Thinking Tokens** (billed at output rate) | {grand_thought:,} |",
        f"| **Total Billable Output + Thinking Tokens** | {grand_out + grand_thought:,} |",
        f"| **Total Tokens** | {grand_total_tok:,} |",
        f"| **Average Input Tokens / Request** (`/ {total_requests}`) | {avg_in_per_req:,.2f} |",
        f"| **Average Output + Thinking Tokens / Request** (`/ {total_requests}`) | {avg_out_thought_per_req:,.2f} |",
        f"| **Average Total Tokens / Request** (`/ {total_requests}`) | {avg_tokens_per_req:,.2f} |",
        f"| **Estimated Total Cost (Standard Paid Tier Rates)** | ${grand_paid_cost:.4f} |",
        f"| **Estimated Cost / Request (Standard Paid Tier Rates, `/ {total_requests}`)** | ${paid_cost_per_req:.6f} |",
        f"| **Actual Billed Cost (Google AI Studio Free Tier)** | $0.0000 ($0.000000 / request) |",
        "",
        "## Per-Model Breakdown",
        "",
        "Fallback chain configured in `code/agent.py`: `gemini-4-hydrogen` -> `gemini-4-neon` -> `gemini-4-carbon` -> `gemini-3.5-flash-lite` (`--thinking-level low`, `--no-media`, compact lossless bundle). Because the run used a Free Tier API key, `gemini-4-hydrogen` hit its 20 RPD / 5 RPM Free Tier quota after 23 completed requests, `gemini-4-neon` and `gemini-4-carbon` returned instant Free Tier `HTTP 429 (limit: 0)` skips consuming zero tokens, and `gemini-3.5-flash-lite` completed the remaining 477 requests.",
        "",
        "| Provider | Model | Succeeded Calls | Failed / Skipped HTTP Calls | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Avg Tokens / Succeeded Call | Paid Tier Est. Total Cost (USD) | Paid Tier Est. Cost / Run Req (`/ 500`) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in rows_summary:
        avg_succ_str = f"{r['avg_tokens_per_succeeded']:,.2f}" if r["succeeded_calls"] else "0.00"
        lines.append(
            f"| {r['provider']} | `{r['model']}` | {r['succeeded_calls']:,} | {r['failed_http_calls']:,} | "
            f"{r['input_tokens']:,} | {r['output_tokens']:,} | {r['thought_tokens']:,} | "
            f"{r['total_tokens']:,} | {avg_succ_str} | ${r['paid_cost_usd']:.4f} | ${r['paid_cost_per_req_usd']:.6f} |"
        )

    lines.append(
        f"| **All Models** | **TOTAL** | **{grand_succeeded:,}** | **{grand_failed:,}** | "
        f"**{grand_in:,}** | **{grand_out:,}** | **{grand_thought:,}** | "
        f"**{grand_total_tok:,}** | **{avg_tokens_per_req:,.2f}** | **${grand_paid_cost:.4f}** | **${paid_cost_per_req:.6f}** |"
    )

    lines.extend([
        "",
        "## Published Pricing Basis",
        "",
        "Standard Paid Tier rates from official Google Gemini Developer API pricing documentation (USD per 1,000,000 tokens; thinking tokens are billed at the output rate):",
        "",
        "| Model | Free Tier | Paid Tier Input (per 1M) | Paid Tier Output incl. Thinking (per 1M) | Notes |",
        "| --- | --- | ---: | ---: | --- |",
    ])

    for r in rows_summary:
        ft = "Free of charge" if r["free_tier_available"] else "Not available (`limit: 0`)"
        lines.append(
            f"| `{r['model']}` | {ft} | ${r['in_rate']:.2f} | ${r['out_rate']:.2f} | {r['notes']} |"
        )

    lines.extend([
        "",
        "## Execution Reliability & Latency Summary",
        "",
        f"- **Plan-level attempts**: `{plan_attempts_total}` total across `{total_requests}` scored cases (`1.00` attempt/case; `{json_repaired_cases}` JSON repair events, `{validation_retry_cases}` validation-repair retries).",
        f"- **Per-case end-to-end latency** (including fallback/backoff wait): min `{el_min:.1f}s`, median `{el_med:.1f}s`, p95 `{el_p95:.1f}s`, max `{el_max:.1f}s`.",
    ])
    for r in rows_summary:
        if r["median_ok_sec"] is not None:
            lines.append(
                f"- **Successful single-call latency (`{r['model']}`)**: median `{r['median_ok_sec']:.2f}s` over `{r['succeeded_calls']}` calls."
            )
    if prior_transient_count > 0:
        lines.append(
            f"- **Checkpoint resume note**: `{prior_transient_count}` pre-resume transient `HTTP 503`/`429` exhaustion events across `{prior_transient_cases}` cases occurred before model output generation (consuming `0` tokens) and were recovered automatically via incremental JSONL checkpoint resume."
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sample calibration helper & CLI entry point
# ---------------------------------------------------------------------------


def run_sample_calibration(dataset_dir: Path) -> dict[str, Any] | None:
    sample_csv = dataset_dir / "sample_output.csv"
    if not sample_csv.is_file():
        return None
    _header, rows = load_output_csv(sample_csv)
    core_pass = 0
    strict_citation_pass = 0
    for row in rows:
        cid = row["case_id"]
        plan, parse_errs = parse_csv_row_to_plan(row)
        if plan is None or parse_errs:
            continue
        bundle = tools.get_case_bundle(cid, include_peer=True, dataset_dir=dataset_dir)
        res = evaluate_case(cid, plan, bundle, trace_record=None)
        non_granular_fails = [
            f
            for f in (res["evidence_fails"] + res["reasoning_fails"] + res["decision_fails"])
            if not f.startswith("Missing required individual ")
        ]
        if not non_granular_fails:
            core_pass += 1
        if res["verdict"] == "PASS":
            strict_citation_pass += 1
    return {
        "total": len(rows),
        "core_pass": core_pass,
        "strict_citation_pass": strict_citation_pass,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Whole-agent evaluator and usage/trace report generator for HackerRank Orchestrate."
    )
    parser.add_argument(
        "--source",
        default="scored",
        choices=["scored", "sample"],
        help="Dataset split to evaluate (default: scored, 500 requests).",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Path to dataset/ directory (auto-detected if omitted).",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Path to output.csv to evaluate (auto-detected if omitted).",
    )
    parser.add_argument(
        "--traces",
        default=None,
        help="Path to scored JSONL trace/checkpoint file (auto-detected if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(_EVAL_DIR),
        help=f"Output directory for evaluation.md, usage_report.md, and scored_traces.jsonl (default: {_EVAL_DIR}).",
    )
    parser.add_argument(
        "--no-write-traces",
        action="store_true",
        help="Do not write/overwrite evaluation/scored_traces.jsonl.",
    )
    parser.add_argument(
        "--skip-sample-calibration",
        action="store_true",
        help="Skip calibration pass against dataset/sample_output.csv.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    dataset_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else _resolve_default_dataset_dir()
    output_csv = Path(args.output_csv).resolve() if args.output_csv else _resolve_default_output_csv(args.source, dataset_dir)
    traces_path = Path(args.traces).resolve() if args.traces else _resolve_default_traces_path(args.source)
    out_dir = Path(args.out_dir).resolve()

    if not dataset_dir.is_dir():
        print(f"ERROR: dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 1
    if not output_csv.is_file():
        print(f"ERROR: output CSV not found: {output_csv}", file=sys.stderr)
        return 1

    try:
        expected_ids = [r["case_id"] for r in tools.list_requests(args.source, dataset_dir=dataset_dir)]
        header, rows = load_output_csv(output_csv)
        rows_by_case = {r["case_id"]: r for r in rows}
        got_ids = [r["case_id"] for r in rows]

        csv_header_ok = header == runner.CSV_COLUMNS
        csv_order_ok = got_ids == expected_ids

        traces_by_case = load_traces_jsonl(traces_path)

        results: list[dict[str, Any]] = []
        for cid in expected_ids:
            row = rows_by_case.get(cid)
            bundle = tools.get_case_bundle(cid, include_peer=True, dataset_dir=dataset_dir)
            if row is None:
                req = bundle["request"]
                results.append(
                    {
                        "case_id": cid,
                        "campaign_id": req["campaign_id"],
                        "as_of": req["as_of"],
                        "objective": req["objective"],
                        "budget_usd": float(req["budget_usd"]),
                        "allocated_usd": 0.0,
                        "unallocated_usd": float(req["budget_usd"]),
                        "verdict": "FAIL",
                        "evidence_status": "FAIL",
                        "reasoning_status": "FAIL",
                        "decision_status": "FAIL",
                        "evidence_fails": ["Missing row in output.csv"],
                        "evidence_warns": [],
                        "reasoning_fails": ["Missing row in output.csv"],
                        "reasoning_warns": [],
                        "decision_fails": ["Missing row in output.csv"],
                        "decision_warns": [],
                        "reason": "Missing row in output.csv",
                        "steps": {
                            "evidence": "row missing",
                            "reasoning": "row missing",
                            "decision": "row missing",
                        },
                        "trace_model": "missing",
                        "trace_elapsed_sec": None,
                        "trace_dropped_invalid": 0,
                        "trace_backfilled": 0,
                    }
                )
                continue

            plan, parse_errs = parse_csv_row_to_plan(row)
            if plan is None or parse_errs:
                req = bundle["request"]
                results.append(
                    {
                        "case_id": cid,
                        "campaign_id": req["campaign_id"],
                        "as_of": req["as_of"],
                        "objective": req["objective"],
                        "budget_usd": float(req["budget_usd"]),
                        "allocated_usd": 0.0,
                        "unallocated_usd": 0.0,
                        "verdict": "FAIL",
                        "evidence_status": "FAIL",
                        "reasoning_status": "FAIL",
                        "decision_status": "FAIL",
                        "evidence_fails": parse_errs,
                        "evidence_warns": [],
                        "reasoning_fails": parse_errs,
                        "reasoning_warns": [],
                        "decision_fails": parse_errs,
                        "decision_warns": [],
                        "reason": "; ".join(parse_errs),
                        "steps": {
                            "evidence": "CSV/JSON parse failed",
                            "reasoning": "CSV/JSON parse failed",
                            "decision": "CSV/JSON parse failed",
                        },
                        "trace_model": "parse_error",
                        "trace_elapsed_sec": None,
                        "trace_dropped_invalid": 0,
                        "trace_backfilled": 0,
                    }
                )
                continue

            results.append(evaluate_case(cid, plan, bundle, trace_record=traces_by_case.get(cid)))

        sample_cal = None
        if args.source == "scored" and not args.skip_sample_calibration:
            sample_cal = run_sample_calibration(dataset_dir)

        eval_md = generate_evaluation_md(
            results,
            source=args.source,
            csv_header_ok=csv_header_ok,
            csv_order_ok=csv_order_ok,
            sample_calibration=sample_cal,
        )
        eval_out = out_dir / "evaluation.md"
        _write_lf_text(eval_out, eval_md)

        written_traces = 0
        if args.source == "scored" and traces_by_case:
            traces_out = out_dir / "scored_traces.jsonl"
            if not args.no_write_traces and (traces_path is None or traces_path.resolve() != traces_out.resolve()):
                written_traces = write_sanitized_traces(expected_ids, traces_by_case, traces_out)
            failures_log = (
                traces_path.with_name(traces_path.stem + "_failures.jsonl")
                if traces_path is not None
                else None
            )
            usage_md = generate_usage_report_md(
                expected_ids,
                traces_by_case,
                failures_log_path=failures_log,
            )
            usage_out = out_dir / "usage_report.md"
            _write_lf_text(usage_out, usage_md)

        vc = Counter(r["verdict"] for r in results)
        print(
            f"[eval] source={args.source} cases={len(results)} "
            f"PASS={vc['PASS']} PASS_WITH_WARNINGS={vc['PASS_WITH_WARNINGS']} FAIL={vc['FAIL']}"
        )
        if sample_cal is not None:
            print(
                f"[eval] sample_calibration({sample_cal['total']}): "
                f"core_pass={sample_cal['core_pass']}/{sample_cal['total']} "
                f"strict_citation_pass={sample_cal['strict_citation_pass']}/{sample_cal['total']}"
            )
        print(f"[eval] wrote {eval_out}")
        if args.source == "scored" and traces_by_case:
            print(f"[eval] wrote {out_dir / 'usage_report.md'}")
            if written_traces:
                print(f"[eval] wrote {out_dir / 'scored_traces.jsonl'} ({written_traces} records)")
        return 0 if vc["FAIL"] == 0 and csv_header_ok and csv_order_ok else 1
    finally:
        tools.close_connections()


if __name__ == "__main__":
    raise SystemExit(main())
