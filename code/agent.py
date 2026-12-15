"""LLM campaign-planning agent for HackerRank Orchestrate (December 2026).

Fetches a case's strict ``as_of``-filtered evidence bundle via
``tools.get_case_bundle``, attaches relevant creative media inline when
available, sends the bundle and agency decision rules to Gemini via the
``google-genai`` Interactions API with JSON Schema structured output, validates
the resulting plan against deterministic budget/cap/guardrail checks, and
prints valid JSON matching the required output contract.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError

# Allow running both as `python code/agent.py` and as `import code.agent`
_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from tools import DEFAULT_DATASET_DIR, get_case_bundle  # noqa: E402

DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_FALLBACK_MODELS = ("gemini-4-neon", "gemini-4-carbon", "gemini-3.5-flash-lite")
DEPRECATED_MODELS = frozenset({"gemini-4-argon"})
DEPRECATED_MODEL_PREFIXES = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")

DEFAULT_THINKING_LEVEL = "medium"
DEFAULT_TIMEOUT_SEC = 60.0
DEFAULT_TRANSIENT_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE_SEC = 2.0
TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
MAX_INLINE_MEDIA_BYTES = 15 * 1024 * 1024  # 15 MB safety cap for inline request media

OUTPUT_KEYS = (
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

SYSTEM_INSTRUCTION = """You are a senior performance-marketing strategist at a media agency making budget allocation, creative, and A/B testing decisions for a client campaign.

Follow these strict rules without exception:

1. STRICT CUTOFF (`as_of`):
   - Use ONLY evidence available on or before the request's `as_of` date (the bundle is already strictly filtered to `<= as_of`).
   - Treat any report with `status: "pending"` (e.g., `settles_on > as_of`) as UNSETTLED today. Never assume a pending metric will pass, and never allocate today's budget based on an unsettled primary or secondary result.
   - For `ad_limits`, enforce ONLY `effective_ad_limits` (`effective_on <= as_of`). Do NOT spend against `upcoming_ad_limits` (`effective_on > as_of`); you may mention upcoming releases only in rationale/notes when relevant.

2. ELIGIBILITY, BUDGET & FORWARD CAPS:
   - Allocate ONLY to client scopes where `eligible` is `true` (never to `ineligible_scopes` or `peer_scopes`).
   - CRITICAL: `delivery_report.spend_usd` is PAST historical spend from earlier measurement flights. NEVER deduct historical `delivery.spend_usd` from `scope.max_spend_usd` or `ad_limits.max_spend_usd`, and NEVER copy historical `delivery.spend_usd` as your new `allocation_usd` when the binding forward cap is higher.
   - `scope.max_spend_usd` and active `effective_ad_limits.max_spend_usd` are FORWARD additional-spend limits on today's remaining `request.budget_usd`.
   - Total spend allocated to any `scope_id` MUST NOT exceed that scope's `max_spend_usd` (if non-null; if `max_spend_usd == 0`, allocate $0 to that scope).
   - Total spend allocated to any `(ad_variant_id, scope_id)` MUST NOT exceed its active `effective_ad_limit.max_spend_usd` (if present; if `0`, allocate $0 to that ad in that scope).
   - All `allocation_usd` values must be > 0 (omit $0 rows from `allocations_json`).
   - `sum(allocation_usd) + unallocated_budget_usd` MUST equal `request.budget_usd` exactly, with `unallocated_budget_usd >= 0`.
   - Allocate budget greedily up to each selected placement's binding forward cap (`min(remaining_budget, remaining_scope_cap, active_ad_limit)`). Leave funds in `unallocated_budget_usd` ONLY when binding forward caps, zero-cap/ineligible scopes, or an explicit request-level constraint (e.g., negative net value, mutually exclusive full-budget alternatives, worst-case unresolved audit rule, or zero budget) genuinely prevents spending more. `unallocated_budget_usd` is computed from rollout allocations alone (do NOT subtract proposed future test costs from `unallocated_budget_usd`).

3. PRIMARY OBJECTIVE & SECONDARY GUARDRAIL:
   - Every funded `(ad_variant_id, scope_id)` MUST have a confirmed primary outcome AND a confirmed secondary metric that strictly satisfies `secondary_operator` against `secondary_limit_pct` (`meets_limit == true`).
   - Never fund an ad/scope whose OWN secondary metric fails (`meets_limit == false`), is pending (`status == "pending"`), or is unavailable (`status == "unavailable"`).
   - CRITICAL: A `pending` or `failed` secondary metric on ONE ad variant inside a scope does NOT block funding a DIFFERENT confirmed, limit-clearing ad variant in that same scope.
   - Optimize the client's `objective`:
     * `cost_per_outcome`: lower USD per qualifying outcome is better.
     * `max_confirmed_outcomes`: higher confirmed qualifying outcome count is better.
     * `net_value`: higher net contribution per dollar of observed ad spend (`net_value / spend_usd`) is better when ranking across capped scopes, and only fund placements with positive net value (using `outcome_value_usd`, `incentive_cost_usd`, and any signed ad-specific terms in the request or limits).
   - Check `eligible_candidate_summary` and `deterministic_baseline_allocation` to verify which eligible deliveries are confirmed & clearing vs. zero-capped/failed/pending and how much forward cap headroom each placement can absorb. Follow the baseline allocation up to binding forward caps unless an explicit request-specific rule in the question, active ad limits, or outcome reconciliations overrides it.
   - Use the latest visible snapshot per delivery/event/metric (`is_latest_as_of == true`), respecting signed reconciliations and re-opened pending audits.

4. CREATIVES, VIDEO SEGMENTS & A/B COMPARISONS:
   - When `ab_tests` contains a completed comparison visible by `as_of`, include a `status: "analyzed"` entry in `comparisons_json` with the exact `comparison_id` and `arms`, stating what `varied`, what was `held_fixed`, and a precise `finding` covering both arms' primary and secondary metrics, spend/outcome counts, and secondary-limit pass/fail. Only credit an isolated element when nothing else varied.
   - When the request asks for a follow-up test or creative edit — or when video segment engagement, copy, or attached media reveals a strong testable change — include:
     * An entry in `creative_recommendations_json` naming `ad_variant_id` (or `null` for a brand-new creative), `element`, exact `reference` (e.g., timestamp range like `00:03–00:04` from `video_segment_metrics` and exact visual/on-screen text from the attached creative, or exact copy line), `proposed_change`, `reason`, and `source_id`.
     * A `status: "proposed"` entry in `comparisons_json` with `comparison_id: null`, short clear `arms`, `varied`, `held_fixed`, and a concrete `decision_rule` referencing both the primary metric and the secondary limit.
     * If the request or active limit specifies test pricing or a result deadline, also include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and (only when a test deadline is specified) `fits_deadline`.
   - Use peer creatives/deliveries only for inspiration or benchmarking when goal, audience, and measurement window are comparable; never fund peer ads.

5. EVIDENCE CITATIONS & OUTPUT FORMAT:
   - In `decision_metrics_json`, include every candidate ad/placement from the eligible scopes that affects the decision (confirmed winners, rejected limit-failers, and pending candidates). Use `null` for pending/unavailable metric values and `meets_limit`, and `0` for measured zeros.
   - In `evidence_refs_json`, cite EVERY individual supporting record as its own separate entry — do NOT roll multiple reports into a single delivery or A/B test summary:
     * The request `case_id` (budget, objective, `as_of` cutoff, secondary limit).
     * Every eligible `scope_id` (market/region and spend cap).
     * Every active `ad-limit_*` ID on an eligible scope (and any relevant upcoming `ad-limit_*` ID).
     * Every completed `ab-test_*` ID visible by `as_of`.
     * For every evaluated eligible delivery, BOTH its qualifying `outcome-report_*` ID (exact count/status) AND its latest `secondary-report_*` ID (exact numerator/denominator/window_days or pending status with expected `settles_on`).
     * Every `delivery_*` ID supporting a funded placement, a completed A/B test arm, a pending/blocked candidate, or an excluded out-of-scope/peer delivery mentioned in your reasoning.
     * Every `video-segment_*` ID used for creative edits or segment comparisons, and any `ad_*` ID whose copy or visuals informed a recommendation or test.
     * Never invent or cite any record ID absent from the cutoff-filtered bundle.
   - Keep `rationale` concise, direct, and grounded in exact numbers, dates, and limits answering every part of the client's question.
   - Return ONLY valid JSON conforming strictly to the provided JSON Schema."""


# ---------------------------------------------------------------------------
# Pydantic output schema matching dataset/output_json.md & sample_output.csv
# ---------------------------------------------------------------------------


class ScopeRef(BaseModel):
    scope_id: str = Field(description="Scope identifier from case_scopes.sqlite, e.g. 'scope_110'.")


class AllocationItem(BaseModel):
    ad_variant_id: str = Field(description="Funded client ad_id from ads.sqlite, e.g. 'ad_12'.")
    scope: ScopeRef = Field(description="Target eligible scope.")
    allocation_usd: float = Field(description="Allocated budget in USD (> 0).")


class PrimaryMetric(BaseModel):
    name: str = Field(description="Primary objective metric name, e.g. 'cost_per_outcome', 'max_confirmed_outcomes', or 'net_value'.")
    value: Optional[float] = Field(description="Numeric metric value rounded to 2 decimals, or null if pending/unavailable.")
    unit: str = Field(description="Metric unit: 'USD' or 'count'.")
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"] = Field(
        description="Settlement status as of the cutoff date."
    )


class SecondaryMetric(BaseModel):
    name: str = Field(description="Secondary guardrail metric name from the request.")
    value: Optional[float] = Field(description="Rate in percent rounded to 2 decimals, or null if pending/unavailable.")
    unit: str = Field(description="Metric unit, typically 'percent'.")
    numerator: Optional[int] = Field(default=None, description="Optional reviewed numerator count.")
    denominator: Optional[int] = Field(default=None, description="Optional reviewed denominator count.")
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"] = Field(
        description="Settlement status as of the cutoff date."
    )
    operator: Literal["<=", ">=", "<", ">"] = Field(description="Limit operator from the request.")
    limit: float = Field(description="Secondary limit threshold in percent from the request.")
    meets_limit: Optional[bool] = Field(
        description="true if confirmed and satisfies the limit, false if fails, null if pending/unavailable."
    )


class DecisionMetricItem(BaseModel):
    ad_variant_id: str = Field(description="Candidate ad_id evaluated for this decision.")
    scope: ScopeRef = Field(description="Scope evaluated for this ad.")
    spend_usd: Optional[float] = Field(default=None, description="Observed historical spend in USD.")
    qualifying_outcomes: Optional[int] = Field(default=None, description="Observed confirmed qualifying outcome count, or null if pending.")
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: Optional[str] = Field(
        description="Base ad_id to keep/edit, or null for a brand-new creative concept."
    )
    element: str = Field(description="Creative element targeted, e.g. 'video opening', 'primary copy', 'cup count'.")
    reference: Optional[str] = Field(
        default=None,
        description="Exact timestamp range (e.g. '00:03–00:04'), image detail, or copy line supporting the change.",
    )
    proposed_change: str = Field(description="Concrete edit, keep instruction, or creative brief.")
    reason: Optional[str] = Field(default=None, description="Evidence-backed reason for the recommendation.")
    source_id: Optional[str] = Field(
        default=None,
        description="Primary supporting source ID (e.g. 'video-segment_02' or 'ad_13').",
    )


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"] = Field(description="'analyzed' for a completed test, 'proposed' for a recommended future test.")
    comparison_id: Optional[str] = Field(
        description="Recorded comparison_id (e.g. 'ab-test_01') when status='analyzed', or null when status='proposed'."
    )
    arms: list[str] = Field(description="Arm IDs for analyzed tests or short arm labels for proposed tests.")
    varied: list[str] = Field(description="List of elements that differ between arms.")
    held_fixed: list[str] = Field(description="List of factors held constant across arms.")
    finding: Optional[str] = Field(
        default=None,
        description="Required for status='analyzed': results for each arm on primary and secondary metrics and what the test supports.",
    )
    decision_rule: Optional[str] = Field(
        default=None,
        description="Required for status='proposed': primary and secondary result required to switch.",
    )
    estimated_cost_usd: Optional[float] = Field(
        default=None,
        description="Include only when test pricing is specified: total cost of both arms plus one-time fees.",
    )
    available_for_test_usd: Optional[float] = Field(
        default=None,
        description="Include only when test pricing is specified: unallocated rollout budget available for the test.",
    )
    fits_budget: Optional[bool] = Field(
        default=None,
        description="Include only when test pricing is specified: whether available_for_test_usd >= estimated_cost_usd.",
    )
    fits_deadline: Optional[bool] = Field(
        default=None,
        description="Include only when a test result deadline is specified: whether delivery + review can settle in time.",
    )


class EvidenceRefItem(BaseModel):
    source_id: str = Field(
        description=(
            "Single exact record ID from the cutoff-filtered bundle: case_*, scope_*, ad-limit_*, "
            "ab-test_*, outcome-report_*, secondary-report_*, delivery_*, video-segment_*, or ad_*."
        )
    )
    detail: str = Field(description="Concise factual claim supported by this individual record.")


class CampaignPlan(BaseModel):
    allocations_json: list[AllocationItem] = Field(
        description="Funded placements with ad_variant_id, scope.scope_id, and allocation_usd (> 0). Empty list [] if none."
    )
    unallocated_budget_usd: float = Field(
        description="Remaining budget after rollout allocations (budget_usd - sum(allocation_usd))."
    )
    decision_metrics_json: list[DecisionMetricItem] = Field(
        description="Primary and secondary metrics for every candidate ad/placement affecting the decision."
    )
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(
        description="Creative edits/keeps/briefs supported by evidence, or [] if not requested/needed."
    )
    comparisons_json: list[ComparisonItem] = Field(
        description="Analyzed completed A/B comparisons and/or proposed future A/B tests, or []."
    )
    evidence_refs_json: list[EvidenceRefItem] = Field(
        description=(
            "Individual record-level citations (one entry per source_id) covering case_id, eligible scopes, "
            "active ad_limits, completed ab_tests, each evaluated delivery's outcome-report_* and secondary-report_*, "
            "funded/pending/A-B deliveries, and cited video-segment_* or ad_* records."
        )
    )
    rationale: str = Field(
        description="Concise explanation of the allocation, guardrails, pending/blocked options, and next test/edit."
    )


# ---------------------------------------------------------------------------
# Bundle compaction & multimodal media preparation
# ---------------------------------------------------------------------------


def _clean_number(value: float) -> int | float:
    rounded = round(float(value), 2)
    if rounded.is_integer():
        return int(rounded)
    return rounded


def serialize_plan(plan: CampaignPlan) -> dict[str, Any]:
    """Serialize ``CampaignPlan`` to clean JSON-ready dict preserving required nulls."""
    allocations = [
        {
            "ad_variant_id": a.ad_variant_id,
            "scope": {"scope_id": a.scope.scope_id},
            "allocation_usd": _clean_number(a.allocation_usd),
        }
        for a in plan.allocations_json
        if a.allocation_usd > 0
    ]

    decision_metrics: list[dict[str, Any]] = []
    for dm in plan.decision_metrics_json:
        sec_obj: dict[str, Any] = {
            "name": dm.secondary.name,
            "value": round(dm.secondary.value, 2) if dm.secondary.value is not None else None,
            "unit": dm.secondary.unit,
        }
        if dm.secondary.numerator is not None:
            sec_obj["numerator"] = dm.secondary.numerator
        if dm.secondary.denominator is not None:
            sec_obj["denominator"] = dm.secondary.denominator
        sec_obj.update(
            {
                "status": dm.secondary.status,
                "operator": dm.secondary.operator,
                "limit": _clean_number(dm.secondary.limit),
                "meets_limit": dm.secondary.meets_limit,
            }
        )

        entry: dict[str, Any] = {
            "ad_variant_id": dm.ad_variant_id,
            "scope": {"scope_id": dm.scope.scope_id},
        }
        if dm.spend_usd is not None:
            entry["spend_usd"] = round(dm.spend_usd, 2)
        if dm.qualifying_outcomes is not None:
            entry["qualifying_outcomes"] = dm.qualifying_outcomes
        entry["primary"] = {
            "name": dm.primary.name,
            "value": round(dm.primary.value, 2) if dm.primary.value is not None else None,
            "unit": dm.primary.unit,
            "status": dm.primary.status,
        }
        entry["secondary"] = sec_obj
        decision_metrics.append(entry)

    creative_recs: list[dict[str, Any]] = []
    for rec in plan.creative_recommendations_json:
        item: dict[str, Any] = {
            "ad_variant_id": rec.ad_variant_id,
            "element": rec.element,
        }
        if rec.reference is not None:
            item["reference"] = rec.reference
        item["proposed_change"] = rec.proposed_change
        if rec.reason is not None:
            item["reason"] = rec.reason
        if rec.source_id is not None:
            item["source_id"] = rec.source_id
        creative_recs.append(item)

    comparisons: list[dict[str, Any]] = []
    for comp in plan.comparisons_json:
        item = {
            "status": comp.status,
            "comparison_id": comp.comparison_id if comp.status == "analyzed" else None,
            "arms": comp.arms,
            "varied": comp.varied,
            "held_fixed": comp.held_fixed,
        }
        if comp.status == "analyzed" and comp.finding is not None:
            item["finding"] = comp.finding
        if comp.estimated_cost_usd is not None:
            item["estimated_cost_usd"] = _clean_number(comp.estimated_cost_usd)
        if comp.available_for_test_usd is not None:
            item["available_for_test_usd"] = _clean_number(comp.available_for_test_usd)
        if comp.fits_budget is not None:
            item["fits_budget"] = comp.fits_budget
        if comp.fits_deadline is not None:
            item["fits_deadline"] = comp.fits_deadline
        if comp.status == "proposed" and comp.decision_rule is not None:
            item["decision_rule"] = comp.decision_rule
        comparisons.append(item)

    evidence_refs = [
        {"source_id": ref.source_id, "detail": ref.detail}
        for ref in plan.evidence_refs_json
    ]

    return {
        "allocations_json": allocations,
        "unallocated_budget_usd": _clean_number(plan.unallocated_budget_usd),
        "decision_metrics_json": decision_metrics,
        "creative_recommendations_json": creative_recs,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": plan.rationale.strip(),
    }


def _question_mentions_peer(bundle: dict[str, Any]) -> bool:
    question_lower = bundle["request"]["question"].lower()
    if any(kw in question_lower for kw in ("peer", "competitor", "benchmark")):
        return True
    for creative in bundle["creatives"]["peer_creatives"]:
        brand = (creative.get("brand") or "").strip().lower()
        if brand and brand in question_lower:
            return True
    return False


def _compact_outcome_item(rep: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "report_id": rep["report_id"],
        "event": rep["event"],
        "count": rep["count"],
        "status": rep["status"],
        "reported_on": rep["reported_on"],
    }
    if rep.get("settles_on") is not None:
        item["settles_on"] = rep["settles_on"]
    if rep.get("measurement_definition"):
        item["measurement_definition"] = rep["measurement_definition"]
    return item


def _compact_secondary_item(rep: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "report_id": rep["report_id"],
        "metric": rep["metric"],
        "numerator": rep["numerator"],
        "denominator": rep["denominator"],
        "rate_pct": rep["rate_pct"],
        "window_days": rep["window_days"],
        "reported_on": rep["reported_on"],
        "status": rep["status"],
    }
    if rep.get("settles_on") is not None:
        item["settles_on"] = rep["settles_on"]
    if rep.get("meets_limit") is not None:
        item["meets_limit"] = rep["meets_limit"]
    return item


def _compact_delivery_item(deliv: dict[str, Any]) -> dict[str, Any]:
    """Strip scope/ad metadata duplicated across deliveries while preserving every metric & ID."""
    item: dict[str, Any] = {
        "delivery_id": deliv["delivery_id"],
        "scope_id": deliv["scope_id"],
        "scope_eligible": deliv["scope_eligible"],
        "ad_id": deliv["ad_id"],
        "delivery_date": deliv["delivery_date"],
        "spend_usd": deliv["spend_usd"],
        "impressions": deliv["impressions"],
        "clicks": deliv["clicks"],
    }
    if deliv.get("interactions") is not None:
        item["interactions"] = deliv["interactions"]
    if deliv.get("video_starts") is not None:
        item["video_starts"] = deliv["video_starts"]

    q_out = deliv.get("qualifying_outcome_report")
    if q_out is not None:
        item["qualifying_outcome_report"] = _compact_outcome_item(q_out)
    item["qualifying_outcomes"] = deliv.get("qualifying_outcomes")

    funnels = deliv.get("funnel_reports") or []
    if funnels:
        item["funnel_reports"] = [_compact_outcome_item(f) for f in funnels]

    other_outs = deliv.get("other_outcome_reports") or []
    if other_outs:
        item["other_outcome_reports"] = [_compact_outcome_item(o) for o in other_outs]

    pm = deliv["primary_metric"]
    primary_compact: dict[str, Any] = {
        "name": pm["name"],
        "value": pm["value"],
        "unit": pm["unit"],
        "status": pm["status"],
    }
    if pm.get("note"):
        primary_compact["note"] = pm["note"]
    item["primary_metric"] = primary_compact

    sec = deliv["secondary_metric"]
    sec_compact: dict[str, Any] = {
        "report_id": sec["report_id"],
        "name": sec["name"],
        "value": sec["value"],
        "numerator": sec["numerator"],
        "denominator": sec["denominator"],
        "window_days": sec["window_days"],
        "reported_on": sec["reported_on"],
        "status": sec["status"],
        "operator": sec["operator"],
        "limit": sec["limit"],
        "meets_limit": sec["meets_limit"],
    }
    if sec.get("settles_on") is not None:
        sec_compact["settles_on"] = sec["settles_on"]
    item["secondary_metric"] = sec_compact

    # Only include additional secondary reports if there are metrics beyond primary secondary
    extra_secs = [
        _compact_secondary_item(s)
        for s in (deliv.get("all_secondary_reports") or [])
        if s["report_id"] != sec.get("report_id")
    ]
    if extra_secs:
        item["other_secondary_reports"] = extra_secs

    return item


def _compact_scope_item(scope: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in scope.items()
        if k not in ("case_id", "is_peer_scope", "effective_ad_limits", "upcoming_ad_limits")
        and v is not None
    }


_SPECIAL_ALLOCATION_RE = re.compile(
    r"full-budget alternative|at most one|positive net value|signed contribution|"
    r"per qualifying unit|per-order contribution|worst-case|unresolved|adjudicated|"
    r"reconciler|audited rate must be|defer that ad|cannot ship|different assignment|"
    r"delivery blocks|remaining_capacity|hold the rollout",
    re.IGNORECASE,
)


def _has_special_allocation_constraint(bundle: dict[str, Any]) -> bool:
    """Return True if the request has custom valuation/audit/hold rules beyond standard greedy capping."""
    req = bundle["request"]
    question = req.get("question") or ""
    if _SPECIAL_ALLOCATION_RE.search(question):
        return True
    if req["objective"] == "net_value" and (
        req.get("outcome_value_usd") is None or req.get("incentive_cost_usd") is not None
    ):
        return True

    # Multi-delivery arms or multiple deliveries for the same (scope_id, ad_id) require custom pooling checks
    for comp in bundle["ab_tests"].get("comparisons", []):
        if comp.get("has_multi_delivery_arm"):
            return True

    pair_counts: dict[tuple[str, str], int] = {}
    for d in bundle["performance_summary"]["deliveries"]:
        if d.get("scope_eligible"):
            pair = (d["scope_id"], d["ad_id"])
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
            if pair_counts[pair] > 1:
                return True

    # Ad limits expressed purely as unit capacity without max_spend_usd
    for lim in bundle["scopes_and_caps"].get("effective_ad_limits", []):
        if lim.get("max_spend_usd") is None and lim.get("remaining_capacity") is not None:
            return True

    return False


def _build_eligible_candidate_summary(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a deterministic per-eligible-scope summary of clearing vs blocked/failed/pending deliveries."""
    objective = bundle["request"]["objective"]
    eff_limits = {
        (lim["scope_id"], lim["ad_id"]): lim
        for lim in bundle["scopes_and_caps"].get("effective_ad_limits", [])
    }
    delivs_by_scope: dict[str, list[dict[str, Any]]] = {}
    for d in bundle["performance_summary"]["deliveries"]:
        delivs_by_scope.setdefault(d["scope_id"], []).append(d)

    summaries: list[dict[str, Any]] = []
    for scope in bundle["scopes_and_caps"]["eligible_scopes"]:
        sid = scope["scope_id"]
        scope_cap = scope["max_spend_usd"]
        clearing: list[dict[str, Any]] = []
        zero_capped: list[dict[str, Any]] = []
        failed_sec: list[dict[str, Any]] = []
        pending_or_unavail: list[dict[str, Any]] = []

        for d in delivs_by_scope.get(sid, []):
            pm = d["primary_metric"]
            sec = d["secondary_metric"]
            lim = eff_limits.get((sid, d["ad_id"]))
            ad_cap = lim["max_spend_usd"] if lim is not None else None
            caps = [c for c in (scope_cap, ad_cap) if c is not None]
            effective_cap = min(caps) if caps else None

            row: dict[str, Any] = {
                "ad_id": d["ad_id"],
                "delivery_id": d["delivery_id"],
                "historical_spend_usd": d["spend_usd"],
                "primary_value": pm["value"],
                "primary_status": pm["status"],
                "secondary_value": sec["value"],
                "secondary_status": sec["status"],
                "meets_limit": sec["meets_limit"],
                "forward_effective_cap_usd": effective_cap,
            }
            if objective == "net_value" and pm["value"] is not None and d["spend_usd"] > 0:
                row["net_value_per_spend_usd"] = round(float(pm["value"]) / float(d["spend_usd"]), 4)
            if lim is not None:
                row["ad_limit_id"] = lim["limit_id"]
                row["forward_ad_limit_usd"] = ad_cap

            if sec["status"] != "confirmed" or sec["meets_limit"] is None or pm["status"] == "pending":
                pending_or_unavail.append(row)
            elif sec["meets_limit"] is False:
                failed_sec.append(row)
            elif effective_cap is not None and effective_cap <= 0:
                zero_capped.append(row)
            elif objective == "net_value" and pm["value"] is not None and float(pm["value"]) <= 0:
                zero_capped.append(row)
            else:
                clearing.append(row)

        def _rank_key(item: dict[str, Any]) -> tuple[int, float]:
            if objective == "net_value":
                roi = item.get("net_value_per_spend_usd")
                if roi is not None:
                    return (0, -float(roi))
            val = item["primary_value"]
            if val is None:
                return (1, 0.0)
            if objective == "cost_per_outcome":
                return (0, float(val))
            return (0, -float(val))

        clearing.sort(key=_rank_key)
        summaries.append(
            {
                "scope_id": sid,
                "region": scope.get("region") or scope.get("country"),
                "forward_scope_cap_usd": scope_cap,
                "clearing_candidates_ranked": clearing,
                "zero_cap_or_closed": zero_capped,
                "failed_secondary_limit": failed_sec,
                "pending_or_unavailable": pending_or_unavail,
            }
        )

    return summaries


def compute_baseline_allocation(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compute greedy optimal forward-cap allocation across confirmed clearing eligible placements.

    Never deducts historical ``delivery.spend_usd`` from forward scope or ad caps.
    """
    req = bundle["request"]
    budget = float(req["budget_usd"])
    objective = req["objective"]
    summary = _build_eligible_candidate_summary(bundle)

    scope_rem: dict[str, float] = {}
    candidates: list[tuple[str, str, float | None, float | None, float]] = []

    for scope_entry in summary:
        sid = scope_entry["scope_id"]
        scap = scope_entry["forward_scope_cap_usd"]
        scope_rem[sid] = float("inf") if scap is None else float(scap)
        for cand in scope_entry["clearing_candidates_ranked"]:
            if cand["primary_status"] != "confirmed":
                continue
            ad_cap = cand.get("forward_ad_limit_usd")
            ad_cap_num = float("inf") if ad_cap is None else float(ad_cap)
            roi = cand.get("net_value_per_spend_usd")
            candidates.append((sid, cand["ad_id"], cand["primary_value"], roi, ad_cap_num))

    def _global_sort_key(item: tuple[str, str, float | None, float | None, float]) -> tuple[int, float, str, str]:
        sid, aid, pval, roi, _ = item
        if objective == "net_value" and roi is not None:
            return (0, -float(roi), sid, aid)
        if pval is None:
            return (1, 0.0, sid, aid)
        if objective == "cost_per_outcome":
            return (0, float(pval), sid, aid)
        return (0, -float(pval), sid, aid)

    candidates.sort(key=_global_sort_key)

    remaining_budget = budget
    allocations: list[dict[str, Any]] = []
    for sid, aid, _pval, _roi, ad_cap_num in candidates:
        if remaining_budget <= 1e-6:
            break
        take = min(remaining_budget, scope_rem[sid], ad_cap_num)
        if take > 1e-6:
            take_clean = _clean_number(take)
            allocations.append(
                {
                    "ad_variant_id": aid,
                    "scope_id": sid,
                    "allocation_usd": take_clean,
                }
            )
            remaining_budget = round(remaining_budget - float(take_clean), 2)
            if scope_rem[sid] != float("inf"):
                scope_rem[sid] = round(scope_rem[sid] - float(take_clean), 2)

    allocated_total = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
    unallocated = round(max(0.0, budget - allocated_total), 2)

    return {
        "has_special_request_constraint": _has_special_allocation_constraint(bundle),
        "request_budget_usd": _clean_number(budget),
        "max_bookable_usd": _clean_number(allocated_total),
        "expected_unallocated_budget_usd": _clean_number(unallocated),
        "recommended_allocations": allocations,
        "note": (
            "Computed strictly from confirmed, secondary-limit-clearing candidates using forward "
            "scope/ad caps (historical delivery spend is NOT subtracted from forward caps). "
            "Follow these forward-cap amounts unless an explicit request-specific rule overrides them."
        ),
    }


def build_prompt_evidence(
    bundle: dict[str, Any],
    *,
    compact: bool = True,
) -> dict[str, Any]:
    """Build a compact, lossless JSON view of ``get_case_bundle`` for the LLM."""
    include_peer = _question_mentions_peer(bundle)
    delivered_ad_ids = {
        d["ad_id"] for d in bundle["performance_summary"]["deliveries"]
    }

    campaign_creatives = [
        {
            "ad_id": c["ad_id"],
            "brand": c["brand"],
            "ad_source": c["ad_source"],
            "ad_copy": c["ad_copy"],
            "cta": c["cta"],
            "media_type": c["media_type"],
            "media_paths": c["media_paths"],
            "delivered_in_case_scope_ids": c["delivered_in_case_scope_ids"],
        }
        for c in bundle["creatives"]["campaign_creatives"]
        if c["ad_id"] in delivered_ad_ids or not delivered_ad_ids
    ]

    peer_creatives = (
        [
            {
                "ad_id": c["ad_id"],
                "brand": c["brand"],
                "ad_source": c["ad_source"],
                "ad_copy": c["ad_copy"],
                "cta": c["cta"],
                "media_type": c["media_type"],
                "media_paths": c["media_paths"],
                "delivered_in_peer_scope_ids": c["delivered_in_peer_scope_ids"],
            }
            for c in bundle["creatives"]["peer_creatives"]
        ]
        if include_peer
        else []
    )

    ab_summary = []
    for comp in bundle["ab_tests"]["comparisons"]:
        ab_summary.append(
            {
                "comparison_id": comp["comparison_id"],
                "reported_on": comp["reported_on"],
                "has_multi_delivery_arm": comp["has_multi_delivery_arm"],
                "arms": [
                    {
                        "arm_id": a["arm_id"],
                        "delivery_ids": a["delivery_ids"],
                        "ad_ids": a["ad_ids"],
                        "scope_ids": a["scope_ids"],
                        "total_spend_usd": a["total_spend_usd"],
                        "total_impressions": a["total_impressions"],
                        "total_clicks": a["total_clicks"],
                        "assignment_methods": a["assignment_methods"],
                        "changed_elements": a["changed_elements"],
                        "held_fixed_notes": a["held_fixed_notes"],
                    }
                    for a in comp["arms"]
                ],
            }
        )

    scopes_payload = (
        [_compact_scope_item(s) for s in bundle["scopes_and_caps"]["scopes"]]
        if compact
        else bundle["scopes_and_caps"]["scopes"]
    )
    deliveries_payload = (
        [_compact_delivery_item(d) for d in bundle["performance_summary"]["deliveries"]]
        if compact
        else bundle["performance_summary"]["deliveries"]
    )
    superseded_out = [
        _compact_outcome_item(r) if compact else r
        for r in bundle["outcome_reports"]["superseded_reports"]
        if not r["is_peer_delivery"]
    ]
    superseded_sec = [
        _compact_secondary_item(r) if compact else r
        for r in bundle["secondary_reports"]["superseded_reports"]
        if not r["is_peer_delivery"]
    ]

    evidence: dict[str, Any] = {
        "request": bundle["request"],
        "campaign_brief": {
            "campaign_id": bundle["brief"]["campaign_id"],
            "title": bundle["brief"]["title"],
            "brief_path": bundle["brief"]["brief_path"],
            "content": bundle["brief"]["content"],
        },
        "scopes": scopes_payload,
        "eligible_candidate_summary": _build_eligible_candidate_summary(bundle),
        "deterministic_baseline_allocation": compute_baseline_allocation(bundle),
        "effective_ad_limits": bundle["scopes_and_caps"]["effective_ad_limits"],
        "upcoming_ad_limits": bundle["scopes_and_caps"]["upcoming_ad_limits"],
        "deliveries_with_metrics": deliveries_payload,
        "creatives": campaign_creatives,
    }

    if superseded_out or not compact:
        evidence["superseded_outcome_reports"] = superseded_out
    if superseded_sec or not compact:
        evidence["superseded_secondary_reports"] = superseded_sec
    if ab_summary or not compact:
        evidence["ab_tests"] = ab_summary
    if bundle["video_segment_metrics"]["segments"] or not compact:
        evidence["video_segment_metrics"] = bundle["video_segment_metrics"]["segments"]

    if include_peer:
        evidence["peer_scopes"] = (
            [_compact_scope_item(s) for s in bundle["scopes_and_caps"]["peer_scopes"]]
            if compact
            else bundle["scopes_and_caps"]["peer_scopes"]
        )
        evidence["peer_creatives"] = peer_creatives
        evidence["peer_deliveries_with_metrics"] = (
            [_compact_delivery_item(d) for d in bundle["performance_summary"]["peer_deliveries"]]
            if compact
            else bundle["performance_summary"]["peer_deliveries"]
        )

    return evidence


def _guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def build_multimodal_input(
    bundle: dict[str, Any],
    *,
    attach_media: bool = True,
    compact_bundle: bool = True,
    repair_feedback: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct the Interactions API multimodal input list and attached-media manifest."""
    evidence = build_prompt_evidence(bundle, compact=compact_bundle)
    evidence_json = (
        json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
        if compact_bundle
        else json.dumps(evidence, ensure_ascii=False, indent=2)
    )
    prompt_parts = [
        "Analyze the following strictly cutoff-filtered campaign evidence bundle and produce the complete campaign plan JSON.",
        "Every fact, metric, timestamp, and source_id must come strictly from this evidence (and any attached creative media below).",
        "",
        "EVIDENCE BUNDLE (JSON):",
        evidence_json,
    ]
    if repair_feedback:
        prompt_parts.extend(
            [
                "",
                "PREVIOUS ATTEMPT FAILED DETERMINISTIC VALIDATION — FIX ALL ISSUES BELOW:",
                repair_feedback,
            ]
        )

    blocks: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(prompt_parts)}]
    attached_manifest: list[dict[str, Any]] = []

    if not attach_media:
        return blocks, attached_manifest

    delivered_ad_ids = {d["ad_id"] for d in bundle["performance_summary"]["deliveries"]}
    include_peer = _question_mentions_peer(bundle)
    candidate_creatives = list(bundle["creatives"]["campaign_creatives"])
    if include_peer:
        candidate_creatives.extend(bundle["creatives"]["peer_creatives"])

    seen_paths: set[str] = set()
    total_bytes = 0

    for creative in candidate_creatives:
        is_peer = creative["ad_source"] == "peer"
        if not is_peer and creative["ad_id"] not in delivered_ad_ids:
            continue
        for rel_path, abs_path_str in zip(
            creative.get("media_paths", []), creative.get("media_abs_paths", [])
        ):
            if rel_path in seen_paths:
                continue
            file_path = Path(abs_path_str)
            if not file_path.is_file():
                continue
            size = file_path.stat().st_size
            if total_bytes + size > MAX_INLINE_MEDIA_BYTES:
                continue

            mime_type = _guess_mime_type(file_path)
            if mime_type.startswith("video/"):
                block_type = "video"
            elif mime_type.startswith("image/"):
                block_type = "image"
            else:
                continue

            b64_data = base64.b64encode(file_path.read_bytes()).decode("ascii")
            blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"Creative media for ad_id={creative['ad_id']} "
                        f"(brand={creative['brand']}, source={creative['ad_source']}, "
                        f"file={rel_path}). Inspect visual details and exact timestamps from the start of this asset."
                    ),
                }
            )
            blocks.append(
                {
                    "type": block_type,
                    "data": b64_data,
                    "mime_type": mime_type,
                }
            )
            seen_paths.add(rel_path)
            total_bytes += size
            attached_manifest.append(
                {
                    "ad_id": creative["ad_id"],
                    "media_path": rel_path,
                    "mime_type": mime_type,
                    "bytes": size,
                }
            )

    return blocks, attached_manifest


# ---------------------------------------------------------------------------
# Deterministic evidence catalog, citation enrichment, and plan validation
# ---------------------------------------------------------------------------

_SOURCE_ID_RE = re.compile(
    r"\b(?:case|scope|ad-limit|ab-test|outcome-report|secondary-report|video-segment|delivery|ad)_\d+\b"
)


def _fmt_usd(value: float) -> str:
    cleaned = _clean_number(value)
    return f"${cleaned}"


def build_valid_source_catalog(bundle: dict[str, Any]) -> dict[str, str]:
    """Map every cutoff-visible ``source_id`` in ``bundle`` to a concise factual note."""
    catalog: dict[str, str] = {}
    req = bundle["request"]
    case_id = req["case_id"]
    catalog[case_id] = (
        f"Objective: {req['objective']} on {req['success_event']}. "
        f"Budget {_fmt_usd(req['budget_usd'])}, cutoff {bundle['as_of']}, "
        f"secondary limit {req['secondary_metric']} {req['secondary_operator']} "
        f"{_clean_number(req['secondary_limit_pct'])}%."
    )

    scopes_by_id: dict[str, dict[str, Any]] = {}
    for scope in bundle["scopes_and_caps"]["scopes"]:
        sid = scope["scope_id"]
        scopes_by_id[sid] = scope
        place = scope.get("region") or scope.get("country") or sid
        if scope["eligible"]:
            cap_str = (
                f"Spend cap {_fmt_usd(scope['max_spend_usd'])}."
                if scope["max_spend_usd"] is not None
                else "No scope spend cap specified."
            )
            catalog[sid] = f"Eligible placement in {place} ({scope['audience']}). {cap_str}"
        else:
            catalog[sid] = f"Ineligible placement in {place} ({scope['audience']})."

    for scope in bundle["scopes_and_caps"].get("peer_scopes", []):
        sid = scope["scope_id"]
        scopes_by_id[sid] = scope
        place = scope.get("region") or scope.get("country") or sid
        catalog[sid] = f"Peer benchmark scope in {place} ({scope['audience']}); not eligible for client rollout."

    for lim in bundle["scopes_and_caps"].get("all_visible_ad_limits", []):
        lid = lim["limit_id"]
        parts: list[str] = []
        if lim.get("max_spend_usd") is not None:
            parts.append(f"max spend {_fmt_usd(lim['max_spend_usd'])}")
        if lim.get("remaining_capacity") is not None:
            parts.append(f"remaining capacity {lim['remaining_capacity']}")
        cap_desc = ", ".join(parts) if parts else "limit set"
        if lim.get("is_latest_effective"):
            status_label = f"Active cap (effective {lim['effective_on']})"
        elif not lim.get("is_effective_as_of"):
            status_label = f"Scheduled future cap (effective {lim['effective_on']}, not active on {bundle['as_of']})"
        else:
            status_label = f"Earlier superseded cap (effective {lim['effective_on']})"
        catalog[lid] = (
            f"{status_label} for {lim['ad_id']} in {lim['scope_id']}: {cap_desc}. {lim['reason']}"
        )

    for comp in bundle["ab_tests"].get("comparisons", []):
        cid = comp["comparison_id"]
        arm_desc = ", ".join(
            f"{a['arm_id']} ({'/'.join(a['ad_ids'])}, {'/'.join(a['delivery_ids'])})"
            for a in comp["arms"]
        )
        catalog[cid] = (
            f"Completed A/B comparison reported {comp['reported_on']} with arms: {arm_desc}."
        )

    all_delivs = (
        bundle["performance_summary"]["deliveries"]
        + bundle["performance_summary"].get("peer_deliveries", [])
    )
    deliv_by_id: dict[str, dict[str, Any]] = {}
    for deliv in all_delivs:
        did = deliv["delivery_id"]
        deliv_by_id[did] = deliv
        place = deliv.get("region") or deliv.get("country") or deliv["scope_id"]
        peer_prefix = "Peer delivery: " if deliv.get("is_peer_delivery") else ""
        catalog[did] = (
            f"{peer_prefix}{deliv['ad_id']} ran in {place} ({deliv['scope_id']}) on "
            f"{deliv['delivery_date']}: {_fmt_usd(deliv['spend_usd'])} spent, "
            f"{deliv['impressions']:,} impressions, {deliv['clicks']:,} clicks."
        )

    for rep in bundle["outcome_reports"].get("reports", []):
        rid = rep["report_id"]
        deliv = deliv_by_id.get(rep["delivery_id"], {})
        place = deliv.get("region") or deliv.get("country") or rep["scope_id"]
        if rep["status"] == "confirmed":
            detail = (
                f"{place} {rep['event']} report for {rep['ad_id']} ({rep['delivery_id']}): "
                f"{rep['count']} confirmed (reported {rep['reported_on']})."
            )
        elif rep["status"] == "pending":
            detail = (
                f"{place} {rep['event']} report for {rep['ad_id']} ({rep['delivery_id']}): "
                f"pending (expected {rep['settles_on']}, reported {rep['reported_on']})."
            )
        else:
            detail = (
                f"{place} {rep['event']} report for {rep['ad_id']} ({rep['delivery_id']}): "
                f"unavailable (reported {rep['reported_on']})."
            )
        if rep.get("measurement_definition"):
            detail = f"{detail} {rep['measurement_definition']}"
        catalog[rid] = detail

    for rep in bundle["secondary_reports"].get("reports", []):
        rid = rep["report_id"]
        deliv = deliv_by_id.get(rep["delivery_id"], {})
        place = deliv.get("region") or deliv.get("country") or rep["scope_id"]
        if rep["status"] == "confirmed":
            catalog[rid] = (
                f"{rep['metric']} for {rep['ad_id']} in {place} ({rep['delivery_id']}): "
                f"{rep['numerator']} of {rep['denominator']} ({rep['rate_pct']}%) "
                f"over {rep['window_days']} days (reported {rep['reported_on']})."
            )
        elif rep["status"] == "pending":
            denom_str = (
                f" ({rep['denominator']} in review cohort)"
                if rep.get("denominator") is not None
                else ""
            )
            catalog[rid] = (
                f"{rep['metric']} for {rep['ad_id']} in {place} ({rep['delivery_id']}): "
                f"pending{denom_str}, expected {rep['settles_on']} (reported {rep['reported_on']})."
            )
        else:
            catalog[rid] = (
                f"{rep['metric']} for {rep['ad_id']} in {place} ({rep['delivery_id']}): "
                f"unavailable (reported {rep['reported_on']})."
            )

    for seg in bundle["video_segment_metrics"].get("segments", []):
        seg_id = seg["segment_report_id"]
        cta_rate = (
            f" ({seg['cta_clicks_per_100_playbacks']} per 100 playbacks)"
            if seg.get("cta_clicks_per_100_playbacks") is not None
            else ""
        )
        catalog[seg_id] = (
            f"{seg['ad_id']} ({seg['delivery_id']}) segment {seg['timestamp_range']}: "
            f"{seg['playbacks_at_start']:,} starts, {seg['playbacks_at_end']:,} reaching end "
            f"({seg['completion_rate_pct']}%), {seg['cta_clicks']} CTA clicks{cta_rate}."
        )

    for creative in bundle["creatives"].get("creatives", []):
        aid = creative["ad_id"]
        cta_part = f", CTA '{creative['cta']}'" if creative.get("cta") else ""
        copy_text = (creative.get("ad_copy") or "").strip().replace("\n", " ")
        if len(copy_text) > 140:
            copy_text = copy_text[:137] + "..."
        copy_part = f": {copy_text}" if copy_text else "."
        catalog[aid] = (
            f"{creative['brand']} {creative['ad_source']} creative ({creative['media_type']}{cta_part}){copy_part}"
        )

    return catalog


def _extract_mentioned_source_ids(plan: dict[str, Any], valid_ids: set[str]) -> list[str]:
    text_blobs: list[str] = [plan.get("rationale", "")]
    for rec in plan.get("creative_recommendations_json", []):
        for field in ("ad_variant_id", "element", "reference", "proposed_change", "reason", "source_id"):
            val = rec.get(field)
            if isinstance(val, str):
                text_blobs.append(val)
    for comp in plan.get("comparisons_json", []):
        for field in ("comparison_id", "finding", "decision_rule"):
            val = comp.get(field)
            if isinstance(val, str):
                text_blobs.append(val)
        for list_field in ("arms", "varied", "held_fixed"):
            for item in comp.get(list_field, []):
                if isinstance(item, str):
                    text_blobs.append(item)

    found: list[str] = []
    seen: set[str] = set()
    for match in _SOURCE_ID_RE.finditer("\n".join(text_blobs)):
        sid = match.group(0)
        if sid in valid_ids and sid not in seen:
            seen.add(sid)
            found.append(sid)
    return found


def get_required_source_ids(
    plan: dict[str, Any],
    bundle: dict[str, Any],
    catalog: dict[str, str],
) -> list[str]:
    """Return ordered list of cutoff-valid ``source_id``s that must appear in ``evidence_refs_json``."""
    required: list[str] = []
    seen: set[str] = set()

    def _add(sid: str | None) -> None:
        if sid and sid in catalog and sid not in seen:
            seen.add(sid)
            required.append(sid)

    # 1. Request case_id
    _add(bundle["request"]["case_id"])

    # 2. Eligible scopes
    eligible_scope_ids = {s["scope_id"] for s in bundle["scopes_and_caps"]["eligible_scopes"]}
    for scope in bundle["scopes_and_caps"]["eligible_scopes"]:
        _add(scope["scope_id"])

    # 3. Completed A/B tests visible by as_of
    ab_delivery_ids: set[str] = set()
    for comp in bundle["ab_tests"].get("comparisons", []):
        _add(comp["comparison_id"])
        for arm in comp["arms"]:
            ab_delivery_ids.update(arm["delivery_ids"])

    # 4. Active and upcoming ad limits on eligible scopes
    for lim in bundle["scopes_and_caps"].get("effective_ad_limits", []):
        if lim["scope_id"] in eligible_scope_ids:
            _add(lim["limit_id"])
    for lim in bundle["scopes_and_caps"].get("upcoming_ad_limits", []):
        if lim["scope_id"] in eligible_scope_ids:
            _add(lim["limit_id"])

    # 5. Outcome & secondary reports for every eligible or evaluated delivery, plus key deliveries
    funded_pairs = {
        (a["scope"]["scope_id"], a["ad_variant_id"])
        for a in plan.get("allocations_json", [])
    }
    evaluated_pairs = {
        (dm["scope"]["scope_id"], dm["ad_variant_id"])
        for dm in plan.get("decision_metrics_json", [])
    }

    for deliv in bundle["performance_summary"]["deliveries"]:
        pair = (deliv["scope_id"], deliv["ad_id"])
        in_eligible = deliv["scope_id"] in eligible_scope_ids
        if in_eligible or pair in evaluated_pairs:
            q_out = deliv.get("qualifying_outcome_report")
            if q_out is not None:
                _add(q_out["report_id"])
            sec = deliv.get("secondary_metric", {})
            if sec.get("report_id"):
                _add(sec["report_id"])

            is_pending = (
                (q_out is not None and q_out.get("status") == "pending")
                or sec.get("status") == "pending"
            )
            if pair in funded_pairs or deliv["delivery_id"] in ab_delivery_ids or is_pending:
                _add(deliv["delivery_id"])

    # 6. Video segments & creatives backing creative_recommendations_json
    segments = bundle["video_segment_metrics"].get("segments", [])
    for rec in plan.get("creative_recommendations_json", []):
        _add(rec.get("source_id"))
        rec_ad = rec.get("ad_variant_id")
        if rec_ad:
            _add(rec_ad)
        ref_str = rec.get("reference") or ""
        if ref_str:
            norm_ref = ref_str.replace("-", "–")
            for seg in segments:
                if rec_ad and seg["ad_id"] != rec_ad:
                    continue
                if seg["timestamp_range"] in norm_ref or seg["timestamp_range"].replace("–", "-") in ref_str:
                    _add(seg["segment_report_id"])

    # 7. Any other cutoff-valid ID explicitly referenced in rationale/comparisons/recommendations
    for mentioned_id in _extract_mentioned_source_ids(plan, set(catalog.keys())):
        _add(mentioned_id)

    return required


def enrich_evidence_refs(
    plan: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ensure ``evidence_refs_json`` explicitly lists all individual cutoff-valid record IDs.

    Preserves the LLM's richer ``detail`` text for every valid cutoff-visible
    ``source_id``, removes any hallucinated or post-cutoff IDs, deduplicates by
    ``source_id``, and backfills any omitted required individual report, scope,
    limit, delivery, A/B test, segment, or creative IDs directly from ``bundle``.
    """
    catalog = build_valid_source_catalog(bundle)
    llm_refs = plan.get("evidence_refs_json", [])

    llm_details: dict[str, str] = {}
    llm_valid_order: list[str] = []
    dropped_invalid: list[str] = []

    for entry in llm_refs:
        sid = (entry.get("source_id") or "").strip()
        detail = (entry.get("detail") or "").strip()
        if sid not in catalog:
            if sid:
                dropped_invalid.append(sid)
            continue
        if sid not in llm_details:
            llm_details[sid] = detail or catalog[sid]
            llm_valid_order.append(sid)
        elif detail and len(detail) > len(llm_details[sid]):
            llm_details[sid] = detail

    required_ids = get_required_source_ids(plan, bundle, catalog)
    final_ids: list[str] = []
    seen: set[str] = set()
    backfilled_ids: list[str] = []

    for sid in required_ids:
        if sid not in seen:
            seen.add(sid)
            final_ids.append(sid)
            if sid not in llm_details:
                backfilled_ids.append(sid)

    for sid in llm_valid_order:
        if sid not in seen:
            seen.add(sid)
            final_ids.append(sid)

    enriched_refs = [
        {"source_id": sid, "detail": llm_details.get(sid, catalog[sid])}
        for sid in final_ids
    ]

    enriched_plan = dict(plan)
    enriched_plan["evidence_refs_json"] = enriched_refs

    stats = {
        "llm_ref_count": len(llm_refs),
        "dropped_invalid_ids": dropped_invalid,
        "backfilled_ids": backfilled_ids,
        "final_ref_count": len(enriched_refs),
    }
    return enriched_plan, stats


def validate_plan(plan: dict[str, Any], bundle: dict[str, Any]) -> list[str]:
    """Validate serialized plan against hard budget, eligibility, cap, guardrail, and citation rules."""
    errors: list[str] = []

    for key in OUTPUT_KEYS:
        if key not in plan:
            errors.append(f"Missing required key: {key}")
    if errors:
        return errors

    request = bundle["request"]
    budget = float(request["budget_usd"])
    allocations = plan["allocations_json"]
    unallocated = float(plan["unallocated_budget_usd"])

    if unallocated < -1e-6:
        errors.append(f"unallocated_budget_usd must be >= 0, got {unallocated}")

    scopes_by_id = {s["scope_id"]: s for s in bundle["scopes_and_caps"]["scopes"]}
    eff_limits = {
        (lim["scope_id"], lim["ad_id"]): lim
        for lim in bundle["scopes_and_caps"]["effective_ad_limits"]
    }
    delivs_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in bundle["performance_summary"]["deliveries"]:
        delivs_by_pair.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    total_allocated = 0.0
    spend_by_scope: dict[str, float] = {}
    spend_by_pair: dict[tuple[str, str], float] = {}

    for alloc in allocations:
        ad_id = alloc["ad_variant_id"]
        scope_id = alloc["scope"]["scope_id"]
        amt = float(alloc["allocation_usd"])
        if amt < 0:
            errors.append(f"Negative allocation {amt} for ({ad_id}, {scope_id})")
        total_allocated += amt
        spend_by_scope[scope_id] = spend_by_scope.get(scope_id, 0.0) + amt
        pair = (scope_id, ad_id)
        spend_by_pair[pair] = spend_by_pair.get(pair, 0.0) + amt

        scope = scopes_by_id.get(scope_id)
        if scope is None:
            errors.append(f"Allocated to unknown or non-client scope_id={scope_id}")
        elif not scope["eligible"]:
            errors.append(f"Allocated to ineligible scope_id={scope_id}")

        pair_delivs = delivs_by_pair.get(pair, [])
        if not pair_delivs:
            errors.append(f"Allocated to ({ad_id}, {scope_id}) which has no cutoff-visible delivery")
        else:
            if len(pair_delivs) == 1:
                d = pair_delivs[0]
                sec = d["secondary_metric"]
                if sec["status"] != "confirmed" or sec["meets_limit"] is not True:
                    errors.append(
                        f"Allocated to ({ad_id}, {scope_id}) whose secondary metric "
                        f"status={sec['status']}, meets_limit={sec['meets_limit']}"
                    )

    if abs((total_allocated + unallocated) - budget) > 0.01:
        errors.append(
            f"Budget mismatch: allocated ({total_allocated:.2f}) + unallocated ({unallocated:.2f}) "
            f"!= request budget ({budget:.2f})"
        )

    for scope_id, spent in spend_by_scope.items():
        scope = scopes_by_id.get(scope_id)
        if scope is not None and scope["max_spend_usd"] is not None:
            if spent > float(scope["max_spend_usd"]) + 0.01:
                errors.append(
                    f"Scope {scope_id} allocation ({spent:.2f}) exceeds scope cap ({scope['max_spend_usd']})"
                )

    for (scope_id, ad_id), spent in spend_by_pair.items():
        lim = eff_limits.get((scope_id, ad_id))
        if lim is not None and lim["max_spend_usd"] is not None:
            if spent > float(lim["max_spend_usd"]) + 0.01:
                errors.append(
                    f"Ad limit violation: ({ad_id}, {scope_id}) allocation ({spent:.2f}) "
                    f"exceeds active {lim['limit_id']} cap ({lim['max_spend_usd']})"
                )

    # Under-allocation check for standard forward-cap cases (no custom valuation/audit overrides)
    if not _has_special_allocation_constraint(bundle):
        baseline = compute_baseline_allocation(bundle)
        max_bookable = float(baseline["max_bookable_usd"])
        if max_bookable > 0.01 and total_allocated + 0.01 < max_bookable:
            # Identify specific unused headroom across confirmed clearing placements
            headroom_notes: list[str] = []
            for scope_entry in _build_eligible_candidate_summary(bundle):
                sid = scope_entry["scope_id"]
                scap = scope_entry["forward_scope_cap_usd"]
                scope_left = (
                    float("inf")
                    if scap is None
                    else max(0.0, float(scap) - spend_by_scope.get(sid, 0.0))
                )
                if scope_left <= 0.01:
                    continue
                for cand in scope_entry["clearing_candidates_ranked"]:
                    if cand["primary_status"] != "confirmed":
                        continue
                    aid = cand["ad_id"]
                    acap = cand.get("forward_ad_limit_usd")
                    ad_left = (
                        float("inf")
                        if acap is None
                        else max(0.0, float(acap) - spend_by_pair.get((sid, aid), 0.0))
                    )
                    usable = min(unallocated, scope_left, ad_left)
                    if usable > 0.01:
                        headroom_notes.append(
                            f"({aid}, {sid}) can absorb ${_clean_number(usable)} more "
                            f"(forward cap={cand['forward_effective_cap_usd']})"
                        )
            errors.append(
                f"Under-allocation: allocated ${_clean_number(total_allocated)} of "
                f"${_clean_number(budget)} leaving ${_clean_number(unallocated)} unallocated, "
                f"but ${_clean_number(max_bookable)} is bookable across confirmed, limit-clearing "
                f"eligible placements (baseline={baseline['recommended_allocations']}). "
                f"Do not deduct historical delivery spend from forward caps and do not let pending/failed "
                f"metrics on other ads block confirmed clearing ads. Unused headroom: "
                f"{'; '.join(headroom_notes[:4])}"
            )

    # Citation integrity & completeness checks
    catalog = build_valid_source_catalog(bundle)
    cited_ids: set[str] = set()
    for ref in plan.get("evidence_refs_json", []):
        sid = (ref.get("source_id") or "").strip()
        detail = (ref.get("detail") or "").strip()
        if sid not in catalog:
            errors.append(f"Invalid or post-cutoff evidence_refs_json source_id={sid!r}")
        elif sid in cited_ids:
            errors.append(f"Duplicate evidence_refs_json source_id={sid!r}")
        else:
            cited_ids.add(sid)
        if not detail:
            errors.append(f"Empty detail for evidence_refs_json source_id={sid!r}")

    required_ids = get_required_source_ids(plan, bundle, catalog)
    missing_refs = [sid for sid in required_ids if sid not in cited_ids]
    if missing_refs:
        errors.append(f"Missing required individual evidence_refs_json IDs: {missing_refs}")

    return errors


# ---------------------------------------------------------------------------
# Malformed JSON cleaning, repair, and structured parsing
# ---------------------------------------------------------------------------


class PlanParseError(RuntimeError):
    """Raised when LLM output cannot be parsed into a valid CampaignPlan after repair and retries."""

    def __init__(self, message: str, *, case_id: str, attempts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.case_id = case_id
        self.attempts = attempts


def _extract_json_object_slice(text: str) -> str:
    """Strip markdown fences and extract the outermost balanced ``{...}`` object."""
    stripped = text.strip()

    # Strip leading/trailing markdown code fences if present
    fence_match = re.search(r"```(?:json|JSON)?\s*\n(.*?)```", stripped, flags=re.DOTALL)
    if fence_match:
        stripped = fence_match.group(1).strip()

    start = stripped.find("{")
    if start == -1:
        return stripped

    depth = 0
    in_string = False
    quote_char = ""
    escape = False
    end = -1

    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote_char:
                in_string = False
            continue

        if ch in ('"', "'"):
            in_string = True
            quote_char = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break

    if end != -1:
        return stripped[start : end + 1]
    return stripped[start:]


def repair_json_text(raw_text: str) -> str:
    """Deterministically clean common LLM JSON syntax errors without corrupting string literals.

    Handles:
    - Markdown code fences and surrounding prose
    - Raw unescaped control characters (newline, CR, tab) inside double-quoted strings
    - Single-quoted JSON keys/strings outside double-quoted strings
    - Structural smart quotes outside ASCII double-quoted strings
    - JS-style ``//`` and ``/* ... */`` comments outside strings
    - Unquoted object keys (e.g., ``{scope_id: "scope_29"}``)
    - Trailing commas before ``}`` or ``]``
    - Bare Python literals ``True``, ``False``, ``None`` outside strings
    """
    text = _extract_json_object_slice(raw_text)

    # Pass 1: String-aware scan to strip comments, escape raw control chars in strings,
    # convert single-quoted tokens and structural smart quotes to standard JSON strings.
    out: list[str] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]

        # Standard double-quoted string: preserve contents, escape raw control chars
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 < n:
                        out.append(c)
                        out.append(text[i + 1])
                        i += 2
                        continue
                    out.append("\\\\")
                    i += 1
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    break
                if c == "\n":
                    out.append("\\n")
                elif c == "\r":
                    out.append("\\r")
                elif c == "\t":
                    out.append("\\t")
                else:
                    out.append(c)
                i += 1
            continue

        # Structural smart double quotes outside a string
        if ch in ("\u201c", "\u201d"):
            out.append('"')
            i += 1
            while i < n:
                c = text[i]
                if c in ("\u201d", '"'):
                    out.append('"')
                    i += 1
                    break
                if c == "\n":
                    out.append("\\n")
                elif c == "\r":
                    out.append("\\r")
                elif c == "\t":
                    out.append("\\t")
                else:
                    out.append(c)
                i += 1
            continue

        # Single-quoted string outside double quotes -> convert to double-quoted JSON string
        if ch == "'":
            out.append('"')
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 < n:
                        nxt = text[i + 1]
                        if nxt == "'":
                            out.append("'")
                        elif nxt == '"':
                            out.append('\\"')
                        else:
                            out.append(c)
                            out.append(nxt)
                        i += 2
                        continue
                    out.append("\\\\")
                    i += 1
                    continue
                if c == "'":
                    out.append('"')
                    i += 1
                    break
                if c == '"':
                    out.append('\\"')
                elif c == "\n":
                    out.append("\\n")
                elif c == "\r":
                    out.append("\\r")
                elif c == "\t":
                    out.append("\\t")
                else:
                    out.append(c)
                i += 1
            continue

        # Line comment // ...
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i = min(i + 2, n)
            continue

        out.append(ch)
        i += 1

    cleaned = "".join(out)

    # Pass 2: Token-safe fixes OUTSIDE double-quoted strings only:
    # quote unquoted object keys, strip trailing commas, normalize True/False/None.
    parts: list[str] = []
    pos = 0
    str_re = re.compile(r'"(?:\\.|[^"\\])*"')

    def _fix_non_string_chunk(chunk: str) -> str:
        # Quote unquoted keys right after '{' or ',' (e.g. `{scope_id:` or `, ad_variant_id:`)
        chunk = re.sub(
            r'([\{,]\s*)([A-Za-z_][A-Za-z0-9_\-]*)(\s*:)',
            r'\1"\2"\3',
            chunk,
        )
        # Normalize Python literals outside strings
        chunk = re.sub(r"\bTrue\b", "true", chunk)
        chunk = re.sub(r"\bFalse\b", "false", chunk)
        chunk = re.sub(r"\bNone\b", "null", chunk)
        # Remove trailing commas before closing '}' or ']'
        chunk = re.sub(r",(\s*[\}\]])", r"\1", chunk)
        return chunk

    for match in str_re.finditer(cleaned):
        if match.start() > pos:
            parts.append(_fix_non_string_chunk(cleaned[pos : match.start()]))
        parts.append(match.group(0))
        pos = match.end()
    if pos < len(cleaned):
        parts.append(_fix_non_string_chunk(cleaned[pos:]))

    result = "".join(parts)
    # Catch trailing commas that immediately follow a string token (e.g. `"abc", }`)
    # by running a string-preserving trailing-comma sweep across segment boundaries.
    final_parts: list[str] = []
    tokens = list(str_re.finditer(result))
    if not tokens:
        return re.sub(r",(\s*[\}\]])", r"\1", result).strip()

    cursor = 0
    for match in tokens:
        if match.start() > cursor:
            seg = re.sub(r",(\s*[\}\]])", r"\1", result[cursor : match.start()])
            final_parts.append(seg)
        final_parts.append(match.group(0))
        cursor = match.end()
    if cursor < len(result):
        final_parts.append(re.sub(r",(\s*[\}\]])", r"\1", result[cursor:]))

    return "".join(final_parts).strip()


def _format_parse_error_feedback(exc: Exception) -> str:
    """Format a concise, actionable JSON/schema repair instruction for an LLM retry."""
    if isinstance(exc, ValidationError):
        lines = [
            "Your previous response failed JSON/schema validation for CampaignPlan:",
        ]
        for err in exc.errors()[:10]:
            loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
            lines.append(f"- {loc}: {err.get('msg')} (type={err.get('type')})")
        lines.append(
            "Return ONLY a single valid RFC 8259 JSON object matching the exact schema, "
            "with all 7 required top-level keys, double-quoted keys and strings, no trailing commas, "
            "no comments, and no markdown code fences."
        )
        return "\n".join(lines)

    if isinstance(exc, json.JSONDecodeError):
        return (
            f"Your previous response was malformed JSON ({exc.msg} at line {exc.lineno}, column {exc.colno}). "
            "Return ONLY a single valid RFC 8259 JSON object matching the exact schema, "
            "with double-quoted keys and strings, no trailing commas, no comments, and no markdown code fences."
        )

    return (
        f"Your previous response could not be parsed ({exc}). "
        "Return ONLY a single valid RFC 8259 JSON object matching the exact schema."
    )


def parse_campaign_plan(raw_text: str) -> tuple[CampaignPlan, bool]:
    """Parse ``raw_text`` into ``CampaignPlan``, repairing common JSON glitches if needed.

    Returns ``(parsed_plan, was_repaired)``. Raises ``json.JSONDecodeError`` or
    ``pydantic.ValidationError`` if the text remains invalid after deterministic repair.
    """
    try:
        return CampaignPlan.model_validate_json(raw_text), False
    except (json.JSONDecodeError, ValidationError):
        repaired = repair_json_text(raw_text)
        data = json.loads(repaired)
        return CampaignPlan.model_validate(data), True


# ---------------------------------------------------------------------------
# Gemini Interactions API execution
# ---------------------------------------------------------------------------


def _extract_usage(interaction: Any) -> dict[str, Any]:
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    if isinstance(usage, dict):
        return dict(usage)
    return {
        k: getattr(usage, k)
        for k in ("total_input_tokens", "total_output_tokens", "total_tokens", "total_thought_tokens")
        if getattr(usage, k, None) is not None
    }


def _log_progress(
    t0: float,
    message: str,
    *,
    enabled: bool = True,
    stream: Any = None,
) -> None:
    if not enabled:
        return
    target = stream if stream is not None else sys.stderr
    elapsed = time.monotonic() - t0
    print(f"[t+{elapsed:.1f}s] {message}", file=target, flush=True)


def _is_deprecated_model(model_name: str) -> bool:
    norm = model_name.strip().lower()
    if norm in DEPRECATED_MODELS:
        return True
    return any(norm.startswith(prefix) for prefix in DEPRECATED_MODEL_PREFIXES)


def resolve_model_chain(
    primary_model: str | None = None,
    fallback_models: Sequence[str] | str | None = None,
    *,
    t0: float | None = None,
    log_progress: bool = True,
) -> list[str]:
    """Resolve an ordered, deduplicated list of non-deprecated Gemini models.

    Any deprecated model (such as ``gemini-4-argon`` or legacy ``gemini-2.5-*`` /
    ``gemini-2.0-*`` / ``gemini-1.5-*``) is skipped or replaced with
    ``DEFAULT_MODEL`` (``gemini-4-hydrogen``).
    """
    raw_primary = (primary_model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    if _is_deprecated_model(raw_primary):
        if t0 is not None:
            _log_progress(
                t0,
                f"substituting deprecated model={raw_primary} with {DEFAULT_MODEL}",
                enabled=log_progress,
            )
        raw_primary = DEFAULT_MODEL

    raw_fallbacks: list[str] = []
    if fallback_models is None:
        env_fb = os.environ.get("GEMINI_FALLBACK_MODEL")
        if env_fb is None:
            raw_fallbacks = list(DEFAULT_FALLBACK_MODELS)
        elif env_fb.strip().lower() in ("", "none", "off", "false"):
            raw_fallbacks = []
        else:
            raw_fallbacks = [m.strip() for m in env_fb.split(",") if m.strip()]
    elif isinstance(fallback_models, str):
        if fallback_models.strip().lower() not in ("", "none", "off", "false"):
            raw_fallbacks = [m.strip() for m in fallback_models.split(",") if m.strip()]
    else:
        raw_fallbacks = [m.strip() for m in fallback_models if m and m.strip()]

    chain: list[str] = [raw_primary]
    for fb in raw_fallbacks:
        if _is_deprecated_model(fb):
            if t0 is not None:
                _log_progress(
                    t0,
                    f"skipping deprecated fallback model={fb}",
                    enabled=log_progress,
                )
            continue
        if fb not in chain:
            chain.append(fb)
    return chain


def _extract_http_status(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = getattr(resp, "status_code", None)
        if isinstance(val, int):
            return val
    return None


def _is_zero_quota_error(exc: BaseException) -> bool:
    """Return True when HTTP 429 explicitly reports a zero quota limit on the active tier."""
    return _extract_http_status(exc) == 429 and "limit: 0" in str(exc).lower()


def is_transient_error(exc: BaseException) -> tuple[bool, str]:
    """Return ``(is_transient, reason)`` for HTTP 408/429/5xx, timeout, and network drop errors."""
    status = _extract_http_status(exc)
    if status is not None:
        if status in TRANSIENT_HTTP_STATUS_CODES:
            return True, f"HTTP {status}"
        return False, f"HTTP {status}"

    cls_name = type(exc).__name__
    msg_lower = str(exc).lower()
    if (
        isinstance(exc, TimeoutError)
        or "timeout" in cls_name.lower()
        or "timed out" in msg_lower
        or "timeout" in msg_lower
    ):
        return True, cls_name

    if cls_name in (
        "APIConnectionError",
        "ConnectError",
        "ReadError",
        "WriteError",
        "RemoteProtocolError",
        "PoolTimeout",
    ) or isinstance(exc, ConnectionError):
        return True, cls_name

    return False, cls_name


def _create_genai_client(
    api_key: str | None = None,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> genai.Client:
    load_dotenv()
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your "
            "environment or a local .env file before running code/agent.py."
        )
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
    timeout_ms = max(1000, int(timeout_sec * 1000))
    # Set both per-request timeout_ms and underlying httpx client timeout, and disable
    # the SDK's hidden 5-attempt retry loop so our transient retry helper controls backoff & fallbacks.
    http_options = genai_types.HttpOptions(
        timeout=timeout_ms,
        client_args={"timeout": float(timeout_sec)},
        retry_options=genai_types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=resolved_key, http_options=http_options)


def _call_interaction_with_retry(
    client: genai.Client,
    *,
    models: Sequence[str],
    system_instruction: str,
    input_blocks: list[dict[str, Any]],
    response_format: dict[str, Any],
    generation_config: dict[str, Any],
    timeout_sec: float,
    max_transient_attempts: int = DEFAULT_TRANSIENT_ATTEMPTS,
    backoff_base_sec: float = DEFAULT_BACKOFF_BASE_SEC,
    t0: float,
    log_progress: bool = True,
    plan_attempt_label: str = "",
    attached_media_count: int = 0,
    text_chars: int = 0,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> tuple[Any, str, list[dict[str, Any]]]:
    """Call ``client.interactions.create`` with explicit timeout, transient retries, and model fallback."""
    if not models:
        raise ValueError("models must contain at least one model name")
    if max_transient_attempts < 1:
        raise ValueError(f"max_transient_attempts must be >= 1, got {max_transient_attempts}")

    rng_jitter = jitter_fn or (lambda: random.uniform(0.0, 0.5))
    call_history: list[dict[str, Any]] = []
    last_exc: Exception | None = None
    thinking_label = generation_config.get("thinking_level", "default")
    prefix = f"{plan_attempt_label} " if plan_attempt_label else ""

    for model_idx, current_model in enumerate(models):
        if model_idx > 0:
            _log_progress(
                t0,
                f"{prefix}switching to fallback model={current_model}",
                enabled=log_progress,
            )

        for t_attempt in range(1, max_transient_attempts + 1):
            call_start = time.monotonic()
            _log_progress(
                t0,
                (
                    f"{prefix}calling model={current_model} attempt {t_attempt}/{max_transient_attempts} "
                    f"(timeout={timeout_sec:.0f}s, thinking={thinking_label}, "
                    f"media={attached_media_count}, text_chars={text_chars})"
                ),
                enabled=log_progress,
            )
            try:
                interaction = client.interactions.create(
                    model=current_model,
                    system_instruction=system_instruction,
                    input=input_blocks,
                    response_format=response_format,
                    generation_config=generation_config,
                    store=False,
                    timeout=float(timeout_sec),
                )
                duration_s = round(time.monotonic() - call_start, 2)
                usage = _extract_usage(interaction)
                tokens = usage.get("total_tokens")
                call_history.append(
                    {
                        "model": current_model,
                        "transient_attempt": t_attempt,
                        "ok": True,
                        "duration_s": duration_s,
                        "interaction_id": getattr(interaction, "id", None),
                        "usage": usage,
                    }
                )
                _log_progress(
                    t0,
                    (
                        f"{prefix}response received (model={current_model}, "
                        f"call_s={duration_s:.1f}s, total_tokens={tokens}, "
                        f"interaction_id={getattr(interaction, 'id', None)})"
                    ),
                    enabled=log_progress,
                )
                return interaction, current_model, call_history
            except Exception as exc:
                duration_s = round(time.monotonic() - call_start, 2)
                transient, reason = is_transient_error(exc)
                call_history.append(
                    {
                        "model": current_model,
                        "transient_attempt": t_attempt,
                        "ok": False,
                        "duration_s": duration_s,
                        "transient": transient,
                        "error_type": type(exc).__name__,
                        "reason": reason,
                        "error": str(exc)[:300],
                    }
                )
                last_exc = exc

                if not transient:
                    _log_progress(
                        t0,
                        f"{prefix}non-transient error on model={current_model} ({reason}): {str(exc)[:180]}",
                        enabled=log_progress,
                    )
                    raise

                if _is_zero_quota_error(exc):
                    _log_progress(
                        t0,
                        (
                            f"{prefix}model={current_model} has zero quota on current API tier "
                            f"(HTTP 429 limit: 0); skipping remaining retries for this model"
                        ),
                        enabled=log_progress,
                    )
                    break

                has_more_attempts = t_attempt < max_transient_attempts
                has_fallback = model_idx + 1 < len(models)
                if has_more_attempts:
                    delay = backoff_base_sec * (2 ** (t_attempt - 1)) + float(rng_jitter())
                    _log_progress(
                        t0,
                        (
                            f"{prefix}transient error on model={current_model} "
                            f"({reason}: {str(exc)[:120]}); retrying in {delay:.1f}s"
                        ),
                        enabled=log_progress,
                    )
                    sleep_fn(delay)
                elif has_fallback:
                    delay = min(backoff_base_sec * (2 ** (t_attempt - 1)), 8.0) + float(rng_jitter())
                    _log_progress(
                        t0,
                        (
                            f"{prefix}model={current_model} exhausted {max_transient_attempts} transient "
                            f"attempts ({reason}); waiting {delay:.1f}s before fallback"
                        ),
                        enabled=log_progress,
                    )
                    sleep_fn(delay)
                else:
                    _log_progress(
                        t0,
                        (
                            f"{prefix}model={current_model} exhausted {max_transient_attempts} transient "
                            f"attempts ({reason}) with no remaining fallbacks"
                        ),
                        enabled=log_progress,
                    )

    assert last_exc is not None
    raise RuntimeError(
        f"All models {list(models)} failed after transient retries: "
        f"{type(last_exc).__name__}: {last_exc}"
    ) from last_exc


def run_case(
    case_id: str = "case_01",
    *,
    model: str | None = None,
    fallback_models: Sequence[str] | str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    attach_media: bool = True,
    compact_bundle: bool = True,
    timeout_sec: float | None = None,
    max_transient_attempts: int = DEFAULT_TRANSIENT_ATTEMPTS,
    max_retries: int = 2,
    log_progress: bool = True,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    api_key: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the LLM campaign-planning agent on ``case_id``.

    Returns ``(plan_dict, metadata_dict)``, where ``plan_dict`` contains the 7
    required output contract keys and ``metadata_dict`` captures model, token
    usage, timing, attached media, and deterministic validation results.
    """
    t0 = time.monotonic()
    bundle = get_case_bundle(case_id, include_peer=True, dataset_dir=dataset_dir)
    _log_progress(
        t0,
        (
            f"bundle built (case_id={case_id}, as_of={bundle['as_of']}, "
            f"deliveries={len(bundle['performance_summary']['deliveries'])})"
        ),
        enabled=log_progress,
    )

    resolved_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else float(os.environ.get("GEMINI_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
    )
    model_chain = resolve_model_chain(
        model, fallback_models, t0=t0, log_progress=log_progress
    )
    client = _create_genai_client(api_key=api_key, timeout_sec=resolved_timeout)
    response_schema = CampaignPlan.model_json_schema()

    repair_feedback: str | None = None
    attempts_meta: list[dict[str, Any]] = []
    final_plan: dict[str, Any] | None = None
    validation_errors: list[str] = []
    last_parse_error: str | None = None
    last_model_used = model_chain[0]

    total_plan_attempts = max_retries + 1
    for attempt in range(1, total_plan_attempts + 1):
        input_blocks, attached_media = build_multimodal_input(
            bundle,
            attach_media=attach_media,
            compact_bundle=compact_bundle,
            repair_feedback=repair_feedback,
        )
        text_chars = sum(len(b.get("text", "")) for b in input_blocks if b["type"] == "text")
        plan_label = f"plan {attempt}/{total_plan_attempts}" if attempt > 1 else ""

        interaction, model_used, call_history = _call_interaction_with_retry(
            client,
            models=model_chain,
            system_instruction=SYSTEM_INSTRUCTION,
            input_blocks=input_blocks,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": response_schema,
            },
            generation_config={"thinking_level": thinking_level},
            timeout_sec=resolved_timeout,
            max_transient_attempts=max_transient_attempts,
            t0=t0,
            log_progress=log_progress,
            plan_attempt_label=plan_label,
            attached_media_count=len(attached_media),
            text_chars=text_chars,
            sleep_fn=sleep_fn,
        )
        last_model_used = model_used
        raw_text = interaction.output_text
        if not raw_text:
            last_parse_error = (
                f"Gemini returned empty output_text for {case_id} "
                f"(status={getattr(interaction, 'status', None)})"
            )
            _log_progress(t0, f"parse error: {last_parse_error}", enabled=log_progress)
            attempts_meta.append(
                {
                    "attempt": attempt,
                    "model_used": model_used,
                    "interaction_id": getattr(interaction, "id", None),
                    "status": getattr(interaction, "status", None),
                    "usage": _extract_usage(interaction),
                    "call_history": call_history,
                    "attached_media": attached_media,
                    "json_repaired": False,
                    "parse_error": last_parse_error,
                    "validation_errors": [],
                }
            )
            repair_feedback = (
                "Your previous response was empty. Return ONLY a single valid RFC 8259 JSON "
                "object matching the exact CampaignPlan schema with all 7 required top-level keys."
            )
            continue

        try:
            parsed, json_repaired = parse_campaign_plan(raw_text)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_parse_error = f"{type(exc).__name__}: {exc}"
            _log_progress(
                t0,
                f"parse/schema error ({type(exc).__name__}); scheduling repair retry",
                enabled=log_progress,
            )
            attempts_meta.append(
                {
                    "attempt": attempt,
                    "model_used": model_used,
                    "interaction_id": getattr(interaction, "id", None),
                    "status": getattr(interaction, "status", None),
                    "usage": _extract_usage(interaction),
                    "call_history": call_history,
                    "attached_media": attached_media,
                    "json_repaired": False,
                    "parse_error": last_parse_error,
                    "raw_output_preview": raw_text[:400],
                    "validation_errors": [],
                }
            )
            repair_feedback = _format_parse_error_feedback(exc)
            continue

        last_parse_error = None
        serialized = serialize_plan(parsed)
        serialized, citation_stats = enrich_evidence_refs(serialized, bundle)
        validation_errors = validate_plan(serialized, bundle)

        attempts_meta.append(
            {
                "attempt": attempt,
                "model_used": model_used,
                "interaction_id": getattr(interaction, "id", None),
                "status": getattr(interaction, "status", None),
                "usage": _extract_usage(interaction),
                "call_history": call_history,
                "attached_media": attached_media,
                "json_repaired": json_repaired,
                "parse_error": None,
                "citation_stats": citation_stats,
                "validation_errors": list(validation_errors),
            }
        )
        final_plan = serialized
        _log_progress(
            t0,
            (
                f"validated (valid={len(validation_errors) == 0}, "
                f"refs={citation_stats['final_ref_count']}, "
                f"json_repaired={json_repaired}, errors={len(validation_errors)})"
            ),
            enabled=log_progress,
        )
        if not validation_errors:
            break
        repair_feedback = "\n".join(f"- {err}" for err in validation_errors)

    if final_plan is None:
        raise PlanParseError(
            f"Failed to obtain valid CampaignPlan JSON for {case_id} after "
            f"{len(attempts_meta)} attempt(s): {last_parse_error}",
            case_id=case_id,
            attempts=attempts_meta,
        )

    metadata = {
        "case_id": case_id,
        "campaign_id": bundle["request"]["campaign_id"],
        "as_of": bundle["as_of"],
        "model": last_model_used,
        "model_chain": model_chain,
        "thinking_level": thinking_level,
        "timeout_sec": resolved_timeout,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "attempts": attempts_meta,
        "valid": len(validation_errors) == 0,
        "validation_errors": validation_errors,
    }
    return final_plan, metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the campaign-planning LLM agent on a single case_id and print valid JSON."
    )
    parser.add_argument(
        "--case-id",
        default="case_01",
        help="Case ID from marketing_requests.csv or sample_marketing_requests.csv (default: case_01).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Primary Gemini model name (default: GEMINI_MODEL env var or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--fallback-model",
        default=None,
        help=(
            "Comma-separated fallback Gemini model(s) on transient failures, or 'none' to disable "
            f"(default: GEMINI_FALLBACK_MODEL env var or {','.join(DEFAULT_FALLBACK_MODELS)})."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-request timeout in seconds (default: GEMINI_TIMEOUT_SEC env var or {DEFAULT_TIMEOUT_SEC}).",
    )
    parser.add_argument(
        "--transient-attempts",
        type=int,
        default=DEFAULT_TRANSIENT_ATTEMPTS,
        help=f"Max attempts per model on transient 408/429/5xx/timeout errors (default: {DEFAULT_TRANSIENT_ATTEMPTS}).",
    )
    parser.add_argument(
        "--thinking-level",
        default=DEFAULT_THINKING_LEVEL,
        choices=["minimal", "low", "medium", "high", "xhigh"],
        help=f"Gemini thinking level (default: {DEFAULT_THINKING_LEVEL}).",
    )
    parser.add_argument(
        "--no-media",
        action="store_true",
        help="Do not attach inline creative video/image files to the prompt.",
    )
    parser.add_argument(
        "--no-compact-bundle",
        action="store_true",
        help="Send full pretty-printed bundle JSON instead of the compact lossless evidence bundle.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print compact single-line JSON instead of pretty-printed JSON.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress [t+...s] progress timestamps on stderr.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the bundle, multimodal payload, and JSON schema without calling the LLM API.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    compact_bundle = not args.no_compact_bundle
    if args.dry_run:
        t0 = time.monotonic()
        bundle = get_case_bundle(args.case_id, include_peer=True)
        _log_progress(t0, f"bundle built (case_id={args.case_id})", enabled=not args.quiet)
        blocks, attached = build_multimodal_input(
            bundle,
            attach_media=not args.no_media,
            compact_bundle=compact_bundle,
        )
        schema = CampaignPlan.model_json_schema()
        model_chain = resolve_model_chain(
            args.model, args.fallback_model, t0=t0, log_progress=not args.quiet
        )
        summary = {
            "case_id": args.case_id,
            "as_of": bundle["as_of"],
            "model_chain": model_chain,
            "timeout_sec": (
                args.timeout
                if args.timeout is not None
                else float(os.environ.get("GEMINI_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
            ),
            "compact_bundle": compact_bundle,
            "input_blocks": len(blocks),
            "text_chars": sum(len(b.get("text", "")) for b in blocks if b["type"] == "text"),
            "attached_media": attached,
            "schema_required_keys": schema.get("required", []),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    try:
        plan, metadata = run_case(
            args.case_id,
            model=args.model,
            fallback_models=args.fallback_model,
            thinking_level=args.thinking_level,
            attach_media=not args.no_media,
            compact_bundle=compact_bundle,
            timeout_sec=args.timeout,
            max_transient_attempts=args.transient_attempts,
            log_progress=not args.quiet,
        )
    except (PlanParseError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if metadata["validation_errors"]:
        print(
            f"WARNING: validation warnings for {args.case_id}: {metadata['validation_errors']}",
            file=sys.stderr,
        )

    if args.compact:
        print(json.dumps(plan, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
