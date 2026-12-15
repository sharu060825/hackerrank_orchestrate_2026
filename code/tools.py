"""Read-only data retrieval tools for HackerRank Orchestrate (December 2026).

All temporal queries enforce strict ``as_of`` cutoff filtering (``<= as_of``)
so no post-cutoff reports, limits, deliveries, or test results ever leak into
a case decision. All SQLite databases under ``dataset/`` are opened strictly
in read-only mode.
"""

from __future__ import annotations

import atexit
import csv
import re
import sqlite3
import threading
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s+`([^`]+)`")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}

__all__ = [
    "DEFAULT_DATASET_DIR",
    "close_connections",
    "list_requests",
    "get_request",
    "get_brief_by_campaign_id",
    "get_campaign_brief",
    "get_case_scopes",
    "get_ad_limits",
    "get_scopes_and_caps",
    "get_ad_creatives",
    "get_video_segment_metrics",
    "get_ab_tests",
    "get_delivery_reports",
    "get_outcome_reports",
    "get_secondary_reports",
    "get_case_performance_summary",
    "get_case_bundle",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_dataset_dir(dataset_dir: Path | str | None) -> Path:
    path = Path(dataset_dir) if dataset_dir is not None else DEFAULT_DATASET_DIR
    return path.resolve()


def _validate_iso_date(value: str, *, field_name: str = "as_of") -> str:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        raise ValueError(f"{field_name} must be an ISO YYYY-MM-DD date string, got {value!r}")
    date.fromisoformat(value)
    return value


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return float(stripped)


_THREAD_LOCAL = threading.local()
_ALL_CONNS_LOCK = threading.Lock()
_ALL_OPEN_CONNS: list[sqlite3.Connection] = []


def _get_sqlite_ro(dataset_dir: Path, filename: str) -> sqlite3.Connection:
    """Return a thread-local read-only SQLite connection for ``dataset_dir / filename``."""
    cache: dict[tuple[Path, str], sqlite3.Connection] | None = getattr(
        _THREAD_LOCAL, "sqlite_conns", None
    )
    if cache is None:
        cache = {}
        _THREAD_LOCAL.sqlite_conns = cache

    key = (dataset_dir, filename)
    conn = cache.get(key)
    if conn is not None:
        return conn

    db_path = dataset_dir / filename
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    uri = f"{db_path.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    cache[key] = conn
    with _ALL_CONNS_LOCK:
        _ALL_OPEN_CONNS.append(conn)
    return conn


def close_connections() -> None:
    """Close all cached read-only SQLite connections opened by this module."""
    cache: dict[tuple[Path, str], sqlite3.Connection] | None = getattr(
        _THREAD_LOCAL, "sqlite_conns", None
    )
    if cache is not None:
        cache.clear()
    with _ALL_CONNS_LOCK:
        for conn in _ALL_OPEN_CONNS:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        _ALL_OPEN_CONNS.clear()


atexit.register(close_connections)


def _sql_placeholders(values: Sequence[Any]) -> str:
    return ",".join("?" for _ in values)


@lru_cache(maxsize=8)
def _load_requests_index(dataset_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    by_case_id: dict[str, dict[str, Any]] = {}
    scored_order: list[str] = []
    sample_order: list[str] = []

    sources = [
        ("scored", "marketing_requests.csv", scored_order),
        ("sample", "sample_marketing_requests.csv", sample_order),
    ]
    for source_name, filename, order_list in sources:
        csv_path = dataset_dir / filename
        if not csv_path.is_file():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                case_id = raw["case_id"].strip()
                parsed = {
                    "case_id": case_id,
                    "campaign_id": raw["campaign_id"].strip(),
                    "question": raw["question"],
                    "as_of": _validate_iso_date(raw["as_of"].strip(), field_name="as_of"),
                    "decision_deadline": _validate_iso_date(
                        raw["decision_deadline"].strip(), field_name="decision_deadline"
                    ),
                    "budget_usd": float(raw["budget_usd"]),
                    "objective": raw["objective"].strip(),
                    "success_event": raw["success_event"].strip(),
                    "outcome_value_usd": _parse_optional_float(raw.get("outcome_value_usd")),
                    "incentive_cost_usd": _parse_optional_float(raw.get("incentive_cost_usd")),
                    "secondary_metric": raw["secondary_metric"].strip(),
                    "secondary_operator": raw["secondary_operator"].strip(),
                    "secondary_limit_pct": float(raw["secondary_limit_pct"]),
                    "request_source": source_name,
                }
                by_case_id[case_id] = parsed
                order_list.append(case_id)

    return by_case_id, scored_order, sample_order


@lru_cache(maxsize=8)
def _load_briefs_index(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    briefs_dir = dataset_dir / "campaign_briefs"
    if not briefs_dir.is_dir():
        raise FileNotFoundError(f"Campaign briefs directory not found: {briefs_dir}")

    index: dict[str, dict[str, Any]] = {}
    for md_path in sorted(briefs_dir.glob("*.md")):
        content = md_path.read_text(encoding="utf-8")
        match = _CAMPAIGN_ID_RE.search(content)
        if not match:
            continue
        campaign_id = match.group(1).strip()
        title = ""
        sections: dict[str, str] = {}
        current_heading: str | None = None
        current_lines: list[str] = []

        for line in content.splitlines():
            if line.startswith("# ") and not title:
                title = line[2:].strip()
            elif line.startswith("## "):
                if current_heading is not None:
                    sections[current_heading] = "\n".join(current_lines).strip()
                current_heading = line[3:].strip()
                current_lines = []
            elif current_heading is not None:
                current_lines.append(line)
        if current_heading is not None:
            sections[current_heading] = "\n".join(current_lines).strip()

        index[campaign_id] = {
            "campaign_id": campaign_id,
            "title": title,
            "brief_path": md_path.relative_to(dataset_dir).as_posix(),
            "brief_abs_path": str(md_path),
            "content": content,
            "sections": sections,
        }
    return index


def _resolve_case_and_cutoff(
    case_id: str,
    as_of: str | None,
    dataset_dir: Path,
) -> tuple[dict[str, Any], str]:
    request = get_request(case_id, dataset_dir=dataset_dir)
    cutoff = _validate_iso_date(as_of, field_name="as_of") if as_of is not None else request["as_of"]
    return request, cutoff


def _format_ms_timestamp(ms: int) -> str:
    total_seconds = ms / 1000.0
    minutes = int(total_seconds // 60)
    seconds = total_seconds - minutes * 60
    if ms % 1000 == 0:
        return f"{minutes:02d}:{int(seconds):02d}"
    sec_str = f"{seconds:05.2f}".rstrip("0").rstrip(".")
    # Ensure leading zero on single-digit seconds (e.g., 07.8)
    if "." in sec_str:
        whole, frac = sec_str.split(".", 1)
        sec_str = f"{int(whole):02d}.{frac}"
    else:
        sec_str = f"{int(sec_str):02d}"
    return f"{minutes:02d}:{sec_str}"


@lru_cache(maxsize=1024)
def _resolve_media_asset(dataset_dir: Path, rel_path: str) -> tuple[str, bool]:
    full_path = (dataset_dir / rel_path).resolve()
    return str(full_path), full_path.is_file()


def _parse_media_info(media_path: str | None, dataset_dir: Path) -> dict[str, Any]:
    raw = (media_path or "").strip()
    if not raw:
        return {
            "media_path": "",
            "media_paths": [],
            "media_abs_paths": [],
            "media_type": "text_only",
            "media_exists": True,
        }

    rel_paths = [part.strip() for part in raw.splitlines() if part.strip()]
    resolved = [_resolve_media_asset(dataset_dir, p) for p in rel_paths]
    abs_paths = [item[0] for item in resolved]
    all_exist = all(item[1] for item in resolved)

    if len(rel_paths) > 1:
        media_type = "carousel"
    else:
        ext = Path(rel_paths[0]).suffix.lower()
        if ext in _IMAGE_EXTS:
            media_type = "image"
        elif ext in _VIDEO_EXTS:
            media_type = "video"
        else:
            media_type = "other"

    return {
        "media_path": raw,
        "media_paths": rel_paths,
        "media_abs_paths": abs_paths,
        "media_type": media_type,
        "media_exists": all_exist,
    }


def _evaluate_secondary_limit(
    numerator: int | None,
    denominator: int | None,
    operator: str,
    limit_pct: float,
) -> bool | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    lhs = Decimal(numerator) * Decimal(100)
    rhs = Decimal(str(limit_pct)) * Decimal(denominator)
    if operator == "<=":
        return lhs <= rhs
    if operator == ">=":
        return lhs >= rhs
    if operator == "<":
        return lhs < rhs
    if operator == ">":
        return lhs > rhs
    raise ValueError(f"Unsupported secondary_operator: {operator!r}")


def _fetch_case_scope_rows(
    dataset_dir: Path,
    case_id: str,
    *,
    eligible_only: bool = False,
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM case_scopes WHERE case_id = ?"
    params: list[Any] = [case_id]
    if eligible_only:
        sql += " AND eligible = 1"
    sql += " ORDER BY eligible DESC, scope_id ASC"
    conn = _get_sqlite_ro(dataset_dir, "case_scopes.sqlite")
    rows = conn.execute(sql, params).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["eligible"] = bool(item["eligible"]) if item["eligible"] is not None else None
        item["is_peer_scope"] = False
        result.append(item)
    return result


def _fetch_campaign_ads_map(
    dataset_dir: Path,
    campaign_id: str,
    *,
    include_peer_ads: bool = True,
) -> dict[str, dict[str, Any]]:
    sql = "SELECT * FROM ads WHERE campaign_id = ?"
    params: list[Any] = [campaign_id]
    if not include_peer_ads:
        sql += " AND ad_source = 'campaign'"
    sql += " ORDER BY ad_source ASC, ad_id ASC"
    conn = _get_sqlite_ro(dataset_dir, "ads.sqlite")
    rows = conn.execute(sql, params).fetchall()
    return {row["ad_id"]: dict(row) for row in rows}


def _fetch_ads_by_ids(dataset_dir: Path, ad_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    unique_ids = sorted(set(ad_ids))
    if not unique_ids:
        return {}
    sql = f"SELECT * FROM ads WHERE ad_id IN ({_sql_placeholders(unique_ids)})"
    conn = _get_sqlite_ro(dataset_dir, "ads.sqlite")
    rows = conn.execute(sql, unique_ids).fetchall()
    return {row["ad_id"]: dict(row) for row in rows}


def _fetch_peer_deliveries_and_scopes(
    dataset_dir: Path,
    campaign_id: str,
    as_of: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    peer_ads = {
        ad_id: ad
        for ad_id, ad in _fetch_campaign_ads_map(dataset_dir, campaign_id, include_peer_ads=True).items()
        if ad["ad_source"] == "peer"
    }
    if not peer_ads:
        return [], {}, {}

    peer_ad_ids = sorted(peer_ads.keys())
    deliv_conn = _get_sqlite_ro(dataset_dir, "delivery_report.sqlite")
    deliv_rows = deliv_conn.execute(
        f"""
        SELECT * FROM delivery_report
        WHERE ad_id IN ({_sql_placeholders(peer_ad_ids)})
          AND delivery_date <= ?
        ORDER BY delivery_date ASC, delivery_id ASC
        """,
        [*peer_ad_ids, as_of],
    ).fetchall()

    if not deliv_rows:
        return [], {}, peer_ads

    scope_ids = sorted({row["scope_id"] for row in deliv_rows})
    scope_conn = _get_sqlite_ro(dataset_dir, "case_scopes.sqlite")
    scope_rows = scope_conn.execute(
        f"""
        SELECT * FROM case_scopes
        WHERE scope_id IN ({_sql_placeholders(scope_ids)})
          AND case_id IS NULL
        ORDER BY scope_id ASC
        """,
        scope_ids,
    ).fetchall()

    peer_scopes: dict[str, dict[str, Any]] = {}
    for row in scope_rows:
        item = dict(row)
        item["eligible"] = None
        item["is_peer_scope"] = True
        peer_scopes[item["scope_id"]] = item

    filtered_deliveries = [
        dict(row) for row in deliv_rows if row["scope_id"] in peer_scopes
    ]
    return filtered_deliveries, peer_scopes, peer_ads


def _fetch_deliveries_for_scopes(
    dataset_dir: Path,
    scope_ids: Sequence[str],
    as_of: str,
) -> list[dict[str, Any]]:
    unique_scopes = sorted(set(scope_ids))
    if not unique_scopes:
        return []
    conn = _get_sqlite_ro(dataset_dir, "delivery_report.sqlite")
    rows = conn.execute(
        f"""
        SELECT * FROM delivery_report
        WHERE scope_id IN ({_sql_placeholders(unique_scopes)})
          AND delivery_date <= ?
        ORDER BY delivery_date ASC, delivery_id ASC
        """,
        [*unique_scopes, as_of],
    ).fetchall()
    return [dict(row) for row in rows]


def _classify_outcome_row(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row)
    if item["count"] is None:
        item["status"] = "pending" if item["settles_on"] is not None else "unavailable"
    else:
        item["status"] = "confirmed"
    return item


def _classify_secondary_row(
    row: dict[str, Any],
    *,
    request: dict[str, Any],
) -> dict[str, Any]:
    item = dict(row)
    num = item["numerator"]
    den = item["denominator"]
    if num is None:
        status = "pending" if item["settles_on"] is not None else "unavailable"
        rate_pct = None
    elif den is None or den <= 0:
        status = "unavailable"
        rate_pct = None
    else:
        status = "confirmed"
        rate_pct = round(100.0 * num / den, 2)

    matches_request_metric = item["metric"] == request["secondary_metric"]
    meets_limit = (
        _evaluate_secondary_limit(
            num,
            den,
            request["secondary_operator"],
            request["secondary_limit_pct"],
        )
        if matches_request_metric and status == "confirmed"
        else None
    )
    item["rate_pct"] = rate_pct
    item["exact_rate_pct"] = (100.0 * num / den) if status == "confirmed" else None
    item["status"] = status
    item["matches_request_metric"] = matches_request_metric
    item["limit_pct"] = request["secondary_limit_pct"] if matches_request_metric else None
    item["operator"] = request["secondary_operator"] if matches_request_metric else None
    item["meets_limit"] = meets_limit
    return item


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_requests(
    source: str = "scored",
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> list[dict[str, Any]]:
    """Return marketing requests from ``scored``, ``sample``, or ``all`` CSVs."""
    ds_dir = _resolve_dataset_dir(dataset_dir)
    by_case_id, scored_order, sample_order = _load_requests_index(ds_dir)
    if source == "scored":
        ids = scored_order
    elif source == "sample":
        ids = sample_order
    elif source == "all":
        ids = sample_order + scored_order
    else:
        raise ValueError(f"source must be 'scored', 'sample', or 'all', got {source!r}")
    return [dict(by_case_id[cid]) for cid in ids]


def get_request(
    case_id: str,
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch a single marketing request row by ``case_id`` (scored or sample)."""
    ds_dir = _resolve_dataset_dir(dataset_dir)
    by_case_id, _, _ = _load_requests_index(ds_dir)
    if case_id not in by_case_id:
        raise KeyError(f"Unknown case_id: {case_id!r}")
    return dict(by_case_id[case_id])


def get_brief_by_campaign_id(
    campaign_id: str,
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch a campaign brief from ``dataset/campaign_briefs/`` by ``campaign_id``."""
    ds_dir = _resolve_dataset_dir(dataset_dir)
    briefs = _load_briefs_index(ds_dir)
    if campaign_id not in briefs:
        raise KeyError(f"No campaign brief found for campaign_id: {campaign_id!r}")
    brief = dict(briefs[campaign_id])
    brief["sections"] = dict(brief["sections"])
    return brief


def get_campaign_brief(
    case_id: str,
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch the campaign brief associated with ``case_id``."""
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request = get_request(case_id, dataset_dir=ds_dir)
    brief = get_brief_by_campaign_id(request["campaign_id"], dataset_dir=ds_dir)
    brief["case_id"] = case_id
    return brief


def get_case_scopes(
    case_id: str,
    *,
    eligible_only: bool = False,
    include_peer_scopes: bool = False,
    as_of: str | None = None,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch scopes and scope-level spend caps from ``case_scopes.sqlite``.

    Client scopes carry ``eligible`` and ``max_spend_usd``. When
    ``include_peer_scopes=True``, peer scopes (``case_id IS NULL``) linked to
    deliveries of peer ads for this campaign on or before ``as_of`` are also
    returned under ``peer_scopes``.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, ds_dir)
    scopes = _fetch_case_scope_rows(ds_dir, case_id, eligible_only=eligible_only)

    eligible_scopes = [s for s in scopes if s["eligible"] is True]
    ineligible_scopes = [s for s in scopes if s["eligible"] is False]
    bookable_scopes = [
        s for s in eligible_scopes if s["max_spend_usd"] is None or s["max_spend_usd"] > 0
    ]
    zero_cap_scopes = [s for s in eligible_scopes if s["max_spend_usd"] == 0]

    peer_scopes: list[dict[str, Any]] = []
    if include_peer_scopes:
        _, peer_scope_map, _ = _fetch_peer_deliveries_and_scopes(
            ds_dir, request["campaign_id"], cutoff
        )
        peer_scopes = [peer_scope_map[sid] for sid in sorted(peer_scope_map)]

    return {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "scopes": scopes,
        "eligible_scopes": eligible_scopes,
        "ineligible_scopes": ineligible_scopes,
        "bookable_scopes": bookable_scopes,
        "zero_cap_scopes": zero_cap_scopes,
        "peer_scopes": peer_scopes,
    }


def get_ad_limits(
    case_id: str,
    *,
    as_of: str | None = None,
    eligible_scopes_only: bool = False,
    include_history: bool = True,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch ad-specific spend/capacity limits from ``ad_limits.sqlite`` strictly by ``as_of``.

    - Only rows with ``reported_on <= as_of`` are visible.
    - ``effective_limits`` contains the single active limit per ``(scope_id, ad_id)``
      having ``effective_on <= as_of`` (choosing the latest by ``effective_on``, then
      ``reported_on``, then ``limit_id``).
    - ``upcoming_limits`` contains rows already reported by ``as_of`` whose
      ``effective_on > as_of`` (scheduled future releases, NOT active on ``as_of``).
    - ``all_visible_limits`` preserves every visible row in chronological order when
      ``include_history=True``.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, ds_dir)
    scopes = _fetch_case_scope_rows(ds_dir, case_id, eligible_only=eligible_scopes_only)
    scope_ids = [s["scope_id"] for s in scopes]

    visible_rows: list[dict[str, Any]] = []
    if scope_ids:
        conn = _get_sqlite_ro(ds_dir, "ad_limits.sqlite")
        raw_rows = conn.execute(
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({_sql_placeholders(scope_ids)})
              AND reported_on <= ?
            ORDER BY scope_id ASC, ad_id ASC, reported_on ASC, effective_on ASC, limit_id ASC
            """,
            [*scope_ids, cutoff],
        ).fetchall()
        visible_rows = [dict(r) for r in raw_rows]

    effective_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    upcoming_limits: list[dict[str, Any]] = []

    for row in visible_rows:
        is_eff = row["effective_on"] <= cutoff
        row["is_effective_as_of"] = is_eff
        row["is_latest_effective"] = False
        if is_eff:
            key = (row["scope_id"], row["ad_id"])
            prev = effective_by_pair.get(key)
            if prev is None or (
                row["effective_on"],
                row["reported_on"],
                row["limit_id"],
            ) > (
                prev["effective_on"],
                prev["reported_on"],
                prev["limit_id"],
            ):
                effective_by_pair[key] = row
        else:
            upcoming_limits.append(dict(row))

    latest_ids = {row["limit_id"] for row in effective_by_pair.values()}
    for row in visible_rows:
        if row["limit_id"] in latest_ids:
            row["is_latest_effective"] = True

    effective_limits = [
        dict(effective_by_pair[k]) for k in sorted(effective_by_pair.keys())
    ]

    result: dict[str, Any] = {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "effective_limits": effective_limits,
        "upcoming_limits": upcoming_limits,
    }
    if include_history:
        result["all_visible_limits"] = visible_rows
    return result


def get_scopes_and_caps(
    case_id: str,
    *,
    as_of: str | None = None,
    eligible_only: bool = False,
    include_peer_scopes: bool = False,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Combined view of ``case_scopes.sqlite`` and cutoff-filtered ``ad_limits.sqlite``."""
    ds_dir = _resolve_dataset_dir(dataset_dir)
    scope_data = get_case_scopes(
        case_id,
        eligible_only=eligible_only,
        include_peer_scopes=include_peer_scopes,
        as_of=as_of,
        dataset_dir=ds_dir,
    )
    limit_data = get_ad_limits(
        case_id,
        as_of=scope_data["as_of"],
        eligible_scopes_only=eligible_only,
        include_history=True,
        dataset_dir=ds_dir,
    )

    eff_by_scope: dict[str, list[dict[str, Any]]] = {}
    for lim in limit_data["effective_limits"]:
        eff_by_scope.setdefault(lim["scope_id"], []).append(lim)

    upcoming_by_scope: dict[str, list[dict[str, Any]]] = {}
    for lim in limit_data["upcoming_limits"]:
        upcoming_by_scope.setdefault(lim["scope_id"], []).append(lim)

    enriched_scopes: list[dict[str, Any]] = []
    for scope in scope_data["scopes"]:
        item = dict(scope)
        item["effective_ad_limits"] = eff_by_scope.get(scope["scope_id"], [])
        item["upcoming_ad_limits"] = upcoming_by_scope.get(scope["scope_id"], [])
        enriched_scopes.append(item)

    return {
        "case_id": case_id,
        "campaign_id": scope_data["campaign_id"],
        "as_of": scope_data["as_of"],
        "scopes": enriched_scopes,
        "eligible_scopes": [s for s in enriched_scopes if s["eligible"] is True],
        "ineligible_scopes": [s for s in enriched_scopes if s["eligible"] is False],
        "peer_scopes": scope_data["peer_scopes"],
        "effective_ad_limits": limit_data["effective_limits"],
        "upcoming_ad_limits": limit_data["upcoming_limits"],
        "all_visible_ad_limits": limit_data["all_visible_limits"],
    }


def get_ad_creatives(
    case_id: str,
    *,
    include_peer_ads: bool = True,
    delivered_only: bool = False,
    as_of: str | None = None,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch client and (optionally) peer ad creatives/media from ``ads.sqlite``.

    Handles single-asset media, empty (text-only) media, and newline-delimited
    carousel media paths. Annotates each creative with the scopes in which it
    delivered on or before ``as_of``.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, ds_dir)
    campaign_id = request["campaign_id"]

    ads_map = _fetch_campaign_ads_map(ds_dir, campaign_id, include_peer_ads=include_peer_ads)

    case_scopes = _fetch_case_scope_rows(ds_dir, case_id)
    case_deliveries = _fetch_deliveries_for_scopes(
        ds_dir, [s["scope_id"] for s in case_scopes], cutoff
    )
    case_scopes_by_ad: dict[str, list[str]] = {}
    for deliv in case_deliveries:
        case_scopes_by_ad.setdefault(deliv["ad_id"], [])
        if deliv["scope_id"] not in case_scopes_by_ad[deliv["ad_id"]]:
            case_scopes_by_ad[deliv["ad_id"]].append(deliv["scope_id"])

    peer_scopes_by_ad: dict[str, list[str]] = {}
    if include_peer_ads:
        peer_delivs, _, _ = _fetch_peer_deliveries_and_scopes(ds_dir, campaign_id, cutoff)
        for deliv in peer_delivs:
            peer_scopes_by_ad.setdefault(deliv["ad_id"], [])
            if deliv["scope_id"] not in peer_scopes_by_ad[deliv["ad_id"]]:
                peer_scopes_by_ad[deliv["ad_id"]].append(deliv["scope_id"])

    # Also include any ad delivered in the case even if its campaign_id ever differed
    missing_ad_ids = [
        d["ad_id"] for d in case_deliveries if d["ad_id"] not in ads_map
    ]
    if missing_ad_ids:
        ads_map.update(_fetch_ads_by_ids(ds_dir, missing_ad_ids))

    creatives: list[dict[str, Any]] = []
    for ad_id in sorted(ads_map.keys(), key=lambda aid: (ads_map[aid]["ad_source"], aid)):
        ad = dict(ads_map[ad_id])
        delivered_case_scopes = case_scopes_by_ad.get(ad_id, [])
        delivered_peer_scopes = peer_scopes_by_ad.get(ad_id, [])
        if delivered_only and not delivered_case_scopes and not delivered_peer_scopes:
            continue
        media_info = _parse_media_info(ad.get("media_path"), ds_dir)
        ad.update(media_info)
        ad["delivered_in_case_scope_ids"] = delivered_case_scopes
        ad["delivered_in_peer_scope_ids"] = delivered_peer_scopes
        creatives.append(ad)

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": cutoff,
        "creatives": creatives,
        "campaign_creatives": [c for c in creatives if c["ad_source"] == "campaign"],
        "peer_creatives": [c for c in creatives if c["ad_source"] == "peer"],
    }


def get_video_segment_metrics(
    case_id: str,
    *,
    as_of: str | None = None,
    delivery_ids: Sequence[str] | None = None,
    ad_id: str | None = None,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch video segment engagement metrics strictly filtered by ``as_of``.

    Only segments whose ``reported_on <= as_of`` AND whose delivery belongs to
    ``case_id`` with ``delivery_date <= as_of`` are returned.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, ds_dir)
    scopes = _fetch_case_scope_rows(ds_dir, case_id)
    scope_map = {s["scope_id"]: s for s in scopes}
    deliveries = _fetch_deliveries_for_scopes(ds_dir, list(scope_map.keys()), cutoff)

    if delivery_ids is not None:
        allowed_dids = set(delivery_ids)
        deliveries = [d for d in deliveries if d["delivery_id"] in allowed_dids]
    if ad_id is not None:
        deliveries = [d for d in deliveries if d["ad_id"] == ad_id]

    deliv_map = {d["delivery_id"]: d for d in deliveries}
    ads_map = _fetch_ads_by_ids(ds_dir, [d["ad_id"] for d in deliveries])

    segments: list[dict[str, Any]] = []
    if deliv_map:
        dids = sorted(deliv_map.keys())
        conn = _get_sqlite_ro(ds_dir, "video_segment_metrics.sqlite")
        rows = conn.execute(
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({_sql_placeholders(dids)})
              AND reported_on <= ?
            ORDER BY delivery_id ASC, segment_start_ms ASC, segment_end_ms ASC, segment_report_id ASC
            """,
            [*dids, cutoff],
        ).fetchall()

        for raw in rows:
            seg = dict(raw)
            deliv = deliv_map[seg["delivery_id"]]
            scope = scope_map[deliv["scope_id"]]
            ad = ads_map.get(deliv["ad_id"], {})
            media_info = _parse_media_info(ad.get("media_path"), ds_dir)

            start_ms = seg["segment_start_ms"]
            end_ms = seg["segment_end_ms"]
            starts = seg["playbacks_at_start"]
            ends = seg["playbacks_at_end"]
            cta_clicks = seg["cta_clicks"]

            seg["ad_id"] = deliv["ad_id"]
            seg["scope_id"] = deliv["scope_id"]
            seg["region"] = scope["region"]
            seg["delivery_date"] = deliv["delivery_date"]
            seg["media_paths"] = media_info["media_paths"]
            seg["segment_start_sec"] = start_ms / 1000.0
            seg["segment_end_sec"] = end_ms / 1000.0
            seg["timestamp_range"] = f"{_format_ms_timestamp(start_ms)}–{_format_ms_timestamp(end_ms)}"
            seg["completion_rate_pct"] = (
                round(100.0 * ends / starts, 2) if starts > 0 else None
            )
            seg["cta_clicks_per_100_playbacks"] = (
                round(100.0 * cta_clicks / starts, 2)
                if cta_clicks is not None and starts > 0
                else None
            )
            segments.append(seg)

    return {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "segments": segments,
    }


def get_delivery_reports(
    case_id: str,
    *,
    as_of: str | None = None,
    eligible_only: bool = False,
    include_peer: bool = False,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch deliveries from ``delivery_report.sqlite`` strictly by ``delivery_date <= as_of``."""
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, ds_dir)

    case_scopes = _fetch_case_scope_rows(ds_dir, case_id, eligible_only=eligible_only)
    scope_map = {s["scope_id"]: s for s in case_scopes}
    raw_case_deliveries = _fetch_deliveries_for_scopes(ds_dir, list(scope_map.keys()), cutoff)

    raw_peer_deliveries: list[dict[str, Any]] = []
    peer_scope_map: dict[str, dict[str, Any]] = {}
    if include_peer:
        raw_peer_deliveries, peer_scope_map, _ = _fetch_peer_deliveries_and_scopes(
            ds_dir, request["campaign_id"], cutoff
        )

    all_ad_ids = [d["ad_id"] for d in raw_case_deliveries] + [
        d["ad_id"] for d in raw_peer_deliveries
    ]
    ads_map = _fetch_ads_by_ids(ds_dir, all_ad_ids)

    def _enrich(deliv: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
        ad = ads_map.get(deliv["ad_id"], {})
        impressions = deliv["impressions"]
        clicks = deliv["clicks"]
        return {
            **deliv,
            "ad_source": ad.get("ad_source"),
            "brand": ad.get("brand"),
            "country": scope["country"],
            "region": scope["region"],
            "audience": scope["audience"],
            "platform": scope["platform"],
            "channel": scope["channel"],
            "device": scope["device"],
            "os": scope["os"],
            "language": scope["language"],
            "age_band": scope["age_band"],
            "scope_eligible": scope["eligible"],
            "scope_max_spend_usd": scope["max_spend_usd"],
            "is_peer_delivery": scope["is_peer_scope"],
            "ctr_pct": round(100.0 * clicks / impressions, 4) if impressions > 0 else None,
        }

    deliveries = [_enrich(d, scope_map[d["scope_id"]]) for d in raw_case_deliveries]
    peer_deliveries = [
        _enrich(d, peer_scope_map[d["scope_id"]]) for d in raw_peer_deliveries
    ]

    return {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "deliveries": deliveries,
        "peer_deliveries": peer_deliveries,
    }


def _get_outcome_reports_impl(
    case_id: str,
    *,
    as_of: str | None,
    latest_only: bool,
    stage: str | None,
    include_peer: bool,
    dataset_dir: Path,
    prefetched_deliv_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if stage is not None and stage not in ("funnel", "outcome"):
        raise ValueError(f"stage must be 'funnel', 'outcome', or None, got {stage!r}")

    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, dataset_dir)
    deliv_bundle = prefetched_deliv_bundle or get_delivery_reports(
        case_id, as_of=cutoff, eligible_only=False, include_peer=include_peer, dataset_dir=dataset_dir
    )

    all_deliveries = deliv_bundle["deliveries"] + deliv_bundle["peer_deliveries"]
    deliv_map = {d["delivery_id"]: d for d in all_deliveries}

    visible_rows: list[dict[str, Any]] = []
    if deliv_map:
        dids = sorted(deliv_map.keys())
        sql = f"""
            SELECT * FROM outcome_reports
            WHERE delivery_id IN ({_sql_placeholders(dids)})
              AND reported_on <= ?
        """
        params: list[Any] = [*dids, cutoff]
        if stage is not None:
            sql += " AND stage = ?"
            params.append(stage)
        sql += " ORDER BY delivery_id ASC, event ASC, reported_on ASC, report_id ASC"
        conn = _get_sqlite_ro(dataset_dir, "outcome_reports.sqlite")
        raw_rows = conn.execute(sql, params).fetchall()

        for raw in raw_rows:
            item = _classify_outcome_row(dict(raw))
            deliv = deliv_map[item["delivery_id"]]
            item["ad_id"] = deliv["ad_id"]
            item["scope_id"] = deliv["scope_id"]
            item["scope_eligible"] = deliv["scope_eligible"]
            item["is_peer_delivery"] = deliv["is_peer_delivery"]
            item["matches_success_event"] = item["event"] == request["success_event"]
            visible_rows.append(item)

    latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in visible_rows:
        key = (row["delivery_id"], row["event"])
        prev = latest_by_key.get(key)
        if prev is None or (row["reported_on"], row["report_id"]) > (
            prev["reported_on"],
            prev["report_id"],
        ):
            latest_by_key[key] = row

    latest_ids = {row["report_id"] for row in latest_by_key.values()}
    superseded: list[dict[str, Any]] = []
    for row in visible_rows:
        is_latest = row["report_id"] in latest_ids
        row["is_latest_as_of"] = is_latest
        if not is_latest:
            superseded.append(row)

    selected = (
        [r for r in visible_rows if r["is_latest_as_of"]]
        if latest_only
        else visible_rows
    )

    return {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "success_event": request["success_event"],
        "latest_only": latest_only,
        "reports": selected,
        "superseded_reports": superseded,
    }


def get_outcome_reports(
    case_id: str,
    *,
    as_of: str | None = None,
    latest_only: bool = True,
    stage: str | None = None,
    include_peer: bool = False,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch funnel and outcome reports from ``outcome_reports.sqlite`` strictly by ``as_of``.

    Only rows with ``reported_on <= as_of`` (for deliveries with
    ``delivery_date <= as_of``) are returned. When ``latest_only=True``, the
    latest visible snapshot per ``(delivery_id, event)`` is returned in
    ``reports`` (handling pending-to-settled transitions and signed
    reconciliations), while earlier superseded visible snapshots are placed in
    ``superseded_reports``.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    return _get_outcome_reports_impl(
        case_id,
        as_of=as_of,
        latest_only=latest_only,
        stage=stage,
        include_peer=include_peer,
        dataset_dir=ds_dir,
    )


def _get_secondary_reports_impl(
    case_id: str,
    *,
    as_of: str | None,
    latest_only: bool,
    metric: str | None,
    include_peer: bool,
    dataset_dir: Path,
    prefetched_deliv_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, dataset_dir)
    deliv_bundle = prefetched_deliv_bundle or get_delivery_reports(
        case_id, as_of=cutoff, eligible_only=False, include_peer=include_peer, dataset_dir=dataset_dir
    )

    all_deliveries = deliv_bundle["deliveries"] + deliv_bundle["peer_deliveries"]
    deliv_map = {d["delivery_id"]: d for d in all_deliveries}

    visible_rows: list[dict[str, Any]] = []
    if deliv_map:
        dids = sorted(deliv_map.keys())
        sql = f"""
            SELECT * FROM secondary_reports
            WHERE delivery_id IN ({_sql_placeholders(dids)})
              AND reported_on <= ?
        """
        params: list[Any] = [*dids, cutoff]
        if metric is not None:
            sql += " AND metric = ?"
            params.append(metric)
        sql += " ORDER BY delivery_id ASC, metric ASC, reported_on ASC, report_id ASC"
        conn = _get_sqlite_ro(dataset_dir, "secondary_reports.sqlite")
        raw_rows = conn.execute(sql, params).fetchall()

        for raw in raw_rows:
            item = _classify_secondary_row(dict(raw), request=request)
            deliv = deliv_map[item["delivery_id"]]
            item["ad_id"] = deliv["ad_id"]
            item["scope_id"] = deliv["scope_id"]
            item["scope_eligible"] = deliv["scope_eligible"]
            item["is_peer_delivery"] = deliv["is_peer_delivery"]
            visible_rows.append(item)

    latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in visible_rows:
        key = (row["delivery_id"], row["metric"])
        prev = latest_by_key.get(key)
        if prev is None or (row["reported_on"], row["report_id"]) > (
            prev["reported_on"],
            prev["report_id"],
        ):
            latest_by_key[key] = row

    latest_ids = {row["report_id"] for row in latest_by_key.values()}
    superseded: list[dict[str, Any]] = []
    for row in visible_rows:
        is_latest = row["report_id"] in latest_ids
        row["is_latest_as_of"] = is_latest
        if not is_latest:
            superseded.append(row)

    selected = (
        [r for r in visible_rows if r["is_latest_as_of"]]
        if latest_only
        else visible_rows
    )

    return {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "secondary_metric": request["secondary_metric"],
        "secondary_operator": request["secondary_operator"],
        "secondary_limit_pct": request["secondary_limit_pct"],
        "latest_only": latest_only,
        "reports": selected,
        "superseded_reports": superseded,
    }


def get_secondary_reports(
    case_id: str,
    *,
    as_of: str | None = None,
    latest_only: bool = True,
    metric: str | None = None,
    include_peer: bool = False,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch secondary metric reports from ``secondary_reports.sqlite`` strictly by ``as_of``.

    Only rows with ``reported_on <= as_of`` (for deliveries with
    ``delivery_date <= as_of``) are returned. When ``latest_only=True``, returns
    the latest visible snapshot per ``(delivery_id, metric)`` — accurately
    reflecting re-opened audits (where a later snapshot is pending) as well as
    updated confirmed audits.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    return _get_secondary_reports_impl(
        case_id,
        as_of=as_of,
        latest_only=latest_only,
        metric=metric,
        include_peer=include_peer,
        dataset_dir=ds_dir,
    )


def _get_ab_tests_impl(
    case_id: str,
    *,
    as_of: str | None,
    include_delivery_metrics: bool,
    dataset_dir: Path,
    prefetched_deliveries: list[dict[str, Any]] | None = None,
    prefetched_perf: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, dataset_dir)
    if prefetched_deliveries is not None:
        deliv_map = {d["delivery_id"]: d for d in prefetched_deliveries}
    else:
        deliv_bundle = get_delivery_reports(
            case_id, as_of=cutoff, eligible_only=False, include_peer=False, dataset_dir=dataset_dir
        )
        deliv_map = {d["delivery_id"]: d for d in deliv_bundle["deliveries"]}

    ab_rows: list[dict[str, Any]] = []
    if deliv_map:
        dids = sorted(deliv_map.keys())
        conn = _get_sqlite_ro(dataset_dir, "ab_tests.sqlite")
        raw_rows = conn.execute(
            f"""
            SELECT * FROM ab_tests
            WHERE delivery_id IN ({_sql_placeholders(dids)})
              AND reported_on <= ?
            ORDER BY comparison_id ASC, arm_id ASC, delivery_id ASC
            """,
            [*dids, cutoff],
        ).fetchall()
        ab_rows = [dict(r) for r in raw_rows]

    perf_by_delivery: dict[str, dict[str, Any]] = {}
    if include_delivery_metrics and ab_rows:
        if prefetched_perf is not None:
            perf_by_delivery = prefetched_perf
        else:
            perf = get_case_performance_summary(
                case_id, as_of=cutoff, eligible_only=False, include_peer=False, dataset_dir=dataset_dir
            )
            perf_by_delivery = {row["delivery_id"]: row for row in perf["deliveries"]}

    grouped: dict[str, dict[str, Any]] = {}
    for row in ab_rows:
        comp_id = row["comparison_id"]
        if comp_id not in grouped:
            grouped[comp_id] = {
                "comparison_id": comp_id,
                "reported_on": row["reported_on"],
                "arms_map": {},
            }
        elif row["reported_on"] > grouped[comp_id]["reported_on"]:
            grouped[comp_id]["reported_on"] = row["reported_on"]

        arm_id = row["arm_id"]
        arms_map = grouped[comp_id]["arms_map"]
        if arm_id not in arms_map:
            arms_map[arm_id] = {
                "arm_id": arm_id,
                "reported_on": row["reported_on"],
                "assignment_methods": [],
                "changed_elements": [],
                "held_fixed_notes": [],
                "delivery_ids": [],
                "deliveries": [],
            }
        arm = arms_map[arm_id]
        for field_in, field_out in (
            ("assignment_method", "assignment_methods"),
            ("changed_element", "changed_elements"),
            ("held_fixed", "held_fixed_notes"),
        ):
            val = row[field_in]
            if val not in arm[field_out]:
                arm[field_out].append(val)

        did = row["delivery_id"]
        arm["delivery_ids"].append(did)
        if include_delivery_metrics and did in perf_by_delivery:
            arm["deliveries"].append(perf_by_delivery[did])
        else:
            arm["deliveries"].append(deliv_map[did])

    comparisons: list[dict[str, Any]] = []
    for comp_id in sorted(grouped.keys()):
        comp_raw = grouped[comp_id]
        arms_list: list[dict[str, Any]] = []
        for arm_id in sorted(comp_raw["arms_map"].keys()):
            arm = comp_raw["arms_map"][arm_id]
            d_rows = arm["deliveries"]
            arm["delivery_count"] = len(d_rows)
            arm["ad_ids"] = sorted({d["ad_id"] for d in d_rows})
            arm["scope_ids"] = sorted({d["scope_id"] for d in d_rows})
            arm["total_spend_usd"] = round(sum(d["spend_usd"] for d in d_rows), 2)
            arm["total_impressions"] = sum(d["impressions"] for d in d_rows)
            arm["total_clicks"] = sum(d["clicks"] for d in d_rows)
            arms_list.append(arm)

        comparisons.append(
            {
                "comparison_id": comp_id,
                "reported_on": comp_raw["reported_on"],
                "arm_count": len(arms_list),
                "has_multi_delivery_arm": any(a["delivery_count"] > 1 for a in arms_list),
                "arms": arms_list,
            }
        )

    return {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "comparisons": comparisons,
    }


def get_ab_tests(
    case_id: str,
    *,
    as_of: str | None = None,
    include_delivery_metrics: bool = True,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Fetch completed A/B comparisons from ``ab_tests.sqlite`` strictly by ``as_of``.

    Groups rows by ``comparison_id`` and ``arm_id`` (preserving multi-delivery
    arms). When ``include_delivery_metrics=True``, attaches each arm delivery's
    cutoff-filtered delivery, outcome, and secondary report summaries.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    return _get_ab_tests_impl(
        case_id,
        as_of=as_of,
        include_delivery_metrics=include_delivery_metrics,
        dataset_dir=ds_dir,
    )


def _compute_primary_metric(
    request: dict[str, Any],
    spend_usd: float,
    outcome_report: dict[str, Any] | None,
) -> dict[str, Any]:
    objective = request["objective"]
    unit = "count" if objective == "max_confirmed_outcomes" else "USD"

    if outcome_report is None:
        return {"name": objective, "unit": unit, "value": None, "status": "unavailable"}

    status = outcome_report["status"]
    count = outcome_report["count"]
    if status != "confirmed" or count is None:
        return {"name": objective, "unit": unit, "value": None, "status": status}

    if objective == "cost_per_outcome":
        if count <= 0:
            return {"name": objective, "unit": unit, "value": None, "status": "unavailable"}
        return {
            "name": objective,
            "unit": unit,
            "value": round(spend_usd / count, 2),
            "exact_value": spend_usd / count,
            "status": "confirmed",
        }

    if objective == "max_confirmed_outcomes":
        return {
            "name": objective,
            "unit": unit,
            "value": count,
            "status": "confirmed",
        }

    if objective == "net_value":
        outcome_val = request.get("outcome_value_usd")
        if outcome_val is None:
            return {
                "name": objective,
                "unit": unit,
                "value": None,
                "status": "unavailable",
                "note": "outcome_value_usd not set in request CSV; check question/limits for ad-specific valuation.",
            }
        incentive = request.get("incentive_cost_usd") or 0.0
        net_val = count * (outcome_val - incentive) - spend_usd
        return {
            "name": objective,
            "unit": unit,
            "value": round(net_val, 2),
            "exact_value": net_val,
            "status": "confirmed",
        }

    return {"name": objective, "unit": unit, "value": None, "status": "unavailable"}


def _assemble_case_performance_summary(
    request: dict[str, Any],
    cutoff: str,
    deliv_bundle: dict[str, Any],
    latest_outcomes: list[dict[str, Any]],
    latest_secondaries: list[dict[str, Any]],
    effective_limits: list[dict[str, Any]],
    upcoming_limits: list[dict[str, Any]],
) -> dict[str, Any]:
    outcomes_by_deliv: dict[str, list[dict[str, Any]]] = {}
    for rep in latest_outcomes:
        outcomes_by_deliv.setdefault(rep["delivery_id"], []).append(rep)

    secondaries_by_deliv: dict[str, list[dict[str, Any]]] = {}
    for rep in latest_secondaries:
        secondaries_by_deliv.setdefault(rep["delivery_id"], []).append(rep)

    eff_limit_by_pair = {
        (lim["scope_id"], lim["ad_id"]): lim for lim in effective_limits
    }
    upcoming_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lim in upcoming_limits:
        upcoming_by_pair.setdefault((lim["scope_id"], lim["ad_id"]), []).append(lim)

    def _assemble(deliv: dict[str, Any]) -> dict[str, Any]:
        did = deliv["delivery_id"]
        d_outcomes = outcomes_by_deliv.get(did, [])
        d_secondaries = secondaries_by_deliv.get(did, [])

        funnel_reports = [o for o in d_outcomes if o["stage"] == "funnel"]
        outcome_reports = [o for o in d_outcomes if o["stage"] == "outcome"]

        qualifying_outcome = next(
            (o for o in outcome_reports if o["event"] == request["success_event"]),
            outcome_reports[0] if len(outcome_reports) == 1 else None,
        )
        primary_secondary = next(
            (s for s in d_secondaries if s["metric"] == request["secondary_metric"]),
            None,
        )

        primary_metric = _compute_primary_metric(
            request, deliv["spend_usd"], qualifying_outcome
        )

        if primary_secondary is not None:
            secondary_summary = {
                "report_id": primary_secondary["report_id"],
                "name": primary_secondary["metric"],
                "unit": "percent",
                "value": primary_secondary["rate_pct"],
                "exact_value": primary_secondary["exact_rate_pct"],
                "numerator": primary_secondary["numerator"],
                "denominator": primary_secondary["denominator"],
                "window_days": primary_secondary["window_days"],
                "reported_on": primary_secondary["reported_on"],
                "settles_on": primary_secondary["settles_on"],
                "status": primary_secondary["status"],
                "operator": primary_secondary["operator"],
                "limit": primary_secondary["limit_pct"],
                "meets_limit": primary_secondary["meets_limit"],
            }
        else:
            secondary_summary = {
                "report_id": None,
                "name": request["secondary_metric"],
                "unit": "percent",
                "value": None,
                "exact_value": None,
                "numerator": None,
                "denominator": None,
                "window_days": None,
                "reported_on": None,
                "settles_on": None,
                "status": "unavailable",
                "operator": request["secondary_operator"],
                "limit": request["secondary_limit_pct"],
                "meets_limit": None,
            }

        pair = (deliv["scope_id"], deliv["ad_id"])
        return {
            **deliv,
            "qualifying_outcome_report": qualifying_outcome,
            "qualifying_outcomes": qualifying_outcome["count"] if qualifying_outcome else None,
            "funnel_reports": funnel_reports,
            "other_outcome_reports": [
                o for o in outcome_reports if o is not qualifying_outcome
            ],
            "primary_metric": primary_metric,
            "secondary_metric": secondary_summary,
            "all_secondary_reports": d_secondaries,
            "effective_ad_limit": eff_limit_by_pair.get(pair),
            "upcoming_ad_limits": upcoming_by_pair.get(pair, []),
        }

    return {
        "case_id": request["case_id"],
        "campaign_id": request["campaign_id"],
        "as_of": cutoff,
        "objective": request["objective"],
        "success_event": request["success_event"],
        "secondary_metric": request["secondary_metric"],
        "secondary_operator": request["secondary_operator"],
        "secondary_limit_pct": request["secondary_limit_pct"],
        "deliveries": [_assemble(d) for d in deliv_bundle["deliveries"]],
        "peer_deliveries": [_assemble(d) for d in deliv_bundle["peer_deliveries"]],
    }


def get_case_performance_summary(
    case_id: str,
    *,
    as_of: str | None = None,
    eligible_only: bool = False,
    include_peer: bool = False,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Joined cutoff-filtered performance table for all deliveries of ``case_id``.

    Joins ``delivery_report``, latest ``outcome_reports`` (both funnel and
    qualifying outcome), latest ``secondary_reports``, and active/upcoming
    ``ad_limits`` — all strictly filtered by ``<= as_of``.
    """
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, ds_dir)

    deliv_bundle = get_delivery_reports(
        case_id,
        as_of=cutoff,
        eligible_only=eligible_only,
        include_peer=include_peer,
        dataset_dir=ds_dir,
    )
    outcome_bundle = _get_outcome_reports_impl(
        case_id,
        as_of=cutoff,
        latest_only=True,
        stage=None,
        include_peer=include_peer,
        dataset_dir=ds_dir,
        prefetched_deliv_bundle=deliv_bundle,
    )
    secondary_bundle = _get_secondary_reports_impl(
        case_id,
        as_of=cutoff,
        latest_only=True,
        metric=None,
        include_peer=include_peer,
        dataset_dir=ds_dir,
        prefetched_deliv_bundle=deliv_bundle,
    )
    limits_bundle = get_ad_limits(
        case_id, as_of=cutoff, eligible_scopes_only=eligible_only, include_history=False, dataset_dir=ds_dir
    )

    return _assemble_case_performance_summary(
        request,
        cutoff,
        deliv_bundle,
        outcome_bundle["reports"],
        secondary_bundle["reports"],
        limits_bundle["effective_limits"],
        limits_bundle["upcoming_limits"],
    )


def get_case_bundle(
    case_id: str,
    *,
    as_of: str | None = None,
    include_peer: bool = True,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Retrieve all cutoff-filtered evidence for a ``case_id`` in one call."""
    ds_dir = _resolve_dataset_dir(dataset_dir)
    request, cutoff = _resolve_case_and_cutoff(case_id, as_of, ds_dir)

    scopes_and_caps = get_scopes_and_caps(
        case_id,
        as_of=cutoff,
        eligible_only=False,
        include_peer_scopes=include_peer,
        dataset_dir=ds_dir,
    )
    deliv_bundle = get_delivery_reports(
        case_id,
        as_of=cutoff,
        eligible_only=False,
        include_peer=include_peer,
        dataset_dir=ds_dir,
    )
    all_outcomes = _get_outcome_reports_impl(
        case_id,
        as_of=cutoff,
        latest_only=False,
        stage=None,
        include_peer=include_peer,
        dataset_dir=ds_dir,
        prefetched_deliv_bundle=deliv_bundle,
    )
    all_secondaries = _get_secondary_reports_impl(
        case_id,
        as_of=cutoff,
        latest_only=False,
        metric=None,
        include_peer=include_peer,
        dataset_dir=ds_dir,
        prefetched_deliv_bundle=deliv_bundle,
    )
    perf = _assemble_case_performance_summary(
        request,
        cutoff,
        deliv_bundle,
        [r for r in all_outcomes["reports"] if r["is_latest_as_of"]],
        [r for r in all_secondaries["reports"] if r["is_latest_as_of"]],
        scopes_and_caps["effective_ad_limits"],
        scopes_and_caps["upcoming_ad_limits"],
    )
    perf_by_deliv = {d["delivery_id"]: d for d in perf["deliveries"]}

    return {
        "request": request,
        "as_of": cutoff,
        "brief": get_campaign_brief(case_id, dataset_dir=ds_dir),
        "scopes_and_caps": scopes_and_caps,
        "creatives": get_ad_creatives(
            case_id, include_peer_ads=include_peer, as_of=cutoff, dataset_dir=ds_dir
        ),
        "video_segment_metrics": get_video_segment_metrics(
            case_id, as_of=cutoff, dataset_dir=ds_dir
        ),
        "ab_tests": _get_ab_tests_impl(
            case_id,
            as_of=cutoff,
            include_delivery_metrics=True,
            dataset_dir=ds_dir,
            prefetched_deliveries=perf["deliveries"],
            prefetched_perf=perf_by_deliv,
        ),
        "performance_summary": perf,
        "outcome_reports": all_outcomes,
        "secondary_reports": all_secondaries,
    }
