"""Fast, resumable concurrent batch runner for HackerRank Orchestrate (December 2026).

Generates ``output.csv`` matching ``dataset/output.csv`` / ``dataset/sample_output.csv``
exact headers and column formatting, with incremental JSONL checkpointing,
configurable worker concurrency, per-case hard timeouts, transient error retries
with fallback models, live progress/ETA logging, and strict per-row validation.

Notes on dataset scope:
- ``--source scored`` (default): 500 scored requests in ``dataset/marketing_requests.csv``
  (the exact contract required for HackerRank ``output.csv`` submission).
- ``--source sample``: 37 sample requests in ``dataset/sample_marketing_requests.csv``.
- ``--source all``: all 537 requests (37 sample + 500 scored in exact CSV order).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

_CODE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from agent import (  # noqa: E402
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SEC,
    DEFAULT_TRANSIENT_ATTEMPTS,
    OUTPUT_KEYS,
    PlanParseError,
    resolve_model_chain,
    run_case,
    validate_plan,
)
from tools import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    close_connections,
    get_case_bundle,
    list_requests,
)

CSV_COLUMNS = ("case_id",) + OUTPUT_KEYS
JSON_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)

DEFAULT_OUTPUT_PATH = _REPO_ROOT / "output.csv"
DEFAULT_CHECKPOINT_DIR = _CODE_DIR / ".checkpoints"
DEFAULT_WORKERS = 3
DEFAULT_BATCH_THINKING_LEVEL = "low"
DEFAULT_STAGGER_SEC = 0.4


# ---------------------------------------------------------------------------
# Formatting, validation, and CSV I/O helpers
# ---------------------------------------------------------------------------


def _format_duration(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:
        return "0s"
    sec = int(round(seconds))
    if sec < 60:
        return f"{sec}s"
    minutes, rem_s = divmod(sec, 60)
    if minutes < 60:
        return f"{minutes}m" if rem_s == 0 or minutes >= 10 else f"{minutes}m {rem_s}s"
    hours, rem_m = divmod(minutes, 60)
    return f"{hours}h {rem_m}m"


def _format_unallocated_csv(value: Any) -> str:
    num = round(float(value), 2)
    if num.is_integer():
        return str(int(num))
    return f"{num:.2f}".rstrip("0").rstrip(".")


def plan_to_csv_row(case_id: str, plan: dict[str, Any]) -> dict[str, str]:
    """Convert a validated ``plan`` dict into exact CSV string cells (compact single-line JSON)."""
    row: dict[str, str] = {"case_id": case_id}
    for col in JSON_COLUMNS:
        row[col] = json.dumps(plan[col], ensure_ascii=False, separators=(",", ":"))
    row["unallocated_budget_usd"] = _format_unallocated_csv(plan["unallocated_budget_usd"])
    rationale = " ".join(str(plan["rationale"]).splitlines()).strip()
    row["rationale"] = rationale
    return row


def validate_row_for_csv(
    case_id: str,
    plan: dict[str, Any],
    bundle: dict[str, Any],
) -> list[str]:
    """Validate both domain rules (``validate_plan``) and CSV/JSON serialization invariants."""
    errors: list[str] = []

    if not isinstance(plan, dict):
        return [f"{case_id}: plan must be a dict, got {type(plan).__name__}"]

    for key in OUTPUT_KEYS:
        if key not in plan:
            errors.append(f"Missing required key: {key}")
    if errors:
        return errors

    # Verify JSON array columns serialize cleanly as compact single-line JSON arrays of objects
    for col in JSON_COLUMNS:
        val = plan[col]
        if not isinstance(val, list):
            errors.append(f"{col} must be a JSON array (list), got {type(val).__name__}")
            continue
        for idx, elem in enumerate(val):
            if not isinstance(elem, dict):
                errors.append(f"{col}[{idx}] must be an object (dict), got {type(elem).__name__}")
        try:
            dumped = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
            if "\n" in dumped or "\r" in dumped:
                errors.append(f"{col} serialized JSON contains raw newline")
            reloaded = json.loads(dumped)
            if not isinstance(reloaded, list):
                errors.append(f"{col} did not round-trip as JSON array")
        except (TypeError, ValueError) as exc:
            errors.append(f"{col} JSON serialization failed: {exc}")

    # Verify rationale is a non-empty string
    rationale = plan.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string")

    # Domain checks: budget + unallocated == case budget, caps, eligibility, secondary limit, cutoff source_ids
    errors.extend(validate_plan(plan, bundle))
    return errors


def write_output_csv(
    output_path: Path,
    case_ids: Sequence[str],
    records_by_case: dict[str, dict[str, Any]],
) -> int:
    """Atomically write ``output.csv`` in exact ``case_ids`` order (UTF-8, LF line endings)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    written = 0
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(CSV_COLUMNS),
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for cid in case_ids:
            rec = records_by_case.get(cid)
            if rec is None:
                continue
            row = plan_to_csv_row(cid, rec["plan"])
            writer.writerow(row)
            written += 1
        handle.flush()
        os.fsync(handle.fileno())

    os.replace(tmp_path, output_path)
    return written


def verify_output_csv(
    output_path: Path,
    expected_case_ids: Sequence[str],
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> list[str]:
    """Read back generated ``output.csv`` and verify header, LF endings, order, and JSON cells."""
    errors: list[str] = []
    if not output_path.is_file():
        return [f"Output CSV not found: {output_path}"]

    raw_bytes = output_path.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append("Output CSV contains CRLF line endings; UTF-8 LF is required.")
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"Output CSV is not valid UTF-8: {exc}")
        return errors

    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            errors.append(f"Header mismatch: got {reader.fieldnames}, expected {list(CSV_COLUMNS)}")
            return errors
        rows = list(reader)

    got_ids = [r["case_id"] for r in rows]
    expected_list = list(expected_case_ids)
    if got_ids != expected_list:
        missing = [cid for cid in expected_list if cid not in set(got_ids)]
        extra = [cid for cid in got_ids if cid not in set(expected_list)]
        errors.append(
            f"case_id coverage/order mismatch: expected {len(expected_list)}, got {len(got_ids)} "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )

    for row in rows:
        cid = row["case_id"]
        parsed_plan: dict[str, Any] = {"rationale": row["rationale"]}
        parse_ok = True
        for col in JSON_COLUMNS:
            cell = row[col]
            if "\n" in cell or "\r" in cell:
                errors.append(f"{cid}: {col} contains newline")
            try:
                val = json.loads(cell)
                if not isinstance(val, list):
                    errors.append(f"{cid}: {col} is not a JSON array")
                    parse_ok = False
                parsed_plan[col] = val
            except json.JSONDecodeError as exc:
                errors.append(f"{cid}: invalid JSON in {col}: {exc}")
                parse_ok = False

        try:
            parsed_plan["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
        except ValueError:
            errors.append(f"{cid}: invalid unallocated_budget_usd={row['unallocated_budget_usd']!r}")
            parse_ok = False

        if parse_ok:
            bundle = get_case_bundle(cid, include_peer=True, dataset_dir=dataset_dir)
            row_errs = validate_row_for_csv(cid, parsed_plan, bundle)
            for err in row_errs:
                errors.append(f"{cid}: {err}")

    return errors


# ---------------------------------------------------------------------------
# Incremental JSONL checkpointing
# ---------------------------------------------------------------------------


def load_checkpoint(
    checkpoint_path: Path,
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    revalidate: bool = True,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Load valid completed case records from a JSONL checkpoint file.

    Returns ``(records_by_case_id, skipped_invalid_count)``. Later lines for the
    same ``case_id`` supersede earlier ones; truncated/corrupted lines are
    safely ignored so interrupted runs resume cleanly.
    """
    records: dict[str, dict[str, Any]] = {}
    skipped_invalid = 0
    if not checkpoint_path.is_file():
        return records, skipped_invalid

    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                skipped_invalid += 1
                continue
            cid = rec.get("case_id")
            plan = rec.get("plan")
            if not isinstance(cid, str) or not isinstance(plan, dict):
                skipped_invalid += 1
                continue
            if revalidate:
                try:
                    bundle = get_case_bundle(cid, include_peer=True, dataset_dir=dataset_dir)
                    errs = validate_row_for_csv(cid, plan, bundle)
                except Exception:
                    errs = ["failed to load bundle for checkpoint validation"]
                if errs:
                    skipped_invalid += 1
                    continue
            records[cid] = rec

    return records, skipped_invalid


def append_checkpoint_record(checkpoint_path: Path, record: dict[str, Any]) -> None:
    """Append one completed case record to the JSONL checkpoint file and fsync."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with checkpoint_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _extract_total_tokens(metadata: dict[str, Any]) -> int:
    total = 0
    for att in metadata.get("attempts", []):
        usage = att.get("usage") or {}
        if isinstance(usage.get("total_tokens"), int):
            total += usage["total_tokens"]
        else:
            total += int(usage.get("total_input_tokens") or 0) + int(
                usage.get("total_output_tokens") or 0
            )
    return total


def _summarize_usage(records_by_case: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
    by_model: dict[str, dict[str, int]] = {}
    for rec in records_by_case.values():
        meta = rec.get("metadata") or {}
        for att in meta.get("attempts", []):
            model = att.get("model_used") or meta.get("model") or "unknown"
            usage = att.get("usage") or {}
            bucket = by_model.setdefault(
                model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            )
            bucket["calls"] += 1
            inp = int(usage.get("total_input_tokens") or 0)
            out = int(usage.get("total_output_tokens") or 0)
            tot = int(usage.get("total_tokens") or (inp + out))
            bucket["input_tokens"] += inp
            bucket["output_tokens"] += out
            bucket["total_tokens"] += tot
    return by_model


# ---------------------------------------------------------------------------
# Concurrent batch execution
# ---------------------------------------------------------------------------


def select_case_ids(
    *,
    source: str = "scored",
    limit: int | None = None,
    explicit_case_ids: Sequence[str] | None = None,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> list[str]:
    """Return ordered list of ``case_id``s matching dataset CSV order."""
    if explicit_case_ids:
        all_known = {r["case_id"] for r in list_requests("all", dataset_dir=dataset_dir)}
        selected: list[str] = []
        for cid in explicit_case_ids:
            clean = cid.strip()
            if not clean:
                continue
            if clean not in all_known:
                raise KeyError(f"Unknown case_id in --case-ids: {clean!r}")
            if clean not in selected:
                selected.append(clean)
        return selected[:limit] if limit is not None else selected

    requests = list_requests(source, dataset_dir=dataset_dir)
    ids = [r["case_id"] for r in requests]
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        ids = ids[:limit]
    return ids


def run_batch(
    *,
    source: str = "scored",
    limit: int | None = None,
    explicit_case_ids: Sequence[str] | None = None,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    checkpoint_path: Path | str | None = None,
    workers: int = DEFAULT_WORKERS,
    model: str | None = None,
    fallback_models: Sequence[str] | str | None = None,
    thinking_level: str = DEFAULT_BATCH_THINKING_LEVEL,
    attach_media: bool = False,
    compact_bundle: bool = True,
    timeout_sec: float | None = None,
    max_transient_attempts: int = DEFAULT_TRANSIENT_ATTEMPTS,
    max_retries: int = 2,
    stagger_sec: float = DEFAULT_STAGGER_SEC,
    resume: bool = True,
    verbose_agent: bool = False,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    case_runner: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = run_case,
    stream: Any = None,
) -> dict[str, Any]:
    """Run the resumable concurrent batch and write validated ``output.csv``."""
    log_stream = stream if stream is not None else sys.stderr
    out_file = Path(output_path).resolve()
    ckpt_file = (
        Path(checkpoint_path).resolve()
        if checkpoint_path is not None
        else (DEFAULT_CHECKPOINT_DIR / f"checkpoint_{source}.jsonl").resolve()
    )
    failures_file = ckpt_file.with_name(ckpt_file.stem + "_failures.jsonl")

    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    target_case_ids = select_case_ids(
        source=source,
        limit=limit,
        explicit_case_ids=explicit_case_ids,
        dataset_dir=dataset_dir,
    )
    total_cases = len(target_case_ids)
    model_chain = resolve_model_chain(model, fallback_models, log_progress=False)
    resolved_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else float(os.environ.get("GEMINI_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
    )

    records_by_case: dict[str, dict[str, Any]] = {}
    skipped_invalid_ckpt = 0
    if resume:
        loaded, skipped_invalid_ckpt = load_checkpoint(
            ckpt_file, dataset_dir=dataset_dir, revalidate=True
        )
        for cid in target_case_ids:
            if cid in loaded:
                records_by_case[cid] = loaded[cid]
    elif ckpt_file.exists():
        ckpt_file.unlink()

    resumed_count = len(records_by_case)
    pending_case_ids = [cid for cid in target_case_ids if cid not in records_by_case]

    print(
        (
            f"[batch] source={source} total={total_cases} resumed={resumed_count} "
            f"pending={len(pending_case_ids)} workers={workers} "
            f"models={model_chain} thinking={thinking_level} media={attach_media} "
            f"timeout={resolved_timeout:.0f}s checkpoint={ckpt_file}"
        ),
        file=log_stream,
        flush=True,
    )
    if skipped_invalid_ckpt:
        print(
            f"[batch] ignored {skipped_invalid_ckpt} invalid/partial checkpoint line(s); will re-run them",
            file=log_stream,
            flush=True,
        )

    io_lock = threading.Lock()
    batch_start = time.monotonic()
    completed_this_run = 0
    succeeded_this_run = 0
    failed_cases: list[dict[str, Any]] = []

    def _worker(idx: int, cid: str) -> tuple[str, dict[str, Any] | None, str | None, float]:
        if stagger_sec > 0 and idx < workers:
            time.sleep(stagger_sec * idx)
        t_case = time.monotonic()
        try:
            plan, metadata = case_runner(
                cid,
                model=model,
                fallback_models=fallback_models,
                thinking_level=thinking_level,
                attach_media=attach_media,
                compact_bundle=compact_bundle,
                timeout_sec=resolved_timeout,
                max_transient_attempts=max_transient_attempts,
                max_retries=max_retries,
                log_progress=verbose_agent,
                dataset_dir=dataset_dir,
            )
            bundle = get_case_bundle(cid, include_peer=True, dataset_dir=dataset_dir)
            row_errors = validate_row_for_csv(cid, plan, bundle)
            elapsed = time.monotonic() - t_case
            if row_errors:
                return cid, None, f"Row validation failed: {row_errors}", elapsed
            record = {
                "case_id": cid,
                "plan": plan,
                "metadata": metadata,
                "saved_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            }
            return cid, record, None, elapsed
        except (PlanParseError, Exception) as exc:
            elapsed = time.monotonic() - t_case
            return cid, None, f"{type(exc).__name__}: {exc}", elapsed

    interrupted = False
    if pending_case_ids:
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(_worker, idx, cid): cid
                    for idx, cid in enumerate(pending_case_ids)
                }
                for future in as_completed(future_map):
                    cid, record, err_msg, case_elapsed = future.result()
                    with io_lock:
                        completed_this_run += 1
                        done_total = resumed_count + completed_this_run
                        remaining = total_cases - done_total
                        wall_elapsed = max(time.monotonic() - batch_start, 0.001)
                        rate_per_sec = completed_this_run / wall_elapsed
                        eta_str = _format_duration(remaining / rate_per_sec) if remaining > 0 else "0s"

                        if record is not None:
                            append_checkpoint_record(ckpt_file, record)
                            records_by_case[cid] = record
                            succeeded_this_run += 1
                            meta = record.get("metadata") or {}
                            model_used = meta.get("model", "unknown")
                            toks = _extract_total_tokens(meta)
                            print(
                                (
                                    f"[{done_total}/{total_cases}] {cid} ok in {case_elapsed:.1f}s "
                                    f"(model={model_used}, tokens={toks}) | ETA {eta_str}"
                                ),
                                file=log_stream,
                                flush=True,
                            )
                        else:
                            fail_rec = {
                                "case_id": cid,
                                "error": err_msg,
                                "elapsed_sec": round(case_elapsed, 2),
                                "failed_at": datetime.now(timezone.utc)
                                .astimezone()
                                .isoformat(timespec="seconds"),
                            }
                            failed_cases.append(fail_rec)
                            append_checkpoint_record(failures_file, fail_rec)
                            print(
                                (
                                    f"[{done_total}/{total_cases}] {cid} FAILED in {case_elapsed:.1f}s "
                                    f"({err_msg}) | ETA {eta_str}"
                                ),
                                file=log_stream,
                                flush=True,
                            )
        except KeyboardInterrupt:
            interrupted = True
            print(
                "\n[batch] interrupted by user; flushing partial output.csv from saved checkpoints...",
                file=log_stream,
                flush=True,
            )

    rows_written = write_output_csv(out_file, target_case_ids, records_by_case)

    # Verify CSV only against the cases actually present if interrupted/failed, or full target list if complete
    expected_in_csv = (
        target_case_ids
        if len(records_by_case) == total_cases
        else [cid for cid in target_case_ids if cid in records_by_case]
    )
    csv_errors = verify_output_csv(out_file, expected_in_csv, dataset_dir=dataset_dir)
    usage_by_model = _summarize_usage(records_by_case)
    wall_total = round(time.monotonic() - batch_start, 2)

    print(
        (
            f"[batch] done in {_format_duration(wall_total)}: "
            f"written={rows_written}/{total_cases} (resumed={resumed_count}, "
            f"new_ok={succeeded_this_run}, failed={len(failed_cases)}, "
            f"csv_errors={len(csv_errors)}) -> {out_file}"
        ),
        file=log_stream,
        flush=True,
    )
    if usage_by_model:
        print(f"[batch] token usage by model: {json.dumps(usage_by_model)}", file=log_stream, flush=True)
    if csv_errors:
        print(f"[batch] CSV validation errors: {csv_errors[:5]}", file=log_stream, flush=True)

    return {
        "source": source,
        "total_cases": total_cases,
        "resumed": resumed_count,
        "new_ok": succeeded_this_run,
        "failed": len(failed_cases),
        "failed_case_ids": [f["case_id"] for f in failed_cases],
        "rows_written": rows_written,
        "output_path": str(out_file),
        "checkpoint_path": str(ckpt_file),
        "csv_errors": csv_errors,
        "usage_by_model": usage_by_model,
        "wall_sec": wall_total,
        "interrupted": interrupted,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable concurrent batch runner generating output.csv for HackerRank Orchestrate."
    )
    parser.add_argument(
        "--source",
        default="scored",
        choices=["scored", "sample", "all"],
        help=(
            "Which request set to run: 'scored' (500 rows, required for submission output.csv), "
            "'sample' (37 rows), or 'all' (537 rows: 37 sample + 500 scored). Default: scored."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N cases from the selected source (useful for smoke tests).",
    )
    parser.add_argument(
        "--case-ids",
        default=None,
        help="Optional comma-separated list of explicit case_ids to run.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--checkpoint-file",
        default=None,
        help="Path to JSONL checkpoint file (default: code/.checkpoints/checkpoint_<source>.jsonl).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Concurrent worker threads (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Primary Gemini model (default: GEMINI_MODEL env var or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--fallback-model",
        default=None,
        help=(
            "Comma-separated fallback Gemini model(s), or 'none' to disable "
            f"(default: {','.join(DEFAULT_FALLBACK_MODELS)})."
        ),
    )
    parser.add_argument(
        "--thinking-level",
        default=DEFAULT_BATCH_THINKING_LEVEL,
        choices=["minimal", "low", "medium", "high", "xhigh"],
        help=f"Gemini thinking level (default: {DEFAULT_BATCH_THINKING_LEVEL}).",
    )
    media_group = parser.add_mutually_exclusive_group()
    media_group.add_argument(
        "--with-media",
        action="store_true",
        help="Attach inline creative video/image assets to LLM calls.",
    )
    media_group.add_argument(
        "--no-media",
        action="store_true",
        help="Do not attach inline creative media (default in batch mode for speed).",
    )
    parser.add_argument(
        "--no-compact-bundle",
        action="store_true",
        help="Send full pretty-printed bundle JSON instead of compact lossless JSON.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-request timeout in seconds (default: GEMINI_TIMEOUT_SEC or {DEFAULT_TIMEOUT_SEC}).",
    )
    parser.add_argument(
        "--transient-attempts",
        type=int,
        default=DEFAULT_TRANSIENT_ATTEMPTS,
        help=f"Max transient retry attempts per model (default: {DEFAULT_TRANSIENT_ATTEMPTS}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max JSON/validation repair retries per case (default: 2).",
    )
    parser.add_argument(
        "--stagger-sec",
        type=float,
        default=DEFAULT_STAGGER_SEC,
        help=f"Initial worker launch stagger in seconds to avoid burst 429s (default: {DEFAULT_STAGGER_SEC}).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore and overwrite any existing checkpoint file.",
    )
    parser.add_argument(
        "--verbose-agent",
        action="store_true",
        help="Also print per-attempt [t+...s] logs from agent.run_case.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    explicit_ids = (
        [c.strip() for c in args.case_ids.split(",") if c.strip()]
        if args.case_ids
        else None
    )
    try:
        summary = run_batch(
            source=args.source,
            limit=args.limit,
            explicit_case_ids=explicit_ids,
            output_path=args.output,
            checkpoint_path=args.checkpoint_file,
            workers=args.workers,
            model=args.model,
            fallback_models=args.fallback_model,
            thinking_level=args.thinking_level,
            attach_media=bool(args.with_media),
            compact_bundle=not args.no_compact_bundle,
            timeout_sec=args.timeout,
            max_transient_attempts=args.transient_attempts,
            max_retries=args.max_retries,
            stagger_sec=args.stagger_sec,
            resume=not args.no_resume,
            verbose_agent=args.verbose_agent,
        )
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        close_connections()

    if summary["interrupted"] or summary["failed"] > 0 or summary["csv_errors"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
