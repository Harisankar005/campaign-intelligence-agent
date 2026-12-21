"""Official CLI entry point, batch runner, durable checkpointing, and atomic output.csv writer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

# Support both `python code/main.py` and `python -m code.main` from repo root
_CODE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CODE_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.agent import AGENT_CODE_VERSION, AgentConfig, CampaignAgent, CaseExecutionResult, is_straightforward_request
from code.tools import needs_constraint_tool
from code.evidence import build_case_evidence
from code.media import (
    DEFAULT_PROMPT_VERSION as MEDIA_PROMPT_VERSION,
    SCHEMA_VERSION as MEDIA_SCHEMA_VERSION,
    MediaInspector,
    MediaObservationCache,
    resolve_safe_media_path,
)
from code.model_client import (
    ConfigurationError,
    ImageInput,
    ModelConfig,
    ModelPricing,
    RuntimeModelClient,
    ToolDeclaration,
    UsageLedger,
    next_quota_reset_utc,
    redact_secrets,
    verify_groq_quotas,
)
from code.output_schema import OUTPUT_CSV_COLUMNS, validate_output_csv, validate_output_row
from code.prompts import PROMPT_VERSION, get_prompt_fingerprint
from code.repository import DatasetRepository
from code.schemas import RequestRecord


def compute_dataset_fingerprint(dataset_dir: Path) -> str:
    """Compute SHA-256 fingerprint over SQLite databases, request CSVs, briefs, and media assets."""
    h = hashlib.sha256()
    targets: list[tuple[str, Path]] = []
    for p in sorted(dataset_dir.glob("*.sqlite")):
        targets.append((p.name, p))
    for csv_name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        cp = dataset_dir / csv_name
        if cp.exists():
            targets.append((csv_name, cp))
    briefs_dir = dataset_dir / "campaign_briefs"
    if briefs_dir.exists():
        for p in sorted(briefs_dir.glob("*.md")):
            targets.append((f"campaign_briefs/{p.name}", p))
    media_dir = dataset_dir / "media"
    if media_dir.exists():
        media_files = sorted(
            (p for p in media_dir.rglob("*") if p.is_file()),
            key=lambda p: p.relative_to(dataset_dir).as_posix(),
        )
        for p in media_files:
            targets.append((p.relative_to(dataset_dir).as_posix(), p))
    for rel_key, path in targets:
        h.update(rel_key.encode("utf-8"))
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def compute_code_and_prompt_fingerprint() -> str:
    """Compute SHA-256 fingerprint over prompt templates and core runtime modules."""
    h = hashlib.sha256()
    h.update(f"{AGENT_CODE_VERSION}|{PROMPT_VERSION}|{get_prompt_fingerprint()}".encode("utf-8"))
    h.update(f"|{MEDIA_PROMPT_VERSION}|{MEDIA_SCHEMA_VERSION}".encode("utf-8"))
    for fname in (
        "agent.py",
        "tools.py",
        "constraints.py",
        "optimizer.py",
        "metrics.py",
        "comparisons.py",
        "media.py",
        "model_client.py",
        "output_schema.py",
        "repository.py",
        "schemas.py",
        "main.py",
    ):
        p = _CODE_DIR / fname
        if p.exists():
            h.update(fname.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def compute_checkpoint_key(
    *,
    request: RequestRecord,
    dataset_fingerprint: str,
    code_fingerprint: str,
    model_config: ModelConfig,
    agent_config: AgentConfig,
) -> str:
    """Build deterministic checkpoint key invalidating on request, data, code/prompt, or model changes."""
    payload = {
        "request": json.loads(request.model_dump_json()),
        "dataset_fingerprint": dataset_fingerprint,
        "code_fingerprint": code_fingerprint,
        "model": {
            "provider": model_config.provider,
            "primary_model": model_config.primary_model,
            "vision_model": model_config.vision_model,
            "fallback_model": model_config.fallback_model,
            "compact_model": model_config.compact_model,
            "primary_candidates": model_config.primary_candidates,
            "vision_candidates": model_config.vision_candidates,
            "fallback_candidates": model_config.fallback_candidates,
            "compact_candidates": model_config.compact_candidates,
        },
        "agent_config": agent_config.model_dump(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix="tmp_ck_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_output_csv(output_path: Path, rows: list[dict[str, str]]) -> None:
    """Atomically write UTF-8 LF output.csv with exact column order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="tmp_out_", suffix=".csv", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            writer = csv.DictWriter(f, fieldnames=list(OUTPUT_CSV_COLUMNS), lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _load_valid_checkpoint(
    *,
    checkpoint_path: Path,
    expected_key: str,
    repo: DatasetRepository,
    request: RequestRecord,
    expected_provider: str | None = None,
    expected_dataset_fp: str | None = None,
    allow_migrated_pass: bool = False,
) -> tuple[CaseExecutionResult | None, str]:
    """Load and validate a reusable checkpoint; return (result, status_reason)."""
    if not checkpoint_path.exists():
        return None, "missing"
    try:
        raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except Exception:
        return None, "corrupt_json"
    if raw.get("provider") == "mock" and expected_provider != "mock":
        return None, "mock_provider_rejected"
    mig = raw.get("migration_audit")
    is_migrated_pass = (
        isinstance(mig, dict)
        and mig.get("independent_verdict") == "PASS"
        and bool(expected_dataset_fp and mig.get("dataset_fingerprint") == expected_dataset_fp)
    )
    if raw.get("checkpoint_key") != expected_key and not (allow_migrated_pass and is_migrated_pass):
        return None, "key_mismatch"
    if isinstance(mig, dict):
        if mig.get("independent_verdict") != "PASS":
            return None, "migration_verdict_not_pass"
        if expected_dataset_fp and mig.get("dataset_fingerprint") != expected_dataset_fp:
            return None, "migration_dataset_mismatch"
    status = raw.get("execution_status")
    if status not in ("success", "conservatively_blocked"):
        return None, f"status_not_reusable:{status}"
    csv_dict = raw.get("csv_dict")
    if not isinstance(csv_dict, dict):
        return None, "missing_csv_dict"

    bundle = build_case_evidence(repo, request)
    violations = validate_output_row(csv_dict, bundle)
    if violations:
        return None, f"validation_failed:{violations[0]}"

    try:
        res = CaseExecutionResult.model_validate(raw["result"])
        return res, "reused"
    except Exception:
        return None, "result_schema_mismatch"


def _aggregate_usage_dicts(usage_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-model call counts, tokens, and costs across usage_summary dicts."""
    by_model: dict[tuple[str, str], dict[str, Any]] = {}
    total_calls = 0
    total_in = 0
    total_out = 0
    total_tok = 0
    missing_usage = 0
    missing_pricing = 0
    total_cost = Decimal("0")

    for us in usage_dicts:
        if not isinstance(us, dict):
            continue
        for pm in us.get("per_model", []):
            key = (str(pm.get("provider", "unknown")), str(pm.get("model_id", "unknown")))
            bucket = by_model.setdefault(
                key,
                {
                    "provider": key[0],
                    "model_id": key[1],
                    "calls": 0,
                    "fallback_calls": 0,
                    "error_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "calls_missing_usage": 0,
                    "estimated_cost_usd": Decimal("0"),
                    "calls_missing_pricing": 0,
                },
            )
            calls = int(pm.get("calls", 0))
            in_t = int(pm.get("input_tokens", 0) or 0)
            out_t = int(pm.get("output_tokens", 0) or 0)
            tot_t = int(pm.get("total_tokens", 0) or 0)
            miss_u = int(pm.get("calls_missing_usage", 0))
            miss_p = int(pm.get("calls_missing_pricing", 0))
            bucket["calls"] += calls
            bucket["fallback_calls"] += int(pm.get("fallback_calls", 0))
            bucket["error_calls"] += int(pm.get("error_calls", 0))
            bucket["input_tokens"] += in_t
            bucket["output_tokens"] += out_t
            bucket["total_tokens"] += tot_t
            bucket["calls_missing_usage"] += miss_u
            bucket["calls_missing_pricing"] += miss_p

            total_calls += calls
            total_in += in_t
            total_out += out_t
            total_tok += tot_t
            missing_usage += miss_u
            missing_pricing += miss_p
            if pm.get("estimated_cost_usd") is not None:
                c_val = Decimal(str(pm["estimated_cost_usd"]))
                bucket["estimated_cost_usd"] += c_val
                total_cost += c_val

    return {
        "total_calls": total_calls,
        "total_input_tokens": total_in if (total_calls > 0 and missing_usage < total_calls) else None,
        "total_output_tokens": total_out if (total_calls > 0 and missing_usage < total_calls) else None,
        "total_tokens": total_tok if (total_calls > 0 and missing_usage < total_calls) else None,
        "calls_missing_usage": missing_usage,
        "estimated_total_cost_usd": str(total_cost) if (total_calls > 0 and missing_pricing < total_calls) else None,
        "calls_missing_pricing": missing_pricing,
        "per_model": [
            {
                **b,
                "estimated_cost_usd": str(b["estimated_cost_usd"]) if b["calls_missing_pricing"] < b["calls"] else None,
            }
            for b in sorted(by_model.values(), key=lambda x: (x["provider"], x["model_id"]))
        ],
    }


def _aggregate_case_usage(results: list[CaseExecutionResult]) -> dict[str, Any]:
    """Aggregate per-model call counts, tokens, and costs across executed and resumed cases."""
    return _aggregate_usage_dicts([r.trace.usage_summary or {} for r in results])


def _attempt_signature(case_id: str, trace_dict: dict[str, Any]) -> str:
    """Deterministic signature for deduplicating recorded case execution attempts."""
    payload = {
        "case_id": case_id,
        "elapsed_ms": trace_dict.get("elapsed_ms"),
        "execution_status": trace_dict.get("execution_status"),
        "agent_code_version": trace_dict.get("agent_code_version"),
        "prompt_version": trace_dict.get("prompt_version"),
        "usage_summary": trace_dict.get("usage_summary"),
        "tool_calls": [
            {"name": t.get("tool_name"), "call_id": t.get("call_id"), "ok": t.get("ok")}
            for t in (trace_dict.get("tool_calls") or [])
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]


def _record_attempt_usage(
    ledger_path: Path,
    *,
    attempt_id: str,
    case_id: str,
    execution_status: str,
    usage_summary: dict[str, Any],
    source: str,
    lock: threading.Lock | None = None,
) -> None:
    """Persist a case execution attempt's usage record without duplicating existing signatures."""
    def _do() -> None:
        existing: dict[str, Any] = {"attempts": {}}
        if ledger_path.exists():
            try:
                existing = json.loads(ledger_path.read_text(encoding="utf-8"))
                if not isinstance(existing.get("attempts"), dict):
                    existing = {"attempts": {}}
            except Exception:
                existing = {"attempts": {}}
        if attempt_id not in existing["attempts"]:
            existing["attempts"][attempt_id] = {
                "case_id": case_id,
                "execution_status": execution_status,
                "source": source,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "usage_summary": usage_summary,
            }
            _atomic_write_json(ledger_path, existing)

    if lock is not None:
        with lock:
            _do()
    else:
        _do()


def migrate_checkpoints_audited(
    *,
    repo: DatasetRepository,
    requests: list[RequestRecord],
    model_config: ModelConfig,
    agent_config: AgentConfig,
    checkpoint_dir: Path,
    trace_dir: Path,
) -> dict[str, Any]:
    """Independently evaluate all existing checkpoints, preserve PASS with original traces, and archive non-PASS for rerun."""
    from code.evaluation.main import evaluate_case
    from code.evaluation.raw_source import RawDatasetReader

    dataset_fp = compute_dataset_fingerprint(repo.dataset_dir)
    code_fp = compute_code_and_prompt_fingerprint()
    ledger_path = checkpoint_dir.parent / "attempt_usage_ledger.json"
    archive_dir = checkpoint_dir.parent / "archived_non_pass"
    archive_ck_dir = archive_dir / "checkpoints"
    archive_tr_dir = archive_dir / "traces"

    reader = RawDatasetReader(repo.dataset_dir)
    req_by_id = {r.case_id: r for r in requests}
    raw_reqs = {
        r.case_id: r
        for r in reader.load_requests(repo.dataset_dir / "marketing_requests.csv")
    }

    preserved_pass: list[str] = []
    quarantined_rerun: list[dict[str, Any]] = []
    skipped_unknown: list[str] = []

    try:
        for ck_path in sorted(checkpoint_dir.glob("*.json")):
            cid = ck_path.stem
            raw = json.loads(ck_path.read_text(encoding="utf-8"))
            tr_path = trace_dir / f"{cid}.json"
            tr_data = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else raw.get("result", {}).get("trace")
            if isinstance(tr_data, dict):
                _record_attempt_usage(
                    ledger_path,
                    attempt_id=_attempt_signature(cid, tr_data),
                    case_id=cid,
                    execution_status=str(raw.get("execution_status") or tr_data.get("execution_status") or "unknown"),
                    usage_summary=tr_data.get("usage_summary") or {},
                    source="pre_migration_checkpoint",
                )

            req_obj = req_by_id.get(cid)
            raw_req = raw_reqs.get(cid)
            if req_obj is None or raw_req is None:
                skipped_unknown.append(cid)
                continue

            if raw.get("provider") == "mock" and model_config.provider != "mock":
                verdict = "FAIL"
                failures = ["mock_provider_rejected"]
                reviews: list[str] = []
            else:
                cd = reader.reconstruct_case(raw_req)
                ev = evaluate_case(
                    case_data=cd,
                    csv_row=raw.get("csv_dict"),
                    trace_data=tr_data if isinstance(tr_data, dict) else None,
                    dataset_dir=repo.dataset_dir,
                )
                verdict = ev.verdict
                failures = ev.failures
                reviews = ev.review_flags

            if verdict == "PASS" and raw.get("execution_status") in ("success", "conservatively_blocked"):
                target_key = compute_checkpoint_key(
                    request=req_obj,
                    dataset_fingerprint=dataset_fp,
                    code_fingerprint=code_fp,
                    model_config=model_config,
                    agent_config=agent_config,
                )
                mig_meta = raw.get("migration_audit")
                orig_key = (
                    mig_meta.get("original_checkpoint_key")
                    if isinstance(mig_meta, dict) and mig_meta.get("original_checkpoint_key")
                    else raw.get("checkpoint_key")
                )
                orig_trace = raw.get("result", {}).get("trace", {})
                raw["migration_audit"] = {
                    "original_checkpoint_key": orig_key,
                    "target_checkpoint_key": target_key,
                    "dataset_fingerprint": dataset_fp,
                    "code_fingerprint": code_fp,
                    "independent_verdict": "PASS",
                    "original_execution_status": raw.get("execution_status"),
                    "original_agent_code_version": orig_trace.get("agent_code_version"),
                    "original_prompt_version": orig_trace.get("prompt_version"),
                    "migrated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                raw["checkpoint_key"] = target_key
                _atomic_write_json(ck_path, raw)
                if not tr_path.exists() and isinstance(tr_data, dict):
                    _atomic_write_json(tr_path, tr_data)
                preserved_pass.append(cid)
            else:
                archive_ck_dir.mkdir(parents=True, exist_ok=True)
                archive_tr_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(ck_path), str(archive_ck_dir / ck_path.name))
                if tr_path.exists():
                    shutil.move(str(tr_path), str(archive_tr_dir / tr_path.name))
                quarantined_rerun.append(
                    {
                        "case_id": cid,
                        "original_status": raw.get("execution_status"),
                        "independent_verdict": verdict,
                        "failures": failures,
                        "review_flags": reviews,
                    }
                )
    finally:
        reader.close()

    audit = {
        "migrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": dataset_fp,
        "target_code_fingerprint": code_fp,
        "total_inspected": len(preserved_pass) + len(quarantined_rerun) + len(skipped_unknown),
        "preserved_pass_count": len(preserved_pass),
        "quarantined_for_rerun_count": len(quarantined_rerun),
        "skipped_unknown_count": len(skipped_unknown),
        "preserved_pass_case_ids": preserved_pass,
        "quarantined_cases": quarantined_rerun,
    }
    _atomic_write_json(checkpoint_dir.parent / "checkpoint_migration_audit.json", audit)
    return audit


def run_batch(
    *,
    repo: DatasetRepository,
    requests: list[RequestRecord],
    output_path: Path,
    model_client: RuntimeModelClient,
    agent_config: AgentConfig,
    checkpoint_dir: Path,
    trace_dir: Path,
    media_cache_dir: Path,
    concurrency: int = 4,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute a batch of requests with durable checkpoints, traces, accounting, and atomic CSV output."""
    t_batch_start = time.monotonic()
    dataset_fp = compute_dataset_fingerprint(repo.dataset_dir)
    code_fp = compute_code_and_prompt_fingerprint()

    media_cache = MediaObservationCache(media_cache_dir)
    media_inspector = MediaInspector(
        dataset_dir=repo.dataset_dir,
        model_client=model_client,
        cache=media_cache,
    )
    agent = CampaignAgent(
        repo=repo,
        model_client=model_client,
        media_inspector=media_inspector,
        config=agent_config,
    )

    is_mock_provider = model_client.config.provider == "mock"
    is_prod_checkpoint_dir = checkpoint_dir.resolve() == (_CODE_DIR / ".cache" / "checkpoints").resolve()
    persist_checkpoints = not (is_mock_provider and is_prod_checkpoint_dir)
    attempt_ledger_path = checkpoint_dir.parent / "attempt_usage_ledger.json"
    attempt_ledger_lock = threading.Lock()

    results_by_id: dict[str, CaseExecutionResult] = {}
    checkpoint_events: Counter[str] = Counter()
    lock = threading.Lock()
    to_execute_heavy: list[tuple[RequestRecord, str, Path]] = []
    to_execute_light_complex: list[tuple[RequestRecord, str, Path]] = []
    to_execute_compact: list[tuple[RequestRecord, str, Path]] = []

    for req in requests:
        ck_key = compute_checkpoint_key(
            request=req,
            dataset_fingerprint=dataset_fp,
            code_fingerprint=code_fp,
            model_config=model_client.config,
            agent_config=agent_config,
        )
        ck_path = checkpoint_dir / f"{req.case_id}.json"
        if resume and persist_checkpoints:
            cached_res, reason = _load_valid_checkpoint(
                checkpoint_path=ck_path,
                expected_key=ck_key,
                repo=repo,
                request=req,
                expected_provider=model_client.config.provider,
                expected_dataset_fp=dataset_fp,
                allow_migrated_pass=True,
            )
            checkpoint_events[reason] += 1
            if cached_res is not None:
                results_by_id[req.case_id] = cached_res
                trace_file = trace_dir / f"{req.case_id}.json"
                trace_dump = cached_res.trace.model_dump(mode="json")
                if not trace_file.exists():
                    _atomic_write_json(trace_file, trace_dump)
                _record_attempt_usage(
                    attempt_ledger_path,
                    attempt_id=_attempt_signature(req.case_id, trace_dump),
                    case_id=req.case_id,
                    execution_status=cached_res.execution_status,
                    usage_summary=cached_res.trace.usage_summary or {},
                    source="reused_checkpoint",
                    lock=attempt_ledger_lock,
                )
                continue
        else:
            checkpoint_events["mock_prod_isolated" if not persist_checkpoints else "resume_disabled"] += 1
        b_cls = build_case_evidence(repo, req)
        if agent_config.enable_compact_path and is_straightforward_request(b_cls)[0]:
            to_execute_compact.append((req, ck_key, ck_path))
        elif needs_constraint_tool(b_cls):
            to_execute_heavy.append((req, ck_key, ck_path))
        else:
            to_execute_light_complex.append((req, ck_key, ck_path))

    # Prioritize heavy NL-constraint cases first for Flash-Lite while interleaving compact cases for Gemma
    to_execute_complex = to_execute_heavy + to_execute_light_complex
    to_execute: list[tuple[RequestRecord, str, Path]] = []
    max_len = max(len(to_execute_complex), len(to_execute_compact))
    for i in range(max_len):
        if i < len(to_execute_complex):
            to_execute.append(to_execute_complex[i])
        if i < len(to_execute_compact):
            to_execute.append(to_execute_compact[i])

    def process_one(req: RequestRecord, ck_key: str, ck_path: Path) -> CaseExecutionResult:
        res = agent.run_case(req)
        trace_dump = res.trace.model_dump(mode="json")
        _atomic_write_json(trace_dir / f"{req.case_id}.json", trace_dump)
        if persist_checkpoints:
            _record_attempt_usage(
                attempt_ledger_path,
                attempt_id=f"run_{uuid.uuid4().hex[:12]}",
                case_id=req.case_id,
                execution_status=res.execution_status,
                usage_summary=res.trace.usage_summary or {},
                source="executed_attempt",
                lock=attempt_ledger_lock,
            )
            _atomic_write_json(
                ck_path,
                {
                    "checkpoint_key": ck_key,
                    "provider": model_client.config.provider,
                    "case_id": req.case_id,
                    "execution_status": res.execution_status,
                    "csv_dict": res.csv_dict,
                    "result": res.model_dump(mode="json"),
                },
            )
        return res

    if to_execute:
        workers = max(1, min(concurrency, len(to_execute)))
        progress_path = checkpoint_dir.parent / "batch_progress.json"
        completed_now = 0
        succeeded_now = 0
        failed_now = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(process_one, req, ck_key, ck_path): req.case_id for req, ck_key, ck_path in to_execute}
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    err_msg = redact_secrets(f"Unhandled batch worker error: {exc}")
                    req_obj = next(r for r in requests if r.case_id == cid)
                    b = build_case_evidence(repo, req_obj)
                    from code.agent import AgentTrace

                    res = CaseExecutionResult(
                        case_id=cid,
                        execution_status="failed",
                        output_row=None,
                        csv_dict=None,
                        trace=AgentTrace(
                            case_id=cid,
                            campaign_id=b.request.campaign_id,
                            as_of=b.request.as_of,
                            execution_status="failed",
                            error=err_msg,
                        ),
                        error=err_msg,
                    )
                with lock:
                    results_by_id[cid] = res
                    completed_now += 1
                    if res.execution_status in ("success", "conservatively_blocked") and res.csv_dict is not None:
                        succeeded_now += 1
                    else:
                        failed_now += 1
                    if completed_now == 1 or completed_now % 5 == 0 or completed_now == len(to_execute):
                        _atomic_write_json(
                            progress_path,
                            {
                                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                                "total_requests": len(requests),
                                "resumed_from_checkpoint": checkpoint_events.get("reused", 0),
                                "pending_this_pass": len(to_execute) - completed_now,
                                "succeeded_this_pass": succeeded_now,
                                "failed_this_pass": failed_now,
                                "total_completed": checkpoint_events.get("reused", 0) + succeeded_now,
                                "last_case_id": cid,
                                "last_status": res.execution_status,
                                "elapsed_s": round(time.monotonic() - t_batch_start, 2),
                                "quota_router": model_client.router.snapshot() if hasattr(model_client, "router") else None,
                            },
                        )

    ordered_results = [results_by_id[r.case_id] for r in requests]
    status_counts = Counter(r.execution_status for r in ordered_results)

    failed_or_incomplete = [
        {"case_id": r.case_id, "status": r.execution_status, "error": r.error}
        for r in ordered_results
        if r.execution_status in ("failed", "incomplete") or r.csv_dict is None
    ]

    csv_written = False
    csv_validation: dict[str, Any] | None = None
    if not failed_or_incomplete:
        csv_rows = [r.csv_dict for r in ordered_results if r.csv_dict is not None]
        atomic_write_output_csv(output_path, csv_rows)
        bundles_by_id = {r.case_id: build_case_evidence(repo, r) for r in requests}
        csv_validation = validate_output_csv(
            output_path,
            [r.case_id for r in requests],
            bundles_by_id=bundles_by_id,
        )
        csv_written = bool(csv_validation["valid"])

    usage_summary = model_client.ledger.summarize()
    final_results_usage = _aggregate_case_usage(ordered_results)
    cumulative_usage = final_results_usage
    total_attempts_recorded = len(ordered_results)
    if persist_checkpoints and attempt_ledger_path.exists():
        try:
            ledger_data = json.loads(attempt_ledger_path.read_text(encoding="utf-8"))
            attempts_map = ledger_data.get("attempts") or {}
            if isinstance(attempts_map, dict) and attempts_map:
                cumulative_usage = _aggregate_usage_dicts(
                    [v.get("usage_summary") or {} for v in attempts_map.values() if isinstance(v, dict)]
                )
                total_attempts_recorded = len(attempts_map)
        except Exception:
            pass
    retry_count = sum(max(0, t.attempts - 1) for t in model_client.ledger.traces)
    latencies = sorted(r.trace.elapsed_ms for r in ordered_results)
    avg_ms = (sum(latencies) / len(latencies)) if latencies else 0.0
    p95_ms = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0

    summary = {
        "total_requests": len(requests),
        "status_counts": dict(status_counts),
        "reused_from_checkpoint": checkpoint_events.get("reused", 0),
        "checkpoint_events": dict(checkpoint_events),
        "dataset_fingerprint": dataset_fp,
        "code_fingerprint": code_fp,
        "output_path": str(output_path),
        "csv_written": csv_written,
        "csv_validation": csv_validation,
        "failed_or_incomplete": failed_or_incomplete,
        "elapsed_s": round(time.monotonic() - t_batch_start, 3),
        "avg_case_ms": round(avg_ms, 1),
        "p95_case_ms": p95_ms,
        "retries": retry_count,
        "media_cache": media_cache.stats(),
        "usage": usage_summary,
        "final_results_usage": final_results_usage,
        "cumulative_usage": cumulative_usage,
        "total_attempts_recorded": total_attempts_recorded,
        "quota_router": model_client.router.snapshot() if hasattr(model_client, "router") else None,
        "per_case": [
            {
                "case_id": r.case_id,
                "execution_status": r.execution_status,
                "solver_status": r.trace.solver_status,
                "unallocated_budget_usd": r.csv_dict["unallocated_budget_usd"] if r.csv_dict else None,
                "tool_calls": r.trace.total_tool_calls,
                "model_calls": r.trace.model_calls_used,
                "elapsed_ms": r.trace.elapsed_ms,
                "error": r.error,
            }
            for r in ordered_results
        ],
    }
    _atomic_write_json(trace_dir / "run_summary.json", summary)
    return summary


def run_live_smoke_test(
    *,
    repo: DatasetRepository,
    model_client: RuntimeModelClient,
    confirm_live_api: bool,
) -> dict[str, Any]:
    """Minimal 4-call smoke test verifying model availability, JSON, native tools, and local vision."""
    if not confirm_live_api:
        raise ConfigurationError(
            "Live API smoke test requires explicit --confirm-live-api authorization flag."
        )

    # 1. Structured JSON generation & model availability
    json_raw = model_client.complete_json(
        "Return ONLY JSON matching {\"status\":\"ok\",\"model_check\":true}.",
        "Confirm readiness.",
        "SmokeCheck",
    )
    json_parsed = json.loads(json_raw)

    # 2. Native tool calling + tool-result continuation (2 calls max)
    ping_tool = ToolDeclaration(
        name="get_budget_echo",
        description="Return the verified budget in USD for a test request.",
        parameters_json_schema={
            "type": "object",
            "properties": {"case_id": {"type": "string"}},
            "required": ["case_id"],
        },
    )
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "Call get_budget_echo for case_01 and then state the returned USD number."}
    ]
    tc_resp = model_client.generate_with_tools(
        "You must call get_budget_echo first, then answer concisely.",
        msgs,
        tools=[ping_tool],
    )
    tool_continued_text = ""
    if tc_resp.tool_calls:
        tc = tc_resp.tool_calls[0]
        msgs.append(
            {
                "role": "assistant",
                "content": tc_resp.text,
                "tool_calls": [t.model_dump() for t in tc_resp.tool_calls],
                "raw_content": tc_resp.raw_content,
            }
        )
        msgs.append(
            {
                "role": "tool",
                "name": tc.name,
                "tool_call_id": tc.call_id,
                "response_dict": {"case_id": "case_01", "budget_usd": 180},
                "content": json.dumps({"case_id": "case_01", "budget_usd": 180}),
            }
        )
        cont_resp = model_client.generate_with_tools(
            "Summarize the returned budget_usd.",
            msgs,
            tools=[ping_tool],
        )
        tool_continued_text = cont_resp.text

    # 3. Actual local image interpretation (1 vision call on a small local dataset image)
    sample_img_rel = next(
        a.media_paths[0]
        for a in repo.get_campaign_ads("campaign_07")
        if a.media_paths and a.media_paths[0].endswith(".jpg")
    )
    img_bytes = resolve_safe_media_path(repo.dataset_dir, sample_img_rel).read_bytes()
    vis_resp = model_client.inspect_images(
        "Describe only visible objects/colors in JSON: {\"summary\": str, \"visible_text\": [str]}.",
        "Inspect this local creative image concisely.",
        [ImageInput(data=img_bytes, mime_type="image/jpeg", label=sample_img_rel)],
        response_format="json",
    )

    return {
        "smoke_test_passed": True,
        "json_check": json_parsed,
        "tool_call_emitted": [t.name for t in tc_resp.tool_calls],
        "tool_continuation_reply": tool_continued_text,
        "vision_image": sample_img_rel,
        "vision_reply": json.loads(vis_resp.text),
        "usage": model_client.ledger.summarize(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HackerRank Orchestrate Dec 2026 Campaign Planning Agent")
    p.add_argument("--dataset", type=Path, default=_REPO_ROOT / "dataset", help="Path to dataset directory")
    p.add_argument("--requests", type=Path, default=None, help="Explicit requests CSV path")
    p.add_argument("--sample", action="store_true", help="Run sample_marketing_requests.csv instead of scored requests")
    p.add_argument("--output", type=Path, default=None, help="Output CSV path (defaults to repo-root output.csv for scored runs)")
    p.add_argument("--limit", type=int, default=None, help="Run only first N requests")
    p.add_argument("--case-ids", type=str, default=None, help="Comma-separated case IDs to execute")
    p.add_argument("--concurrency", type=int, default=None, help="Max concurrent cases")
    p.add_argument("--checkpoint-dir", type=Path, default=_CODE_DIR / ".cache" / "checkpoints")
    p.add_argument("--trace-dir", type=Path, default=None, help="Directory for structured per-case runtime traces")
    p.add_argument("--media-cache-dir", type=Path, default=_CODE_DIR / ".cache" / "media")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and re-run")
    p.add_argument("--env-file", type=Path, default=_REPO_ROOT / ".env")
    p.add_argument("--provider", type=str, default=None, choices=["gemini", "openai", "groq"])
    p.add_argument("--model", type=str, default=None, help="Override PRIMARY_MODEL")
    p.add_argument("--vision-model", type=str, default=None, help="Override VISION_MODEL")
    p.add_argument("--fallback-model", type=str, default=None, help="Override FALLBACK_MODEL")
    p.add_argument("--pricing-json", type=str, default=None, help="Override MODEL_PRICING_JSON")
    p.add_argument("--max-tool-turns", type=int, default=8)
    p.add_argument("--max-total-tool-calls", type=int, default=20)
    p.add_argument("--max-model-calls", type=int, default=20)
    p.add_argument("--max-elapsed-s", type=float, default=120.0)
    p.add_argument("--max-correction-attempts", type=int, default=2)
    p.add_argument("--smoke-test", action="store_true", help="Run minimal live API readiness smoke test")
    p.add_argument("--verify-groq", action="store_true", help="Verify Groq API key, available models, and live rate-limit headers")
    p.add_argument("--dry-run", action="store_true", help="Validate configuration and exit without making API calls")
    p.add_argument(
        "--wait-for-reset",
        action="store_true",
        help="Automatically resume from checkpoints across temporary errors and 1:30 PM IST (08:00 UTC) RPD reset until complete.",
    )
    p.add_argument("--max-passes", type=int, default=20, help="Max resume passes when --wait-for-reset is active")
    p.add_argument(
        "--migrate-checkpoints",
        action="store_true",
        help="Independently evaluate existing checkpoints, preserve PASS with original traces, and archive non-PASS for rerun.",
    )
    p.add_argument(
        "--evaluate-on-complete",
        action="store_true",
        help="Automatically run code/evaluation/main.py once all requests complete and CSV is written.",
    )
    return p


def _configure_model_from_args(args: argparse.Namespace) -> ModelConfig:
    env_path = str(args.env_file) if args.env_file and args.env_file.exists() else None
    cfg = ModelConfig.from_env(env_path)
    if args.provider:
        cfg.provider = args.provider  # type: ignore[assignment]
    if args.model:
        cfg.primary_model = args.model
    if args.vision_model:
        cfg.vision_model = args.vision_model
    if args.fallback_model:
        cfg.fallback_model = args.fallback_model
    if args.pricing_json:
        parsed = json.loads(args.pricing_json)
        cfg.pricing = {
            mid: ModelPricing(
                input_usd_per_1m=p["input_usd_per_1m"],
                output_usd_per_1m=p["output_usd_per_1m"],
            )
            for mid, p in parsed.items()
        }
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo = DatasetRepository(args.dataset)
    model_cfg = _configure_model_from_args(args)
    ledger = UsageLedger()

    if args.verify_groq:
        res = verify_groq_quotas(model_cfg)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.smoke_test:
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "smoke_test_ready": bool(
                            model_cfg.primary_model
                            and (model_cfg.gemini_api_key or model_cfg.openai_api_key or model_cfg.groq_api_key)
                        ),
                        "provider": model_cfg.provider,
                        "primary_model": model_cfg.primary_model,
                        "vision_model": model_cfg.resolve_model("vision"),
                        "message": "Dry check only (no billable calls made).",
                    },
                    indent=2,
                )
            )
            return 0
        client = RuntimeModelClient(model_cfg, ledger=ledger)
        res = run_live_smoke_test(repo=repo, model_client=client, confirm_live_api=True)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "provider": model_cfg.provider,
                    "primary_model": model_cfg.primary_model,
                    "vision_model": model_cfg.resolve_model("vision"),
                    "has_api_key": bool(model_cfg.gemini_api_key or model_cfg.openai_api_key or model_cfg.groq_api_key),
                    "has_groq_key": bool(model_cfg.groq_api_key),
                },
                indent=2,
            )
        )
        return 0

    client = RuntimeModelClient(model_cfg, ledger=ledger)

    if args.requests is not None:
        requests = repo.load_requests(args.requests)
    elif args.sample:
        requests = repo.load_requests(args.dataset / "sample_marketing_requests.csv")
    else:
        requests = repo.load_requests(args.dataset / "marketing_requests.csv")

    if args.case_ids:
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        requests = [r for r in requests if r.case_id in wanted]
    if args.limit is not None:
        requests = requests[: args.limit]

    if args.output is not None:
        output_path = args.output
    elif args.sample or args.limit is not None or args.case_ids is not None:
        output_path = _CODE_DIR / ".cache" / "partial_output.csv"
    else:
        output_path = _REPO_ROOT / "output.csv"

    if args.trace_dir is not None:
        trace_dir = args.trace_dir
    elif not args.sample and args.limit is None and args.case_ids is None:
        trace_dir = _CODE_DIR / "evaluation" / "traces"
    else:
        trace_dir = _CODE_DIR / ".cache" / "traces"

    agent_cfg = AgentConfig(
        max_tool_turns=args.max_tool_turns,
        max_total_tool_calls=args.max_total_tool_calls,
        max_model_calls=args.max_model_calls,
        max_elapsed_s=args.max_elapsed_s,
        max_correction_attempts=args.max_correction_attempts,
    )

    if args.migrate_checkpoints:
        audit = migrate_checkpoints_audited(
            repo=repo,
            requests=requests,
            model_config=model_cfg,
            agent_config=agent_cfg,
            checkpoint_dir=args.checkpoint_dir,
            trace_dir=trace_dir,
        )
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0

    concurrency = args.concurrency or model_cfg.max_concurrency

    pass_num = 0
    while True:
        pass_num += 1
        summary = run_batch(
            repo=repo,
            requests=requests,
            output_path=output_path,
            model_client=client,
            agent_config=agent_cfg,
            checkpoint_dir=args.checkpoint_dir,
            trace_dir=trace_dir,
            media_cache_dir=args.media_cache_dir,
            concurrency=concurrency,
            resume=(not args.no_resume) or (pass_num > 1),
        )
        if summary["csv_written"] or not args.wait_for_reset or pass_num >= args.max_passes:
            break

        done_now = sum(summary["status_counts"].get(s, 0) for s in ("success", "conservatively_blocked"))
        reused = int(summary.get("reused_from_checkpoint", 0))
        newly_done = done_now - reused
        q_snap = summary.get("quota_router") or {}
        models_q = q_snap.get("models") or {}
        flash_exhausted = all(
            (models_q.get(m, {}).get("rpd_exhausted", False))
            for m in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
            if m in models_q
        )
        if newly_done <= 0 or (flash_exhausted and len(summary.get("failed_or_incomplete", [])) > 0 and newly_done < 5):
            reset_dt = next_quota_reset_utc()
            sleep_s = max(30.0, (reset_dt - datetime.now(timezone.utc)).total_seconds() + 15.0)
            # Cap single sleep if reset is far (>6h) vs normal same-day reset
            sleep_s = min(sleep_s, 6 * 3600.0)
            print(
                f"[pass {pass_num}] Waiting {int(sleep_s)}s for quota reset at {reset_dt.isoformat()} "
                f"(done={done_now}/{len(requests)}, failed={len(summary.get('failed_or_incomplete', []))}).",
                flush=True,
            )
            _atomic_write_json(
                args.checkpoint_dir.parent / "batch_progress.json",
                {
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "state": "waiting_for_quota_reset",
                    "pass_num": pass_num,
                    "done": done_now,
                    "total_requests": len(requests),
                    "next_reset_utc": reset_dt.isoformat(),
                    "sleep_seconds": int(sleep_s),
                    "quota_router": q_snap,
                },
            )
            time.sleep(sleep_s)
        else:
            print(
                f"[pass {pass_num}] Progress made (+{newly_done}, total={done_now}/{len(requests)}); "
                "pausing 45s before resuming remaining cases.",
                flush=True,
            )
            time.sleep(45.0)

    eval_summary: dict[str, Any] | None = None
    if summary["csv_written"] and args.evaluate_on_complete:
        from code.evaluation.main import evaluate_run

        req_csv = args.requests or (
            args.dataset / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
        )
        eval_summary = evaluate_run(
            dataset_dir=args.dataset,
            requests_csv=req_csv,
            output_csv=output_path,
            trace_dir=trace_dir,
            run_summary_path=trace_dir / "run_summary.json",
            eval_md_path=_CODE_DIR / "evaluation" / "evaluation.md",
            usage_md_path=_CODE_DIR / "evaluation" / "usage_report.md",
        )
        summary["independent_evaluation"] = eval_summary
        _atomic_write_json(args.checkpoint_dir.parent / "scored_final_status.json", summary)

    print(
        json.dumps(
            {
                "csv_written": summary["csv_written"],
                "total_requests": summary["total_requests"],
                "status_counts": summary["status_counts"],
                "elapsed_s": summary["elapsed_s"],
                "failed_or_incomplete_count": len(summary.get("failed_or_incomplete", [])),
                "independent_evaluation": eval_summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if summary["csv_written"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
