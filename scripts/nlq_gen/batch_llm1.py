"""Batch LLM-1 NLQ generation from slots pool."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nlq_gen.llm1_lib import (
    ROOT as LIB_ROOT,
    atomic_write_json,
    build_messages,
    call_llm,
    create_client,
    get_batch_slot_status,
    load_allowed_chart_types,
    load_config,
    next_draft_id,
    parse_llm_json,
    update_batch_state,
    validate_llm1_output,
    write_call_markdown,
)


@dataclass
class SlotResult:
    slot_id: str
    draft_id: str | None
    ok: bool
    error: str | None
    latency_sec: float
    cached: bool = False


def select_slots(all_slots: list[dict], limit: int, slot_ids_str: str | None) -> list[dict]:
    if slot_ids_str:
        want = {s.strip() for s in slot_ids_str.split(",") if s.strip()}
        return [s for s in all_slots if s["slot_id"] in want]
    return all_slots[:limit]


def process_one_slot(
    slot: dict,
    config: dict,
    client,
    force: bool,
    trace_root: Path,
    logs_root: Path,
    state_path: Path,
) -> SlotResult:
    import time

    slot_id = slot["slot_id"]
    cached = get_batch_slot_status(state_path, slot_id)
    if not force and cached and cached.get("status") == "ok":
        return SlotResult(
            slot_id,
            cached.get("draft_id"),
            True,
            "cached",
            0.0,
            cached=True,
        )

    draft_id = next_draft_id(trace_root)
    draft_dir = trace_root / draft_id
    log_path = logs_root / draft_id / "call.md"
    allowed = load_allowed_chart_types()
    forbidden = config.get("forbidden_terms", [])
    system, user = build_messages(slot, config)
    t0 = time.perf_counter()
    parse_retries = int(config.get("batch", {}).get("parse_retries", 2))

    try:
        raw = call_llm(client, config, system, user)
        output = None
        for attempt in range(parse_retries + 1):
            try:
                if attempt == 0:
                    output = parse_llm_json(raw)
                else:
                    raw = call_llm(client, config, system, user)
                    output = parse_llm_json(raw)
                break
            except json.JSONDecodeError:
                if attempt >= parse_retries:
                    raise

        assert output is not None
        ok, errors, warnings = validate_llm1_output(output, slot, forbidden, allowed)
        latency = time.perf_counter() - t0
        write_call_markdown(
            log_path,
            draft_id,
            slot_id,
            config["provider"]["model"],
            system,
            user,
            raw,
            errors,
            warnings,
            latency,
        )
        if ok:
            atomic_write_json(draft_dir / "llm1_output.json", output)
            update_batch_state(
                state_path,
                slot_id,
                {
                    "status": "ok",
                    "draft_id": draft_id,
                    "latency_sec": round(latency, 2),
                },
            )
            return SlotResult(slot_id, draft_id, True, None, latency)

        update_batch_state(
            state_path,
            slot_id,
            {
                "status": "failed",
                "draft_id": draft_id,
                "errors": errors,
                "warnings": warnings,
            },
        )
        return SlotResult(slot_id, draft_id, False, "; ".join(errors), latency)

    except Exception:
        latency = time.perf_counter() - t0
        tb = traceback.format_exc()
        write_call_markdown(
            log_path,
            draft_id,
            slot_id,
            config["provider"]["model"],
            system,
            user,
            tb,
            ["exception during LLM call or parse"],
            [],
            latency,
        )
        update_batch_state(
            state_path,
            slot_id,
            {
                "status": "failed",
                "draft_id": draft_id,
                "error": tb.splitlines()[-1] if tb else "unknown",
            },
        )
        return SlotResult(slot_id, draft_id, False, tb, latency)


def run_batch(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    pool = json.loads(Path(args.slots).read_text(encoding="utf-8"))
    slots = select_slots(pool["slots"], args.limit, args.slot_ids)
    concurrency = (
        args.concurrency
        or config["concurrency"].get("max_probed")
        or 4
    )
    total = len(slots)
    print(
        f"[LLM-1] Running {total} slots (concurrency={concurrency}, limit={args.limit})",
        flush=True,
    )

    if args.dry_run:
        for s in slots:
            print(s["slot_id"])
        return

    client = create_client(config)
    trace_root = LIB_ROOT / "item_trace"
    logs_root = LIB_ROOT / "logs" / "llm1"
    state_path = LIB_ROOT / "data" / "llm1_batch_state.json"
    results: list[SlotResult] = []
    done = 0

    with ThreadPoolExecutor(max_workers=int(concurrency)) as executor:
        futs = {
            executor.submit(
                process_one_slot,
                s,
                config,
                client,
                args.force,
                trace_root,
                logs_root,
                state_path,
            ): s
            for s in slots
        }
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res.cached:
                print(f"[{done}/{total}] {res.slot_id} ... SKIP (cached)", flush=True)
            elif res.ok:
                print(
                    f"[{done}/{total}] {res.slot_id} → {res.draft_id} ... OK ({res.latency_sec:.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"[{done}/{total}] {res.slot_id} → {res.draft_id} ... FAIL",
                    flush=True,
                )
                print(res.error, flush=True)
            results.append(res)

    ok_n = sum(1 for r in results if r.ok and not r.cached)
    fail_n = sum(1 for r in results if not r.ok)
    skip_n = sum(1 for r in results if r.cached)
    summary = {
        "ok": ok_n,
        "failed": fail_n,
        "skipped": skip_n,
        "total": total,
        "concurrency": concurrency,
    }
    summary_path = LIB_ROOT / "data" / "llm1_batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[LLM-1] Done: {ok_n} ok, {fail_n} failed, {skip_n} skipped → {summary_path}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="BrowseVis LLM-1 batch NLQ generation")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run LLM-1 on slots from pool")
    run_p.add_argument("--slots", default="data/slots_pool.json")
    run_p.add_argument("--limit", type=int, default=10)
    run_p.add_argument("--slot-ids", default=None)
    run_p.add_argument("--concurrency", type=int, default=None)
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--config", default="config/llm1.yaml")
    run_p.set_defaults(func=run_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
