"""Batch LLM-2 gold code generation."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.code_gen.llm2_lib import (
    ROOT as LIB_ROOT,
    load_config,
    load_eligible_items,
    process_one_item,
)
from scripts.nlq_gen.llm1_lib import atomic_write_json, create_client, load_batch_state, save_batch_state


def run_batch(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    slot_ids = None
    if args.slot_ids:
        slot_ids = [s.strip() for s in args.slot_ids.split(",") if s.strip()]
    limit = args.limit
    if limit is None:
        limit = len(slot_ids) if slot_ids else int(config["batch"].get("default_limit", 10))
    items = load_eligible_items(config, limit=limit, slot_ids=slot_ids)
    concurrency = (
        args.concurrency
        or config["concurrency"].get("max_probed")
        or 4
    )
    total = len(items)
    print(
        f"[LLM-2] Running {total} items (concurrency={concurrency}, limit={limit})",
        flush=True,
    )
    if args.dry_run:
        for item in items:
            print(f"  {item.slot_id} → {item.draft_id} ({item.item_id})")
        return

    client = create_client(config)
    logs_root = LIB_ROOT / "logs" / "llm2"
    state_path = LIB_ROOT / config["batch"]["state_path"]
    results = []
    done = 0

    with ThreadPoolExecutor(max_workers=int(concurrency)) as executor:
        futs = {
            executor.submit(
                process_one_item,
                item,
                config,
                client,
                force=args.force,
                logs_root=logs_root,
                state_path=state_path,
            ): item
            for item in items
        }
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            line = res.progress_line or f"{res.slot_id} → {res.draft_id}"
            if res.cached:
                print(f"[{done}/{total}] {line}", flush=True)
            elif res.ok:
                print(f"[{done}/{total}] {line}", flush=True)
            else:
                print(f"[{done}/{total}] {line}", flush=True)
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
    summary_path = LIB_ROOT / config["batch"]["summary_path"]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[LLM-2] Done: {ok_n} ok, {fail_n} failed, {skip_n} skipped → {summary_path}",
        flush=True,
    )


def cmd_status(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    state_path = LIB_ROOT / config["batch"]["state_path"]
    state = load_batch_state(state_path)
    if args.slot_id:
        entry = state.get(args.slot_id)
        print(json.dumps(entry or {"status": "not_found"}, indent=2))
        return
    counts: dict[str, int] = {}
    for entry in state.values():
        st = entry.get("status", "unknown")
        counts[st] = counts.get(st, 0) + 1
    print(json.dumps({"counts": counts, "total": len(state)}, indent=2))


def cmd_mark_reviewed(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    state_path = LIB_ROOT / config["batch"]["state_path"]
    state = load_batch_state(state_path)
    entry = state.get(args.slot_id)
    if not entry:
        raise SystemExit(f"Unknown slot_id: {args.slot_id}")
    draft_id = entry.get("draft_id")
    if not draft_id:
        raise SystemExit(f"No draft_id for {args.slot_id}")
    trace_path = LIB_ROOT / "item_trace" / draft_id / "item_trace.json"
    trace = {}
    if trace_path.exists():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
    stages = trace.setdefault("stages", {})
    llm2_stage = stages.setdefault("llm2", {})
    llm2_stage["human_review"] = {
        "passed": args.passed.lower() == "true",
        "reviewer": args.reviewer or "cli",
        "reviewed_at": __import__("datetime").date.today().isoformat(),
        "notes": args.notes or "",
    }
    atomic_write_json(trace_path, trace)
    entry["human_review"] = llm2_stage["human_review"]
    if args.passed.lower() == "true":
        entry["status"] = "ok"
    else:
        entry["status"] = "failed"
    state[args.slot_id] = entry
    save_batch_state(state_path, state)
    print(f"Marked {args.slot_id} human_review.passed={args.passed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BrowseVis LLM-2 gold code batch")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run LLM-2 on anchored items")
    run_p.add_argument("--limit", type=int, default=None)
    run_p.add_argument("--slot-ids", default=None)
    run_p.add_argument("--concurrency", type=int, default=None)
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--config", default="config/llm2.yaml")
    run_p.set_defaults(func=run_batch)

    st_p = sub.add_parser("status", help="Show batch state summary")
    st_p.add_argument("--slot-id", default=None)
    st_p.add_argument("--config", default="config/llm2.yaml")
    st_p.set_defaults(func=cmd_status)

    mr_p = sub.add_parser("mark-reviewed", help="Mark LLM-2 human review")
    mr_p.add_argument("--slot-id", required=True)
    mr_p.add_argument("--passed", required=True, choices=["true", "false"])
    mr_p.add_argument("--reviewer", default=None)
    mr_p.add_argument("--notes", default=None)
    mr_p.add_argument("--config", default="config/llm2.yaml")
    mr_p.set_defaults(func=cmd_mark_reviewed)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
