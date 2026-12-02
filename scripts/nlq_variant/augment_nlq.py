"""Generate conversational NLQ variants for dev_pilot.json (robustness eval)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nlq_gen.llm1_lib import call_llm, create_client, parse_llm_json, strip_markdown_fences
from scripts.nlq_variant.nlq_variant_verify import (
    DEFAULT_JACCARD_MAX,
    build_params,
    token_jaccard,
    verify,
)

PILOT_PATH = ROOT / "BrowseVis-Bench" / "dev_pilot.json"
ERROR_LOG_PATH = ROOT / "data" / "augment_error_log.json"
REPORT_PATH = ROOT / "data" / "augment_report.json"

DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_PROVIDER_ID = "deepseek"
MAX_RETRIES = 3
SAVE_INTERVAL = 10

SYSTEM_PROMPT = """You are a helpful assistant rewriting data-visualization requests into casual, conversational English.

Task:
Given a formal NLQ and its PARAMS_JSON, rewrite it into ONE casual, spoken-style question that a non-expert might ask a colleague.

STRICT CONSTRAINTS:
- Keep the SAME chart intent, countries/entities, year numbers, and indicator meaning.
- Years in PARAMS_JSON.years must be preserved completely: if the base covers a full range (e.g. 2005–2015), write the full range (e.g. "from 2005 to 2015"). Do NOT shrink a range to a few sample years (e.g. only 2005, 2015, and 2021).
- If the base NLQ names a group (BRICS, G7, G20), keep the group name and do NOT re-list every member country after an em-dash or in parentheses.
- You MAY use colloquial phrasing, contractions, and synonyms (e.g., "line graph" for line chart).
- You MAY use country abbreviations (US, UK) if the same countries are meant (when the base listed countries individually).
- You MUST NOT change which countries, years, numbers, or metric are requested.
- Do NOT add new filters, countries, years, or chart types.
- Sound natural and informal — not like a report or expert brief.

Output JSON only:
{"variation": "..."}
"""

file_lock = threading.Lock()


def load_llm_config(model: str = DEFAULT_MODEL) -> dict[str, Any]:
    return {
        "provider": {
            "provider_id": DEFAULT_PROVIDER_ID,
            "model": model,
            "max_retries": 3,
            "retry_backoff_sec": 2.0,
        },
        "batch": {
            "temperature": 0.7,
        },
    }


def atomic_write_json_list(path: Path, payload: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def build_user_prompt(base_nlq: str, params: dict[str, Any], reject_reason: str | None = None) -> str:
    context_str = json.dumps(params, ensure_ascii=False, sort_keys=True)
    extra = ""
    if reject_reason:
        extra = (
            f"\n\nPREVIOUS ATTEMPT REJECTED: {reject_reason}\n"
            "Fix the issue. Keep all original numbers, countries, entity groups, and chart semantics."
        )
    return (
        f'Original NLQ:\n"""{base_nlq}"""\n\n'
        f"PARAMS_JSON (do NOT change any value):\n{context_str}\n\n"
        "Rewrite into ONE casual conversational variant as required."
        f"{extra}\n"
        "Output JSON only."
    )


def call_llm_variant(
    client,
    config: dict[str, Any],
    base_nlq: str,
    params: dict[str, Any],
    reject_reason: str | None = None,
) -> str:
    user = build_user_prompt(base_nlq, params, reject_reason)
    raw = call_llm(client, config, SYSTEM_PROMPT, user)
    cleaned = strip_markdown_fences(raw)
    data = parse_llm_json(cleaned)
    variation = data.get("variation") or data.get("variations", [None])[0]
    if not variation or not str(variation).strip():
        raise ValueError("LLM returned empty variation")
    return str(variation).strip()


def process_item(
    item: dict[str, Any],
    *,
    client,
    config: dict[str, Any],
    jaccard_max: float,
) -> dict[str, Any]:
    item_id = item["id"]
    base_nlq = item.get("NLQ") or ""
    params = build_params(item)
    result: dict[str, Any] = {
        "id": item_id,
        "ok": False,
        "variant": None,
        "reason": None,
        "jaccard": None,
        "attempts": 0,
    }

    if not base_nlq:
        result["reason"] = "missing base NLQ"
        return result

    reject_reason: str | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        result["attempts"] = attempt
        try:
            variant = call_llm_variant(client, config, base_nlq, params, reject_reason)
            ok, reason = verify(item, base_nlq, variant, jaccard_max=jaccard_max)
            result["jaccard"] = token_jaccard(base_nlq, variant)
            if ok:
                result["ok"] = True
                result["variant"] = variant
                return result
            reject_reason = reason
            result["reason"] = reason
            result["variant"] = variant
        except Exception as exc:
            reject_reason = str(exc)
            result["reason"] = reject_reason

    return result


def has_variant(item: dict[str, Any]) -> bool:
    variants = item.get("nlq_variants") or []
    return any(v.get("style") == "conversational" and v.get("text") for v in variants)


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment dev_pilot NLQs with conversational variants.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--item-ids", default=None, help="Comma-separated bv_ ids")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Regenerate even if variant exists")
    parser.add_argument("--dry-run", action="store_true", help="Skip LLM calls; test param extraction only")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--jaccard-max", type=float, default=DEFAULT_JACCARD_MAX)
    parser.add_argument("--save-interval", type=int, default=SAVE_INTERVAL)
    args = parser.parse_args()

    if not PILOT_PATH.exists():
        raise SystemExit(f"Missing {PILOT_PATH}")

    data: list[dict[str, Any]] = json.loads(PILOT_PATH.read_text(encoding="utf-8"))
    gold_backup = {row["id"]: row.get("gold_code") for row in data}

    if args.item_ids:
        want = {x.strip() for x in args.item_ids.split(",") if x.strip()}
        indices = [i for i, row in enumerate(data) if row["id"] in want]
    else:
        indices = list(range(len(data)))

    tasks: list[tuple[int, dict[str, Any]]] = []
    for idx in indices:
        row = data[idx]
        if args.force or not has_variant(row):
            tasks.append((idx, row))

    if args.limit is not None:
        tasks = tasks[: args.limit]

    print(f"Model: {args.model} | concurrency: {args.concurrency} | dry_run: {args.dry_run}")
    print(f"Total items: {len(data)} | pending: {len(tasks)}")

    if not tasks:
        print("Nothing to process.")
        return

    config = load_llm_config(args.model)
    client = create_client(config)

    errors: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    jaccards: list[float] = []
    reason_counter: Counter[str] = Counter()
    success = 0
    batch_buffer = 0

    def save_checkpoint() -> None:
        atomic_write_json_list(PILOT_PATH, data)

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(
                process_item,
                row,
                client=client,
                config=config,
                jaccard_max=args.jaccard_max,
            ): idx
            for idx, row in tasks
        }

        for n, future in enumerate(as_completed(futures), start=1):
            idx = futures[future]
            proc = future.result()
            item_id = proc["id"]

            if proc["ok"] and proc["variant"]:
                if not args.dry_run:
                    data[idx]["nlq_variants"] = [
                        {"style": "conversational", "text": proc["variant"]}
                    ]
                else:
                    samples.append(
                        {
                            "id": item_id,
                            "base_nlq": data[idx].get("NLQ"),
                            "variant": proc["variant"],
                            "jaccard": proc.get("jaccard"),
                            "chart_type": data[idx].get("chart_type"),
                        }
                    )
                success += 1
                if proc["jaccard"] is not None:
                    jaccards.append(proc["jaccard"])
            else:
                reason = proc.get("reason") or "unknown"
                reason_counter[reason.split(":")[0]] += 1
                errors.append(
                    {
                        "id": item_id,
                        "reason": reason,
                        "attempts": proc.get("attempts"),
                        "last_variant": proc.get("variant"),
                        "base_nlq": data[idx].get("NLQ"),
                    }
                )

            batch_buffer += 1
            if not args.dry_run and batch_buffer >= args.save_interval:
                with file_lock:
                    save_checkpoint()
                batch_buffer = 0

            if n % 10 == 0 or n == len(tasks):
                print(f"Progress: {n}/{len(tasks)} | success: {success}", flush=True)

    if not args.dry_run:
        with file_lock:
            save_checkpoint()
    elif samples:
        dry_path = ROOT / "data" / "augment_dryrun_samples.json"
        dry_path.write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Dry-run samples: {dry_path}")

    # Verify gold_code unchanged.
    gold_changed = [
        row["id"]
        for row in data
        if row.get("gold_code") != gold_backup.get(row["id"])
    ]

    report = {
        "model": args.model,
        "dry_run": args.dry_run,
        "total_items": len(data),
        "processed": len(tasks),
        "success": success,
        "failed": len(errors),
        "coverage": round(success / len(data), 4) if data else 0.0,
        "success_rate": round(success / len(tasks), 4) if tasks else 0.0,
        "avg_jaccard": round(sum(jaccards) / len(jaccards), 4) if jaccards else None,
        "reason_distribution": dict(reason_counter.most_common()),
        "gold_code_changed_ids": gold_changed,
    }

    ERROR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ERROR_LOG_PATH.write_text(json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Augment Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Error log: {ERROR_LOG_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
