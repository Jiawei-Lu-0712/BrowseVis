"""Run the full BrowseVis test split across all configured baselines."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.no_browse import run_no_browse, save_artifact
from baselines.oracle_data import run_oracle
from baselines.react_browse import run_react_browse
from baselines.search_browse import run_search_browse
from eval.bench_loader import load_bench
from scripts.eval_llm_lib import AgentOutput, load_eval_config

DEFAULT_BACKBONES = ["gemini-3.5-flash", "gpt-5.4"]

BASELINES = {
    "no_browse": run_no_browse,
    "search_browse": run_search_browse,
    "oracle": run_oracle,
    "react_browse": run_react_browse,
}


def _log(msg: str) -> None:
    """Print without breaking tqdm progress bars."""
    tqdm.write(msg)


def _artifact_path(runs_dir: Path, baseline: str, model: str, item_id: str) -> Path:
    return runs_dir / baseline / model / item_id / "artifact.json"


def _artifact_is_ok(path: Path) -> bool:
    """True when a prior run in this runs_dir produced a non-failed artifact."""
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if (data.get("extraction_log") or {}).get("run_failed"):
        return False
    return bool(str(data.get("viz_code") or "").strip() or data.get("data_table"))


def _cached_result(
    *,
    runs_dir: Path,
    baseline: str,
    model: str,
    item_id: str,
) -> dict | None:
    art_path = _artifact_path(runs_dir, baseline, model, item_id)
    if not _artifact_is_ok(art_path):
        return None
    return {
        "status": "ok",
        "artifact": str(art_path),
        "key": f"{baseline}|{model}|{item_id}",
        "cached": True,
    }


def run_one(
    baseline: str,
    model: str,
    item: dict,
    *,
    runs_dir: Path,
    logs_dir: Path,
) -> dict:
    key = f"{baseline}|{model}|{item['id']}"
    out_dir = runs_dir / baseline / model / item["id"]
    log_dir = logs_dir / baseline / model / item["id"]

    fn = BASELINES[baseline]
    _log(f"[baseline] {baseline} / {model} / {item['id']} ...")
    try:
        output = fn(item, model, logs_dir=log_dir)
        art_path = save_artifact(output, out_dir, baseline=baseline, model=model)
        result = {"status": "ok", "artifact": str(art_path), "key": key}
        _log(f"[baseline] OK -> {art_path}")
        return result
    except Exception:
        err = traceback.format_exc()
        _log(err)
        output = AgentOutput(
            item_id=item["id"],
            viz_code="",
            data_table=[],
            extraction_log={
                "run_failed": True,
                "reason": "run_exception",
                "error": err,
            },
        )
        art_path = save_artifact(
            output,
            out_dir,
            baseline=baseline,
            model=model,
        )
        result = {
            "status": "failed_scored_zero",
            "artifact": str(art_path),
            "key": key,
            "baseline": baseline,
            "model": model,
            "item_id": item["id"],
            "error": err,
        }
        _log(f"[baseline] FAILED (scored 0) -> {art_path}")
        return result


def _resolve_models(args: argparse.Namespace, cfg: dict) -> list[str]:
    return list(args.models or cfg.get("eval_backbones") or DEFAULT_BACKBONES)


def _resolve_baselines(args: argparse.Namespace) -> list[str]:
    return list(args.baselines or list(BASELINES.keys()))


def _resolve_concurrency(args: argparse.Namespace, cfg: dict) -> dict[str, int]:
    """Per-baseline worker caps. React defaults to serial (1)."""
    conc_cfg = cfg.get("concurrency") or {}
    cli_default = getattr(args, "concurrency", None)
    yaml_default = int(conc_cfg.get("default") or 16)

    def _one_shot(name: str) -> int:
        # Blanket --concurrency overrides both one-shot baselines.
        if cli_default is not None:
            return max(1, int(cli_default))
        return max(1, int(conc_cfg.get(name) or yaml_default))

    react_cli = getattr(args, "react_concurrency", None)
    react = max(
        1,
        int(react_cli if react_cli is not None else conc_cfg.get("react") or 1),
    )

    return {
        "no_browse": _one_shot("no_browse"),
        "search_browse": _one_shot("search_browse"),
        "oracle": _one_shot("oracle"),
        "react_browse": react,
        "default": max(1, int(cli_default if cli_default is not None else yaml_default)),
    }


def _run_task_list(
    tasks: list[tuple[str, str, dict]],
    *,
    runs_dir: Path,
    logs_dir: Path,
    force: bool,
    conc: dict[str, int],
    dry_run: bool = False,
) -> list[dict]:
    """Run one-shot pools together; run ReAct afterward, serial by default."""
    if dry_run:
        return [
            {
                "status": "planned",
                "key": f"{baseline}|{model}|{item['id']}",
                "baseline": baseline,
                "model": model,
                "item_id": item["id"],
                "artifact": str(_artifact_path(runs_dir, baseline, model, item["id"])),
            }
            for baseline, model, item in tasks
        ]

    results: list[dict] = []
    pending: dict[str, list[tuple[str, str, dict]]] = {
        "no_browse": [],
        "search_browse": [],
        "oracle": [],
        "react_browse": [],
    }

    for baseline, model, item in tasks:
        key = f"{baseline}|{model}|{item['id']}"
        if not force:
            cached = _cached_result(
                runs_dir=runs_dir,
                baseline=baseline,
                model=model,
                item_id=item["id"],
            )
            if cached is not None:
                _log(f"[baseline] skip existing artifact {key}")
                results.append(cached)
                continue
        if baseline not in pending:
            pending.setdefault(baseline, [])
        pending[baseline].append((baseline, model, item))

    n_pending = sum(len(v) for v in pending.values())
    pbar = tqdm(
        total=n_pending,
        desc="baselines",
        unit="run",
        dynamic_ncols=True,
        disable=n_pending == 0,
    )

    def _drain_pool(pending_tasks: list[tuple[str, str, dict]], workers: int) -> None:
        if not pending_tasks:
            return
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(
                    run_one,
                    baseline,
                    model,
                    item,
                    runs_dir=runs_dir,
                    logs_dir=logs_dir,
                ): (baseline, model, item["id"])
                for baseline, model, item in pending_tasks
            }
            for fut in as_completed(futures):
                baseline, model, item_id = futures[fut]
                result = fut.result()
                result["updated_at"] = datetime.now(timezone.utc).isoformat()
                results.append(result)
                status = result.get("status") or "?"
                pbar.set_postfix_str(
                    f"{baseline}/{model}/{item_id} [{status}]", refresh=False
                )
                pbar.update(1)

    try:
        # Phase 1: all one-shot baselines in parallel (separate caps).
        phase1 = [
            (
                "no_browse",
                pending.get("no_browse") or [],
                conc.get("no_browse") or conc["default"],
            ),
            (
                "search_browse",
                pending.get("search_browse") or [],
                conc.get("search_browse") or conc["default"],
            ),
            (
                "oracle",
                pending.get("oracle") or [],
                conc.get("oracle") or conc["default"],
            ),
        ]
        phase1 = [(name, tasks_, workers) for name, tasks_, workers in phase1 if tasks_]
        if phase1:
            _log(
                "[baseline] phase1 "
                + ", ".join(
                    f"{name}×{workers} ({len(tasks_)} slots)"
                    for name, tasks_, workers in phase1
                )
            )
            with ThreadPoolExecutor(max_workers=len(phase1)) as meta:
                futs = [
                    meta.submit(_drain_pool, tasks_, workers)
                    for _name, tasks_, workers in phase1
                ]
                for fut in as_completed(futs):
                    fut.result()

        # Any other non-react baselines (future-proof): shared default pool after phase1.
        other = []
        for name, tasks_ in pending.items():
            if name in ("no_browse", "search_browse", "oracle", "react_browse"):
                continue
            other.extend(tasks_)
        if other:
            _drain_pool(other, conc["default"])

        # Phase 2: react serial (workers=1) after one-shot baselines finish.
        react_tasks = pending.get("react_browse") or []
        if react_tasks:
            react_workers = conc.get("react_browse") or 1
            _log(
                f"[baseline] phase2 react_browse×{react_workers} ({len(react_tasks)} slots)"
            )
            _drain_pool(react_tasks, react_workers)
    finally:
        pbar.close()
    return results


def cmd_full_batch(args: argparse.Namespace) -> None:
    cfg = load_eval_config()
    test_path = ROOT / "BrowseVis-Bench" / "test.json"
    items = load_bench(test_path)
    if not items:
        raise SystemExit(f"No benchmark items found in {test_path}")

    models = _resolve_models(args, cfg)
    baselines = _resolve_baselines(args)
    runs_dir = Path(args.runs_dir or cfg.get("runs_dir") or "runs/full")
    logs_dir = Path(args.logs_dir or cfg.get("logs_dir") or "logs/eval_llm")
    conc = _resolve_concurrency(args, cfg)
    tasks = [(baseline, model, item) for item in items for baseline in baselines for model in models]
    print(
        f"[full-batch] {len(items)} items × {len(baselines)} baselines × "
        f"{len(models)} models = {len(tasks)} slots "
        f"(no_browse={conc['no_browse']}, search_browse={conc['search_browse']}, "
        f"oracle={conc['oracle']}, react={conc['react_browse']})",
        flush=True,
    )
    results = _run_task_list(
        tasks,
        runs_dir=runs_dir,
        logs_dir=logs_dir,
        force=args.force,
        conc=conc,
        dry_run=args.dry_run,
    )

    summary_path = runs_dir / "full_batch_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    counts = {
        status: sum(1 for result in results if result.get("status") == status)
        for status in ("ok", "failed_scored_zero", "planned")
    }
    print(f"[full-batch] Summary -> {summary_path} {counts}", flush=True)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--baselines", nargs="*", choices=sorted(BASELINES), default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--react-concurrency", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the complete run matrix without calling models or browsers",
    )


def main() -> None:
    p = argparse.ArgumentParser(description="BrowseVis baseline runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("full-batch", help="Run the complete BrowseVis-Bench/test.json split")
    _add_common_args(f)
    f.set_defaults(func=cmd_full_batch)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
