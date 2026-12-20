"""CLI for batch evaluation and reports."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.aggregate_score import aggregate_score
from eval.bench_loader import load_bench, load_item, snapshot_path
from eval.re_fetch import RefetchFailedError, refresh_snapshots_for_items
from eval.score_datascore import score_data
from eval.score_execute import score_execute
from eval.score_vis_structure import SUBDIM_KEYS as L2_SUBDIM_KEYS
from eval.score_vis_structure import score_vis_structure
from eval.score_vis_vlm import VLM_SUBDIM_KEYS as L3_SUBDIM_KEYS
from eval.score_vis_vlm import score_vis_vlm
from scripts.eval_llm_lib import load_eval_config

L1_SUBDIM_KEYS = (
    "column_coverage",
    "entity_match",
    "numeric_accuracy",
    "evidence_coverage",
)

REPORT_SCORE_KEYS = ("L0", "L1", "L2", "L3", "BrowseVis-Score")


def _make_l3_zero(verdict: str) -> dict:
    return {
        "score": 0.0,
        "subscores": {k: 0.0 for k in L3_SUBDIM_KEYS},
        "verdict": verdict,
    }


def _skipped_l1() -> dict:
    return {
        "score": None,
        "verdict": "skipped",
        "subscores": {k: None for k in L1_SUBDIM_KEYS},
        "skipped": True,
    }


def _zero_l1() -> dict:
    return {
        "score": 0.0,
        "subscores": {k: 0.0 for k in L1_SUBDIM_KEYS},
        "zeroed_by_execute": True,
    }


def _zero_l2() -> dict:
    return {
        "score": 0.0,
        "subscores": {k: 0.0 for k in L2_SUBDIM_KEYS},
        "zeroed_by_execute": True,
    }


def load_run_artifact(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def score_single_run(
    artifact: dict,
    item: dict,
    *,
    skip_vlm: bool = False,
    skip_l1: bool = False,
    skip_refetch: bool = False,
    preserve_l1: bool = False,
    previous_score: dict | None = None,
) -> dict:
    viz_code = artifact.get("viz_code") or ""
    data_table = artifact.get("data_table") or []
    extraction_log = artifact.get("extraction_log") or {}

    l0 = score_execute(viz_code, data_table)
    pass_execute = bool(l0["pass_execute"])

    if pass_execute:
        if skip_l1:
            l1 = _skipped_l1()
            data_score = 0.0
        else:
            prev_l1 = (previous_score or {}).get("L1") if isinstance(previous_score, dict) else None
            if (
                preserve_l1
                and isinstance(prev_l1, dict)
                and prev_l1.get("score") is not None
                and not prev_l1.get("zeroed_by_execute")
            ):
                l1 = prev_l1
                data_score = float(l1.get("score") or 0.0)
            else:
                l1 = score_data(
                    data_table,
                    item,
                    extraction_log=extraction_log,
                    skip_refetch=skip_refetch,
                )
                data_score = float(l1.get("score") or 0.0)
        l2 = score_vis_structure(viz_code, data_table, item)
    else:
        l1 = _zero_l1()
        l2 = _zero_l2()
        data_score = 0.0
    structure_score = float(l2.get("score") or 0.0)

    # L3: rescore only when not skip_vlm; otherwise keep prior VLM result if L0 passes.
    if skip_vlm:
        prev_l3 = (previous_score or {}).get("L3") if isinstance(previous_score, dict) else None
        if (
            pass_execute
            and isinstance(prev_l3, dict)
            and prev_l3.get("verdict") == "vlm"
            and float(prev_l3.get("score") or 0) > 0
        ):
            l3 = prev_l3
            vlm_score = float(l3.get("score") or 0.0)
        else:
            l3 = _make_l3_zero("execute_failed" if not pass_execute else "skipped")
            vlm_score = 0.0
    elif pass_execute:
        l3 = score_vis_vlm(viz_code, data_table, item)
        vlm_score = float(l3.get("score") or 0.0)
    else:
        l3 = _make_l3_zero("execute_failed")
        vlm_score = 0.0

    combined = aggregate_score(
        pass_execute=pass_execute,
        data_score=data_score,
        structure_score=structure_score,
        vlm_score=vlm_score,
        skip_data=skip_l1,
    )
    if skip_l1 and pass_execute:
        combined["skipped_l1"] = True
    if skip_vlm and l3.get("verdict") == "skipped":
        combined["components"]["vlm"] = None
        combined["skipped_vlm"] = True
    elif skip_vlm and pass_execute and vlm_score > 0:
        combined["preserved_vlm"] = True
    return {
        "item_id": item["id"],
        "baseline": artifact.get("baseline"),
        "model": artifact.get("model"),
        "L0": l0,
        "L1": l1,
        "L2": l2,
        "L3": l3,
        "BrowseVis-Score": combined,
    }


def make_zero_score(
    *,
    item_id: str,
    baseline: str,
    model: str,
    run_status: str = "missing_artifact",
    error: str | None = None,
) -> dict:
    return {
        "item_id": item_id,
        "baseline": baseline,
        "model": model,
        "run_status": run_status,
        "error": error,
        "L0": {"score": 0.0, "pass_execute": False},
        "L1": _zero_l1(),
        "L2": _zero_l2(),
        "L3": {"score": 0.0, "verdict": run_status, "subscores": {k: 0.0 for k in L3_SUBDIM_KEYS}},
        "BrowseVis-Score": {
            "BrowseVis_score": 0.0,
            "components": {"data": 0.0, "structure": 0.0, "vlm": 0.0},
            "zeroed_by_execute": True,
        },
    }


def _artifact_model(art_path: Path) -> str:
    """Model slug from runs/<baseline>/<model>/<item_id>/artifact.json."""
    return art_path.parent.parent.name


def _artifact_baseline(art_path: Path) -> str:
    return art_path.parent.parent.parent.name


def _artifact_item_id(art_path: Path) -> str:
    return art_path.parent.name


def _resolve_subset_path(subset: str | None) -> Path | None:
    if not subset:
        return None
    path = Path(subset)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _full_item_ids(bench_path: Path | None = None) -> list[str]:
    return [str(row["id"]) for row in load_bench(bench_path) if row.get("id")]


def _resolve_expect_matrix(
    args: argparse.Namespace,
    cfg: dict,
    bench_path: Path | None = None,
) -> list[tuple[str, str, str]]:
    """Return expected (baseline, model, item_id) slots for the full test set."""
    item_ids = _full_item_ids(bench_path)
    baselines = list(
        getattr(args, "baselines", None)
        or ["no_browse", "search_browse", "oracle", "react_browse"]
    )
    models = list(
        getattr(args, "models", None)
        or cfg.get("eval_backbones")
        or ["gemini-3.5-flash", "gpt-5.4"]
    )
    return [(b, m, iid) for b in baselines for m in models for iid in item_ids]


def _score_one_artifact(
    art_path: Path,
    runs_dir: Path,
    scores_dir: Path,
    *,
    skip_vlm: bool,
    skip_l1: bool = False,
    skip_refetch: bool = False,
    preserve_l1: bool = False,
    bench_path: Path | None = None,
) -> dict:
    artifact = load_run_artifact(art_path)
    item_id = artifact.get("item_id") or _artifact_item_id(art_path)
    item = load_item(item_id, bench_path)
    out_path = scores_dir / art_path.parent.relative_to(runs_dir) / "score.json"
    previous_score = None
    if (skip_vlm or preserve_l1) and out_path.exists():
        try:
            previous_score = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            previous_score = None
    scored = score_single_run(
        artifact,
        item,
        skip_vlm=skip_vlm,
        skip_l1=skip_l1,
        skip_refetch=skip_refetch,
        preserve_l1=preserve_l1,
        previous_score=previous_score,
    )
    if artifact.get("extraction_log", {}).get("run_failed"):
        scored["run_status"] = "failed_scored_zero"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scored, indent=2), encoding="utf-8")
    return scored


def _print_refetch_abort(exc: RefetchFailedError, args: argparse.Namespace) -> None:
    print(f"[eval] ERROR: {exc}", file=sys.stderr, flush=True)
    seen: set[tuple[str, str]] = set()
    for row in exc.failures:
        key = (str(row.get("url") or ""), str(row.get("error") or ""))
        if key in seen:
            continue
        seen.add(key)
        print(
            f"[eval]   failed endpoint [{row.get('kind', 'unknown')}]: "
            f"{row.get('url')} -> {row.get('error')}",
            file=sys.stderr,
            flush=True,
        )
    if exc.log_path is not None:
        print(f"[eval] Failed endpoints log: {exc.log_path}", file=sys.stderr, flush=True)
    cmd_parts = [
        "python eval/run_eval.py batch",
        f"--runs-dir {getattr(args, 'runs_dir', 'runs/full')}",
        f"--scores-dir {getattr(args, 'scores_dir', 'scores/full')}",
    ]
    if getattr(args, "subset", None):
        cmd_parts.append(f"--subset {args.subset}")
    cmd_parts.append("--skip-refetch")
    print(
        "[eval] Scoring stopped. After manually updating the affected snapshots "
        "according to the log, re-run with --skip-refetch:\n  "
        + " ".join(cmd_parts),
        file=sys.stderr,
        flush=True,
    )


def cmd_batch(args: argparse.Namespace) -> None:
    cfg = load_eval_config()
    runs_dir = Path(args.runs_dir)
    scores_dir = Path(args.scores_dir or cfg.get("scores_dir") or "scores/full")
    bench_path = _resolve_subset_path(getattr(args, "subset", None))
    scores_dir.mkdir(parents=True, exist_ok=True)

    models_filter = set(args.models) if args.models else None

    conc_cfg = cfg.get("concurrency") or {}
    concurrency = max(1, int(args.concurrency or conc_cfg.get("default") or 2))

    artifacts = sorted(runs_dir.rglob("artifact.json"))
    baselines_filter = set(args.baselines) if getattr(args, "baselines", None) else None
    if baselines_filter:
        artifacts = [p for p in artifacts if _artifact_baseline(p) in baselines_filter]
    if models_filter:
        artifacts = [p for p in artifacts if _artifact_model(p) in models_filter]

    results: list[dict] = []
    scored_keys: set[tuple[str, str, str]] = set()
    n_error = 0

    preserve_l1 = bool(getattr(args, "rescore_l2_only", False))
    skip_l1 = bool(getattr(args, "skip_l1", False))
    skip_refetch = bool(getattr(args, "skip_refetch", False))
    skip_vlm = bool(args.skip_vlm or preserve_l1)

    if not skip_l1 and not preserve_l1 and not skip_refetch and artifacts:
        batch_items: list[dict] = []
        seen_ids: set[str] = set()
        for art_path in artifacts:
            try:
                art = load_run_artifact(art_path)
                item_id = str(art.get("item_id") or _artifact_item_id(art_path))
            except Exception:
                item_id = _artifact_item_id(art_path)
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            try:
                batch_items.append(load_item(item_id, bench_path))
            except KeyError:
                continue
        if batch_items:
            print(
                f"[eval] Refreshing snapshots from source_pages for {len(batch_items)} item(s)...",
                flush=True,
            )
            try:
                refresh_snapshots_for_items(batch_items, skip_refetch=False)
            except RefetchFailedError as exc:
                _print_refetch_abort(exc, args)
                raise SystemExit(1) from exc

    def _work(
        art_path: Path,
    ) -> tuple[Path, dict | None, str | None, RefetchFailedError | None]:
        try:
            scored = _score_one_artifact(
                art_path,
                runs_dir,
                scores_dir,
                skip_vlm=skip_vlm,
                skip_l1=skip_l1,
                skip_refetch=skip_refetch,
                preserve_l1=preserve_l1,
                bench_path=bench_path,
            )
            return art_path, scored, None, None
        except RefetchFailedError as exc:
            return art_path, None, None, exc
        except Exception:
            return art_path, None, traceback.format_exc(), None

    print(
        f"[eval] Scoring {len(artifacts)} artifacts "
        f"(concurrency={concurrency}, skip_l1={skip_l1}, skip_vlm={skip_vlm}, "
        f"skip_refetch={skip_refetch})...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_work, p): p for p in artifacts
        }
        with tqdm(
            total=len(artifacts),
            desc="eval",
            unit="score",
            dynamic_ncols=True,
            disable=len(artifacts) == 0,
        ) as pbar:
            for fut in as_completed(futures):
                art_path, scored, err, refetch_exc = fut.result()
                if refetch_exc is not None:
                    for pending in futures:
                        pending.cancel()
                    _print_refetch_abort(refetch_exc, args)
                    raise SystemExit(1) from refetch_exc
                if err:
                    n_error += 1
                    tqdm.write(f"[eval] ERROR scoring {art_path}:\n{err}")
                    baseline = _artifact_baseline(art_path)
                    model = _artifact_model(art_path)
                    item_id = _artifact_item_id(art_path)
                    zero = make_zero_score(
                        item_id=item_id,
                        baseline=baseline,
                        model=model,
                        run_status="eval_error",
                        error=err,
                    )
                    out_path = (
                        scores_dir / art_path.parent.relative_to(runs_dir) / "score.json"
                    )
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps(zero, indent=2), encoding="utf-8")
                    results.append(zero)
                    scored_keys.add((baseline, model, item_id))
                    pbar.set_postfix_str(f"{baseline}/{model}/{item_id} [error]", refresh=False)
                    pbar.update(1)
                    continue
                assert scored is not None
                results.append(scored)
                baseline = scored.get("baseline") or _artifact_baseline(art_path)
                model = scored.get("model") or _artifact_model(art_path)
                item_id = scored.get("item_id") or _artifact_item_id(art_path)
                scored_keys.add((baseline, model, item_id))
                pbar.set_postfix_str(f"{baseline}/{model}/{item_id}", refresh=False)
                pbar.update(1)

    # Fill missing expected slots with score 0 (denominator is the full test set).
    expect = _resolve_expect_matrix(args, cfg, bench_path=bench_path)
    n_filled = 0
    for baseline, model, item_id in expect:
        if models_filter and model not in models_filter:
            continue
        key = (baseline, model, item_id)
        if key in scored_keys:
            continue
        zero = make_zero_score(
            item_id=item_id,
            baseline=baseline,
            model=model,
            run_status="missing_artifact",
        )
        out_path = scores_dir / baseline / model / item_id / "score.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(zero, indent=2), encoding="utf-8")
        results.append(zero)
        n_filled += 1
        print(f"[eval] Filled missing slot {baseline}/{model}/{item_id} -> 0", flush=True)

    summary = {
        "results": results,
        "n_scored": len(results) - n_filled,
        "n_filled_zero": n_filled,
        "n_eval_error": n_error,
        "n_total": len(results),
    }
    summary_path = scores_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[eval] Summary: {summary_path} "
        f"(scored={summary['n_scored']}, filled_zero={n_filled}, errors={n_error})",
        flush=True,
    )


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _extract_subscores(level: dict | None, keys: tuple[str, ...]) -> dict[str, float]:
    subs = (level or {}).get("subscores") or {}
    out: dict[str, float] = {}
    for k in keys:
        try:
            out[k] = float(subs.get(k, 0.0) or 0.0)
        except (TypeError, ValueError):
            out[k] = 0.0
    return out


def _resolve_report_scope(
    cfg: dict,
    args: argparse.Namespace,
) -> tuple[list[str], list[str], list[str]]:
    """Return (item_ids, models, baselines) for a full report."""
    item_ids = _full_item_ids()
    models = list(
        getattr(args, "models", None)
        or cfg.get("eval_backbones")
        or ["gemini-3.5-flash", "gpt-5.4"]
    )
    baselines = list(
        getattr(args, "baselines", None)
        or ["no_browse", "search_browse", "oracle", "react_browse"]
    )
    return item_ids, models, baselines


def _item_meta_fields(meta: dict) -> dict:
    return {
        "difficulty": meta.get("difficulty"),
        "category": meta.get("category"),
    }


def _score_dict_to_report_row(data: dict, item_meta: dict[str, dict]) -> dict:
    iid = data.get("item_id") or ""
    meta = item_meta.get(iid, {})
    row = {
        "baseline": data.get("baseline"),
        "model": data.get("model"),
        "item_id": iid,
        **_item_meta_fields(meta),
        "L0": float((data.get("L0") or {}).get("score") or 0.0),
        "L1": float((data.get("L1") or {}).get("score") or 0.0),
        "L2": float((data.get("L2") or {}).get("score") or 0.0),
        "L3": float((data.get("L3") or {}).get("score") or 0.0),
        "BrowseVis-Score": float(
            (data.get("BrowseVis-Score") or {}).get("BrowseVis_score") or 0.0
        ),
        "run_status": data.get("run_status"),
        "L1_subscores": _extract_subscores(data.get("L1"), L1_SUBDIM_KEYS),
        "L2_subscores": _extract_subscores(data.get("L2"), L2_SUBDIM_KEYS),
        "L3_subscores": _extract_subscores(data.get("L3"), L3_SUBDIM_KEYS),
    }
    return row


def _zero_score_to_report_row(zero: dict, item_meta: dict[str, dict]) -> dict:
    iid = zero["item_id"]
    meta = item_meta.get(iid, {})
    return {
        "baseline": zero["baseline"],
        "model": zero["model"],
        "item_id": iid,
        **_item_meta_fields(meta),
        "L0": float((zero.get("L0") or {}).get("score") or 0.0),
        "L1": float((zero.get("L1") or {}).get("score") or 0.0),
        "L2": float((zero.get("L2") or {}).get("score") or 0.0),
        "L3": float((zero.get("L3") or {}).get("score") or 0.0),
        "BrowseVis-Score": float(
            (zero.get("BrowseVis-Score") or {}).get("BrowseVis_score") or 0.0
        ),
        "run_status": zero.get("run_status"),
        "L1_subscores": {k: 0.0 for k in L1_SUBDIM_KEYS},
        "L2_subscores": {k: 0.0 for k in L2_SUBDIM_KEYS},
        "L3_subscores": {k: 0.0 for k in L3_SUBDIM_KEYS},
    }


def _load_scored_index(
    scores_dir: Path,
    *,
    item_ids: set[str],
    models: set[str],
    baselines: set[str],
) -> dict[tuple[str, str, str], dict]:
    """Load score.json rows keyed by (baseline, model, item_id); prefer canonical paths."""
    index: dict[tuple[str, str, str], tuple[int, dict]] = {}
    for sf in scores_dir.rglob("score.json"):
        try:
            rel = sf.relative_to(scores_dir)
        except ValueError:
            continue
        parts = rel.parts
        if len(parts) != 4 or parts[-1] != "score.json":
            priority = 0
            baseline = model = item_id = None
            data = json.loads(sf.read_text(encoding="utf-8"))
            baseline = data.get("baseline")
            model = data.get("model")
            item_id = data.get("item_id")
        else:
            priority = 1
            baseline, model, item_id = parts[0], parts[1], parts[2]
            data = json.loads(sf.read_text(encoding="utf-8"))
        if not baseline or not model or not item_id:
            continue
        if baseline not in baselines or model not in models or item_id not in item_ids:
            continue
        key = (baseline, model, item_id)
        prev = index.get(key)
        if prev is None or priority >= prev[0]:
            index[key] = (priority, data)
    return {k: v[1] for k, v in index.items()}


def _build_report_rows(
    scores_dir: Path,
    *,
    item_ids: list[str],
    models: list[str],
    baselines: list[str],
    item_meta: dict[str, dict],
) -> tuple[list[dict], int, int]:
    """Build exactly len(item_ids) rows per (baseline, model); fill missing with zero."""
    index = _load_scored_index(
        scores_dir,
        item_ids=set(item_ids),
        models=set(models),
        baselines=set(baselines),
    )
    rows: list[dict] = []
    n_placeholder = 0
    n_missing = 0
    for baseline in baselines:
        for model in models:
            for iid in item_ids:
                key = (baseline, model, iid)
                if key in index:
                    row = _score_dict_to_report_row(index[key], item_meta)
                    status = row.get("run_status")
                    if status == "failed_scored_zero":
                        n_placeholder += 1
                    elif status == "missing_artifact":
                        n_missing += 1
                    rows.append(row)
                else:
                    zero = make_zero_score(
                        item_id=iid,
                        baseline=baseline,
                        model=model,
                        run_status="missing_artifact",
                    )
                    n_missing += 1
                    rows.append(_zero_score_to_report_row(zero, item_meta))
    return rows, n_placeholder, n_missing


def _enrich_item_meta(item_meta: dict[str, dict], item_ids: list[str] | None) -> None:
    """Fill difficulty/category from bench items when missing."""
    ids = item_ids if item_ids is not None else list(item_meta.keys())
    for iid in ids:
        meta = item_meta.setdefault(iid, {})
        if meta.get("difficulty") is not None and meta.get("category") is not None:
            continue
        try:
            item = load_item(iid)
        except KeyError:
            continue
        if meta.get("difficulty") is None:
            meta["difficulty"] = item.get("difficulty")
        if meta.get("category") is None:
            meta["category"] = item.get("category")


def _fmt_mean_row(group: list[dict], keys: tuple[str, ...] = REPORT_SCORE_KEYS) -> str:
    parts = []
    for k in keys:
        if k == "BrowseVis-Score":
            parts.append(f"{_mean([g[k] for g in group]):.4f}")
        else:
            parts.append(f"{_mean([g[k] for g in group]):.2f}")
    return " | ".join(parts)


def _fmt_subscore_row(group: list[dict], bag_key: str, keys: tuple[str, ...]) -> str:
    parts = []
    for k in keys:
        parts.append(f"{_mean([float((g.get(bag_key) or {}).get(k, 0.0)) for g in group]):.2f}")
    return " | ".join(parts)


def _append_bm_score_table(
    lines: list[str],
    *,
    title: str,
    expected_groups: list[tuple[str, str]],
    by_bm: dict[tuple[str, str], list[dict]],
) -> None:
    lines.extend(
        [
            "",
            f"## {title}",
            "",
            "| Baseline | Model | N | L0 | L1 | L2 | L3 | BrowseVis-Score |",
            "|----------|-------|---|----|----|----|----|------------------|",
        ]
    )
    for baseline, model in expected_groups:
        group = by_bm.get((baseline, model), [])
        n = len(group)
        if not group:
            lines.append(f"| {baseline} | {model} | {n} | | | | | |")
            continue
        lines.append(
            f"| {baseline} | {model} | {n} | {_fmt_mean_row(group)} |"
        )
    if not expected_groups and not by_bm:
        lines.append("| (no scores) | | | | | | | |")


def _append_bm_subdim_table(
    lines: list[str],
    *,
    title: str,
    expected_groups: list[tuple[str, str]],
    by_bm: dict[tuple[str, str], list[dict]],
    bag_key: str,
    keys: tuple[str, ...],
    total_key: str,
) -> None:
    header = f"| Baseline | Model | N | {' | '.join(keys)} | {total_key} |"
    sep = (
        "|----------|-------|---|"
        + "|".join(["---"] * len(keys))
        + "|------|"
    )
    lines.extend(["", f"## {title}", "", header, sep])
    for baseline, model in expected_groups:
        group = by_bm.get((baseline, model), [])
        n = len(group)
        if not group:
            empty = " | ".join([""] * (len(keys) + 1))
            lines.append(f"| {baseline} | {model} | {n} | {empty} |")
            continue
        total = _mean([g[total_key] for g in group])
        lines.append(
            f"| {baseline} | {model} | {n} | "
            f"{_fmt_subscore_row(group, bag_key, keys)} | {total:.2f} |"
        )
    if not expected_groups and not by_bm:
        lines.append("| (no scores) | | | |")


def _append_facet_table(
    lines: list[str],
    *,
    title: str,
    rows: list[dict],
    expected_groups: list[tuple[str, str]],
    facet_key: str,
    facet_label: str,
    facet_order: list[str] | None = None,
) -> None:
    """Baseline × Model × facet with L0–L3 + BrowseVis-Score."""
    header = (
        f"| Baseline | Model | {facet_label} | N | L0 | L1 | L2 | L3 | BrowseVis-Score |"
    )
    sep = (
        "|----------|-------|"
        + ("-" * max(len(facet_label), 8))
        + "|---|----|----|----|----|------------------|"
    )
    lines.extend(["", f"## {title}", "", header, sep])

    any_row = False
    for baseline, model in expected_groups:
        group = [
            r
            for r in rows
            if r.get("baseline") == baseline and r.get("model") == model
        ]
        by_facet: dict[str, list[dict]] = defaultdict(list)
        for r in group:
            val = r.get(facet_key)
            if val:
                by_facet[str(val)].append(r)
        facets = facet_order or sorted(by_facet.keys())
        for facet in facets:
            g = by_facet.get(facet, [])
            if not g:
                continue
            any_row = True
            lines.append(
                f"| {baseline} | {model} | {facet} | {len(g)} | {_fmt_mean_row(g)} |"
            )
    if not any_row:
        lines.append("| (none) | | | | | | | | |")


def _append_overall_facet_table(
    lines: list[str],
    *,
    title: str,
    rows: list[dict],
    facet_key: str,
    facet_label: str,
    facet_order: list[str] | None = None,
) -> None:
    header = f"| {facet_label} | N | L0 | L1 | L2 | L3 | BrowseVis-Score |"
    sep = (
        "|"
        + ("-" * max(len(facet_label), 8))
        + "|---|----|----|----|----|------------------|"
    )
    lines.extend(["", f"## {title}", "", header, sep])

    by_facet: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        val = r.get(facet_key)
        if val:
            by_facet[str(val)].append(r)
    facets = facet_order or sorted(by_facet.keys())
    for facet in facets:
        g = by_facet.get(facet, [])
        if not g:
            continue
        lines.append(f"| {facet} | {len(g)} | {_fmt_mean_row(g)} |")
    if not by_facet:
        lines.append("| (none) | | | | | | |")


def _detect_report_label(args: argparse.Namespace) -> str:
    explicit = getattr(args, "label", None) or getattr(args, "report_label", None)
    if explicit:
        return str(explicit).strip().lower()
    return "full"


def _build_eval_report_markdown(
    *,
    rows: list[dict],
    n_placeholder: int,
    n_missing: int,
    n_items: int | None,
    models: list[str],
    baselines: list[str],
    item_ids: list[str] | None,
    models_filter: list[str] | None,
    label: str,
    ts: str,
) -> str:
    by_bm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_bm[(r["baseline"] or "?", r["model"] or "?")].append(r)

    expected_groups = (
        [(b, m) for b in baselines for m in models]
        if item_ids
        else sorted(by_bm.keys())
    )

    title_label = {"full": "Full"}.get(label, label.title())

    lines = [
        f"# BrowseVis Eval {title_label} Report ({ts})",
        "",
        f"- Score rows in report: {len(rows)}",
        f"- Placeholder (failed_scored_zero): {n_placeholder}",
        f"- Eval-filled missing: {n_missing}",
        f"- Report label: `{label}`",
    ]
    if n_items is not None:
        lines.append(f"- Items per (baseline, model): {n_items} (fixed)")
        lines.append(f"- Backbones: {', '.join(models)}")
        lines.append(f"- Baselines: {', '.join(baselines)}")
    if models_filter:
        lines.append(f"- Models filter: {', '.join(sorted(set(models_filter)))}")
    lines.append("- Bench: `BrowseVis-Bench/test.json`")

    _append_bm_score_table(
        lines,
        title="Aggregate by Baseline × Model",
        expected_groups=expected_groups,
        by_bm=by_bm,
    )
    _append_bm_subdim_table(
        lines,
        title="L1 Sub-dimensions",
        expected_groups=expected_groups,
        by_bm=by_bm,
        bag_key="L1_subscores",
        keys=L1_SUBDIM_KEYS,
        total_key="L1",
    )
    _append_bm_subdim_table(
        lines,
        title="L2 Sub-dimensions",
        expected_groups=expected_groups,
        by_bm=by_bm,
        bag_key="L2_subscores",
        keys=L2_SUBDIM_KEYS,
        total_key="L2",
    )
    _append_bm_subdim_table(
        lines,
        title="L3 Sub-dimensions",
        expected_groups=expected_groups,
        by_bm=by_bm,
        bag_key="L3_subscores",
        keys=L3_SUBDIM_KEYS,
        total_key="L3",
    )

    _append_overall_facet_table(
        lines,
        title="Breakdown by Difficulty (overall)",
        rows=rows,
        facet_key="difficulty",
        facet_label="Difficulty",
        facet_order=["easy", "medium", "hard"],
    )
    _append_facet_table(
        lines,
        title="Breakdown by Difficulty (Baseline × Model)",
        rows=rows,
        expected_groups=expected_groups,
        facet_key="difficulty",
        facet_label="Difficulty",
        facet_order=["easy", "medium", "hard"],
    )

    _append_overall_facet_table(
        lines,
        title="Breakdown by Category (overall)",
        rows=rows,
        facet_key="category",
        facet_label="Category",
    )
    _append_facet_table(
        lines,
        title="Breakdown by Category (Baseline × Model)",
        rows=rows,
        expected_groups=expected_groups,
        facet_key="category",
        facet_label="Category",
    )

    lines.append("")
    return "\n".join(lines)


def cmd_report(args: argparse.Namespace) -> None:
    cfg = load_eval_config()
    scores_dir = Path(args.scores_dir)
    item_ids, models, baselines = _resolve_report_scope(cfg, args)

    item_meta: dict[str, dict] = {}
    _enrich_item_meta(item_meta, item_ids)
    rows, n_placeholder, n_missing = _build_report_rows(
        scores_dir,
        item_ids=item_ids,
        models=models,
        baselines=baselines,
        item_meta=item_meta,
    )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    label = _detect_report_label(args)
    out = Path(getattr(args, "out", None) or "") if getattr(args, "out", None) else None
    if out is None or str(out) == ".":
        out = ROOT / "statistic" / f"{ts}-eval-{label}-report.md"
    elif not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    md = _build_eval_report_markdown(
        rows=rows,
        n_placeholder=n_placeholder,
        n_missing=n_missing,
        n_items=len(item_ids),
        models=models,
        baselines=baselines,
        item_ids=item_ids,
        models_filter=list(args.models) if args.models else None,
        label=label,
        ts=ts,
    )
    out.write_text(md, encoding="utf-8")
    print(f"[eval] {label} report: {out}", flush=True)


def cmd_gold_self(args: argparse.Namespace) -> None:
    """Score gold snapshot against itself for sanity check."""
    import pandas as pd

    item = load_item(args.item_id)
    snap = pd.read_csv(snapshot_path(item))
    entity_col = snap.columns[0]
    year_cols = [c for c in snap.columns[1:]]
    viz_code = (
        "import altair as alt\n"
        "import pandas as pd\n"
        f"entity_col = {entity_col!r}\n"
        f"year_cols = {year_cols!r}\n"
        "long_df = df.melt(id_vars=[entity_col], value_vars=year_cols, "
        "var_name='year', value_name='value')\n"
        "long_df['year'] = long_df['year'].astype(str)\n"
        "chart = alt.Chart(long_df).mark_line().encode(\n"
        "    x=alt.X('year:O', title='Year'),\n"
        "    y=alt.Y('value:Q'),\n"
        "    color=alt.Color(entity_col + ':N', title='Entity'),\n"
        ").properties(title='Gold self-check')\n"
    )
    artifact = {
        "viz_code": viz_code,
        "data_table": snap.to_dict(orient="records"),
        "extraction_log": {"source_urls": item.get("source_pages") or []},
        "baseline": "gold_self",
        "model": "oracle",
    }
    try:
        scored = score_single_run(
            artifact,
            item,
            skip_vlm=args.skip_vlm,
            skip_refetch=args.skip_refetch,
        )
    except RefetchFailedError as exc:
        print(f"[eval] ERROR: {exc}", file=sys.stderr, flush=True)
        if exc.log_path is not None:
            print(f"[eval] Failed endpoints log: {exc.log_path}", file=sys.stderr, flush=True)
        print(
            "[eval] Scoring stopped. After manually updating the snapshot, re-run with:\n"
            f"  python eval/run_eval.py gold-self --item-id {args.item_id} --skip-refetch",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1) from exc
    print(json.dumps(scored, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="BrowseVis evaluation runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("batch", help="Score run artifacts")
    b.add_argument("--runs-dir", default="runs/full")
    b.add_argument("--scores-dir", default="scores/full")
    b.add_argument(
        "--subset",
        default=None,
        help="Optional benchmark JSON path (defaults to bench_path in config/eval.yaml)",
    )
    b.add_argument("--baselines", nargs="*", default=None)
    b.add_argument("--models", nargs="*", default=None, help="Only score these backbone models")
    b.add_argument("--concurrency", type=int, default=None)
    b.add_argument("--skip-vlm", action="store_true")
    b.add_argument(
        "--skip-refetch",
        action="store_true",
        help="Skip refreshing snapshots from source_pages before L1 DataScore evaluation",
    )
    b.add_argument(
        "--skip-l1",
        action="store_true",
        help="Skip L1 DataScore (e.g. oracle-data upper bound); renormalize L2+L3 for BrowseVis-Score",
    )
    b.add_argument(
        "--rescore-l2-only",
        action="store_true",
        help="Recompute L2 only; preserve L1/L3 from existing score.json (implies --skip-vlm)",
    )
    b.set_defaults(func=cmd_batch)

    r = sub.add_parser("full-report", help="Write the full markdown eval report")
    r.add_argument("--scores-dir", default="scores/full")
    r.add_argument("--baselines", nargs="*", default=None)
    r.add_argument("--models", nargs="*", default=None, help="Only include these backbone models")
    r.add_argument(
        "--label",
        default="full",
        choices=["full"],
        help="Report label used in the filename",
    )
    r.add_argument(
        "--out",
        default=None,
        help="Output markdown path (default: statistic/YYYY-MM-DD-eval-<label>-report.md)",
    )
    r.set_defaults(func=cmd_report)

    g = sub.add_parser("gold-self", help="Sanity: score gold vs snapshot")
    g.add_argument("--item-id", default="bv_0003")
    g.add_argument("--skip-vlm", action="store_true")
    g.add_argument(
        "--skip-refetch",
        action="store_true",
        help="Skip refreshing snapshot from source_pages before L1 DataScore evaluation",
    )
    g.set_defaults(func=cmd_gold_self)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
