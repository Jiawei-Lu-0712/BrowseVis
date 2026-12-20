"""Sandbox execution of LLM-generated gold visualization code."""

from __future__ import annotations

import ast
import io
import multiprocessing
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_FORBIDDEN = frozenset(
    {"requests", "urllib", "selenium", "sqlite3", "httpx", "aiohttp"}
)


@dataclass
class StaticScanResult:
    ok: bool
    errors: list[str]
    reject_code: str | None = None


@dataclass
class ExecResult:
    ok: bool
    stderr: str
    gold_df: pd.DataFrame | None
    reject_code: str | None = None
    chart_present: bool = False


@dataclass
class RenderResult:
    ok: bool
    png_path: Path | None
    width: int
    height: int
    errors: list[str]
    reject_code: str | None = None


def _module_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            names.add(alias.name.split(".")[0])
    elif isinstance(node, ast.ImportFrom) and node.module:
        names.add(node.module.split(".")[0])
    return names


def static_scan(code: str, forbidden: list[str] | None = None) -> StaticScanResult:
    banned = set(forbidden or []) | set(DEFAULT_FORBIDDEN)
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return StaticScanResult(
            ok=False,
            errors=[f"SyntaxError: {exc}"],
            reject_code="GOLD_EXEC_FAIL",
        )

    for node in ast.walk(tree):
        for mod in _module_names(node):
            if mod in banned:
                errors.append(f"Forbidden import: {mod}")

    if "read_csv" not in code:
        errors.append("gold_code must use pandas.read_csv on snapshot_path")

    if errors:
        code_reject = "GOLD_WEB_LEAK" if any("Forbidden import" in e for e in errors) else "GOLD_EXEC_FAIL"
        return StaticScanResult(ok=False, errors=errors, reject_code=code_reject)
    return StaticScanResult(ok=True, errors=[])


def render_chart_png(chart: Any, out_path: Path) -> RenderResult:
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if hasattr(chart, "save"):
            chart.save(str(out_path))
        elif hasattr(chart, "savefig"):
            chart.savefig(out_path, format="png")
        else:
            return RenderResult(
                False,
                None,
                0,
                0,
                ["chart has no save/savefig"],
                "QC_RENDER_FAIL",
            )
        img = Image.open(out_path)
        w, h = img.size
        return RenderResult(True, out_path, w, h, [])
    except Exception as exc:
        return RenderResult(False, None, 0, 0, [str(exc)], "QC_RENDER_FAIL")


def _execute_gold_code(
    code: str,
    snapshot_path: str,
    png_path: str | None = None,
) -> dict:
    buf = io.StringIO()
    try:
        import altair as alt

        ns: dict[str, Any] = {
            "__name__": "__main__",
            "pd": pd,
            "alt": alt,
            "altair": alt,
            "snapshot_path": snapshot_path,
        }
        exec(code, ns)  # noqa: S102
        gold_df = ns.get("gold_df")
        if gold_df is None:
            return {
                "ok": False,
                "stderr": "gold_code did not assign gold_df",
                "gold_df": None,
                "reject_code": "GOLD_EXEC_FAIL",
                "chart_present": False,
                "render": None,
            }
        if not isinstance(gold_df, pd.DataFrame):
            return {
                "ok": False,
                "stderr": f"gold_df must be a pandas DataFrame, got {type(gold_df).__name__}",
                "gold_df": None,
                "reject_code": "GOLD_EXEC_FAIL",
                "chart_present": False,
                "render": None,
            }

        chart = ns.get("chart")
        render_payload = None
        if png_path:
            if chart is None:
                render_payload = {
                    "ok": False,
                    "width": 0,
                    "height": 0,
                    "errors": ["gold_code did not assign chart"],
                    "reject_code": "QC_RENDER_FAIL",
                }
            else:
                rr = render_chart_png(chart, Path(png_path))
                render_payload = {
                    "ok": rr.ok,
                    "width": rr.width,
                    "height": rr.height,
                    "errors": rr.errors,
                    "reject_code": rr.reject_code,
                }

        return {
            "ok": True,
            "stderr": buf.getvalue(),
            "gold_df": gold_df,
            "reject_code": None,
            "chart_present": chart is not None,
            "render": render_payload,
        }
    except Exception:
        return {
            "ok": False,
            "stderr": traceback.format_exc(),
            "gold_df": None,
            "reject_code": "GOLD_EXEC_FAIL",
            "chart_present": False,
            "render": None,
        }


def _exec_worker(
    code: str,
    snapshot_path: str,
    result_queue: multiprocessing.Queue,
    png_path: str | None = None,
) -> None:
    result_queue.put(_execute_gold_code(code, snapshot_path, png_path))


def run_gold_code(
    code: str,
    snapshot_path: Path,
    *,
    timeout_sec: float = 30.0,
    forbidden: list[str] | None = None,
    png_path: Path | None = None,
    inprocess: bool = False,
) -> ExecResult:
    scan = static_scan(code, forbidden)
    if not scan.ok:
        return ExecResult(
            ok=False,
            stderr="\n".join(scan.errors),
            gold_df=None,
            reject_code=scan.reject_code,
        )

    abs_path = str(snapshot_path.resolve())
    if not snapshot_path.exists():
        return ExecResult(
            ok=False,
            stderr=f"snapshot not found: {abs_path}",
            gold_df=None,
            reject_code="GOLD_EXEC_FAIL",
        )

    png_arg = str(png_path.resolve()) if png_path else None
    if inprocess:
        payload = _execute_gold_code(code, abs_path, png_arg)
        return ExecResult(
            ok=bool(payload["ok"]),
            stderr=str(payload.get("stderr") or ""),
            gold_df=payload.get("gold_df"),
            reject_code=payload.get("reject_code"),
            chart_present=bool(payload.get("chart_present")),
        )

    ctx = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue = ctx.Queue()
    png_arg = str(png_path.resolve()) if png_path else None
    proc = ctx.Process(target=_exec_worker, args=(code, abs_path, queue, png_arg))
    proc.start()
    proc.join(timeout=timeout_sec)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        return ExecResult(
            ok=False,
            stderr=f"Execution timed out after {timeout_sec}s",
            gold_df=None,
            reject_code="GOLD_EXEC_FAIL",
        )

    if queue.empty():
        return ExecResult(
            ok=False,
            stderr="Execution produced no result (process crashed?)",
            gold_df=None,
            reject_code="GOLD_EXEC_FAIL",
        )

    payload = queue.get()
    return ExecResult(
        ok=bool(payload["ok"]),
        stderr=str(payload.get("stderr") or ""),
        gold_df=payload.get("gold_df"),
        reject_code=payload.get("reject_code"),
        chart_present=bool(payload.get("chart_present")),
    )


def run_gold_code_and_render(
    code: str,
    snapshot_path: Path,
    png_path: Path,
    *,
    timeout_sec: float = 30.0,
    forbidden: list[str] | None = None,
) -> tuple[ExecResult, RenderResult]:
    exec_result = run_gold_code(
        code,
        snapshot_path,
        timeout_sec=timeout_sec,
        forbidden=forbidden,
        png_path=png_path,
    )
    if not exec_result.ok:
        return exec_result, RenderResult(
            False,
            None,
            0,
            0,
            [exec_result.stderr],
            exec_result.reject_code or "QC_EXEC_FAIL",
        )

    if not exec_result.chart_present:
        return exec_result, RenderResult(
            False,
            None,
            0,
            0,
            ["gold_code did not assign chart"],
            "QC_RENDER_FAIL",
        )

    if not png_path.exists() or png_path.stat().st_size == 0:
        return exec_result, RenderResult(
            False,
            None,
            0,
            0,
            ["PNG not produced or empty"],
            "QC_RENDER_FAIL",
        )

    from PIL import Image

    img = Image.open(png_path)
    w, h = img.size
    return exec_result, RenderResult(True, png_path, w, h, [])
