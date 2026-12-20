"""Execute agent viz_code with injected tabular data (no network)."""

from __future__ import annotations

import ast
import multiprocessing
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.gold_code_runner import DEFAULT_FORBIDDEN, RenderResult, render_chart_png

# Network libs allowed in RunPython tool only (not in Final Answer viz_code).
RUN_PYTHON_ALLOWED_NETWORK = frozenset({"requests", "urllib", "httpx", "aiohttp"})

# Still banned in RunPython (unrelated / dangerous).
RUN_PYTHON_FORBIDDEN = DEFAULT_FORBIDDEN - RUN_PYTHON_ALLOWED_NETWORK

# Paths that would leak gold snapshots / bench internals.
FORBIDDEN_PATH_MARKERS = (
    "BrowseVis-Bench/snapshots",
    "BrowseVis-Bench\\snapshots",
    "snapshots/bv_",
    "snapshots\\bv_",
    "gold_code",
    "/splits/",
    "\\splits\\",
)


@dataclass
class AgentExecResult:
    ok: bool
    stderr: str
    chart_present: bool
    reject_code: str | None = None


def agent_static_scan(code: str) -> tuple[bool, list[str]]:
    """Strict scan for Final Answer viz_code (no network imports)."""
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module.split(".")[0]]
        else:
            continue
        for mod in mods:
            if mod in DEFAULT_FORBIDDEN:
                errors.append(f"Forbidden import: {mod}")
    return len(errors) == 0, errors


def run_python_static_scan(code: str) -> tuple[bool, list[str]]:
    """Relaxed scan for RunPython tool: allow urllib/requests; block snapshot paths."""
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module.split(".")[0]]
        else:
            continue
        for mod in mods:
            if mod in RUN_PYTHON_FORBIDDEN:
                errors.append(f"Forbidden import: {mod}")
    lower = code
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker in lower:
            errors.append(
                "Forbidden path: reading benchmark snapshots is not allowed"
            )
            break
    return len(errors) == 0, errors


def _agent_exec_worker(
    code: str,
    data_table: list[dict],
    result_queue: multiprocessing.Queue,
    png_path: str | None = None,
) -> None:
    try:
        import altair as alt

        df = pd.DataFrame(data_table)
        ns: dict[str, Any] = {
            "__name__": "__main__",
            "pd": pd,
            "alt": alt,
            "altair": alt,
            "df": df,
            "gold_df": df,
            "data_table": data_table,
            "snapshot_path": None,
        }
        exec(code, ns)  # noqa: S102
        chart = ns.get("chart")
        if chart is None:
            result_queue.put(
                {
                    "ok": False,
                    "stderr": "viz_code did not assign chart",
                    "chart_present": False,
                    "reject_code": "AGENT_EXEC_FAIL",
                }
            )
            return

        render_payload = None
        if png_path:
            rr = render_chart_png(chart, Path(png_path))
            render_payload = {
                "ok": rr.ok,
                "errors": rr.errors,
                "reject_code": rr.reject_code,
            }

        result_queue.put(
            {
                "ok": True,
                "stderr": "",
                "chart_present": True,
                "reject_code": None,
                "render": render_payload,
            }
        )
    except Exception:
        result_queue.put(
            {
                "ok": False,
                "stderr": traceback.format_exc(),
                "chart_present": False,
                "reject_code": "AGENT_EXEC_FAIL",
            }
        )


def run_agent_viz_code(
    code: str,
    data_table: list[dict],
    *,
    timeout_sec: float = 30.0,
    png_path: Path | None = None,
) -> tuple[AgentExecResult, RenderResult | None]:
    ok, errors = agent_static_scan(code)
    if not ok:
        reject = "AGENT_WEB_LEAK" if any("Forbidden import" in e for e in errors) else "AGENT_EXEC_FAIL"
        return AgentExecResult(False, "\n".join(errors), False, reject), None

    ctx = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue = ctx.Queue()
    png_arg = str(png_path.resolve()) if png_path else None
    proc = ctx.Process(
        target=_agent_exec_worker,
        args=(code, data_table, queue, png_arg),
    )
    proc.start()
    proc.join(timeout=timeout_sec)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        return (
            AgentExecResult(
                False,
                f"Execution timed out after {timeout_sec}s",
                False,
                "AGENT_EXEC_FAIL",
            ),
            None,
        )

    if queue.empty():
        return (
            AgentExecResult(False, "No result from worker", False, "AGENT_EXEC_FAIL"),
            None,
        )

    payload = queue.get()
    exec_result = AgentExecResult(
        ok=bool(payload["ok"]),
        stderr=str(payload.get("stderr") or ""),
        chart_present=bool(payload.get("chart_present")),
        reject_code=payload.get("reject_code"),
    )
    render_result = None
    if png_path and payload.get("render"):
        rp = payload["render"]
        render_result = RenderResult(
            ok=bool(rp.get("ok")),
            png_path=png_path if rp.get("ok") else None,
            width=0,
            height=0,
            errors=list(rp.get("errors") or []),
            reject_code=rp.get("reject_code"),
        )
    return exec_result, render_result
