"""Execute viz code and return Altair chart objects for structure scoring."""

from __future__ import annotations

import ast
import traceback
from dataclasses import dataclass
from typing import Any

import pandas as pd

from eval.agent_exec import agent_static_scan
from scripts.gold_code_runner import static_scan


@dataclass
class ChartExecResult:
    ok: bool
    chart: Any | None
    stderr: str
    reject_code: str | None = None


def _extract_chart(namespace: dict) -> Any | None:
    chart = namespace.get("chart")
    if chart is not None:
        return chart
    try:
        import altair as alt

        for val in namespace.values():
            if isinstance(val, alt.TopLevelMixin):
                return val
    except Exception:
        pass
    last = namespace.get("_last_expr")
    if last is not None:
        try:
            import altair as alt

            if isinstance(last, alt.TopLevelMixin):
                return last
        except Exception:
            pass
    return None


def _run_code_in_namespace(code: str, namespace: dict[str, Any]) -> ChartExecResult:
    try:
        import altair as alt

        ns = {"alt": alt, "pd": pd, **namespace}
        modified = code.replace(".show()", "").replace("exit()", "")
        try:
            parsed = ast.parse(modified)
            if parsed.body and isinstance(parsed.body[-1], ast.Expr):
                last_expr = ast.unparse(parsed.body[-1])
                code_without_last = ast.unparse(
                    ast.Module(body=parsed.body[:-1], type_ignores=[])
                )
                exec(code_without_last, ns)  # noqa: S102
                last_val = eval(last_expr, ns)  # noqa: S307
                if last_val is not None:
                    ns["_last_expr"] = last_val
            else:
                exec(modified, ns)  # noqa: S102
        except SyntaxError:
            exec(modified, ns)  # noqa: S102

        chart = _extract_chart(ns)
        if chart is None:
            return ChartExecResult(
                ok=False,
                chart=None,
                stderr="No chart object produced",
                reject_code="CHART_MISSING",
            )
        return ChartExecResult(ok=True, chart=chart, stderr="")
    except Exception:
        return ChartExecResult(
            ok=False,
            chart=None,
            stderr=traceback.format_exc(),
            reject_code="EXEC_FAIL",
        )


def run_gold_code_for_chart(code: str, snapshot_path: str | Any) -> ChartExecResult:
    from pathlib import Path

    path = Path(snapshot_path)
    scan = static_scan(code)
    if not scan.ok:
        return ChartExecResult(
            ok=False,
            chart=None,
            stderr="\n".join(scan.errors),
            reject_code=scan.reject_code,
        )
    if not path.exists():
        return ChartExecResult(
            ok=False,
            chart=None,
            stderr=f"snapshot not found: {path}",
            reject_code="GOLD_EXEC_FAIL",
        )
    return _run_code_in_namespace(
        code,
        {"snapshot_path": str(path.resolve()), "__name__": "__main__"},
    )


def run_agent_code_for_chart(code: str, data_table: list[dict]) -> ChartExecResult:
    ok, errors = agent_static_scan(code)
    if not ok:
        reject = "AGENT_WEB_LEAK" if any("Forbidden import" in e for e in errors) else "AGENT_EXEC_FAIL"
        return ChartExecResult(ok=False, chart=None, stderr="\n".join(errors), reject_code=reject)

    df = pd.DataFrame(data_table)
    return _run_code_in_namespace(
        code,
        {
            "df": df,
            "gold_df": df,
            "data_table": data_table,
            "snapshot_path": None,
            "__name__": "__main__",
        },
    )
