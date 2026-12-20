"""L1 DataScore — wide-format comparison, four sub-dimensions (25% each).

Snapshots are wide tables: first row = column names, first column = entity names.
Sub-dimensions:
  - column_coverage: agent data columns match snapshot (order-insensitive multiset)
  - entity_match: agent entity values match snapshot (order-insensitive multiset)
  - numeric_accuracy: aligned numeric cells within absolute tolerance 0.01
  - evidence_coverage: agent source_urls hit source_pages / accepted_source_pages
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import yaml

from eval.alias_match import (
    is_metadata_column,
    resolve_series_key_map,
    semantic_series_keys,
    semantic_series_labels,
)
from eval.bench_loader import snapshot_path
from eval.re_fetch import update_snapshot_for_score

CONFIG_PATH = Path(__file__).resolve().parent / "eval_config.yaml"

SUBDIM_WEIGHT = 0.25


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def normalize_url(url: str, cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    norm_cfg = cfg.get("url_normalize", {})
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower() if norm_cfg.get("lowercase_host", True) else parsed.netloc
    path = parsed.path.rstrip("/")
    query = "" if norm_cfg.get("strip_query", False) else parsed.query
    fragment = "" if norm_cfg.get("strip_fragment", True) else parsed.fragment
    rebuilt = f"{parsed.scheme}://{host}{path}"
    if query:
        rebuilt += f"?{query}"
    if fragment:
        rebuilt += f"#{fragment}"
    return rebuilt


def url_in_whitelist(agent_url: str, item: dict, cfg: dict | None = None) -> bool:
    allowed = set(item.get("source_pages") or [])
    allowed |= {e["url"] for e in item.get("accepted_source_pages") or [] if e.get("url")}
    norm_allowed = {normalize_url(u, cfg) for u in allowed}
    return normalize_url(agent_url, cfg) in norm_allowed


def _agent_to_df(agent_table: list[dict] | pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Convert agent table to DataFrame; return (df, malformed_cell_count)."""
    if isinstance(agent_table, pd.DataFrame):
        rows = agent_table.to_dict(orient="records")
    else:
        rows = agent_table

    malformed = 0
    cleaned: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        new_row: dict = {}
        for k, v in row.items():
            if isinstance(v, (dict, list)):
                malformed += 1
                new_row[k] = float("nan")
            else:
                new_row[k] = v
        cleaned.append(new_row)
    return pd.DataFrame(cleaned), malformed


def _column_names(df: pd.DataFrame) -> list[str]:
    return [str(c).strip() for c in df.columns]


def _is_metadata_column(name: str) -> bool:
    return is_metadata_column(name)


def _entity_column(df: pd.DataFrame) -> str | None:
    """Prefer Country Name / country; else first non-year column."""
    cols = _column_names(df)
    for preferred in ("Country Name", "country", "Country"):
        if preferred in cols:
            return preferred
    for c in cols:
        if not str(c).isdigit() and not _is_metadata_column(c):
            return c
    return cols[0] if cols else None


def score_column_match(agent_df: pd.DataFrame, gold_df: pd.DataFrame) -> tuple[float, dict]:
    """Compare semantic value series after normalizing long/wide orientation."""
    agent_keys = semantic_series_keys(agent_df)
    gold_keys = semantic_series_keys(gold_df)
    column_map = resolve_series_key_map(
        agent_keys, gold_keys, allow_year_alias=False
    )
    agent_cols = semantic_series_labels(agent_keys)
    gold_cols = semantic_series_labels(gold_keys)
    match = (
        len(agent_keys) == len(gold_keys)
        and len(column_map) == len(gold_keys)
    )
    return (100.0 if match else 0.0), {
        "agent_columns": agent_cols,
        "gold_columns": gold_cols,
        "agent_columns_raw": _column_names(agent_df),
        "gold_columns_raw": _column_names(gold_df),
        "column_map": {
            " | ".join(agent): " | ".join(gold)
            for agent, gold in column_map.items()
        },
        "match": match,
    }


def score_entity_match(agent_df: pd.DataFrame, gold_df: pd.DataFrame) -> tuple[float, dict]:
    """Compare unique entity values so long/wide row multiplicity is irrelevant."""
    agent_ent_col = _entity_column(agent_df)
    gold_ent_col = _entity_column(gold_df)
    if agent_ent_col is None or gold_ent_col is None:
        return 0.0, {"reason": "missing entity column", "match": False}

    agent_entities = sorted(
        {str(v).strip() for v in agent_df[agent_ent_col].tolist()}
    )
    gold_entities = sorted({str(v).strip() for v in gold_df[gold_ent_col].tolist()})
    match = sorted(agent_entities) == sorted(gold_entities)
    return (100.0 if match else 0.0), {
        "agent_entities": agent_entities,
        "gold_entities": gold_entities,
        "agent_entity_column": agent_ent_col,
        "gold_entity_column": gold_ent_col,
        "agent_entity_rows": len(agent_df),
        "gold_entity_rows": len(gold_df),
        "match": match,
    }


def score_numeric_accuracy(
    agent_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    eps: float,
    *,
    item: dict | None = None,
) -> tuple[float, dict]:
    from eval.alias_match import align_tables_for_numeric, score_from_alignment

    if agent_df.shape[1] < 2 or gold_df.shape[1] < 2:
        if gold_df.shape[1] == 1 and agent_df.shape[1] == 1:
            return 100.0, {"reason": "no numeric columns; trivially equal"}
        return 0.0, {"reason": "missing numeric columns"}

    matches, comparisons, detail = align_tables_for_numeric(
        agent_df, gold_df, item=item, eps=eps
    )
    if comparisons == 0:
        reason = detail.get("reason") or "no comparable numeric cells"
        return 0.0, {**detail, "reason": reason}

    score = score_from_alignment(matches, comparisons, scale=100.0)
    return score, detail


def score_evidence_coverage(
    extraction_log: dict | None,
    item: dict,
    cfg: dict | None = None,
) -> tuple[float, dict]:
    log = extraction_log or {}
    agent_urls = log.get("source_urls") or log.get("sources") or []
    if not agent_urls:
        return 0.0, {"reason": "no source_urls in extraction_log"}

    hits = [u for u in agent_urls if url_in_whitelist(u, item, cfg)]
    match = len(hits) > 0
    return (100.0 if match else 0.0), {
        "agent_urls": agent_urls,
        "whitelist_hits": hits,
        "match": match,
    }


def score_data(
    agent_table: list[dict] | pd.DataFrame,
    item: dict,
    *,
    extraction_log: dict | None = None,
    skip_refetch: bool = False,
) -> dict:
    """Return DataScore on 0–100 scale with four wide-format sub-dimensions."""
    eps = 0.01

    refetch_meta = update_snapshot_for_score(item, skip_refetch=skip_refetch)
    if not len(agent_table):
        sub = {
            "column_coverage": 0.0,
            "entity_match": 0.0,
            "numeric_accuracy": 0.0,
            "evidence_coverage": 0.0,
        }
        return {
            "score": 0.0,
            "subscores": sub,
            "detail": {
                "reason": "empty agent table",
                "malformed_cells": 0,
                "re_fetch": refetch_meta,
            },
        }

    agent_df, malformed_cells = _agent_to_df(agent_table)
    gold_df = pd.read_csv(snapshot_path(item))

    column_score, column_detail = score_column_match(agent_df, gold_df)
    entity_score, entity_detail = score_entity_match(agent_df, gold_df)
    numeric_score, numeric_detail = score_numeric_accuracy(
        agent_df, gold_df, eps, item=item
    )
    evidence_score, evidence_detail = score_evidence_coverage(extraction_log, item)

    subscores = {
        "column_coverage": column_score,
        "entity_match": entity_score,
        "numeric_accuracy": numeric_score,
        "evidence_coverage": evidence_score,
    }
    total = sum(subscores[k] * SUBDIM_WEIGHT for k in subscores)

    return {
        "score": round(total, 4),
        "subscores": subscores,
        "detail": {
            "column_coverage": column_detail,
            "entity_match": entity_detail,
            "numeric_accuracy": numeric_detail,
            "evidence_coverage": evidence_detail,
            "malformed_cells": malformed_cells,
            "re_fetch": refetch_meta,
        },
    }
