"""Playwright-backed tools for ReAct baseline."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote_plus, urlparse

import pandas as pd
import yaml

from eval.agent_exec import run_python_static_scan

_ANCHOR_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "anchor.yaml"


def load_anchor_config(path: Path | None = None) -> dict:
    path = path or _ANCHOR_CONFIG_PATH
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class PlaywrightSession:

    def __init__(self, config: dict):
        self._cfg = config
        self._playwright = None
        self._browser = None
        self._page = None
        self.visited_urls: list[str] = []

    def __enter__(self) -> PlaywrightSession:
        from playwright.sync_api import sync_playwright

        pw_cfg = self._cfg.get("playwright", {})
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=bool(pw_cfg.get("headless", True))
        )
        self._page = self._browser.new_page(
            user_agent=pw_cfg.get("user_agent", "BrowserVis-Tool/1.0")
        )
        self._page.set_default_timeout(int(pw_cfg.get("navigation_timeout_ms", 60000)))
        return self

    def __exit__(self, *args: Any) -> None:
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    @property
    def page(self):
        return self._page

    def goto(self, url: str, wait_ms: int = 1500) -> None:
        self._page.goto(url, wait_until="domcontentloaded")
        self._page.wait_for_timeout(wait_ms)
        if not self.visited_urls or self.visited_urls[-1] != url:
            self.visited_urls.append(url)

    def current_html(self) -> str:
        return self._page.content()

    def search_result_urls(self, query: str, domain: str, limit: int) -> list[str]:
        q = query if "site:" in query.lower() else f"site:{domain} {query}"
        search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(q)}"
        self.goto(search_url, wait_ms=2500)
        html = self.current_html()
        if "anomaly-modal" in html.lower() or "bots use duckduckgo" in html.lower():
            return []
        hrefs: list[str] = []
        for link in self._page.locator("a.result__a, a.result-link").all():
            try:
                href = link.get_attribute("href") or ""
            except Exception:
                continue
            if not href.startswith("http"):
                continue
            if "duckduckgo.com" in href:
                continue
            parsed = urlparse(href)
            if domain.replace("www.", "") in parsed.netloc.replace("www.", ""):
                if href not in hrefs:
                    hrefs.append(href)
            if len(hrefs) >= limit:
                break
        if hrefs:
            return hrefs
        for link in self._page.locator("a[href^='http']").all():
            try:
                href = link.get_attribute("href") or ""
            except Exception:
                continue
            if "duckduckgo.com" in href:
                continue
            parsed = urlparse(href)
            if domain.replace("www.", "") in parsed.netloc.replace("www.", ""):
                if href not in hrefs:
                    hrefs.append(href)
            if len(hrefs) >= limit:
                break
        return hrefs

    @staticmethod
    def decode_bing_redirect(href: str) -> str:
        if "bing.com" not in href or "/ck/a" not in href:
            return href
        parsed = urlparse(href)
        u_vals = parse_qs(parsed.query).get("u") or []
        if not u_vals:
            return href
        raw = u_vals[0]
        if raw.startswith("a1"):
            padded = raw[2:] + "=" * (-len(raw[2:]) % 4)
            try:
                return base64.b64decode(padded).decode("utf-8")
            except Exception:
                return href
        return href

    def bing_search_urls(self, query: str, limit: int) -> list[str]:
        if "site:" in query.lower():
            return []
        search_url = f"https://www.bing.com/search?q={quote_plus(query)}"
        self.goto(search_url, wait_ms=3500)
        hrefs: list[str] = []
        for link in self._page.locator("li.b_algo h2 a").all():
            try:
                href = link.get_attribute("href") or ""
            except Exception:
                continue
            if not href.startswith("http"):
                continue
            resolved = self.decode_bing_redirect(href)
            if "bing.com" in resolved or "microsoft.com" in resolved:
                continue
            if resolved not in hrefs:
                hrefs.append(resolved)
            if len(hrefs) >= limit:
                break
        return hrefs


DEFAULT_MAX_COLLECTED_TABLE_ROWS = 266
STDOUT_CAPTURE_LIMIT = 8 * 1024


def _max_collected_table_rows() -> int:
    try:
        from scripts.eval_llm_lib import load_eval_config

        return int(
            (load_eval_config().get("react") or {}).get(
                "max_collected_table_rows", DEFAULT_MAX_COLLECTED_TABLE_ROWS
            )
        )
    except Exception:
        return DEFAULT_MAX_COLLECTED_TABLE_ROWS


def _truncate(text: str, limit: int = STDOUT_CAPTURE_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


class PlaywrightToolRunner:
    def __init__(
        self,
        max_table_rows: int | None = None,
        *,
        scratch_dir: Path | None = None,
    ) -> None:
        cfg = load_anchor_config()
        self._session = PlaywrightSession(cfg)
        self.session = self._session.__enter__()
        self._tables: list[dict] = []
        self._source_urls: list[str] = []
        self._python_vars: dict[str, Any] = {}
        self._max_table_rows = (
            max_table_rows if max_table_rows is not None else _max_collected_table_rows()
        )
        self._truncated_rows = False
        if scratch_dir is None:
            scratch_dir = Path.cwd() / "scratch_react_tmp"
        self._scratch_dir = Path(scratch_dir).resolve()
        self._scratch_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self._session.__exit__(None, None, None)

    def _cap_tables(self) -> None:
        # <= 0 (e.g. -1 in config) means unlimited.
        cap = self._max_table_rows
        if cap <= 0:
            return
        if len(self._tables) > cap:
            self._tables = self._tables[:cap]
            self._truncated_rows = True

    def search_page(
        self,
        query: str,
        *,
        max_matches: int = 20,
        context_chars: int = 120,
    ) -> dict[str, Any]:
        """Find text on the current page (Ctrl+F-like, case-insensitive)."""
        page = self.session.page
        url = page.url
        title = page.title()
        try:
            body_text = page.inner_text("body")
        except Exception:
            body_text = ""
        normalized = " ".join(body_text.split())
        if not normalized:
            return {
                "url": url,
                "title": title,
                "query": query,
                "total_matches": 0,
                "matches": [],
                "error": "page has no visible text; open_url first",
            }

        q_lower = query.lower()
        text_lower = normalized.lower()
        matches: list[dict[str, Any]] = []
        start = 0
        while start < len(normalized):
            idx = text_lower.find(q_lower, start)
            if idx < 0:
                break
            sn_start = max(0, idx - context_chars)
            sn_end = min(len(normalized), idx + len(query) + context_chars)
            snippet = normalized[sn_start:sn_end]
            if sn_start > 0:
                snippet = "…" + snippet
            if sn_end < len(normalized):
                snippet = snippet + "…"
            matches.append({"index": len(matches) + 1, "snippet": snippet})
            if len(matches) >= max_matches:
                break
            start = idx + max(1, len(query))

        total = text_lower.count(q_lower) if q_lower else 0
        return {
            "url": url,
            "title": title,
            "query": query,
            "total_matches": total,
            "matches": matches,
            "truncated": total > len(matches),
        }

    def run_python(self, code: str) -> str:
        ok, errors = run_python_static_scan(code)
        if not ok:
            return json.dumps({"error": "; ".join(errors)})
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        try:
            import altair as alt

            ns: dict[str, Any] = {
                "pd": pd,
                "alt": alt,
                "df": pd.DataFrame(self._tables) if self._tables else pd.DataFrame(),
                "SCRATCH_DIR": str(self._scratch_dir),
                **self._python_vars,
            }
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(code, ns)  # noqa: S102
            self._python_vars = {
                k: v
                for k, v in ns.items()
                if k not in ("pd", "alt", "__builtins__", "SCRATCH_DIR")
            }
            if "df" in ns and isinstance(ns["df"], pd.DataFrame):
                self._tables = ns["df"].to_dict(orient="records")
                self._cap_tables()
            preview = self._tables[:5] if self._tables else []
            payload: dict[str, Any] = {
                "status": "ok",
                "rows": len(self._tables),
                "preview": preview,
                "stdout": _truncate(stdout_buf.getvalue()),
                "stderr": _truncate(stderr_buf.getvalue()),
                "scratch_dir": str(self._scratch_dir),
            }
            if self._truncated_rows:
                payload["truncated_rows"] = True
                payload["row_cap"] = self._max_table_rows
            return json.dumps(payload)
        except Exception:
            return json.dumps(
                {
                    "error": traceback.format_exc(),
                    "stdout": _truncate(stdout_buf.getvalue()),
                    "stderr": _truncate(stderr_buf.getvalue()),
                    "scratch_dir": str(self._scratch_dir),
                }
            )

    def dispatch_text(self, name: str, argument: str) -> str:
        """Dispatch tool from text ReAct Action: ToolName[argument] format."""
        name = name.strip()
        arg = argument.strip()
        try:
            if name == "web_search":
                return self.dispatch("web_search", {"query": arg.strip('"\'')})
            if name == "open_url":
                url = arg.strip('"\'')
                self._source_urls.append(url)
                return self.dispatch("open_url", {"url": url})
            if name == "extract_table":
                url = arg.strip('"\'') if arg else None
                if url:
                    self._source_urls.append(url)
                result = self.dispatch("extract_table", {"url": url} if url else {})
                parsed = json.loads(result)
                rows = parsed.get("rows") or []
                if rows:
                    self._tables.extend(rows)
                    self._cap_tables()
                return result
            if name == "search_page":
                return self.dispatch("search_page", {"query": arg.strip('"\'')})
            if name == "RunPython":
                return self.run_python(arg)
            return json.dumps({"error": f"unknown tool {name}"})
        except Exception:
            return json.dumps({"error": traceback.format_exc()})

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "web_search":
                query = arguments["query"]
                urls = self.session.bing_search_urls(query, limit=5)
                if not urls:
                    urls = self.session.search_result_urls(query, "worldbank.org", limit=5)
                return json.dumps({"urls": urls})
            if name == "open_url":
                url = arguments["url"]
                self.session.goto(url)
                title = self.session.page.title()
                return json.dumps({"url": url, "title": title})
            if name == "extract_table":
                url = arguments.get("url")
                if url:
                    self.session.goto(url)
                html = self.session.current_html()
                try:
                    tables = pd.read_html(io.StringIO(html))
                except ValueError:
                    tables = []
                if not tables:
                    return json.dumps({"rows": [], "error": "no tables"})
                rows = tables[0].head(100).to_dict(orient="records")
                return json.dumps({"rows": rows, "columns": list(tables[0].columns)})
            if name == "search_page":
                return json.dumps(self.search_page(arguments["query"]))
            if name == "RunPython":
                return self.run_python(arguments.get("code", ""))
            if name == "submit_answer":
                return json.dumps({"status": "submitted", **arguments})
            return json.dumps({"error": f"unknown tool {name}"})
        except Exception:
            return json.dumps({"error": traceback.format_exc()})

    @property
    def collected_tables(self) -> list[dict]:
        self._cap_tables()
        return list(self._tables)

    @property
    def truncated_rows(self) -> bool:
        return self._truncated_rows

    @property
    def row_cap(self) -> int:
        return self._max_table_rows

    @property
    def collected_urls(self) -> list[str]:
        return list(dict.fromkeys(self._source_urls))

    @property
    def scratch_dir(self) -> Path:
        return self._scratch_dir
