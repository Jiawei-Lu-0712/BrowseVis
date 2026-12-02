"""Refresh benchmark snapshots before evaluation from source_pages without changing schema.

Row labels, column names, and identifying cells (country, indicator, year,
region, continent, membership) stay as they are. Only numeric cells that
already have a value are replaced when the latest source has that same cell.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import threading
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
EVAL_YAML = ROOT / "config" / "eval.yaml"
BENCH = ROOT / "BrowseVis-Bench"
SNAPSHOT_DIR = BENCH / "snapshots"
CACHE_DIR = ROOT / "eval" / "cache" / "refetch"

USER_AGENT = "BrowseVis-Eval/1.0"
TIMEOUT_SEC = 90

ID_COLUMNS = frozenset(
    {
        "Country Name",
        "Country Code",
        "Indicator Name",
        "Indicator Code",
        "country",
        "year",
        "observation_date",
        "region",
        "continent",
        "entity",
        "membership_status",
        "g20_member",
    }
)

# Snapshot measure columns that come from a World Bank indicator code.
WB_COLUMN_CODES = {
    "gdp_pc_ppp": "NY.GDP.PCAP.PP.KD",
    "life_exp": "SP.DYN.LE00.IN",
    "renewable_share_pct": "EG.FEC.RNEW.ZS",
    "co2_pc": "EN.GHG.CO2.PC.CE.AR5",
    "urban_pop_pct": "SP.URB.TOTL.IN.ZS",
    "population": "SP.POP.TOTL",
    "health_exp_pct_gdp": "SH.XPD.CHEX.GD.ZS",
}

# OWID pages that label countries (continent, membership) and are not a measure.
ENTITY_LIST_OWID_SLUGS = frozenset(
    {
        "continents-according-to-our-world-in-data",
    }
)

# une_rt_a slice that matches the archived unemployment rates (Austria 2014 = 6.0).
EUROSTAT_KEEP = {"freq": "A", "age": "Y15-74", "unit": "PC_ACT", "sex": "T"}
EURO_GEO_NAMES = {
    "AT": "Austria",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "CY": "Cyprus",
    "CZ": "Czech Republic",
    "DE": "Germany",
    "DK": "Denmark",
    "EE": "Estonia",
    "EL": "Greece",
    "ES": "Spain",
    "FI": "Finland",
    "FR": "France",
    "HR": "Croatia",
    "HU": "Hungary",
    "IE": "Ireland",
    "IT": "Italy",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "LV": "Latvia",
    "MT": "Malta",
    "NL": "Netherlands",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "SE": "Sweden",
    "SI": "Slovenia",
    "SK": "Slovakia",
    "UK": "United Kingdom",
    "EU27_2020": "European Union",
}

_FETCH_LOCK = threading.Lock()
_BODY_CACHE: dict[str, bytes] = {}
_BODY_ERRORS: dict[str, str] = {}
_RENDER_LOCKS: dict[tuple, threading.Lock] = defaultdict(threading.Lock)
_RENDER_CACHE: dict[tuple, tuple[str, dict]] = {}


@dataclass
class SeriesStore:
    """metric -> country_key -> year -> value."""

    cells: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    wb_name_to_code: dict[str, str] = field(default_factory=dict)

    def add(self, metric: str, keys: list[str], year: str, value: float) -> None:
        bucket = self.cells.setdefault(metric, {})
        for key in keys:
            if key:
                bucket.setdefault(key, {})[year] = value

    def get(self, metric: str, keys: list[str], year: str) -> float | None:
        bucket = self.cells.get(metric) or {}
        for key in keys:
            hit = bucket.get(key)
            if hit and year in hit:
                return hit[year]
        return None

    def years_for(self, metric: str, keys: list[str]) -> set[str]:
        bucket = self.cells.get(metric) or {}
        found: set[str] = set()
        for key in keys:
            found.update((bucket.get(key) or {}).keys())
        return found


def load_eval_config() -> dict:
    if not EVAL_YAML.exists():
        return {}
    return yaml.safe_load(EVAL_YAML.read_text(encoding="utf-8")) or {}


def refetch_enabled() -> bool:
    cfg = load_eval_config().get("re_fetch") or {}
    return bool(cfg.get("enabled", False))


def _timeout() -> int:
    cfg = load_eval_config().get("re_fetch") or {}
    return int(cfg.get("timeout_sec", TIMEOUT_SEC))


def norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def norm_year(value: str) -> str:
    match = re.match(r"\s*(\d{4})", str(value))
    return match.group(1) if match else str(value).strip()


def norm_date(value: str) -> str:
    match = re.match(r"\s*(\d{4}-\d{2}-\d{2})", str(value))
    return match.group(1) if match else str(value).strip()[:10]


def is_year_header(name: str) -> bool:
    return bool(re.fullmatch(r"\d{4}(?:\.0+)?", str(name).strip()))


def year_header(name: str) -> str:
    return str(name).strip()[:4]


def is_situation_url(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    if "wikipedia.org" in host:
        return True
    if "datahelpdesk.worldbank.org" in host:
        return True
    return False


def classify_source(url: str) -> str:
    if is_situation_url(url):
        return "situation"
    host = urlparse(url).netloc.lower()
    path = urlparse(url).path.lower()
    if "worldbank.org" in host and "/indicator/" in path:
        return "wb"
    if "ourworldindata.org" in host:
        return "owid"
    if "imf.org" in host:
        return "imf"
    if "fred.stlouisfed.org" in host:
        return "fred"
    if "europa.eu" in host and "eurostat" in path:
        return "eurostat"
    return "unknown"


def rewrite_fetch_url(url: str) -> str:
    """Turn a human page URL into the download the same source publishes."""
    kind = classify_source(url)
    if kind == "fred":
        match = re.search(r"/series/([A-Za-z0-9]+)", url)
        if match:
            return f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={match.group(1)}"
    if kind == "eurostat":
        match = re.search(r"/databrowser/view/([^/]+)/", url)
        if match:
            dataset = match.group(1)
            return (
                "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
                f"{dataset}?format=TSV&compressed=false"
            )
    if kind == "owid":
        path = urlparse(url).path
        slug = path.split("/grapher/", 1)[-1].strip("/") if "/grapher/" in path else ""
        if slug and not slug.endswith(".csv"):
            return f"https://ourworldindata.org/grapher/{slug}.csv"
    if kind == "wb":
        match = re.search(r"/indicator/([A-Za-z0-9.]+)", url)
        if match:
            code = match.group(1)
            return (
                "https://api.worldbank.org/v2/country/all/indicator/"
                f"{code}?downloadformat=csv"
            )
    return url


def wb_code(url: str) -> str | None:
    match = re.search(r"/indicator/([A-Za-z0-9.]+)", url)
    return match.group(1) if match else None


def owid_slug(url: str) -> str:
    path = urlparse(url).path
    slug = path.split("/grapher/", 1)[-1].strip("/") if "/grapher/" in path else ""
    return slug[:-4] if slug.endswith(".csv") else slug


def imf_indicator(url: str) -> str:
    match = re.search(r"/api/v1/([^/?]+)", url)
    return match.group(1) if match else "imf"


def fred_series(url: str) -> str:
    match = re.search(r"(?:/series/|id=)([A-Za-z0-9]+)", url)
    return match.group(1) if match else "FRED"


def eurostat_dataset(url: str) -> str:
    match = re.search(r"(?:/data/|/view/)([^/?]+)", url)
    return match.group(1) if match else "eurostat"


def _cache_path(url: str) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.bin"


def fetch_body(url: str) -> bytes:
    fetch_url = rewrite_fetch_url(url)
    with _FETCH_LOCK:
        if fetch_url in _BODY_CACHE:
            return _BODY_CACHE[fetch_url]
        if fetch_url in _BODY_ERRORS:
            raise RuntimeError(_BODY_ERRORS[fetch_url])
    disk = _cache_path(fetch_url)
    if disk.exists() and disk.stat().st_size > 0:
        body = disk.read_bytes()
        with _FETCH_LOCK:
            _BODY_CACHE[fetch_url] = body
        return body
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/csv,application/json,application/octet-stream,*/*",
    }
    try:
        response = requests.get(fetch_url, headers=headers, timeout=_timeout())
        response.raise_for_status()
    except Exception as exc:
        message = f"{fetch_url}: {exc}"
        with _FETCH_LOCK:
            _BODY_ERRORS[fetch_url] = message
        raise RuntimeError(message) from exc
    body = response.content
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    disk.write_bytes(body)
    with _FETCH_LOCK:
        _BODY_CACHE[fetch_url] = body
    return body


# Extra lookup names. The snapshot's own label is never rewritten.
LOOKUP_ALIASES = {
    "russia": "russian federation",
    "russian federation": "russia",
    "south korea": "korea, rep.",
    "korea": "korea, rep.",
    "republic of korea": "korea, rep.",
    "egypt": "egypt, arab rep.",
    "iran": "iran, islamic rep.",
    "venezuela": "venezuela, rb",
    "yemen": "yemen, rep.",
    "slovakia": "slovak republic",
    "slovak republic": "slovakia",
    "syria": "syrian arab republic",
    "laos": "lao pdr",
    "kyrgyzstan": "kyrgyz republic",
    "turkey": "turkiye",
    "turkiye": "turkey",
    "czechia": "czech republic",
    "czech republic": "czechia",
    "hong kong": "hong kong sar, china",
    "macau": "macao sar, china",
    "macao": "macao sar, china",
    "brunei": "brunei darussalam",
    "cape verde": "cabo verde",
    "swaziland": "eswatini",
    "eswatini": "swaziland",
    "gambia": "gambia, the",
    "bahamas": "bahamas, the",
}


def _country_keys(name: str, code: str | None = None) -> list[str]:
    keys = []
    if code and str(code).strip() and str(code).strip().lower() != "nan":
        keys.append("code:" + str(code).strip().upper())
    if name and str(name).strip() and str(name).strip().lower() != "nan":
        label = norm_text(name)
        keys.append(label)
        alias = LOOKUP_ALIASES.get(label)
        if alias and alias not in keys:
            keys.append(alias)
    return keys


def _parse_number(text: str) -> float | None:
    raw = str(text).strip()
    if not raw or raw.startswith(":") or raw.lower() in {"nan", "na", "null"}:
        return None
    token = raw.split()[0].replace(",", "")
    try:
        value = float(token)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def parse_wb(content: bytes, store: SeriesStore, code: str) -> None:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv") and "metadata" not in name.lower()
        ]
        if not names:
            raise ValueError(f"no data csv in World Bank zip for {code}")
        names.sort(key=lambda name: (0 if "API_" in name.upper() else 1, name))
        with archive.open(names[0]) as handle:
            frame = pd.read_csv(handle, skiprows=4)
    metric = f"wb:{code}"
    year_cols = [col for col in frame.columns if is_year_header(str(col))]
    if "Indicator Name" in frame.columns and frame["Indicator Name"].notna().any():
        official = str(frame["Indicator Name"].dropna().iloc[0])
        store.wb_name_to_code[norm_text(official)] = code
    for _, row in frame.iterrows():
        keys = _country_keys(
            str(row.get("Country Name", "")),
            str(row.get("Country Code", "")),
        )
        for col in year_cols:
            value = row[col]
            if pd.isna(value):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                store.add(metric, keys, year_header(str(col)), number)


def parse_owid(content: bytes, store: SeriesStore, slug: str) -> None:
    frame = pd.read_csv(io.BytesIO(content))
    if "Entity" not in frame.columns or "Year" not in frame.columns:
        raise ValueError(f"unexpected OWID columns for {slug}: {list(frame.columns)}")
    value_cols = [col for col in frame.columns if col not in {"Entity", "Code", "Year"}]
    if not value_cols:
        raise ValueError(f"no metric column in OWID {slug}")
    value_col = value_cols[0]
    metric = f"owid:{slug}"
    for _, row in frame.iterrows():
        year_raw = row["Year"]
        if pd.isna(year_raw):
            continue
        try:
            year = str(int(year_raw))
        except (TypeError, ValueError):
            continue
        if int(year) < 1900:
            continue
        value = row[value_col]
        if pd.isna(value):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        code = "" if "Code" not in frame.columns or pd.isna(row["Code"]) else str(row["Code"])
        store.add(metric, _country_keys(str(row["Entity"]), code), year, number)


def parse_imf(content: bytes, store: SeriesStore, indicator: str) -> None:
    payload = json.loads(content.decode("utf-8", errors="replace"))
    values = payload.get("values") or {}
    metric = f"imf:{indicator}"
    for _series, by_country in values.items():
        if not isinstance(by_country, dict):
            continue
        for iso, by_year in by_country.items():
            if not isinstance(by_year, dict):
                continue
            keys = _country_keys(str(iso), str(iso))
            for year_str, val in by_year.items():
                number = _parse_number("" if val is None else str(val))
                if number is None:
                    continue
                store.add(metric, keys, norm_year(str(year_str)), number)


def parse_fred(content: bytes, store: SeriesStore, series_id: str) -> None:
    frame = pd.read_csv(io.BytesIO(content))
    if "observation_date" not in frame.columns:
        raise ValueError("FRED csv missing observation_date")
    value_cols = [col for col in frame.columns if col != "observation_date"]
    if not value_cols:
        raise ValueError("FRED csv missing series column")
    metric = f"fred:{series_id.upper()}"
    for _, row in frame.iterrows():
        number = _parse_number(str(row[value_cols[0]]))
        if number is None:
            continue
        store.add(metric, ["*"], norm_date(str(row["observation_date"])), number)


def parse_eurostat(content: bytes, store: SeriesStore, dataset: str) -> None:
    text = content.decode("utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty Eurostat response")
    header = lines[0].split("\t")
    id_name = header[0]
    dim_names = [part.strip() for part in id_name.split("\\")[0].split(",")]
    years = [norm_year(col) for col in header[1:]]
    metric = f"eurostat:{dataset}"
    for line in lines[1:]:
        parts = line.split("\t")
        dims = [part.strip() for part in parts[0].split(",")]
        if len(dims) != len(dim_names):
            continue
        dim = dict(zip(dim_names, dims))
        if any(dim.get(key) != expected for key, expected in EUROSTAT_KEEP.items() if key in dim):
            continue
        geo = dim.get("geo", "")
        country = EURO_GEO_NAMES.get(geo)
        if not country:
            continue
        keys = _country_keys(country, geo)
        for year, raw in zip(years, parts[1:]):
            number = _parse_number(raw)
            if number is None:
                continue
            store.add(metric, keys, year, number)


def load_sources(urls: list[str]) -> tuple[SeriesStore, list[dict]]:
    store = SeriesStore()
    reports: list[dict] = []
    numeric = [url for url in urls if classify_source(url) not in {"situation", "unknown"}]
    unknown = [url for url in urls if classify_source(url) == "unknown"]
    for url in unknown:
        reports.append({"url": url, "kind": "unknown", "ok": False, "error": "unsupported source"})

    def _one(url: str) -> dict:
        kind = classify_source(url)
        try:
            body = fetch_body(url)
            if kind == "wb":
                code = wb_code(url) or ""
                parse_wb(body, store, code)
            elif kind == "owid":
                parse_owid(body, store, owid_slug(url))
            elif kind == "imf":
                parse_imf(body, store, imf_indicator(url))
            elif kind == "fred":
                parse_fred(body, store, fred_series(url))
            elif kind == "eurostat":
                parse_eurostat(body, store, eurostat_dataset(url))
            return {"url": url, "kind": kind, "fetch_url": rewrite_fetch_url(url), "ok": True}
        except Exception as exc:
            return {
                "url": url,
                "kind": kind,
                "fetch_url": rewrite_fetch_url(url),
                "ok": False,
                "error": str(exc),
            }

    # Parse serially into one store; downloads themselves are cached and parallel.
    workers = min(8, max(1, len(numeric)))
    if numeric:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch_body, url) for url in numeric]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception:
                    pass
    for url in numeric:
        reports.append(_one(url))
    return store, reports


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return [], []
    header = rows[0]
    width = len(header)
    body = []
    for row in rows[1:]:
        if len(row) < width:
            row = row + [""] * (width - len(row))
        body.append(row[:width])
    return header, body


def write_table(header: list[str], body: list[list[str]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(body)
    return buffer.getvalue()


def _col_index(header: list[str], *names: str) -> int | None:
    for name in names:
        if name in header:
            return header.index(name)
    return None


def _row_keys(header: list[str], row: list[str]) -> list[str]:
    keys: list[str] = []
    code_at = _col_index(header, "Country Code", "country_code")
    if code_at is not None and row[code_at].strip():
        keys.append("code:" + row[code_at].strip().upper())
    name_at = _col_index(header, "Country Name", "country", "Entity")
    if name_at is not None and row[name_at].strip():
        keys.extend(_country_keys(row[name_at].strip()))
    return keys


def _metric_for_wb_code(code: str) -> str:
    return f"wb:{code}"


def _match_indicator_code(store: SeriesStore, name: str) -> str | None:
    key = norm_text(name)
    if key in store.wb_name_to_code:
        return store.wb_name_to_code[key]
    hits = [
        code
        for official, code in store.wb_name_to_code.items()
        if key and (key in official or official in key)
    ]
    if len(set(hits)) == 1:
        return hits[0]
    return None


def _series_urls(urls: list[str], kind: str) -> list[str]:
    """Measure downloads only. Entity-list pages are labels, not values."""
    picked = []
    for url in urls:
        if classify_source(url) != kind:
            continue
        if kind == "owid" and owid_slug(url) in ENTITY_LIST_OWID_SLUGS:
            continue
        picked.append(url)
    return picked


def _metric_for_cell(
    header: list[str],
    row: list[str],
    column: str,
    urls: list[str],
    store: SeriesStore,
) -> str | None:
    if column in ID_COLUMNS:
        return None
    wb_urls = _series_urls(urls, "wb")
    owid_urls = _series_urls(urls, "owid")
    imf_urls = _series_urls(urls, "imf")
    fred_urls = _series_urls(urls, "fred")
    euro_urls = _series_urls(urls, "eurostat")

    if is_year_header(column) or column in {"value"} or column in WB_COLUMN_CODES:
        code_at = _col_index(header, "Indicator Code")
        if code_at is not None and row[code_at].strip():
            return _metric_for_wb_code(row[code_at].strip())
        name_at = _col_index(header, "Indicator Name")
        if name_at is not None and row[name_at].strip() and len(wb_urls) > 1:
            matched = _match_indicator_code(store, row[name_at])
            if matched:
                return _metric_for_wb_code(matched)

    mapped = WB_COLUMN_CODES.get(column)
    if mapped and any(wb_code(url) == mapped for url in wb_urls):
        return _metric_for_wb_code(mapped)

    if column == "population" and owid_urls:
        for url in owid_urls:
            if owid_slug(url) == "population":
                return "owid:population"
    if (
        len(wb_urls) == 1
        and not (owid_urls or imf_urls or fred_urls or euro_urls)
        and column not in WB_COLUMN_CODES
    ):
        code = wb_code(wb_urls[0])
        if code:
            return _metric_for_wb_code(code)
    if len(owid_urls) == 1 and column in {"value", "population"}:
        return f"owid:{owid_slug(owid_urls[0])}"
    if len(imf_urls) == 1 and column == "value":
        return f"imf:{imf_indicator(imf_urls[0])}"
    if len(euro_urls) == 1 and column == "value":
        return f"eurostat:{eurostat_dataset(euro_urls[0])}"
    if len(fred_urls) == 1 and column.upper() == fred_series(fred_urls[0]).upper():
        return f"fred:{fred_series(fred_urls[0]).upper()}"
    if len(owid_urls) == 1 and column not in ID_COLUMNS and not is_year_header(column):
        if column not in WB_COLUMN_CODES:
            return f"owid:{owid_slug(owid_urls[0])}"
    return None


def _cell_year(header: list[str], row: list[str], column: str) -> str | None:
    if is_year_header(column):
        return year_header(column)
    if "observation_date" in header and column != "observation_date":
        return norm_date(row[header.index("observation_date")])
    if "year" in header:
        return norm_year(row[header.index("year")])
    return None


def _format_number(value: float) -> str:
    rounded = round(value, 10)
    if abs(rounded - round(rounded)) <= 1e-8 * max(1.0, abs(rounded)):
        return str(int(round(rounded)))
    text = f"{rounded:.10f}".rstrip("0").rstrip(".")
    return text or "0"


def _same_number(old: float, new: float) -> bool:
    return abs(old - new) <= max(1e-8, 1e-9 * max(abs(old), abs(new)))


def _choose_year(
    store: SeriesStore,
    metric: str,
    pairs: list[tuple[list[str], float]],
) -> str | None:
    candidates: set[str] = set()
    for keys, _old in pairs:
        candidates.update(store.years_for(metric, keys))
    best_year = None
    best_score: tuple[float, int] | None = None
    for year in candidates:
        errors = []
        for keys, old in pairs:
            new = store.get(metric, keys, year)
            if new is None:
                continue
            errors.append(abs(new - old) / max(abs(old), 1.0))
        if not errors:
            continue
        errors.sort()
        median = errors[len(errors) // 2]
        score = (median, -len(errors))
        if best_score is None or score < best_score:
            best_score = score
            best_year = year
    if best_score is None or best_score[0] > 0.35:
        return None
    return best_year


def align_table(
    header: list[str],
    body: list[list[str]],
    urls: list[str],
    store: SeriesStore,
) -> tuple[list[list[str]], dict]:
    updated = 0
    unchanged = 0
    unmatched = 0
    year_used: dict[str, str] = {}
    measure_cols = [col for col in header if col not in ID_COLUMNS]

    inferred: dict[tuple[str, int], str] = {}
    for col_at, column in enumerate(header):
        if column in ID_COLUMNS or is_year_header(column) or "year" in header:
            continue
        if "observation_date" in header:
            continue
        groups: dict[str, list[tuple[list[str], float]]] = defaultdict(list)
        for row in body:
            metric = _metric_for_cell(header, row, column, urls, store)
            if not metric:
                continue
            raw = row[col_at].strip()
            if not raw:
                continue
            number = _parse_number(raw)
            if number is None:
                continue
            keys = ["*"] if metric.startswith("fred:") else _row_keys(header, row)
            groups[metric].append((keys, number))
        for metric, pairs in groups.items():
            year = _choose_year(store, metric, pairs)
            if year:
                inferred[(metric, col_at)] = year
                year_used[f"{column}:{metric}"] = year

    out_body = [row[:] for row in body]
    for row in out_body:
        for col_at, column in enumerate(header):
            if column in ID_COLUMNS:
                continue
            raw = row[col_at].strip()
            if not raw:
                continue
            old = _parse_number(raw)
            if old is None:
                continue
            metric = _metric_for_cell(header, row, column, urls, store)
            if not metric:
                unmatched += 1
                continue
            year = _cell_year(header, row, column)
            if year is None:
                year = inferred.get((metric, col_at))
            if not year:
                unmatched += 1
                continue
            keys = ["*"] if metric.startswith("fred:") else _row_keys(header, row)
            new = store.get(metric, keys, year)
            if new is None:
                unmatched += 1
                continue
            if _same_number(old, new):
                unchanged += 1
                continue
            row[col_at] = _format_number(new)
            updated += 1

    stats = {
        "measure_columns": measure_cols,
        "cells_updated": updated,
        "cells_unchanged": unchanged,
        "cells_unmatched": unmatched,
        "inferred_years": year_used,
    }
    return out_body, stats


def render_refreshed_csv(item: dict) -> tuple[str, dict]:
    snapshot_rel = item["data_snapshot"]
    urls = list(item.get("source_pages") or [])
    cache_key = (snapshot_rel, tuple(urls))
    with _RENDER_LOCKS[cache_key]:
        cached = _RENDER_CACHE.get(cache_key)
        if cached is not None:
            return cached
        path = BENCH / snapshot_rel
        header, body = read_table(path)
        numeric_urls = [url for url in urls if classify_source(url) not in {"situation", "unknown"}]
        situation_urls = [url for url in urls if classify_source(url) == "situation"]
        if not numeric_urls:
            text = write_table(header, body)
            info = {
                "ok": True,
                "status": "situation_only",
                "sources": [],
                "situation_urls": situation_urls,
                "cells_updated": 0,
                "cells_unchanged": 0,
                "cells_unmatched": 0,
            }
            _RENDER_CACHE[cache_key] = (text, info)
            return text, info
        store, reports = load_sources(urls)
        ok_reports = [row for row in reports if row.get("ok")]
        if not ok_reports:
            errors = "; ".join(row.get("error", "") for row in reports)
            raise RuntimeError(errors or "all sources failed")
        new_body, stats = align_table(header, body, urls, store)
        text = write_table(header, new_body)
        info = {
            "ok": True,
            "status": "updated" if stats["cells_updated"] else "values_unchanged",
            "sources": reports,
            "situation_urls": situation_urls,
            **stats,
        }
        _RENDER_CACHE[cache_key] = (text, info)
        return text, info


def refresh_snapshot_file(item: dict, dest: Path) -> dict:
    """Write one refreshed CSV."""
    released = (BENCH / item["data_snapshot"]).resolve()
    target = dest.resolve()
    if target == released:
        raise RuntimeError(f"refusing to overwrite released snapshot {released}")
    text, info = render_refreshed_csv(item)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    info["wrote"] = str(target)
    return info


def update_snapshot_for_score(item: dict) -> dict:
    """Used by metric scoring. Rewrites the released snapshot for this item."""
    if not refetch_enabled():
        return {"enabled": False}
    released = (BENCH / item["data_snapshot"]).resolve()
    try:
        text, info = render_refreshed_csv(item)
    except Exception as exc:
        return {"enabled": True, "updated_snapshot": False, "error": str(exc)}
    released.write_text(text, encoding="utf-8", newline="\n")
    info["enabled"] = True
    info["updated_snapshot"] = True
    return info


def _id_columns(header: list[str]) -> list[str]:
    return [col for col in header if col in ID_COLUMNS]


def compare_tables(old_path: Path, new_path: Path) -> dict:
    old_header, old_body = read_table(old_path)
    new_header, new_body = read_table(new_path)
    issues = []
    if old_header != new_header:
        issues.append("column_names")
    if len(old_body) != len(new_body):
        issues.append("row_count")
    id_cols = _id_columns(old_header) if old_header == new_header else []
    identity_cells = 0
    if old_header == new_header and len(old_body) == len(new_body):
        indexes = [old_header.index(col) for col in id_cols]
        for old_row, new_row in zip(old_body, new_body):
            for index in indexes:
                if old_row[index] != new_row[index]:
                    identity_cells += 1
        if identity_cells:
            issues.append("identity_cells")
        # Originally blank numeric cells must stay blank.
        blank_filled = 0
        for old_row, new_row in zip(old_body, new_body):
            for index, name in enumerate(old_header):
                if name in ID_COLUMNS:
                    continue
                if not old_row[index].strip() and new_row[index].strip():
                    blank_filled += 1
        if blank_filled:
            issues.append("blank_cells_filled")
    return {
        "ok": not issues,
        "issues": issues,
        "columns": old_header,
        "rows": len(old_body),
        "identity_mismatches": identity_cells,
        "id_columns": id_cols,
    }


def _group_test_items(subset: Path) -> list[dict]:
    items = json.loads(subset.read_text(encoding="utf-8"))
    grouped: dict[str, dict] = {}
    for item in items:
        rel = item["data_snapshot"]
        slot = grouped.get(rel)
        if slot is None:
            grouped[rel] = {
                "id": Path(rel).stem,
                "data_snapshot": rel,
                "source_pages": list(item.get("source_pages") or []),
                "item_ids": [item["id"]],
            }
            continue
        slot["item_ids"].append(item["id"])
        for url in item.get("source_pages") or []:
            if url not in slot["source_pages"]:
                slot["source_pages"].append(url)
    return list(grouped.values())


def run_preview(subset: Path, out_dir: Path) -> dict:
    released = SNAPSHOT_DIR.resolve()
    target_root = out_dir.resolve()
    if target_root == released or released in target_root.parents or target_root in released.parents:
        raise SystemExit(f"refusing to write into {released}")
    items = _group_test_items(subset)
    target_root.mkdir(parents=True, exist_ok=True)
    results = []
    for item in items:
        dest = target_root / Path(item["data_snapshot"]).name
        numeric_n = sum(
            1 for url in item["source_pages"] if classify_source(url) not in {"situation", "unknown"}
        )
        try:
            info = refresh_snapshot_file(item, dest)
            comparison = compare_tables(BENCH / item["data_snapshot"], dest)
            source_failures = [row for row in info.get("sources") or [] if not row.get("ok")]
            results.append(
                {
                    "snapshot": item["data_snapshot"],
                    "item_ids": item["item_ids"],
                    "numeric_sources": numeric_n,
                    "status": info.get("status"),
                    "cells_updated": info.get("cells_updated", 0),
                    "cells_unchanged": info.get("cells_unchanged", 0),
                    "cells_unmatched": info.get("cells_unmatched", 0),
                    "inferred_years": info.get("inferred_years") or {},
                    "source_failures": source_failures,
                    "compare": comparison,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "snapshot": item["data_snapshot"],
                    "item_ids": item["item_ids"],
                    "numeric_sources": numeric_n,
                    "status": "failed",
                    "error": str(exc),
                    "compare": {"ok": False, "issues": ["missing_file"]},
                }
            )
    expected = {item["data_snapshot"] for item in items}
    written = {row["snapshot"] for row in results if row.get("status") != "failed"}
    summary = {
        "expected": len(expected),
        "written": len(written),
        "missing": sorted(expected - written),
        "structure_mismatches": [
            {"snapshot": row["snapshot"], "issues": row["compare"]["issues"]}
            for row in results
            if row.get("status") != "failed"
            and row.get("compare")
            and not row["compare"].get("ok")
        ],
        "multi_source": sum(1 for row in results if row.get("numeric_sources", 0) > 1),
        "multi_source_fetch_failures": [
            {
                "snapshot": row["snapshot"],
                "failures": row.get("source_failures") or [row.get("error")],
            }
            for row in results
            if row.get("numeric_sources", 0) > 1
            and (row.get("source_failures") or row.get("status") == "failed")
        ],
    }
    report = {"summary": summary, "results": results}
    (target_root / "compare_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh test snapshots into a preview folder")
    parser.add_argument("--subset", default="BrowseVis-Bench/test.json")
    parser.add_argument("--out-dir", default="eval/refetch_preview")
    args = parser.parse_args(argv)
    subset = Path(args.subset)
    if not subset.is_absolute():
        subset = ROOT / subset
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    report = run_preview(subset, out_dir)
    summary = report["summary"]
    print(f"expected {summary['expected']}  written {summary['written']}")
    print(f"missing {len(summary['missing'])}")
    for name in summary["missing"]:
        print(f"  missing {name}")
    print(f"structure mismatches {len(summary['structure_mismatches'])}")
    for row in summary["structure_mismatches"]:
        print(f"  {row['snapshot']} {row['issues']}")
    print(f"multi-source snapshots {summary['multi_source']}")
    print(f"multi-source fetch failures {len(summary['multi_source_fetch_failures'])}")
    for row in summary["multi_source_fetch_failures"]:
        print(f"  {row['snapshot']} {row['failures']}")
    print(f"report {out_dir / 'compare_report.json'}")
    failed = summary["missing"] or summary["structure_mismatches"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
