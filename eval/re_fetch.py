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
import os
import re
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
DEFAULT_FAILURE_LOG = ROOT / "logs" / "refetch_failures.log"

USER_AGENT = "BrowseVis-Eval/1.0"
IMF_USER_AGENT = "curl/8.7.1"
TIMEOUT_SEC = 90
TWH_TO_EJ = 0.0036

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

# Snapshot column aliases mapped to columns inside OWID catalog wide tables (e.g. owid_energy.csv).
OWID_CATALOG_COLUMN_ALIASES = {
    "primary_energy_twh": "total_energy_twh",
    "renewable_share_pct": "renewables_energy_share_pct",
}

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
_UPDATE_LOCK = threading.Lock()
_UPDATED_SNAPSHOTS: dict[tuple[str, tuple[str, ...]], dict] = {}


class RefetchFailedError(RuntimeError):
    """Raised when one or more endpoints fail while refreshing snapshots for scoring."""

    def __init__(
        self,
        message: str,
        failures: list[dict],
        log_path: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.failures = failures
        self.log_path = log_path


@dataclass
class SeriesStore:
    """metric -> country_key -> year -> value, plus indexed OWID catalog wide tables."""

    cells: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    wb_name_to_code: dict[str, str] = field(default_factory=dict)
    catalog_tables: list[dict] = field(default_factory=list)

    def add(self, metric: str, keys: list[str], year: str, value: float) -> None:
        bucket = self.cells.setdefault(metric, {})
        for key in keys:
            if key:
                bucket.setdefault(key, {})[year] = value

    def add_catalog_frame(self, frame: pd.DataFrame) -> None:
        index: dict[str, dict[str, int]] = {}
        countries = frame["country"].tolist()
        years = frame["year"].tolist()
        has_iso = "iso_code" in frame.columns
        isos = frame["iso_code"].tolist() if has_iso else [""] * len(frame)
        for pos, (country, iso, year_raw) in enumerate(zip(countries, isos, years)):
            if pd.isna(year_raw):
                continue
            try:
                year_int = int(year_raw)
            except (TypeError, ValueError):
                continue
            if year_int < 1900:
                continue
            year = str(year_int)
            code = "" if (not has_iso or pd.isna(iso)) else str(iso)
            for key in _country_keys("" if pd.isna(country) else str(country), code):
                if key:
                    index.setdefault(key, {})[year] = pos
        columns = set(frame.columns) - {"country", "year", "iso_code"}
        self.catalog_tables.append({"frame": frame, "index": index, "columns": columns})

    def has_catalog_column(self, column: str) -> bool:
        alias = OWID_CATALOG_COLUMN_ALIASES.get(column)
        for table in self.catalog_tables:
            cols = table["columns"]
            if column in cols or (alias and alias in cols):
                return True
            if column == "renewable_energy_ej" and (
                ("total_energy_twh" in cols and "renewables_energy_share_pct" in cols)
                or "renewables_energy_twh" in cols
            ):
                return True
        return False

    def _catalog_value_at(self, table: dict, pos: int, column: str) -> float | None:
        frame = table["frame"]
        cols = table["columns"]
        if column == "renewable_energy_ej":
            if "total_energy_twh" in cols and "renewables_energy_share_pct" in cols:
                total = _parse_number(frame["total_energy_twh"].iat[pos])
                share = _parse_number(frame["renewables_energy_share_pct"].iat[pos])
                if total is not None and share is not None:
                    return total * (share / 100.0) * TWH_TO_EJ
            if "renewables_energy_twh" in cols:
                ren = _parse_number(frame["renewables_energy_twh"].iat[pos])
                if ren is not None:
                    return ren * TWH_TO_EJ
            return None
        target = column if column in cols else OWID_CATALOG_COLUMN_ALIASES.get(column)
        if not target or target not in cols:
            return None
        return _parse_number(frame[target].iat[pos])

    def _get_catalog(self, column: str, keys: list[str], year: str) -> float | None:
        for table in self.catalog_tables:
            index = table["index"]
            for key in keys:
                by_year = index.get(key)
                if by_year and year in by_year:
                    val = self._catalog_value_at(table, by_year[year], column)
                    if val is not None:
                        return val
        return None

    def _years_for_catalog(self, column: str, keys: list[str]) -> set[str]:
        found: set[str] = set()
        for table in self.catalog_tables:
            index = table["index"]
            for key in keys:
                for year, pos in (index.get(key) or {}).items():
                    if self._catalog_value_at(table, pos, column) is not None:
                        found.add(year)
        return found

    def get(self, metric: str, keys: list[str], year: str) -> float | None:
        if metric.startswith("owid_catalog:"):
            return self._get_catalog(metric.split(":", 1)[1], keys, year)
        bucket = self.cells.get(metric) or {}
        for key in keys:
            hit = bucket.get(key)
            if hit and year in hit:
                return hit[year]
        return None

    def years_for(self, metric: str, keys: list[str]) -> set[str]:
        if metric.startswith("owid_catalog:"):
            return self._years_for_catalog(metric.split(":", 1)[1], keys)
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
    if "oecd.org" in host:
        return "oecd"
    if "fred.stlouisfed.org" in host:
        return "fred"
    if "europa.eu" in host and "eurostat" in path:
        return "eurostat"
    return "unknown"


def is_owid_catalog(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    if "catalog.ourworldindata.org" in host:
        return True
    return "ourworldindata.org" in host and "/grapher/" not in path and path.endswith(".csv")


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


def oecd_dataset(url: str) -> str:
    match = re.search(r"/data/([^/?]+)", url)
    return match.group(1) if match else "oecd"


def fred_series(url: str) -> str:
    match = re.search(r"(?:/series/|id=)([A-Za-z0-9]+)", url)
    return match.group(1) if match else "FRED"


def eurostat_dataset(url: str) -> str:
    match = re.search(r"(?:/data/|/view/)([^/?]+)", url)
    return match.group(1) if match else "eurostat"


def _request_headers(url: str) -> dict[str, str]:
    ua = IMF_USER_AGENT if classify_source(url) == "imf" else USER_AGENT
    return {
        "User-Agent": ua,
        "Accept": "text/csv,application/json,application/octet-stream,*/*",
    }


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
    headers = _request_headers(url)
    last_exc: Exception | None = None
    response = None
    for attempt in range(2):
        try:
            response = requests.get(fetch_url, headers=headers, timeout=_timeout())
            response.raise_for_status()
            last_exc = None
            break
        except (requests.exceptions.SSLError, requests.exceptions.ConnectionError) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(1.0)
                continue
            break
        except Exception as exc:
            last_exc = exc
            break
    if last_exc is not None or response is None:
        message = f"{fetch_url}: {last_exc}"
        with _FETCH_LOCK:
            _BODY_ERRORS[fetch_url] = message
        raise RuntimeError(message) from last_exc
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
    head = content[:256].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        raise ValueError(f"OWID response is HTML instead of CSV (slug={slug!r})")
    frame = pd.read_csv(io.BytesIO(content), low_memory=False)
    if "Entity" in frame.columns and "Year" in frame.columns:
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
            if not math.isfinite(number):
                continue
            code = "" if "Code" not in frame.columns or pd.isna(row["Code"]) else str(row["Code"])
            store.add(metric, _country_keys(str(row["Entity"]), code), year, number)
        return
    if "country" in frame.columns and "year" in frame.columns:
        value_cols = [col for col in frame.columns if col not in {"country", "year", "iso_code"}]
        if not value_cols:
            raise ValueError(f"no metric column in OWID catalog table ({slug!r})")
        store.add_catalog_frame(frame)
        return
    raise ValueError(f"unexpected OWID columns for {slug!r}: {list(frame.columns)[:12]}")


def parse_oecd(content: bytes, store: SeriesStore, dataset: str) -> None:
    frame = pd.read_csv(io.BytesIO(content), low_memory=False)
    required = {"REF_AREA", "TIME_PERIOD", "OBS_VALUE"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"OECD SDMX csv missing columns {sorted(missing)} for {dataset}")
    obs = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    valid = frame[obs.notna()].copy()
    if valid.empty:
        raise ValueError(f"no numeric OECD observations for {dataset}")
    valid["_obs"] = obs[obs.notna()]
    valid["_year"] = valid["TIME_PERIOD"].astype(str).map(norm_year)
    valid["_area"] = valid["REF_AREA"].astype(str).str.strip()
    valid = valid[valid["_obs"].map(math.isfinite) & valid["_area"].ne("")]
    if valid.empty:
        raise ValueError(f"no valid OECD observations for {dataset}")

    area_names: dict[str, str] = {}
    if "Reference area" in valid.columns:
        for area, name in zip(valid["_area"], valid["Reference area"]):
            if area not in area_names and pd.notna(name) and str(name).strip():
                area_names[area] = str(name).strip()

    grouped = valid.groupby(["_area", "_year"], as_index=False)["_obs"].mean()
    metric = f"oecd:{dataset}"
    for _, row in grouped.iterrows():
        area = str(row["_area"])
        year = str(row["_year"])
        number = float(row["_obs"])
        if not math.isfinite(number):
            continue
        keys = _country_keys(area, area)
        ref_name = area_names.get(area)
        if ref_name:
            for extra in _country_keys(ref_name):
                if extra not in keys:
                    keys.append(extra)
        store.add(metric, keys, year, number)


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
            if kind == "owid" and not is_owid_catalog(url) and not owid_slug(url):
                raise ValueError(f"missing OWID grapher slug in {url}")
            body = fetch_body(url)
            if kind == "wb":
                code = wb_code(url) or ""
                parse_wb(body, store, code)
            elif kind == "owid":
                parse_owid(body, store, owid_slug(url))
            elif kind == "imf":
                parse_imf(body, store, imf_indicator(url))
            elif kind == "oecd":
                parse_oecd(body, store, oecd_dataset(url))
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
    owid_catalog_urls = [url for url in owid_urls if is_owid_catalog(url)]
    owid_grapher_urls = [url for url in owid_urls if not is_owid_catalog(url)]
    imf_urls = _series_urls(urls, "imf")
    oecd_urls = _series_urls(urls, "oecd")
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

    if column == "population" and owid_grapher_urls:
        for url in owid_grapher_urls:
            if owid_slug(url) == "population":
                return "owid:population"
    if column == "renewable_share_pct" and owid_grapher_urls:
        for url in owid_grapher_urls:
            if owid_slug(url) == "renewable-share-energy":
                return "owid:renewable-share-energy"
    if owid_catalog_urls and store.has_catalog_column(column):
        return f"owid_catalog:{column}"
    if (
        len(wb_urls) == 1
        and not (owid_urls or imf_urls or oecd_urls or fred_urls or euro_urls)
        and column not in WB_COLUMN_CODES
    ):
        code = wb_code(wb_urls[0])
        if code:
            return _metric_for_wb_code(code)
    if len(owid_grapher_urls) == 1 and column in {"value", "population"}:
        return f"owid:{owid_slug(owid_grapher_urls[0])}"
    if len(imf_urls) == 1 and column == "value":
        return f"imf:{imf_indicator(imf_urls[0])}"
    if len(oecd_urls) == 1 and column == "value":
        return f"oecd:{oecd_dataset(oecd_urls[0])}"
    if len(euro_urls) == 1 and column == "value":
        return f"eurostat:{eurostat_dataset(euro_urls[0])}"
    if len(fred_urls) == 1 and column.upper() == fred_series(fred_urls[0]).upper():
        return f"fred:{fred_series(fred_urls[0]).upper()}"
    if len(owid_grapher_urls) == 1 and column not in ID_COLUMNS and not is_year_header(column):
        if column not in WB_COLUMN_CODES:
            return f"owid:{owid_slug(owid_grapher_urls[0])}"
    if len(oecd_urls) == 1 and column not in ID_COLUMNS and not is_year_header(column):
        if column not in WB_COLUMN_CODES:
            return f"oecd:{oecd_dataset(oecd_urls[0])}"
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
        unknown_urls = [url for url in urls if classify_source(url) == "unknown"]
        situation_urls = [url for url in urls if classify_source(url) == "situation"]
        if not numeric_urls and not unknown_urls:
            text = write_table(header, body)
            info = {
                "ok": True,
                "status": "situation_only",
                "sources": [],
                "failed_sources": [],
                "situation_urls": situation_urls,
                "cells_updated": 0,
                "cells_unchanged": 0,
                "cells_unmatched": 0,
            }
            _RENDER_CACHE[cache_key] = (text, info)
            return text, info
        store, reports = load_sources(urls)
        ok_reports = [row for row in reports if row.get("ok")]
        failed_reports = [row for row in reports if not row.get("ok")]
        if not ok_reports:
            errors = "; ".join(row.get("error", "") for row in reports)
            err = RuntimeError(errors or "all sources failed")
            err.reports = reports  # type: ignore[attr-defined]
            raise err
        new_body, stats = align_table(header, body, urls, store)
        text = write_table(header, new_body)
        info = {
            "ok": True,
            "status": "updated" if stats["cells_updated"] else "values_unchanged",
            "sources": reports,
            "failed_sources": failed_reports,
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


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _item_ids(item: dict) -> list[str]:
    if item.get("item_ids"):
        return [str(x) for x in item["item_ids"]]
    if item.get("id"):
        return [str(item["id"])]
    return []


def _failures_from_reports(
    item: dict,
    reports: list[dict],
    fallback_error: str = "",
) -> list[dict]:
    snapshot_rel = str(item.get("data_snapshot") or "")
    item_ids = _item_ids(item)
    failed = [row for row in reports if not row.get("ok")]
    if failed:
        return [
            {
                "snapshot": snapshot_rel,
                "item_ids": item_ids,
                "kind": row.get("kind") or classify_source(str(row.get("url") or "")),
                "url": str(row.get("url") or ""),
                "fetch_url": str(row.get("fetch_url") or rewrite_fetch_url(str(row.get("url") or ""))),
                "error": str(row.get("error") or fallback_error or "unknown error"),
            }
            for row in failed
        ]
    urls = [u for u in (item.get("source_pages") or []) if classify_source(u) != "situation"]
    if not urls:
        urls = list(item.get("source_pages") or [""])
    return [
        {
            "snapshot": snapshot_rel,
            "item_ids": item_ids,
            "kind": classify_source(url) if url else "unknown",
            "url": url,
            "fetch_url": rewrite_fetch_url(url) if url else "",
            "error": fallback_error or "snapshot refresh failed",
        }
        for url in urls
    ]


def write_refetch_failure_log(
    failures: list[dict],
    log_path: Path | None = None,
) -> Path:
    """Write all failed refetch endpoints and affected snapshots to a log file."""
    target = Path(log_path) if log_path is not None else DEFAULT_FAILURE_LOG
    if not target.is_absolute():
        target = ROOT / target
    target.parent.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    by_endpoint: dict[tuple[str, str], dict] = {}
    by_snapshot: dict[str, dict] = {}
    for row in failures:
        url = str(row.get("url") or "")
        fetch_url = str(row.get("fetch_url") or url)
        snap = str(row.get("snapshot") or "")
        err = str(row.get("error") or "")
        kind = str(row.get("kind") or "unknown")
        iids = list(row.get("item_ids") or [])

        ep_slot = by_endpoint.setdefault(
            (url, fetch_url),
            {"kind": kind, "url": url, "fetch_url": fetch_url, "errors": [], "snapshots": []},
        )
        if err and err not in ep_slot["errors"]:
            ep_slot["errors"].append(err)
        if snap and snap not in ep_slot["snapshots"]:
            ep_slot["snapshots"].append(snap)

        sn_slot = by_snapshot.setdefault(
            snap,
            {"snapshot": snap, "item_ids": [], "endpoints": []},
        )
        for iid in iids:
            if iid not in sn_slot["item_ids"]:
                sn_slot["item_ids"].append(iid)
        sn_slot["endpoints"].append(
            {"kind": kind, "url": url, "fetch_url": fetch_url, "error": err}
        )

    lines = [
        f"BrowseVis Snapshot Re-fetch Failure Log ({ts})",
        f"Failed unique endpoints: {len(by_endpoint)}",
        f"Affected snapshots: {len(by_snapshot)}",
        "",
        "Evaluation was stopped because one or more source endpoints failed to refresh.",
        "Please manually update the affected snapshots under BrowseVis-Bench/snapshots/,",
        "then re-run evaluation with --skip-refetch, e.g.:",
        "  python eval/run_eval.py batch --runs-dir <runs_dir> --scores-dir <scores_dir> --skip-refetch",
        "",
        "=== Failed Endpoints (Deduplicated) ===",
    ]
    for idx, ep in enumerate(by_endpoint.values(), 1):
        lines.append(f"{idx}. [{ep['kind']}] {ep['url']}")
        if ep["fetch_url"] and ep["fetch_url"] != ep["url"]:
            lines.append(f"   fetch_url : {ep['fetch_url']}")
        lines.append(f"   error     : {'; '.join(ep['errors'])}")
        lines.append(f"   snapshots : {', '.join(sorted(ep['snapshots']))}")

    lines.extend(["", "=== Affected Snapshots ==="])
    for snap in sorted(by_snapshot):
        slot = by_snapshot[snap]
        lines.append(f"- {snap} (items: {', '.join(slot['item_ids']) or 'N/A'})")
        for ep in slot["endpoints"]:
            lines.append(f"    [{ep['kind']}] {ep['url']}")
            if ep["fetch_url"] and ep["fetch_url"] != ep["url"]:
                lines.append(f"      fetch_url: {ep['fetch_url']}")
            lines.append(f"      error    : {ep['error']}")

    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return target


def update_snapshot_for_score(
    item: dict,
    *,
    skip_refetch: bool = False,
    log_path: Path | None = None,
) -> dict:
    """Used by metric scoring. Rewrites the released snapshot for this item.

    Raises RefetchFailedError (and writes all failed endpoints to log) if any
    source endpoint fails so evaluation stops instead of scoring against stale data.
    """
    if skip_refetch:
        return {"enabled": False, "skipped": True}
    if not refetch_enabled():
        return {"enabled": False}
    snapshot_rel = item["data_snapshot"]
    urls = list(item.get("source_pages") or [])
    cache_key = (snapshot_rel, tuple(urls))
    with _UPDATE_LOCK:
        prev = _UPDATED_SNAPSHOTS.get(cache_key)
        if prev is not None:
            return dict(prev)

    released = (BENCH / snapshot_rel).resolve()
    try:
        text, info = render_refreshed_csv(item)
    except Exception as exc:
        reports = getattr(exc, "reports", None) or []
        failures = _failures_from_reports(item, reports, str(exc))
        written_log = write_refetch_failure_log(failures, log_path=log_path)
        raise RefetchFailedError(
            f"Snapshot re-fetch failed for {snapshot_rel} ({len(failures)} endpoint error(s)). "
            f"Failed endpoints logged to: {written_log}",
            failures=failures,
            log_path=written_log,
        ) from exc

    failed_sources = [row for row in (info.get("sources") or []) if not row.get("ok")]
    if failed_sources:
        failures = _failures_from_reports(item, info.get("sources") or [])
        written_log = write_refetch_failure_log(failures, log_path=log_path)
        raise RefetchFailedError(
            f"Snapshot re-fetch failed for {snapshot_rel} ({len(failures)} endpoint error(s)). "
            f"Failed endpoints logged to: {written_log}",
            failures=failures,
            log_path=written_log,
        )

    with _UPDATE_LOCK:
        _atomic_write_text(released, text)
        out_info = dict(info)
        out_info["enabled"] = True
        out_info["updated_snapshot"] = True
        _UPDATED_SNAPSHOTS[cache_key] = out_info
        return dict(out_info)


def _group_items_by_snapshot(items: list[dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    for item in items:
        rel = item["data_snapshot"]
        slot = grouped.get(rel)
        if slot is None:
            grouped[rel] = {
                "id": Path(rel).stem,
                "data_snapshot": rel,
                "source_pages": list(item.get("source_pages") or []),
                "item_ids": [str(item["id"])] if item.get("id") else [],
            }
            continue
        if item.get("id") and str(item["id"]) not in slot["item_ids"]:
            slot["item_ids"].append(str(item["id"]))
        for url in item.get("source_pages") or []:
            if url not in slot["source_pages"]:
                slot["source_pages"].append(url)
    return list(grouped.values())


def refresh_snapshots_for_items(
    items: list[dict],
    *,
    skip_refetch: bool = False,
    log_path: Path | None = None,
) -> dict:
    """Pre-refresh all unique snapshots for a batch of items before scoring.

    Refreshes every healthy snapshot, collects ALL failed endpoints across the
    entire batch, writes them to the failure log, and raises RefetchFailedError
    if any endpoint failed.
    """
    if skip_refetch:
        return {"enabled": False, "skipped": True, "updated": 0, "failed": 0}
    if not refetch_enabled():
        return {"enabled": False, "updated": 0, "failed": 0}

    groups = _group_items_by_snapshot(items)
    all_failures: list[dict] = []
    updated_count = 0

    for group in groups:
        snapshot_rel = group["data_snapshot"]
        urls = list(group.get("source_pages") or [])
        cache_key = (snapshot_rel, tuple(urls))
        released = (BENCH / snapshot_rel).resolve()
        try:
            text, info = render_refreshed_csv(group)
        except Exception as exc:
            reports = getattr(exc, "reports", None) or []
            all_failures.extend(_failures_from_reports(group, reports, str(exc)))
            continue

        failed_sources = [row for row in (info.get("sources") or []) if not row.get("ok")]
        if failed_sources:
            all_failures.extend(_failures_from_reports(group, info.get("sources") or []))
            continue

        with _UPDATE_LOCK:
            _atomic_write_text(released, text)
            out_info = dict(info)
            out_info["enabled"] = True
            out_info["updated_snapshot"] = True
            _UPDATED_SNAPSHOTS[cache_key] = out_info
        updated_count += 1

    # Also register per-item source_pages keys for already-updated snapshots so
    # subsequent score_data() calls reuse the refreshed snapshot without rewriting.
    if not all_failures:
        with _UPDATE_LOCK:
            for item in items:
                rel = item["data_snapshot"]
                item_key = (rel, tuple(item.get("source_pages") or []))
                if item_key not in _UPDATED_SNAPSHOTS:
                    for (g_rel, _), g_info in list(_UPDATED_SNAPSHOTS.items()):
                        if g_rel == rel:
                            _UPDATED_SNAPSHOTS[item_key] = g_info
                            break
        return {
            "enabled": True,
            "total_snapshots": len(groups),
            "updated": updated_count,
            "failed": 0,
        }

    written_log = write_refetch_failure_log(all_failures, log_path=log_path)
    unique_failed_urls = {row["url"] for row in all_failures if row.get("url")}
    affected_snaps = {row["snapshot"] for row in all_failures if row.get("snapshot")}
    raise RefetchFailedError(
        f"Snapshot re-fetch failed for {len(affected_snaps)} snapshot(s) "
        f"({len(unique_failed_urls)} failed endpoint(s)). "
        f"All failed endpoints logged to: {written_log}",
        failures=all_failures,
        log_path=written_log,
    )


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
