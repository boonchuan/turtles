"""CSV → parquet ingestion for the Turtle pipeline.

Vendor CSVs vary widely. This module auto-detects the date and OHLCV
columns from a permissive set of aliases, normalises the schema,
validates against the canonical bar schema, and writes parquet.

Output: DataFrame with tz-naive UTC DatetimeIndex and columns
[open, high, low, close, volume].
"""

from __future__ import annotations
import json
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Dict, Any, Iterable

import pandas as pd

from turtles.io.schemas import validate_bar_panel, REQUIRED_BAR_COLUMNS


COLUMN_ALIASES: Dict[str, str] = {
    "date": "date", "datetime": "date", "timestamp": "date",
    "time": "date", "ts": "date",
    "open": "open", "o": "open", "opening_price": "open",
    "high": "high", "h": "high", "highest_price": "high",
    "low": "low", "l": "low", "lowest_price": "low",
    "close": "close", "c": "close", "closing_price": "close",
    "adj_close": "close", "adjusted_close": "close", "adj close": "close",
    "volume": "volume", "v": "volume", "vol": "volume",
}


@dataclass
class IngestReport:
    source_path: str
    output_path: str
    symbol: str
    n_rows_in: int
    n_rows_out: int
    n_dropped_nan: int
    n_dropped_invalid: int
    start_date: str
    end_date: str
    sha256: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _resolve_columns(df: pd.DataFrame) -> Dict[str, str]:
    lower = {c: c.lower().strip() for c in df.columns}
    canonical_seen: Dict[str, str] = {}

    for source, low in lower.items():
        canon = COLUMN_ALIASES.get(low)
        if canon is None:
            continue
        if canon in canonical_seen:
            existing_low = lower[canonical_seen[canon]]
            existing_pri = 0 if "adj" not in existing_low else 1
            new_pri = 0 if "adj" not in low else 1
            if new_pri < existing_pri:
                canonical_seen[canon] = source
        else:
            canonical_seen[canon] = source

    missing = {"date", "open", "high", "low", "close", "volume"} - set(canonical_seen.keys())
    if missing:
        raise ValueError(
            f"Could not resolve required columns {sorted(missing)}. "
            f"Source columns: {list(df.columns)}"
        )
    return {source: canon for canon, source in canonical_seen.items()}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_csv(
    src_path: str | Path,
    symbol: str,
    out_dir: str | Path,
    *,
    timezone: Optional[str] = None,
    date_format: Optional[str] = None,
    drop_zero_volume: bool = False,
) -> IngestReport:
    """Read CSV, normalise to bar schema, write parquet, return report."""
    src_path = Path(src_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(src_path)
    n_in = len(raw)

    rename_map = _resolve_columns(raw)
    df = raw.rename(columns=rename_map)
    keep = ["date", "open", "high", "low", "close", "volume"]
    df = df[[c for c in keep if c in df.columns]]

    if date_format:
        df["date"] = pd.to_datetime(df["date"], format=date_format, errors="coerce")
    else:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n_dropped_nan = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])

    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert("UTC").dt.tz_localize(None)
    elif timezone is not None:
        df["date"] = (
            df["date"].dt.tz_localize(timezone, nonexistent="shift_forward",
                                     ambiguous="NaT")
            .dt.tz_convert("UTC").dt.tz_localize(None)
        )

    df = df.set_index("date").sort_index()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    pre = len(df)
    df = df.dropna(subset=REQUIRED_BAR_COLUMNS)
    n_dropped_nan += pre - len(df)

    bad = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )
    n_dropped_invalid = int(bad.sum())
    df = df[~bad]

    if drop_zero_volume:
        df = df[df["volume"] > 0]

    df = df[~df.index.duplicated(keep="first")]

    validate_bar_panel(df, symbol)

    out_path = out_dir / f"{symbol}.parquet"
    df.to_parquet(out_path, compression="zstd")

    return IngestReport(
        source_path=str(src_path), output_path=str(out_path), symbol=symbol,
        n_rows_in=n_in, n_rows_out=len(df),
        n_dropped_nan=n_dropped_nan, n_dropped_invalid=n_dropped_invalid,
        start_date=str(df.index[0]) if len(df) else "",
        end_date=str(df.index[-1]) if len(df) else "",
        sha256=_file_sha256(src_path),
    )


def load_panel(parquet_path: str | Path, symbol: str = "<unknown>") -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    validate_bar_panel(df, symbol)
    return df


def load_panels(parquet_dir: str | Path, symbols: Iterable[str]) -> Dict[str, pd.DataFrame]:
    parquet_dir = Path(parquet_dir)
    return {
        sym: load_panel(parquet_dir / f"{sym}.parquet", sym)
        for sym in symbols
    }


def append_to_manifest(manifest_path: str | Path, report: IngestReport) -> None:
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
    else:
        manifest = []
    manifest.append(report.as_dict())
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)


def verify_manifest(manifest_path: str | Path) -> Dict[str, bool]:
    """Re-hash sources, return {symbol: matches_recorded_hash}."""
    with open(manifest_path) as f:
        manifest = json.load(f)
    results: Dict[str, bool] = {}
    for entry in manifest:
        path = Path(entry["source_path"])
        if not path.exists():
            results[entry["symbol"]] = False
            continue
        results[entry["symbol"]] = (_file_sha256(path) == entry["sha256"])
    return results
