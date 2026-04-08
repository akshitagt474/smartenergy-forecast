import io
import pandas as pd
import numpy as np


# ── helpers ────────────────────────────────────────────────────────────────────

def _to_bytes_buffer(source) -> io.BytesIO:
    """Always return a re-readable BytesIO so we can peek before parsing."""
    if isinstance(source, (str, bytes)):
        data = source if isinstance(source, bytes) else source.encode()
    elif hasattr(source, "read"):
        data = source.read()
    else:
        with open(source, "rb") as f:
            data = f.read()
    return io.BytesIO(data)


def _sniff_separator(text_sample: str) -> str:
    """Return the most likely field separator from a CSV sample."""
    candidates = [",", ";", "\t", "|"]
    first_line = text_sample.splitlines()[0] if text_sample else ""
    counts = {sep: first_line.count(sep) for sep in candidates}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _field_count(line: str, sep: str) -> int:
    return len(line.split(sep))


def _try_parse_timestamps(series: pd.Series) -> pd.Series:
    """
    Try multiple strategies to parse a series as datetime.
    Returns a datetime series (NaT where unparseable).
    """
    
    parsed = pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=True)
    if parsed.notna().mean() >= 0.8:
        return parsed

    
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() >= 0.8:
        in_range = numeric.between(946_684_800, 4_102_444_800)
        if in_range.mean() >= 0.8:
            return pd.to_datetime(numeric, unit="s", errors="coerce")

    # Strategy 3 — explicit common patterns as a fallback
    for fmt in ("%d-%m-%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S",
                "%m/%d/%Y %H:%M:%S", "%Y%m%d%H%M%S"):
        try:
            p = pd.to_datetime(series, format=fmt, errors="coerce")
            if p.notna().mean() >= 0.8:
                return p
        except Exception:
            pass

    return parsed  # best-effort even if mostly NaT


def _looks_like_timestamp(series: pd.Series) -> bool:
    sample = series.dropna().head(10).astype(str)
    parsed = _try_parse_timestamps(sample)
    return parsed.notna().mean() >= 0.7


def _looks_numeric(series: pd.Series) -> bool:
    converted = pd.to_numeric(series, errors="coerce")
    return converted.notna().mean() >= 0.8


# ── main function ──────────────────────────────────────────────────────────────

def load_csv(file_path_or_buffer) -> pd.DataFrame:
    
    buf = _to_bytes_buffer(file_path_or_buffer)
    text = buf.read().decode("utf-8", errors="replace")
    buf.seek(0)

    sep = _sniff_separator(text)

    # Detect mismatched header: first row has fewer fields than data rows
    lines = [l for l in text.splitlines() if l.strip()]
    header_fields = _field_count(lines[0], sep) if lines else 0
    data_fields   = _field_count(lines[1], sep) if len(lines) > 1 else header_fields
    skip = 1 if data_fields > header_fields else 0

    buf.seek(0)
    df = pd.read_csv(buf, header=None, skiprows=skip, sep=sep)

    # Drop any all-string header row that wasn't skipped
    if df.shape[0] > 0:
        if not pd.to_numeric(df.iloc[0], errors="coerce").notna().any():
            df = df.iloc[1:].reset_index(drop=True)

    n_cols = df.shape[1]

    timestamp_col = None
    value_col     = None

    if n_cols == 2:
        df.columns = ["timestamp", "value"]
        df["timestamp"] = _try_parse_timestamps(df["timestamp"].astype(str))
        timestamp_col, value_col = "timestamp", "value"

    elif n_cols == 3:
        df.columns = ["date", "time", "value"]
        df["timestamp"] = _try_parse_timestamps(
            (df["date"].astype(str) + " " + df["time"].astype(str))
        )
        timestamp_col, value_col = "timestamp", "value"

    elif n_cols == 4:
        df.columns = ["id", "date", "time", "value"]
        df["timestamp"] = _try_parse_timestamps(
            (df["date"].astype(str) + " " + df["time"].astype(str))
        )
        timestamp_col, value_col = "timestamp", "value"

    else:
        # 5+ columns: detect timestamp and value columns by content
        date_cols, numeric_cols = [], []
        for col in df.columns:
            s = df[col].astype(str)
            if _looks_like_timestamp(s) and not _looks_numeric(df[col]):
                date_cols.append(col)
            elif _looks_numeric(df[col]):
                numeric_cols.append(col)

        if not numeric_cols:
            raise ValueError("Could not find a numeric energy-value column.")
        if not date_cols:
            raise ValueError("Could not find a timestamp column.")

        value_col = numeric_cols[0]

        if len(date_cols) == 1:
            df["timestamp"] = _try_parse_timestamps(df[date_cols[0]].astype(str))
        else:
            combined = df[date_cols[0]].astype(str) + " " + df[date_cols[1]].astype(str)
            df["timestamp"] = _try_parse_timestamps(combined)

        timestamp_col = "timestamp"

    # Clean and validate
    df["value"] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[timestamp_col, "value"])
    df = df.rename(columns={timestamp_col: "timestamp"})
    df = df.sort_values("timestamp").reset_index(drop=True)

    if len(df) < 30:
        raise ValueError(
            f"Too little usable data: only {len(df)} valid rows found "
            f"(minimum 30 required). Check that timestamps and numeric "
            f"values are in a supported format."
        )

    return df[["timestamp", "value"]]