"""Shared deterministic date and timestamp parsing utilities."""

from __future__ import annotations

import pandas as pd


def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse mixed date formats deterministically without silent month/day swaps."""
    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    for fmt in ("%d/%m/%Y", "%b %d, %Y"):
        mask = parsed.isna()
        if mask.any():
            parsed.loc[mask] = pd.to_datetime(s.loc[mask], format=fmt, errors="coerce")
    return parsed


def parse_mixed_timestamps(series: pd.Series) -> pd.Series:
    """Parse ISO and DD-MM-YYYY HH:MM:SS timestamps deterministically."""
    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(s.loc[mask], format="%d-%m-%Y %H:%M:%S", errors="coerce")
    return parsed
