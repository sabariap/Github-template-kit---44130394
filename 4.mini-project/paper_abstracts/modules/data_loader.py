"""CSV loading and validation for the six fields used by the application."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd

REQUIRED_COLUMNS = ("paper_id", "title", "year", "venue", "abstract", "keywords")


class DatasetError(ValueError):
    """Raised when an uploaded CSV cannot be used by the application."""


def load_dataset(source: str | Path | bytes | BinaryIO) -> pd.DataFrame:
    """Read a CSV, validate its required fields, and return only those fields."""
    csv_source: str | Path | BinaryIO
    if isinstance(source, bytes):
        csv_source = BytesIO(source)
    else:
        csv_source = source

    try:
        frame = pd.read_csv(csv_source)
    except pd.errors.EmptyDataError as exc:
        raise DatasetError("The CSV file is empty or has no header row.") from exc
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise DatasetError(f"Could not read the CSV file: {exc}") from exc

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise DatasetError(f"Missing required column(s): {missing}.")
    if frame.empty:
        raise DatasetError("The CSV has headers but contains no research-paper records.")

    result = frame.loc[:, REQUIRED_COLUMNS].copy()
    for column in ("paper_id", "title", "venue", "abstract", "keywords"):
        result[column] = result[column].astype("string").fillna("").str.strip()

    result["year"] = pd.to_numeric(result["year"], errors="coerce").astype("Int64")
    return result


def papers_with_abstracts(frame: pd.DataFrame) -> pd.DataFrame:
    """Return records that can be sent for AI processing."""
    return frame.loc[
        frame["paper_id"].ne("") & frame["abstract"].str.strip().ne("")
    ].copy()
