"""Dataset download, loading, and inspection utilities for EduPredict AI."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Literal

import pandas as pd
import requests

UCI_STUDENT_ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# Columns used in the official UCI student-merge.R script to match students
# appearing in both Math and Portuguese datasets.
STUDENT_IDENTITY_COLS = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "nursery",
    "internet",
]


def download_uci_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    force: bool = False,
) -> tuple[Path, Path]:
    """Download and extract the UCI Student Performance CSV files into data_dir."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    mat_path = data_dir / "student-mat.csv"
    por_path = data_dir / "student-por.csv"

    if not force and mat_path.exists() and por_path.exists():
        return mat_path, por_path

    response = requests.get(UCI_STUDENT_ZIP_URL, timeout=60)
    response.raise_for_status()

    target_files = {"student-mat.csv", "student-por.csv", "student.txt"}
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for member in archive.namelist():
            filename = Path(member).name
            if filename in target_files:
                dest = data_dir / filename
                dest.write_bytes(archive.read(member))

    if not mat_path.exists() or not por_path.exists():
        raise FileNotFoundError(
            "Expected student-mat.csv and student-por.csv were not found in the archive."
        )

    return mat_path, por_path


def load_subject_dataset(
    subject: Literal["math", "portuguese"] = "math",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """Load either the Math or Portuguese UCI Student Performance CSV."""
    mat_path, por_path = download_uci_dataset(data_dir=data_dir)
    path = mat_path if subject == "math" else por_path
    df = pd.read_csv(path, sep=";")
    return df


def load_combined_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load both Math and Portuguese datasets with a 'subject' indicator column."""
    mat_df = load_subject_dataset("math", data_dir=data_dir).copy()
    mat_df["subject"] = "Math"

    por_df = load_subject_dataset("portuguese", data_dir=data_dir).copy()
    por_df["subject"] = "Portuguese"

    return pd.concat([mat_df, por_df], ignore_index=True)


def summarize_dataset(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Return summary statistics for a loaded student dataset."""
    return {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "g3_min": int(df["G3"].min()),
        "g3_max": int(df["G3"].max()),
        "g3_mean": round(float(df["G3"].mean()), 2),
        "g3_median": round(float(df["G3"].median()), 2),
        "g3_zero_count": int((df["G3"] == 0).sum()),
    }


def inspect_uci_datasets(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Download if needed and print a beginner-friendly inspection report."""
    mat_df = load_subject_dataset("math", data_dir=data_dir)
    por_df = load_subject_dataset("portuguese", data_dir=data_dir)

    for label, df in [("student-mat.csv (Math)", mat_df), ("student-por.csv (Portuguese)", por_df)]:
        stats = summarize_dataset(df, label)
        print(f"\n=== {stats['name']} ===")
        print(f"Rows: {stats['rows']} | Columns: {stats['columns']}")
        print(f"Missing values: {stats['missing_values']} | Exact duplicates: {stats['exact_duplicate_rows']}")
        print(
            f"Final Grade (G3): min={stats['g3_min']}, max={stats['g3_max']}, "
            f"mean={stats['g3_mean']}, median={stats['g3_median']}, zeros={stats['g3_zero_count']}"
        )

    print("\n=== Columns & Data Types (from student-mat.csv) ===")
    for col, dtype in mat_df.dtypes.items():
        sample_vals = mat_df[col].dropna().unique()[:4].tolist()
        print(f"  - {col:<12} ({str(dtype):<7}) e.g. {sample_vals}")

    # Check overlapping students across Math and Portuguese using the 13 identity attributes
    merged = pd.merge(mat_df, por_df, on=STUDENT_IDENTITY_COLS, suffixes=("_mat", "_por"))
    print(f"\nOverlapping student records matched on 13 identity columns: {len(merged)}")


if __name__ == "__main__":
    inspect_uci_datasets()
