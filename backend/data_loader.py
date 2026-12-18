"""Day 3: load the turbine blade dataset from a CSV file."""
from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "turbine_data.csv"


def load_data(path=DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found. Put the NASA CSV at {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Dataset has no rows")
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing": {c: int(n) for c, n in df.isna().sum().items()},
    }
