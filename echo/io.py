"""Save and load tables. Uses Parquet when pyarrow is installed, else pickle."""
from pathlib import Path
import pandas as pd


def save_table(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow  # noqa: F401
        out = path.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    except ImportError:
        out = path.with_suffix(".pkl")
        df.to_pickle(out)
    return out


def load_table(path) -> pd.DataFrame:
    path = Path(path)
    for suf in (".parquet", ".pkl", ".csv"):
        p = path.with_suffix(suf)
        if p.exists():
            if suf == ".parquet":
                return pd.read_parquet(p)
            if suf == ".pkl":
                return pd.read_pickle(p)
            return pd.read_csv(p)
    raise FileNotFoundError(f"No table at {path} (.parquet/.pkl/.csv)")
