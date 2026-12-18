from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS = [
    "purchase_id", "user_id", "product_id", "quantity",
    "price", "category", "created_at",
]


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"В CSV отсутствуют столбцы: {missing_columns}")
    if df["purchase_id"].isna().any():
        raise ValueError("В purchase_id обнаружены пустые значения")
    if df["purchase_id"].duplicated().any():
        raise ValueError("purchase_id должен быть уникальным")
    return df
