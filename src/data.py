"""تحميل بيانات Telco Customer Churn وتنظيفها."""
from pathlib import Path

import pandas as pd

TARGET = "Churn"
ID_COLUMN = "customerID"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """قراءة الملف الخام كما هو من Kaggle / IBM."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """تنظيف البيانات: تحويل TotalCharges لرقم، حذف الصفوف الفارغة، تحويل الهدف لـ 0/1."""
    df = df.copy()

    # TotalCharges فيه مسافات فاضية لبعض العملاء الجداد
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing = int(df["TotalCharges"].isna().sum())
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    df.attrs["dropped_missing_total_charges"] = missing
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """فصل الـ features عن الـ target وحذف العمود اللي مش مفيد للموديل."""
    X = df.drop(columns=[TARGET, ID_COLUMN])
    y = df[TARGET]
    return X, y


def get_xy(path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = clean(load_raw(path))
    return split_features_target(df)
