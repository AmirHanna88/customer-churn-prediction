"""رسوم الـ EDA الأساسية للمشروع.

التشغيل:
    python -m src.eda
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    df = clean(load_raw())
    df["ChurnLabel"] = df["Churn"].map({0: "Stayed", 1: "Churned"})

    # 1) نسبة العملاء اللي مشيوا
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["ChurnLabel"].value_counts()
    ax.bar(counts.index, counts.values, color=["#4C72B0", "#C44E52"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 40, f"{v} ({v/len(df):.1%})", ha="center")
    ax.set_title("Class balance: churned vs stayed")
    ax.set_ylabel("Customers")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_balance.png", dpi=150)
    plt.close(fig)

    # 2) الـ Churn حسب نوع العقد
    fig, ax = plt.subplots(figsize=(7, 4))
    rate = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, ax=ax)
    ax.set_title("Churn rate by contract type")
    ax.set_ylabel("Churn rate")
    ax.set_xlabel("Contract")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_by_contract.png", dpi=150)
    plt.close(fig)

    # 3) توزيع الـ tenure للعملاء اللي مشيوا واللي فضلوا
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.kdeplot(data=df, x="tenure", hue="ChurnLabel", fill=True, ax=ax, common_norm=False)
    ax.set_title("Tenure distribution by churn status")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tenure_by_churn.png", dpi=150)
    plt.close(fig)

    # 4) MonthlyCharges مقابل الـ Churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="ChurnLabel", y="MonthlyCharges", ax=ax)
    ax.set_title("Monthly charges by churn status")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "charges_by_churn.png", dpi=150)
    plt.close(fig)

    print("saved figures to", FIG_DIR)


if __name__ == "__main__":
    main()
