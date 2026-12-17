"""تقييم الموديل النهائي: ROC، Precision-Recall، Confusion Matrix، Feature Importance.

التشغيل:
    python -m src.evaluate
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
)
from sklearn.model_selection import train_test_split

from src.data import get_xy

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y = get_xy()
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, name="Best model")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_title("ROC curve (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=ax, name="Best model")
    ax.set_title("Precision-Recall curve (test set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pr_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Stayed", "Churned"], ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # permutation importance: بيشتغل مع أي موديل، وبيقيس تأثير كل feature على ROC-AUC
    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
    )
    imp = pd.DataFrame(
        {"feature": X_test.columns, "importance": result.importances_mean, "std": result.importances_std}
    ).sort_values("importance", ascending=False)
    imp.to_csv(ROOT / "reports" / "feature_importance.csv", index=False)

    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#4C72B0")
    ax.set_title("Top 12 features by permutation importance (ROC-AUC drop)")
    ax.set_xlabel("Mean decrease in ROC-AUC")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    print("saved evaluation figures to", FIG_DIR)


if __name__ == "__main__":
    main()
