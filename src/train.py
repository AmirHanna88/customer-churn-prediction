"""تدريب ومقارنة موديلات الـ Classification واختيار الأفضل بـ Cross Validation.

التشغيل:
    python -m src.train
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import get_xy
from src.features import build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42


def build_models(preprocessor) -> dict[str, Pipeline]:
    """خمس موديلات مختلفة، كل واحد جوه Pipeline عشان الـ preprocessing يتحسب جوه الـ CV."""
    return {
        "Logistic Regression": Pipeline(
            [("prep", preprocessor), ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]
        ),
        "KNN": Pipeline(
            [("prep", preprocessor), ("clf", KNeighborsClassifier(n_neighbors=15))]
        ),
        "Decision Tree": Pipeline(
            [("prep", preprocessor), ("clf", DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE))]
        ),
        "Random Forest": Pipeline(
            [("prep", preprocessor), ("clf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1))]
        ),
        "Gradient Boosting": Pipeline(
            [("prep", preprocessor), ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))]
        ),
    }


def tune_models(preprocessor, X_train, y_train, cv) -> dict[str, dict]:
    """GridSearchCV محدود لأهم 3 موديلات، عشان نثبت Hyperparameter Tuning."""
    grids = {
        "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10]},
        "Random Forest": {
            "clf__n_estimators": [300],
            "clf__max_depth": [None, 8],
            "clf__min_samples_leaf": [1, 3],
        },
        "Gradient Boosting": {
            "clf__n_estimators": [150],
            "clf__learning_rate": [0.1],
            "clf__max_depth": [3],
        },
    }
    base = build_models(preprocessor)
    best = {}
    for name, grid in grids.items():
        search = GridSearchCV(base[name], grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        best[name] = {"params": search.best_params_, "cv_roc_auc": float(search.best_score_)}
        print(f"[tune] {name}: {search.best_params_} -> CV ROC-AUC {search.best_score_:.4f}")
    return best


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = get_xy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X)
    models = build_models(preprocessor)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []
    fitted = {}
    for name, pipe in models.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "cv_roc_auc": scores["test_roc_auc"].mean(),
                "cv_f1": scores["test_f1"].mean(),
                "test_accuracy": accuracy_score(y_test, y_pred),
                "test_precision": precision_score(y_test, y_pred),
                "test_recall": recall_score(y_test, y_pred),
                "test_f1": f1_score(y_test, y_pred),
                "test_roc_auc": roc_auc_score(y_test, y_proba),
            }
        )
        print(f"[cv] {name}: ROC-AUC {scores['test_roc_auc'].mean():.4f} | F1 {scores['test_f1'].mean():.4f}")

    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    tuned = tune_models(preprocessor, X_train, y_train, cv)

    # اختيار الموديل النهائي: أعلى CV ROC-AUC، مع ملاحظة إن Recall مهم في مشكلة Churn
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    y_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = best_model.predict(X_test)

    metrics = {
        "best_model": best_name,
        "selection_rule": "highest mean CV ROC-AUC on the training split",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate_train": float(y_train.mean()),
        "test": {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        },
        "cv_table": comparison.round(4).to_dict(orient="records"),
        "tuned_params": tuned,
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")

    # نحفظ نفس الـ split عشان evaluate.py و الـ app يستخدموه
    np.save(MODELS_DIR / "y_test.npy", y_test.to_numpy())
    print(f"[done] best model = {best_name}")
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
