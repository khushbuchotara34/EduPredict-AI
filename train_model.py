"""Train and evaluate Early and Mid-Semester student grade prediction pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    DEFAULT_DATA_DIR,
    PROJECT_ROOT,
    STUDENT_IDENTITY_COLS,
    load_combined_dataset,
)

MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42

CATEGORICAL_FEATURES = [
    "subject",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "higher",
    "internet",
]

EARLY_NUMERIC_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]

MIDTERM_NUMERIC_FEATURES = EARLY_NUMERIC_FEATURES + ["G1", "G2"]
TARGET_COL = "G3"


def build_student_groups(df: pd.DataFrame) -> pd.Series:
    """Create a deterministic student group ID from the 13 UCI identity columns."""
    return df[STUDENT_IDENTITY_COLS].astype(str).agg("|".join, axis=1)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Create a preprocessing transformer fitted strictly inside an ML Pipeline."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return the three beginner-friendly regression estimators to compare."""
    return {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=4,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            random_state=random_state,
        ),
    }


def evaluate_regression_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate real MAE, RMSE, and R^2 regression metrics."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def extract_feature_importance(pipeline: Pipeline, top_n: int = 12) -> list[dict[str, Any]]:
    """Extract normalized feature importance or absolute linear weight from a pipeline."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        raw_scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw_scores = np.abs(np.asarray(model.coef_, dtype=float))
    else:
        return []

    total = float(raw_scores.sum())
    norm_scores = raw_scores / total if total > 0 else raw_scores

    cleaned_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]
    ranked = sorted(
        zip(cleaned_names, norm_scores),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    return [
        {"feature": feat, "importance": round(float(score), 4)}
        for feat, score in ranked
    ]


def train_and_evaluate_mode(
    mode_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    groups_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[Pipeline, dict[str, Any], np.ndarray]:
    """Compare Ridge, Random Forest, and Gradient Boosting using GroupKFold CV and test split."""
    selected_features = numeric_features + categorical_features
    X_train_mode = X_train[selected_features].copy()
    X_test_mode = X_test[selected_features].copy()

    cv = GroupKFold(n_splits=5)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    model_results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for model_name, estimator in get_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", estimator),
            ]
        )

        # Cross-validate strictly on training groups to pick the best model without touching test data.
        cv_scores = cross_validate(
            pipeline,
            X_train_mode,
            y_train,
            groups=groups_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )

        pipeline.fit(X_train_mode, y_train)
        y_pred_test = pipeline.predict(X_test_mode)

        cv_summary = {
            "cv_mae": round(float(-np.mean(cv_scores["test_mae"])), 4),
            "cv_rmse": round(float(-np.mean(cv_scores["test_rmse"])), 4),
            "cv_r2": round(float(np.mean(cv_scores["test_r2"])), 4),
        }
        test_summary = evaluate_regression_predictions(y_test, y_pred_test)

        model_results[model_name] = {**cv_summary, **test_summary}
        fitted_pipelines[model_name] = pipeline
        test_predictions[model_name] = y_pred_test

    # Select best model by lowest GroupKFold CV RMSE (never peeking at test metrics).
    best_model_name = min(
        model_results,
        key=lambda name: model_results[name]["cv_rmse"],
    )
    best_pipeline = fitted_pipelines[best_model_name]
    best_test_preds = test_predictions[best_model_name]

    mode_summary = {
        "mode": mode_name,
        "features": selected_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "best_model": best_model_name,
        "best_test_metrics": {
            "mae": model_results[best_model_name]["mae"],
            "rmse": model_results[best_model_name]["rmse"],
            "r2": model_results[best_model_name]["r2"],
        },
        "models_comparison": model_results,
        "top_feature_importances": extract_feature_importance(best_pipeline),
    }

    return best_pipeline, mode_summary, best_test_preds


def run_training(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run leakage-free training and evaluation for Early and Mid-Semester modes."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_combined_dataset(data_dir=data_dir)
    groups = build_student_groups(df)
    y = df[TARGET_COL].copy()

    # Leakage-free split: group by student identity so no student appears in both train and test.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, y, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    groups_test = groups.iloc[test_idx].reset_index(drop=True)

    overlap_count = len(set(groups_train) & set(groups_test))
    if overlap_count != 0:
        raise RuntimeError(f"Data leakage detected: {overlap_count} overlapping student groups.")

    y_train = train_df[TARGET_COL]
    y_test = test_df[TARGET_COL]

    early_pipeline, early_summary, early_preds = train_and_evaluate_mode(
        mode_name="early",
        X_train=train_df,
        X_test=test_df,
        y_train=y_train,
        y_test=y_test,
        groups_train=groups_train,
        numeric_features=EARLY_NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    midterm_pipeline, midterm_summary, midterm_preds = train_and_evaluate_mode(
        mode_name="midterm",
        X_train=train_df,
        X_test=test_df,
        y_train=y_train,
        y_test=y_test,
        groups_train=groups_train,
        numeric_features=MIDTERM_NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    early_model_path = models_dir / "early_pipeline.pkl"
    midterm_model_path = models_dir / "midterm_pipeline.pkl"
    metrics_path = models_dir / "metrics.json"
    predictions_path = models_dir / "test_predictions.csv"

    joblib.dump(early_pipeline, early_model_path)
    joblib.dump(midterm_pipeline, midterm_model_path)

    test_pred_df = pd.DataFrame(
        {
            "subject": test_df["subject"],
            "G1": test_df["G1"],
            "G2": test_df["G2"],
            "actual_g3": y_test,
            "early_pred_g3": np.round(early_preds, 2),
            "midterm_pred_g3": np.round(midterm_preds, 2),
        }
    )
    test_pred_df.to_csv(predictions_path, index=False)

    report = {
        "dataset": {
            "total_rows": int(len(df)),
            "unique_student_groups": int(groups.nunique()),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_student_groups": int(groups_train.nunique()),
            "test_student_groups": int(groups_test.nunique()),
            "train_test_student_overlap": overlap_count,
        },
        "early_prediction": early_summary,
        "midterm_prediction": midterm_summary,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def print_training_report(report: dict[str, Any]) -> None:
    """Print a clean, readable summary of measured training and test metrics."""
    ds = report["dataset"]
    print("\n=== Leakage-Free Dataset Split ===")
    print(
        f"Total rows: {ds['total_rows']} ({ds['unique_student_groups']} unique students) | "
        f"Train: {ds['train_rows']} rows ({ds['train_student_groups']} students) | "
        f"Test: {ds['test_rows']} rows ({ds['test_student_groups']} students) | "
        f"Student overlap: {ds['train_test_student_overlap']}"
    )

    for key, label in [
        ("early_prediction", "Early Prediction (No G1/G2)"),
        ("midterm_prediction", "Mid-Semester Prediction (With G1/G2)"),
    ]:
        sec = report[key]
        print(f"\n=== {label} ===")
        print(f"Selected best model (by 5-fold GroupKFold CV RMSE): {sec['best_model']}")
        for m_name, m_vals in sec["models_comparison"].items():
            print(
                f"  - {m_name:<18} | CV(MAE={m_vals['cv_mae']:.3f}, RMSE={m_vals['cv_rmse']:.3f}, R2={m_vals['cv_r2']:.3f}) "
                f"| Test(MAE={m_vals['mae']:.3f}, RMSE={m_vals['rmse']:.3f}, R2={m_vals['r2']:.3f})"
            )


if __name__ == "__main__":
    summary = run_training()
    print_training_report(summary)
