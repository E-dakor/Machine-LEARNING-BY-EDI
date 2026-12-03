"""
CS4232 Machine Learning End-of-Semester Examination (Track A: Credit Risk)
Reusable data preparation, preprocessing pipeline, model training, tuning,
evaluation, generalization, and fairness auditing module.

Run from project root:
    python -m src.train_model
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fairlearn.metrics import MetricFrame, false_negative_rate, false_positive_rate, selection_rate
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    CreditDataCleaner,
    FEATURE_COLUMNS,
    ID_COL,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    SENSITIVE_COL,
    TARGET_COL,
)

SEX_MAP = {1: "Male (1)", 2: "Female (2)"}
EDUCATION_LABELS = {
    1: "Graduate School",
    2: "University",
    3: "High School",
    4: "Other / Unknown",
}
MARRIAGE_LABELS = {
    1: "Married",
    2: "Single",
    3: "Other / Unknown",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_default.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


# ---------------------------------------------------------------------------
# Data Loading & Stratified Splitting
# ---------------------------------------------------------------------------
def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the UCI Default of Credit Card Clients CSV dataset and validate schema."""
    df = pd.read_csv(csv_path)
    expected = set([ID_COL, SENSITIVE_COL, TARGET_COL] + FEATURE_COLUMNS)
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing expected columns: {sorted(missing)}")
    return df


def split_dataset(
    df: pd.DataFrame, random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Create a stratified 70% train / 15% validation / 15% test split.

    - Excludes ID (identifier) and SEX (protected attribute retained separately for fairness auditing).
    - Preserves class proportions across all three splits.
    """
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].astype(int).copy()
    sex = df[SENSITIVE_COL].astype(int).copy()

    # Step 1: 70% Train vs 30% Temp (Validation + Test)
    X_train, X_temp, y_train, y_temp, sex_train, sex_temp = train_test_split(
        X,
        y,
        sex,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    # Step 2: Split 30% Temp equally into 15% Validation and 15% Test
    X_val, X_test, y_val, y_test, sex_val, sex_test = train_test_split(
        X_temp,
        y_temp,
        sex_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "sex_train": sex_train,
        "X_val": X_val,
        "y_val": y_val,
        "sex_val": sex_val,
        "X_test": X_test,
        "y_test": y_test,
        "sex_test": sex_test,
    }


# ---------------------------------------------------------------------------
# Pipeline Builders
# ---------------------------------------------------------------------------
def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """
    Build the ColumnTransformer for numerical and nominal categorical features.

    - Numerical pipeline: median imputation + optional StandardScaler.
      Scaling is required for Logistic Regression (gradient/L2-regularization sensitivity)
      but unnecessary for scale-invariant decision tree ensembles.
    - Categorical pipeline: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERICAL_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(estimator: BaseEstimator, scale_numeric: bool = True) -> Pipeline:
    """Combine cleaning, preprocessing, and estimator into a single leakage-free Pipeline."""
    return Pipeline(
        steps=[
            ("cleaner", CreditDataCleaner()),
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("classifier", estimator),
        ]
    )


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
def evaluate_probabilities(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute primary (PR-AUC) and supplementary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fnr": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
    }


def select_optimal_threshold(
    y_val: pd.Series | np.ndarray,
    y_val_prob: np.ndarray,
) -> Tuple[float, pd.DataFrame]:
    """
    Tune the decision threshold on validation probabilities only (never test data).
    Selects the threshold that maximizes F1-score while recording precision, recall,
    and F2-score across a grid of thresholds.
    """
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    rows = []
    for t in thresholds:
        y_pred = (y_val_prob >= t).astype(int)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        beta2 = 4.0
        f2 = (
            (1 + beta2) * prec * rec / (beta2 * prec + rec)
            if (beta2 * prec + rec) > 0
            else 0.0
        )
        rows.append(
            {
                "threshold": float(t),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "f2": float(f2),
            }
        )
    sweep_df = pd.DataFrame(rows)
    best_idx = int(sweep_df["f1"].idxmax())
    best_threshold = float(sweep_df.loc[best_idx, "threshold"])
    return best_threshold, sweep_df


# ---------------------------------------------------------------------------
# Exploratory Data Analysis Figures
# ---------------------------------------------------------------------------
def generate_eda_figures(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> None:
    """Generate clean, publication-ready EDA charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["No Default (0)", "Default (1)"]
    colors = ["#2b5c8f", "#d95f02"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55)
    total = len(df)
    for bar, cnt in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 350,
            f"{cnt:,}\n({cnt / total:.2%})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Target Variable Distribution (Default Payment Next Month)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Borrowers")
    ax.set_ylim(0, max(counts.values) * 1.18)
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_target_distribution.png", dpi=200)
    plt.close(fig)

    # 2. Default Rate by PAY_0 & Credit Limit Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    pay0_rates = df.groupby("PAY_0")[TARGET_COL].agg(["mean", "count"]).reset_index()
    pay0_rates = pay0_rates[pay0_rates["count"] >= 20]
    axes[0].bar(pay0_rates["PAY_0"].astype(str), pay0_rates["mean"] * 100, color="#c0392b", alpha=0.85)
    axes[0].set_title("Default Rate (%) by Most Recent Repayment Status (PAY_0)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("PAY_0 (-2: No Use, -1: Paid Duly, 0: Revolving, >=1: Months Delayed)")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_ylim(0, 90)
    for idx, row in pay0_rates.iterrows():
        axes[0].text(
            list(pay0_rates["PAY_0"].astype(str)).index(str(int(row["PAY_0"]))),
            row["mean"] * 100 + 1.8,
            f"{row['mean']*100:.1f}%",
            ha="center",
            fontsize=8.5,
        )

    sns.kdeplot(
        data=df,
        x="LIMIT_BAL",
        hue=TARGET_COL,
        common_norm=False,
        fill=True,
        alpha=0.35,
        palette={0: "#2b5c8f", 1: "#d95f02"},
        ax=axes[1],
    )
    axes[1].set_title("Credit Limit Distribution by Default Outcome", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Credit Limit (LIMIT_BAL, NT Dollars)")
    axes[1].set_ylabel("Density")
    axes[1].legend(title="Outcome", labels=["Default (1)", "No Default (0)"])

    plt.tight_layout()
    fig.savefig(figures_dir / "eda_repayment_and_credit_limit.png", dpi=200)
    plt.close(fig)

    # 3. Correlation Heatmap (Key Numerical Features + Target)
    corr_cols = [
        "LIMIT_BAL",
        "AGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "BILL_AMT1",
        "BILL_AMT2",
        "PAY_AMT1",
        "PAY_AMT2",
        TARGET_COL,
    ]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Selected Features and Target", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_correlation_heatmap.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full Training, Tuning, Evaluation & Auditing Pipeline
# ---------------------------------------------------------------------------
def run_full_experiment() -> Dict[str, Any]:
    """Execute the end-to-end CS4232 Track A machine learning workflow."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading dataset and generating EDA figures...", flush=True)
    df = load_dataset(DATA_PATH)
    generate_eda_figures(df, FIGURES_DIR)

    dataset_summary = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "exact_duplicates": int(df.duplicated().sum()),
        "feature_duplicates_excl_id": int(df.drop(columns=[ID_COL]).duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()},
        "default_rate": float(df[TARGET_COL].mean()),
        "sex_counts": {str(k): int(v) for k, v in df[SENSITIVE_COL].value_counts().sort_index().items()},
        "education_raw_counts": {str(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()},
        "marriage_raw_counts": {str(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()},
    }

    print("[2/7] Creating stratified 70/15/15 train/validation/test split...", flush=True)
    splits = split_dataset(df, random_state=RANDOM_STATE)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    sex_test = splits["sex_test"]

    split_summary = {
        "train_size": int(len(X_train)),
        "train_default_rate": float(y_train.mean()),
        "val_size": int(len(X_val)),
        "val_default_rate": float(y_val.mean()),
        "test_size": int(len(X_test)),
        "test_default_rate": float(y_test.mean()),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # -----------------------------------------------------------------------
    # Model 1: Logistic Regression Baseline
    # -----------------------------------------------------------------------
    print("[3/7] Training Logistic Regression baseline...", flush=True)
    lr_pipe = build_pipeline(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        scale_numeric=True,
    )
    lr_pipe.fit(X_train, y_train)
    lr_val_prob = lr_pipe.predict_proba(X_val)[:, 1]
    lr_val_metrics = evaluate_probabilities(y_val, lr_val_prob, threshold=0.5)

    # 5-fold CV score for Logistic Regression (for fair comparison table)
    lr_cv = GridSearchCV(
        estimator=build_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            scale_numeric=True,
        ),
        param_grid={"classifier__C": [1.0]},
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
    )
    lr_cv.fit(X_train, y_train)
    lr_cv_pr_auc = float(lr_cv.best_score_)

    # Plot Baseline Confusion Matrix & ROC Curve on Validation Data
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    cm_lr = confusion_matrix(y_val, (lr_val_prob >= 0.5).astype(int))
    ConfusionMatrixDisplay(
        confusion_matrix=cm_lr,
        display_labels=["No Default (0)", "Default (1)"],
    ).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Logistic Regression Validation Confusion Matrix\n(Threshold = 0.50)", fontsize=11, fontweight="bold")

    fpr_lr, tpr_lr, _ = roc_curve(y_val, lr_val_prob)
    axes[1].plot(fpr_lr, tpr_lr, color="#2b5c8f", lw=2, label=f"Logistic Regression (ROC-AUC = {lr_val_metrics['roc_auc']:.4f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random Classifier")
    axes[1].set_title("Logistic Regression Validation ROC Curve", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "baseline_lr_confusion_matrix_roc.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Model 2: Random Forest (Bagging Ensemble) with 5-Fold Stratified CV
    # -----------------------------------------------------------------------
    print("[4/7] Tuning Random Forest with 5-fold stratified GridSearchCV (PR-AUC)...", flush=True)
    rf_pipe = build_pipeline(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        scale_numeric=False,
    )
    rf_param_grid = {
        "classifier__n_estimators": [200, 350],
        "classifier__max_depth": [8, 12, 16],
        "classifier__min_samples_leaf": [5, 10],
        "classifier__max_features": ["sqrt"],
    }
    rf_search = GridSearchCV(
        estimator=rf_pipe,
        param_grid=rf_param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    rf_val_prob = rf_best.predict_proba(X_val)[:, 1]
    rf_val_metrics = evaluate_probabilities(y_val, rf_val_prob, threshold=0.5)
    rf_train_prob = rf_best.predict_proba(X_train)[:, 1]
    rf_train_pr_auc = float(average_precision_score(y_train, rf_train_prob))

    # -----------------------------------------------------------------------
    # Model 3: Gradient Boosting (Boosting Ensemble) with 5-Fold Stratified CV
    # -----------------------------------------------------------------------
    print("[5/7] Tuning Gradient Boosting with 5-fold stratified GridSearchCV (PR-AUC)...", flush=True)
    gb_pipe = build_pipeline(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        scale_numeric=False,
    )
    gb_param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 4],
        "classifier__subsample": [0.8, 1.0],
    }
    gb_search = GridSearchCV(
        estimator=gb_pipe,
        param_grid=gb_param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    gb_search.fit(X_train, y_train)
    gb_best = gb_search.best_estimator_
    gb_val_prob = gb_best.predict_proba(X_val)[:, 1]
    gb_val_metrics = evaluate_probabilities(y_val, gb_val_prob, threshold=0.5)
    gb_train_prob = gb_best.predict_proba(X_train)[:, 1]
    gb_train_pr_auc = float(average_precision_score(y_train, gb_train_prob))

    # Comparison Plot: PR Curves & ROC Curves for all 3 models on Validation Set
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    model_curves = [
        ("Logistic Regression", lr_val_prob, "#2b5c8f"),
        ("Random Forest (Tuned)", rf_val_prob, "#1b9e77"),
        ("Gradient Boosting (Tuned)", gb_val_prob, "#d95f02"),
    ]
    for name, probs, color in model_curves:
        prec_c, rec_c, _ = precision_recall_curve(y_val, probs)
        ap = average_precision_score(y_val, probs)
        axes[0].plot(rec_c, prec_c, lw=2, color=color, label=f"{name} (PR-AUC = {ap:.4f})")

        fpr_c, tpr_c, _ = roc_curve(y_val, probs)
        ra = roc_auc_score(y_val, probs)
        axes[1].plot(fpr_c, tpr_c, lw=2, color=color, label=f"{name} (ROC-AUC = {ra:.4f})")

    baseline_prevalence = float(y_val.mean())
    axes[0].axhline(baseline_prevalence, color="gray", linestyle="--", lw=1.2, label=f"No-Skill Baseline ({baseline_prevalence:.2%})")
    axes[0].set_title("Validation Precision-Recall Curves (Primary Metric)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="upper right", fontsize=9)

    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random Classifier")
    axes[1].set_title("Validation ROC Curves (Supplementary Metric)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_pr_roc_curves.png", dpi=200)
    plt.close(fig)

    # Select best model strictly by validation PR-AUC
    candidates = {
        "Logistic Regression": (lr_pipe, lr_val_prob, lr_val_metrics["pr_auc"], lr_cv_pr_auc),
        "Random Forest": (rf_best, rf_val_prob, rf_val_metrics["pr_auc"], float(rf_search.best_score_)),
        "Gradient Boosting": (gb_best, gb_val_prob, gb_val_metrics["pr_auc"], float(gb_search.best_score_)),
    }
    best_model_name = max(candidates.keys(), key=lambda k: candidates[k][2])
    best_pipeline, best_val_prob, _, _ = candidates[best_model_name]
    print(f"    Selected best model by validation PR-AUC: {best_model_name}", flush=True)

    # -----------------------------------------------------------------------
    # Task 3D: Decision-Threshold Tuning (Validation Data Only) & Permutation Importance
    # -----------------------------------------------------------------------
    print("[6/7] Running threshold tuning, permutation importance, learning curve & fairness audit...", flush=True)
    optimal_threshold, sweep_df = select_optimal_threshold(y_val, best_val_prob)
    val_default_thr_metrics = evaluate_probabilities(y_val, best_val_prob, threshold=0.50)
    val_tuned_thr_metrics = evaluate_probabilities(y_val, best_val_prob, threshold=optimal_threshold)

    # Threshold Tuning Figure
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", color="#2b5c8f", lw=2)
    ax.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", color="#d95f02", lw=2)
    ax.plot(sweep_df["threshold"], sweep_df["f1"], label="F1-Score", color="#1b9e77", lw=2)
    ax.axvline(0.50, color="gray", linestyle="--", lw=1.4, label="Default Threshold (0.50)")
    ax.axvline(optimal_threshold, color="#c0392b", linestyle="-.", lw=1.8, label=f"Tuned Threshold ({optimal_threshold:.2f})")
    ax.set_title(f"Decision-Threshold Tuning on Validation Set ({best_model_name})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Decision Threshold (Predicted Probability Cutoff)")
    ax.set_ylabel("Score")
    ax.set_xlim(0.10, 0.90)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_tuning_precision_recall.png", dpi=200)
    plt.close(fig)

    # Permutation Importance through the fitted pipeline (original input features)
    perm_result = permutation_importance(
        best_pipeline,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": X_val.columns,
                "importance_mean": perm_result.importances_mean,
                "importance_std": perm_result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    top10_perm = perm_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.barh(
        top10_perm["feature"],
        top10_perm["importance_mean"],
        xerr=top10_perm["importance_std"],
        color="#2b5c8f",
        alpha=0.88,
        capsize=3,
    )
    ax.set_title(f"Top 10 Features by Permutation Importance ({best_model_name}, Validation PR-AUC)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Decrease in Validation PR-AUC When Feature Is Permuted")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance_top10.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Task 4A: Generalisation Learning Curve (Stratified 5-Fold CV on Training Set)
    # -----------------------------------------------------------------------
    train_sizes_abs, train_scores, val_scores = learning_curve(
        estimator=best_pipeline,
        X=X_train,
        y=y_train,
        train_sizes=np.linspace(0.15, 1.0, 6),
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
    )
    lc_train_mean = train_scores.mean(axis=1)
    lc_train_std = train_scores.std(axis=1)
    lc_val_mean = val_scores.mean(axis=1)
    lc_val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(train_sizes_abs, lc_train_mean, "o-", color="#2b5c8f", lw=2, label="Training PR-AUC")
    ax.fill_between(
        train_sizes_abs,
        lc_train_mean - lc_train_std,
        lc_train_mean + lc_train_std,
        alpha=0.18,
        color="#2b5c8f",
    )
    ax.plot(train_sizes_abs, lc_val_mean, "s-", color="#d95f02", lw=2, label="5-Fold CV PR-AUC")
    ax.fill_between(
        train_sizes_abs,
        lc_val_mean - lc_val_std,
        lc_val_mean + lc_val_std,
        alpha=0.18,
        color="#d95f02",
    )
    ax.set_title(f"Learning Curve for Selected Model ({best_model_name})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Number of Training Observations")
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "learning_curve_best_model.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Final Held-Out Test Set Evaluation & Task 4B Fairness Audit (Fairlearn MetricFrame)
    # -----------------------------------------------------------------------
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_default_thr_metrics = evaluate_probabilities(y_test, test_prob, threshold=0.50)
    test_tuned_thr_metrics = evaluate_probabilities(y_test, test_prob, threshold=optimal_threshold)
    test_pred_tuned = (test_prob >= optimal_threshold).astype(int)
    test_pred_default = (test_prob >= 0.50).astype(int)

    sex_labels_test = sex_test.map(SEX_MAP)

    # MetricFrame for probability-based PR-AUC
    mf_prob = MetricFrame(
        metrics={"pr_auc": average_precision_score, "roc_auc": roc_auc_score},
        y_true=y_test,
        y_pred=test_prob,
        sensitive_features=sex_labels_test,
    )

    # MetricFrame for thresholded classification metrics (tuned threshold)
    mf_tuned = MetricFrame(
        metrics={
            "recall": recall_score,
            "false_negative_rate": false_negative_rate,
            "precision": precision_score,
            "false_positive_rate": false_positive_rate,
            "selection_rate": selection_rate,
        },
        y_true=y_test,
        y_pred=test_pred_tuned,
        sensitive_features=sex_labels_test,
    )

    # MetricFrame for default 0.50 threshold (for comparison)
    mf_default = MetricFrame(
        metrics={
            "recall": recall_score,
            "false_negative_rate": false_negative_rate,
            "precision": precision_score,
            "selection_rate": selection_rate,
        },
        y_true=y_test,
        y_pred=test_pred_default,
        sensitive_features=sex_labels_test,
    )

    # Fairness Audit Figure
    fairness_plot_df = pd.concat(
        [
            mf_prob.by_group[["pr_auc"]],
            mf_tuned.by_group[["recall", "false_negative_rate", "precision"]],
        ],
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    fairness_plot_df.plot(kind="bar", ax=ax, color=["#2b5c8f", "#1b9e77", "#c0392b", "#e6ab02"], width=0.68)
    ax.set_title(
        f"Held-Out Test Fairness Audit by Recorded SEX ({best_model_name}, Threshold = {optimal_threshold:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylabel("Metric Value")
    ax.set_xlabel("Recorded SEX Group (Excluded from Model Inputs)")
    ax.set_ylim(0, 0.85)
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8.5)
    ax.legend(title="Metric", labels=["PR-AUC", "Recall", "False Negative Rate", "Precision"], loc="upper right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fairness_audit_by_sex.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Save Artifacts
    # -----------------------------------------------------------------------
    print("[7/7] Saving fitted pipeline and verified experimental results...", flush=True)
    pipeline_path = ARTIFACTS_DIR / "credit_risk_pipeline.joblib"
    joblib.dump(best_pipeline, pipeline_path)

    metadata = {
        "selected_model": best_model_name,
        "optimal_threshold": optimal_threshold,
        "default_threshold": 0.50,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "excluded_columns": [ID_COL, SENSITIVE_COL],
        "target_column": TARGET_COL,
        "primary_metric": "PR-AUC (average_precision_score)",
        "test_pr_auc": test_tuned_thr_metrics["pr_auc"],
        "test_roc_auc": test_tuned_thr_metrics["roc_auc"],
        "test_precision_tuned": test_tuned_thr_metrics["precision"],
        "test_recall_tuned": test_tuned_thr_metrics["recall"],
        "test_f1_tuned": test_tuned_thr_metrics["f1"],
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    results = {
        "dataset_summary": dataset_summary,
        "split_summary": split_summary,
        "models": {
            "Logistic Regression": {
                "cv_pr_auc": lr_cv_pr_auc,
                "train_pr_auc": float(average_precision_score(y_train, lr_pipe.predict_proba(X_train)[:, 1])),
                "val_metrics_050": lr_val_metrics,
                "best_params": {"C": 1.0, "max_iter": 1000},
            },
            "Random Forest": {
                "cv_pr_auc": float(rf_search.best_score_),
                "train_pr_auc": rf_train_pr_auc,
                "val_metrics_050": rf_val_metrics,
                "param_grid": rf_param_grid,
                "best_params": rf_search.best_params_,
            },
            "Gradient Boosting": {
                "cv_pr_auc": float(gb_search.best_score_),
                "train_pr_auc": gb_train_pr_auc,
                "val_metrics_050": gb_val_metrics,
                "param_grid": gb_param_grid,
                "best_params": gb_search.best_params_,
            },
        },
        "selected_model": best_model_name,
        "threshold_tuning": {
            "optimal_threshold": optimal_threshold,
            "val_default_050": val_default_thr_metrics,
            "val_tuned": val_tuned_thr_metrics,
        },
        "permutation_importance_top10": perm_df.head(10).to_dict(orient="records"),
        "learning_curve": {
            "train_sizes": [int(x) for x in train_sizes_abs],
            "train_pr_auc_mean": [float(x) for x in lc_train_mean],
            "train_pr_auc_std": [float(x) for x in lc_train_std],
            "cv_pr_auc_mean": [float(x) for x in lc_val_mean],
            "cv_pr_auc_std": [float(x) for x in lc_val_std],
        },
        "final_test_evaluation": {
            "default_050": test_default_thr_metrics,
            "tuned_threshold": test_tuned_thr_metrics,
        },
        "fairness_audit_test": {
            "group_counts": {str(k): int(v) for k, v in sex_labels_test.value_counts().items()},
            "group_base_default_rates": {
                str(k): float(v)
                for k, v in pd.DataFrame({"sex": sex_labels_test, "y": y_test}).groupby("sex")["y"].mean().items()
            },
            "prob_metrics_by_group": mf_prob.by_group.to_dict(orient="index"),
            "prob_metrics_overall": {k: float(v) for k, v in mf_prob.overall.items()},
            "prob_metrics_diff": {k: float(v) for k, v in mf_prob.difference().items()},
            "tuned_metrics_by_group": mf_tuned.by_group.to_dict(orient="index"),
            "tuned_metrics_overall": {k: float(v) for k, v in mf_tuned.overall.items()},
            "tuned_metrics_diff": {k: float(v) for k, v in mf_tuned.difference().items()},
            "default_050_metrics_by_group": mf_default.by_group.to_dict(orient="index"),
        },
    }

    with open(ARTIFACTS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Done! Pipeline saved to:", pipeline_path)
    return results


if __name__ == "__main__":
    res = run_full_experiment()
    print("\n=== SUMMARY OF VERIFIED RESULTS ===")
    for m_name, m_data in res["models"].items():
        vm = m_data["val_metrics_050"]
        print(
            f"{m_name:20s} | CV PR-AUC: {m_data['cv_pr_auc']:.4f} | "
            f"Val PR-AUC: {vm['pr_auc']:.4f} | Val ROC-AUC: {vm['roc_auc']:.4f} | "
            f"Val Prec@0.5: {vm['precision']:.4f} | Val Rec@0.5: {vm['recall']:.4f}"
        )
    print(f"\nSelected Model: {res['selected_model']}")
    tt = res["threshold_tuning"]
    print(
        f"Validation @0.50 -> Prec: {tt['val_default_050']['precision']:.4f}, "
        f"Rec: {tt['val_default_050']['recall']:.4f}, F1: {tt['val_default_050']['f1']:.4f}"
    )
    print(
        f"Validation @{tt['optimal_threshold']:.2f} -> Prec: {tt['val_tuned']['precision']:.4f}, "
        f"Rec: {tt['val_tuned']['recall']:.4f}, F1: {tt['val_tuned']['f1']:.4f}"
    )
    ft = res["final_test_evaluation"]["tuned_threshold"]
    print(
        f"Final Test @{tt['optimal_threshold']:.2f} -> PR-AUC: {ft['pr_auc']:.4f}, "
        f"ROC-AUC: {ft['roc_auc']:.4f}, Prec: {ft['precision']:.4f}, "
        f"Rec: {ft['recall']:.4f}, F1: {ft['f1']:.4f}"
    )
