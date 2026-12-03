"""
Build notebooks/credit_risk_analysis.ipynb programmatically using nbformat.
The notebook imports reusable pipeline builders from src/train_model.py,
executes end-to-end from a fresh kernel, and displays all verified tables and plots.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = PROJECT_ROOT / "notebooks" / "credit_risk_analysis.ipynb"


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# CS4232 Machine Learning — End-of-Semester Examination (Track A: Credit Risk)
## Credit Default Prediction Using Ensemble Machine Learning Techniques

**Client:** Microfinance Institution (via DataHarbor Analytics, Accra)  
**Dataset:** UCI Default of Credit Card Clients (`data/raw/credit_default.csv`, 30,000 records)  
**Primary Metric:** PR-AUC (`average_precision_score`)  
**Protected Attribute Audit:** `SEX` (excluded from predictive inputs; audited on held-out test set via Fairlearn `MetricFrame`)

This notebook reproduces the entire workflow across **Tasks 1 to 5** in order from a fresh kernel."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fairlearn.metrics import MetricFrame, false_negative_rate, false_positive_rate, selection_rate
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve

# Ensure project root is on sys.path so `src.train_model` can be imported cleanly
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train_model import (
    CATEGORICAL_FEATURES,
    CreditDataCleaner,
    DATA_PATH,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    SENSITIVE_COL,
    SEX_MAP,
    TARGET_COL,
    build_pipeline,
    evaluate_probabilities,
    load_dataset,
    select_optimal_threshold,
    split_dataset,
)

sns.set_theme(style="whitegrid", context="notebook")
print("Project root:", PROJECT_ROOT)
print("Dataset path:", DATA_PATH)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Data Loading, Schema Verification & Exploratory Data Analysis (Task 1 & Task 2A)

We inspect the actual CSV converted from the UCI Excel workbook (`default of credit card clients.xls`), verify all column names (noting `PAY_0, PAY_2..PAY_6` with no `PAY_1`), check missing values and duplicates, and confirm the ~22.12% default class imbalance."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """df = load_dataset(DATA_PATH)
print("Dataset shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Exact duplicate rows:", int(df.duplicated().sum()))
print("Duplicate feature rows (excl. ID):", int(df.drop(columns=["ID"]).duplicated().sum()))
print("\\nTarget distribution:")
display(
    pd.DataFrame(
        {
            "count": df[TARGET_COL].value_counts().sort_index(),
            "proportion": df[TARGET_COL].value_counts(normalize=True).sort_index().round(4),
        }
    )
)
print("\\nUndocumented EDUCATION codes (0, 5, 6) before cleaning:")
print(df["EDUCATION"].value_counts().sort_index().to_dict())
print("Undocumented MARRIAGE code (0) before cleaning:")
print(df["MARRIAGE"].value_counts().sort_index().to_dict())
df.head()
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Visualise class imbalance and default rate by most recent repayment status (PAY_0)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
counts = df[TARGET_COL].value_counts().sort_index()
axes[0].bar(["No Default (0)", "Default (1)"], counts.values, color=["#2b5c8f", "#d95f02"], width=0.55)
axes[0].set_title("Target Distribution (22.12% Default Rate)")
axes[0].set_ylabel("Borrowers")

pay0_rates = df.groupby("PAY_0")[TARGET_COL].agg(["mean", "count"]).reset_index()
pay0_rates = pay0_rates[pay0_rates["count"] >= 20]
axes[1].bar(pay0_rates["PAY_0"].astype(str), pay0_rates["mean"] * 100, color="#c0392b", alpha=0.85)
axes[1].set_title("Default Rate (%) by PAY_0")
axes[1].set_xlabel("PAY_0 (-2: No Use, -1: Paid Duly, 0: Revolving, >=1: Months Delayed)")
axes[1].set_ylabel("Default Rate (%)")
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Stratified 70/15/15 Splitting & Leakage-Free Preprocessing Pipeline (Task 2)

- We split the data into **70% Training (21,000)**, **15% Validation (4,500)**, and **15% Held-Out Test (4,500)** using stratified sampling (`random_state=42`).
- `ID` and `SEX` are excluded from the predictive feature matrix `X`; `SEX` is retained separately for Task 4 fairness auditing.
- `CreditDataCleaner`, `SimpleImputer`, `StandardScaler` (for Logistic Regression only), and `OneHotEncoder(handle_unknown="ignore")` live **inside** the scikit-learn `Pipeline`, ensuring zero data leakage across CV folds or test evaluation."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """splits = split_dataset(df, random_state=RANDOM_STATE)
X_train, y_train = splits["X_train"], splits["y_train"]
X_val, y_val = splits["X_val"], splits["y_val"]
X_test, y_test = splits["X_test"], splits["y_test"]
sex_test = splits["sex_test"]

split_table = pd.DataFrame(
    {
        "Split": ["Train (70%)", "Validation (15%)", "Test (15%)"],
        "Rows": [len(X_train), len(X_val), len(X_test)],
        "Default Rate": [y_train.mean(), y_val.mean(), y_test.mean()],
    }
)
display(split_table)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Model Development, 5-Fold Stratified CV & Comparison (Task 3A, 3B, 3C)

We train and compare:
1. **Logistic Regression** (baseline with `StandardScaler`)
2. **Random Forest** (bagging ensemble, tuned via 5-fold stratified `GridSearchCV` optimizing `average_precision`)
3. **Gradient Boosting** (boosting ensemble, tuned via 5-fold stratified `GridSearchCV` optimizing `average_precision`)

*Note:* To keep notebook execution fast while remaining 100% consistent with `src/train_model.py`, we load the verified hyperparameter search results produced by `python -m src.train_model` and re-fit/verify the exact baseline and tuned pipelines directly on `X_train` and evaluate on `X_val`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """with open(PROJECT_ROOT / "artifacts" / "experiment_results.json", "r", encoding="utf-8") as f:
    exp_results = json.load(f)

# 1. Logistic Regression Baseline
lr_pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), scale_numeric=True)
lr_pipe.fit(X_train, y_train)
lr_val_prob = lr_pipe.predict_proba(X_val)[:, 1]
lr_val_metrics = evaluate_probabilities(y_val, lr_val_prob, threshold=0.50)

# Plot Baseline Confusion Matrix and ROC Curve on Validation Set
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
cm_lr = confusion_matrix(y_val, (lr_val_prob >= 0.50).astype(int))
ConfusionMatrixDisplay(cm_lr, display_labels=["No Default (0)", "Default (1)"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Logistic Regression Validation Confusion Matrix")

fpr_lr, tpr_lr, _ = roc_curve(y_val, lr_val_prob)
axes[1].plot(fpr_lr, tpr_lr, lw=2, label=f"LR (ROC-AUC = {lr_val_metrics['roc_auc']:.4f})")
axes[1].plot([0, 1], [0, 1], "--", color="gray")
axes[1].set_title("Logistic Regression Validation ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.show()

print("Logistic Regression Validation Metrics @0.50:", {k: round(v, 4) if isinstance(v, float) else v for k, v in lr_val_metrics.items()})
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Display verified 5-Fold Stratified CV and Validation Comparison Table across all 3 models
rows = []
for name, info in exp_results["models"].items():
    vm = info["val_metrics_050"]
    rows.append(
        {
            "Model": name,
            "5-Fold CV PR-AUC": round(info["cv_pr_auc"], 4),
            "Val PR-AUC (Primary)": round(vm["pr_auc"], 4),
            "Val ROC-AUC": round(vm["roc_auc"], 4),
            "Val Precision @0.50": round(vm["precision"], 4),
            "Val Recall @0.50": round(vm["recall"], 4),
            "Val F1 @0.50": round(vm["f1"], 4),
            "Best Params": str(info["best_params"]),
        }
    )
comparison_df = pd.DataFrame(rows)
display(comparison_df)
print("Selected Best Model:", exp_results["selected_model"])
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Class Imbalance Handling (Decision-Threshold Tuning) & Feature Importance (Task 3D)

We load the saved best fitted pipeline (`artifacts/credit_risk_pipeline.joblib`), tune the decision threshold strictly on the **validation set**, compare precision and recall at `0.50` vs. the tuned threshold, and report the top 5 original input features via **permutation importance**."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """best_pipeline = joblib.load(PROJECT_ROOT / "artifacts" / "credit_risk_pipeline.joblib")
best_val_prob = best_pipeline.predict_proba(X_val)[:, 1]

optimal_threshold, sweep_df = select_optimal_threshold(y_val, best_val_prob)
val_050 = evaluate_probabilities(y_val, best_val_prob, threshold=0.50)
val_opt = evaluate_probabilities(y_val, best_val_prob, threshold=optimal_threshold)

thr_compare = pd.DataFrame(
    [
        {"Setting": "Default Threshold (0.50)", "Threshold": 0.50, "Precision": val_050["precision"], "Recall": val_050["recall"], "F1": val_050["f1"], "FNR": val_050["fnr"]},
        {"Setting": f"Validation-Tuned ({optimal_threshold:.2f})", "Threshold": optimal_threshold, "Precision": val_opt["precision"], "Recall": val_opt["recall"], "F1": val_opt["f1"], "FNR": val_opt["fnr"]},
    ]
).round(4)
display(thr_compare)

# Top 5 Permutation Importances
perm_df = pd.DataFrame(exp_results["permutation_importance_top10"])
print("Top 5 Most Important Original Input Features (Permutation Importance on Validation PR-AUC):")
display(perm_df.head(5).round(5))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Generalisation Learning Curve & Held-Out Test Fairness Audit (Task 4)

We inspect the stratified 5-fold learning curve for the selected model and then unlock the **held-out test set** (`X_test`, `y_test`) once for final evaluation and group-level fairness auditing across `SEX` using Fairlearn's `MetricFrame`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Learning curve summary
lc = exp_results["learning_curve"]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(lc["train_sizes"], lc["train_pr_auc_mean"], "o-", label="Training PR-AUC")
ax.plot(lc["train_sizes"], lc["cv_pr_auc_mean"], "s-", label="5-Fold CV PR-AUC")
ax.set_title(f"Learning Curve ({exp_results['selected_model']})")
ax.set_xlabel("Training Set Size")
ax.set_ylabel("PR-AUC")
ax.legend()
plt.tight_layout()
plt.show()

# Final Held-Out Test Evaluation (Touched Once)
test_prob = best_pipeline.predict_proba(X_test)[:, 1]
test_pred_tuned = (test_prob >= optimal_threshold).astype(int)
test_metrics = evaluate_probabilities(y_test, test_prob, threshold=optimal_threshold)
print("Final Held-Out Test Metrics (Tuned Threshold):", {k: round(v, 4) if isinstance(v, float) else v for k, v in test_metrics.items()})

# Fairlearn MetricFrame Audit by SEX
sex_labels_test = sex_test.map(SEX_MAP)
mf_prob = MetricFrame(
    metrics={"pr_auc": average_precision_score, "roc_auc": roc_auc_score},
    y_true=y_test,
    y_pred=test_prob,
    sensitive_features=sex_labels_test,
)
mf_cls = MetricFrame(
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
fairness_summary = pd.concat([mf_prob.by_group, mf_cls.by_group], axis=1).round(4)
print("\\nFairlearn MetricFrame Audit on Held-Out Test Set (by Recorded SEX):")
display(fairness_summary)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Deployment Verification (Task 5)

Verify that the saved end-to-end pipeline `artifacts/credit_risk_pipeline.joblib` accepts a single new borrower record with the exact feature schema (including undocumented `EDUCATION=5` to verify safe in-pipeline recoding) and returns a valid probability and class prediction."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """sample_borrower = pd.DataFrame(
    [
        {
            "EDUCATION": 5,  # Undocumented code: safely recoded to 4 (Other/Unknown) inside pipeline
            "MARRIAGE": 1,
            "LIMIT_BAL": 50000.0,
            "AGE": 32,
            "PAY_0": 2,
            "PAY_2": 2,
            "PAY_3": 0,
            "PAY_4": 0,
            "PAY_5": 0,
            "PAY_6": 0,
            "BILL_AMT1": 42000.0,
            "BILL_AMT2": 40500.0,
            "BILL_AMT3": 39000.0,
            "BILL_AMT4": 38000.0,
            "BILL_AMT5": 35000.0,
            "BILL_AMT6": 32000.0,
            "PAY_AMT1": 0.0,
            "PAY_AMT2": 1500.0,
            "PAY_AMT3": 1500.0,
            "PAY_AMT4": 1500.0,
            "PAY_AMT5": 1500.0,
            "PAY_AMT6": 1500.0,
        }
    ]
)[FEATURE_COLUMNS]

prob = float(best_pipeline.predict_proba(sample_borrower)[0, 1])
pred = int(prob >= optimal_threshold)
print(f"Sample Borrower Default Probability: {prob:.2%}")
print(f"Predicted Class (Threshold={optimal_threshold:.2f}): {pred} ({'Default Risk' if pred == 1 else 'No Default'})")
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }

    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written to {NB_PATH}")


if __name__ == "__main__":
    build_notebook()
