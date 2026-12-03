"""
CS4232 Machine Learning End-of-Semester Examination (Track A: Credit Risk)
Streamlit Web Application: Credit Default Risk Decision-Support Tool
DataHarbor Analytics — Microfinance Credit Default Prediction

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Import schema and custom transformer module cleanly for pipeline deserialization
from src.preprocessing import CreditDataCleaner, FEATURE_COLUMNS  # noqa: F401

PROJECT_ROOT = Path(__file__).resolve().parent
PIPELINE_PATH = PROJECT_ROOT / "artifacts" / "credit_risk_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"

REPAYMENT_OPTIONS = {
    -2: "-2 — No consumption / balance",
    -1: "-1 — Paid duly (in full)",
    0: "0 — Revolving credit used (paid minimum)",
    1: "1 — Payment delayed 1 month",
    2: "2 — Payment delayed 2 months",
    3: "3 — Payment delayed 3 months",
    4: "4 — Payment delayed 4 months",
    5: "5 — Payment delayed 5 months",
    6: "6 — Payment delayed 6 months",
    7: "7 — Payment delayed 7 months",
    8: "8 — Payment delayed 8+ months",
}

EDUCATION_OPTIONS = {
    1: "Graduate School (1)",
    2: "University (2)",
    3: "High School (3)",
    4: "Other / Unknown (4)",
}

MARRIAGE_OPTIONS = {
    1: "Married (1)",
    2: "Single (2)",
    3: "Other / Unknown (3)",
}

st.set_page_config(
    page_title="Credit Default Risk Predictor | DataHarbor Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_model_and_metadata():
    """
    Load the fitted end-to-end scikit-learn pipeline and threshold metadata.
    Falls back to refitting the exact same pipeline if a cross-version
    scikit-learn pickle mismatch occurs in a hosted environment.
    """
    metadata = {}
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    if PIPELINE_PATH.exists():
        try:
            pipeline = joblib.load(PIPELINE_PATH)
            return pipeline, metadata
        except Exception:
            pass

    # Self-contained fallback: rebuild the exact selected Random Forest pipeline from CSV
    # (avoids importing plotting/fairlearn dependencies at web-app runtime)
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from src.preprocessing import (
        CATEGORICAL_FEATURES,
        NUMERICAL_FEATURES,
        RANDOM_STATE,
        TARGET_COL,
    )

    data_path = PROJECT_ROOT / "data" / "raw" / "credit_default.csv"
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].astype(int).copy()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERICAL_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        steps=[
            ("cleaner", CreditDataCleaner()),
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=350,
                    max_depth=16,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline, metadata


def main() -> None:
    st.title("Credit Default Risk Prediction System")
    st.caption(
        "DataHarbor Analytics | CS4232 Machine Learning (Track A: Credit Risk) | "
        "Decision-Support Prototype for Microfinance Loan Officers"
    )

    try:
        pipeline, metadata = load_model_and_metadata()
    except Exception as exc:
        st.error(f"Failed to load saved model pipeline: {exc}")
        st.stop()

    optimal_threshold = float(metadata.get("optimal_threshold", 0.50))
    selected_model = metadata.get("selected_model", "Ensemble Classifier")

    # Sidebar: System overview & responsible AI disclaimer
    with st.sidebar:
        st.header("Model Overview")
        st.markdown(
            f"""
            - **Selected Algorithm:** `{selected_model}`
            - **Primary Metric:** PR-AUC (`average_precision_score`)
            - **Validation-Tuned Threshold:** `{optimal_threshold:.2f}`
            - **Protected Attribute Handling:** `SEX` is excluded from model inputs and audited separately with Fairlearn.
            """
        )
        if "test_pr_auc" in metadata:
            st.metric("Held-Out Test PR-AUC", f"{metadata['test_pr_auc']:.4f}")
            st.metric("Held-Out Test ROC-AUC", f"{metadata['test_roc_auc']:.4f}")

        st.divider()
        st.subheader("System Limitations")
        st.markdown(
            """
            1. **Dataset Domain Shift:** Trained on the UCI Default of Credit Card Clients dataset (Taiwan, 2005; NT dollars). Local calibration on Ghanaian microfinance data is required before production use.
            2. **Correlation vs. Causation:** Feature contributions reflect statistical associations, not causal proof of borrower default.
            3. **Fairness Monitoring:** Removing `SEX` does not guarantee fairness because correlated features can act as proxies. Ongoing group-level auditing is required.
            """
        )
        st.warning(
            "**Responsible-Use Disclaimer:** This tool is strictly for **early risk identification and loan-officer decision support**. "
            "It must **not** be used as an automated credit-denial system. All high-risk flags should trigger supportive human review "
            "(e.g., repayment reminders or restructuring discussions)."
        )

    st.markdown(
        "Enter a borrower's credit profile, 6-month repayment history, bill statements, and previous payments below "
        "to estimate the probability of default on the next monthly payment."
    )

    # Input Form
    with st.form("borrower_form"):
        st.subheader("1. Borrower Profile & Credit Limit")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            limit_bal = st.number_input(
                "Credit Limit (LIMIT_BAL)",
                min_value=1000,
                max_value=2000000,
                value=120000,
                step=5000,
                help="Total given credit limit (NT dollars in UCI dataset).",
            )
        with col2:
            age = st.number_input(
                "Age (Years)",
                min_value=18,
                max_value=100,
                value=34,
                step=1,
            )
        with col3:
            education = st.selectbox(
                "Education Level",
                options=list(EDUCATION_OPTIONS.keys()),
                index=1,
                format_func=lambda x: EDUCATION_OPTIONS[x],
            )
        with col4:
            marriage = st.selectbox(
                "Marital Status",
                options=list(MARRIAGE_OPTIONS.keys()),
                index=1,
                format_func=lambda x: MARRIAGE_OPTIONS[x],
            )

        st.subheader("2. Historical Repayment Status (Past 6 Months)")
        st.caption(
            "PAY_0 is the most recent month (September); PAY_2 through PAY_6 cover August back to April "
            "(note: the UCI schema omits PAY_1)."
        )
        pay_cols = st.columns(6)
        pay_names = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
        pay_labels = [
            "PAY_0 (Month -1)",
            "PAY_2 (Month -2)",
            "PAY_3 (Month -3)",
            "PAY_4 (Month -4)",
            "PAY_5 (Month -5)",
            "PAY_6 (Month -6)",
        ]
        pay_values = {}
        for col_ui, name, label in zip(pay_cols, pay_names, pay_labels):
            with col_ui:
                pay_values[name] = st.selectbox(
                    label,
                    options=list(REPAYMENT_OPTIONS.keys()),
                    index=2,  # Default: 0 (revolving credit)
                    format_func=lambda x: REPAYMENT_OPTIONS[x],
                    key=name,
                )

        st.subheader("3. Monthly Bill Statement Amounts (BILL_AMT1 – BILL_AMT6)")
        bill_cols = st.columns(6)
        bill_values = {}
        for i, col_ui in enumerate(bill_cols, start=1):
            name = f"BILL_AMT{i}"
            with col_ui:
                bill_values[name] = st.number_input(
                    f"Bill M-{i}",
                    min_value=-500000,
                    max_value=2000000,
                    value=25000,
                    step=1000,
                    key=name,
                )

        st.subheader("4. Previous Monthly Payment Amounts (PAY_AMT1 – PAY_AMT6)")
        pay_amt_cols = st.columns(6)
        pay_amt_values = {}
        for i, col_ui in enumerate(pay_amt_cols, start=1):
            name = f"PAY_AMT{i}"
            with col_ui:
                pay_amt_values[name] = st.number_input(
                    f"Paid M-{i}",
                    min_value=0,
                    max_value=2000000,
                    value=2500,
                    step=500,
                    key=name,
                )

        submitted = st.form_submit_button("Predict Default Risk", type="primary", use_container_width=True)

    if submitted:
        # Build single-row DataFrame matching the exact training schema
        input_record = {
            "EDUCATION": int(education),
            "MARRIAGE": int(marriage),
            "LIMIT_BAL": float(limit_bal),
            "AGE": int(age),
            **{k: int(v) for k, v in pay_values.items()},
            **{k: float(v) for k, v in bill_values.items()},
            **{k: float(v) for k, v in pay_amt_values.items()},
        }
        input_df = pd.DataFrame([input_record])[FEATURE_COLUMNS]

        # Predict probability through the saved end-to-end fitted pipeline
        default_prob = float(pipeline.predict_proba(input_df)[0, 1])
        predicted_class = int(default_prob >= optimal_threshold)

        st.divider()
        st.subheader("Prediction Result")

        res_col1, res_col2, res_col3 = st.columns(3)
        with res_col1:
            st.metric("Estimated Probability of Default", f"{default_prob:.2%}")
        with res_col2:
            label_text = "Default Risk (Class 1)" if predicted_class == 1 else "No Default Expected (Class 0)"
            st.metric("Predicted Class", label_text)
        with res_col3:
            st.metric("Active Decision Threshold", f"{optimal_threshold:.2f}")

        st.progress(min(max(default_prob, 0.0), 1.0))

        if predicted_class == 1:
            st.error(
                f"**High Default Risk Flagged (Probability = {default_prob:.2%} >= {optimal_threshold:.2f}):** "
                "Recommended action — schedule proactive loan-officer outreach, review recent repayment delays, "
                "and evaluate early repayment support or restructuring options."
            )
        else:
            st.success(
                f"**Lower Default Risk (Probability = {default_prob:.2%} < {optimal_threshold:.2f}):** "
                "Standard repayment monitoring applies. Continue routine account follow-up."
            )

        with st.expander("View Submitted Feature Payload (Exact Model Schema)"):
            st.dataframe(input_df, use_container_width=True)


if __name__ == "__main__":
    main()
