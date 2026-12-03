# Credit Default Prediction Using Ensemble Machine Learning Techniques

**Course:** CS4232 – Machine Learning (End of First Semester Examination, 2026/2027)  
**Institution:** Academic City University — Faculty of Computational Sciences and Informatics  
**Track:** Track A – Credit Risk (FinTech)  
**Client Scenario:** DataHarbor Analytics (Accra) — Microfinance Early Default Risk Identification  

---

## 1. Project Overview

This repository implements an end-to-end, reproducible supervised binary classification system predicting whether a borrower will default on their next monthly repayment (`default.payment.next.month`: `0` = No Default, `1` = Default) using the **UCI Default of Credit Card Clients Dataset** (30,000 records).

Key engineering and academic highlights:
- **Primary Evaluation Metric:** PR-AUC (`average_precision_score`), selected to reflect the ~22.12% class imbalance and asymmetric business costs of missed defaults (false negatives) vs. unnecessary follow-up interventions (false positives).
- **Leakage-Free Preprocessing Pipeline:** Custom domain cleaner (`CreditDataCleaner` recoding undocumented `EDUCATION` codes `{0, 5, 6}` to `4` and `MARRIAGE` code `{0}` to `3`), `SimpleImputer`, `StandardScaler` (for Logistic Regression only), and `OneHotEncoder(handle_unknown="ignore")` encapsulated inside a scikit-learn `Pipeline` and `ColumnTransformer`.
- **Stratified 70/15/15 Split & 5-Fold Stratified CV:** Hyperparameter tuning (`GridSearchCV` optimizing `average_precision`) uses training data only; model selection and decision-threshold tuning use validation data only; the held-out test set is evaluated once at the end.
- **Three Core Models:** Logistic Regression (baseline), Random Forest Classifier (bagging ensemble), and Gradient Boosting Classifier (boosting ensemble).
- **Class Imbalance & Interpretability:** Decision-threshold tuning on validation probabilities and permutation importance through the fitted pipeline.
- **Generalisation & Fairness:** 5-fold cross-validated learning curve and group-level fairness auditing across `SEX` (excluded from model inputs) on the held-out test set using Fairlearn's `MetricFrame`.
- **Deployment:** Interactive Streamlit web application (`app.py`) loading the saved fitted end-to-end pipeline (`artifacts/credit_risk_pipeline.joblib`).

---

## 2. Project Directory Structure

```text
.
├── data/
│   └── raw/
│       └── credit_default.csv              # Converted from UCI Excel dataset
├── notebooks/
│   └── credit_risk_analysis.ipynb          # Reproducible end-to-end analysis notebook
├── src/
│   ├── __init__.py
│   ├── train_model.py                      # Reusable pipeline, training, tuning & auditing
│   ├── build_notebook.py                   # Programmatic notebook builder
│   └── build_report_pdf.py                 # ReportLab Markdown-to-PDF exporter
├── artifacts/
│   ├── credit_risk_pipeline.joblib         # Saved fitted end-to-end scikit-learn Pipeline
│   ├── model_metadata.json                 # Selected model, optimal threshold & schema
│   └── experiment_results.json             # Verified experimental metrics
├── reports/
│   ├── figures/                            # Publication-quality charts (PNG)
│   ├── report.md                           # Full academic report source (Markdown)
│   └── report.pdf                          # Compiled academic report (PDF)
├── app.py                                  # Streamlit web application
├── requirements.txt                        # Python dependencies
├── README.md                               # Setup, execution & deployment guide
└── .gitignore
```

---

## 3. Local Setup & Reproduction

### Step 1: Create and Activate a Virtual Environment (Recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 3: Train Models, Tune Hyperparameters, Run Audits & Save Pipeline

```powershell
python -m src.train_model
```

This command runs the complete workflow with `random_state=42`, generates all figures in `reports/figures/`, saves the fitted pipeline to `artifacts/credit_risk_pipeline.joblib`, and writes verified metrics to `artifacts/experiment_results.json`.

### Step 4: Run the Jupyter Notebook

```powershell
jupyter notebook notebooks/credit_risk_analysis.ipynb
```

Or execute non-interactively from a fresh kernel:

```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/credit_risk_analysis.ipynb
```

### Step 5: Launch the Streamlit Web Application Locally

```powershell
streamlit run app.py
```

Open the displayed local URL (typically `http://localhost:8501`) in your browser.

---

## 4. Deploying to Streamlit Community Cloud (Via GitHub)

1. **Initialize a Git repository and push to GitHub** (ensure `artifacts/credit_risk_pipeline.joblib`, `artifacts/model_metadata.json`, `app.py`, `src/train_model.py`, and `requirements.txt` are committed):
   ```powershell
   git init
   git add .
   git commit -m "Complete CS4232 Track A Credit Default Prediction project"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```
2. Visit [https://share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy!** Streamlit Community Cloud will install `requirements.txt` and publish your live public URL.
5. Copy the live URL into your final examination submission email to `peter.yamak@acity.edu.gh`.

---

## 5. Responsible-Use Disclaimer

This system is an academic prototype intended solely for **early risk identification and loan-officer decision support**. It must not be used for automated loan denial. Because the UCI dataset originates from Taiwanese credit card clients (2005), local Ghanaian microfinance calibration and continuous fairness monitoring are mandatory prior to any real-world deployment.
