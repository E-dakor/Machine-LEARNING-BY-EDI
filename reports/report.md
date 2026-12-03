# CREDIT DEFAULT PREDICTION USING ENSEMBLE MACHINE LEARNING TECHNIQUES

**ACADEMIC CITY UNIVERSITY**  
**FACULTY OF COMPUTATIONAL SCIENCES AND INFORMATICS**  
**END OF FIRST SEMESTER EXAMINATION – 2026/2027**  
**Course:** CS4232 – Machine Learning (3 Credit Hours)  
**Lecturer:** Dr. Peter Yamak  
**Project Track:** Track A – Credit Risk (FinTech)  
**Client Scenario:** DataHarbor Analytics (Accra) — Microfinance Credit Default Prediction  

---

**Student Name:** `[Enter Your Full Name]`  
**Student Index / Roll No:** `[Enter Your Index Number]`  
**Date of Submission:** `[Enter Submission Date]`  
**Deployed Web Application URL:** `[Enter Your Streamlit Community Cloud URL After Deployment]`  
**Code Repository URL:** `[Enter Your GitHub Repository URL]`

<!-- PAGEBREAK -->

## Abstract

Microfinance institutions face acute financial losses when borrowers default on scheduled repayments, yet overly restrictive lending policies can exclude creditworthy clients and erode customer trust. Engaged by an Accra-based microfinance client through DataHarbor Analytics, this project develops and evaluates an end-to-end supervised binary classification system to predict next-month credit default using the UCI Default of Credit Card Clients dataset (30,000 borrower records; 22.12% default prevalence). To reflect class imbalance and asymmetric business costs, Precision-Recall Area Under the Curve (PR-AUC, `average_precision_score`) is adopted consistently as the primary evaluation metric across model development, hyperparameter tuning, model selection, and fairness auditing.

A leakage-free scikit-learn `Pipeline` and `ColumnTransformer` architecture encapsulates domain-specific cleaning (recoding undocumented `EDUCATION` codes `{0, 5, 6}` and `MARRIAGE` code `{0}`), median/mode imputation, feature scaling (`StandardScaler` for Logistic Regression only), and safe one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`). Using a stratified 70/15/15 train/validation/test split (`21,000 / 4,500 / 4,500`) and 5-fold stratified `GridSearchCV`, three models are compared: Logistic Regression (baseline; validation PR-AUC = `0.5035`), Random Forest (bagging; 5-fold CV PR-AUC = `0.5590`, validation PR-AUC = `0.5489`), and Gradient Boosting (boosting; 5-fold CV PR-AUC = `0.5640`, validation PR-AUC = `0.5462`). Random Forest is selected by the pre-specified validation PR-AUC criterion and generalizes cleanly to the held-out test set (test PR-AUC = `0.5543`, test ROC-AUC = `0.7796`).

To address the 22.12% class imbalance, decision-threshold tuning on validation probabilities lowers the operating cutoff from `0.50` to `0.27`, lifting validation recall from `34.77%` to `57.29%` (test recall = `58.94%`, test precision = `50.39%`, test F1 = `0.5433`). Permutation importance identifies recent repayment status (`PAY_0`, `PAY_2`), recent statement balance (`BILL_AMT1`), credit limit (`LIMIT_BAL`), and historical payment amount (`PAY_AMT3`) as the five most influential predictors. A Fairlearn `MetricFrame` audit on the held-out test set across recorded `SEX` (excluded from model inputs) reveals residual disparities (PR-AUC `0.5621` Female vs. `0.5496` Male; False Negative Rate `39.05%` Female vs. `43.53%` Male), confirming that removing a sensitive attribute does not guarantee fairness. Finally, the fitted pipeline is serialized with `joblib` and deployed as an interactive Streamlit decision-support web application.

---

## 1. Introduction and Business Problem

DataHarbor Analytics, an Accra-based data science consulting firm, has been commissioned by a fast-growing microfinance institution to build an early-warning credit risk system. The institution's loan officers currently lack a data-driven mechanism to prioritize which active borrowers are most likely to miss their upcoming monthly repayment. Identifying elevated default risk *before* a missed payment occurs enables proactive, supportive interventions—such as SMS repayment reminders, financial counseling, or temporary loan restructuring—rather than reactive debt collection or write-offs.

This report delivers a unified end-to-end solution aligned with all five examination tasks: framing the learning problem and primary metric (Task 1), building a reproducible leakage-free preprocessing pipeline (Task 2), developing, tuning, and interpreting baseline and ensemble models (Task 3), auditing generalization and algorithmic fairness (Task 4), and deploying a live Streamlit web application (Task 5).

---

## 2. Task 1: Problem Framing and Learning Design (8 Marks)

### 2.1 Supervised Binary Classification Formulation

This engagement is formulated as a **supervised binary classification** problem because historical borrower records include a known binary outcome label (`default.payment.next.month`), where:

- `0` = Borrower did **not** default on the next monthly payment (negative class; 23,364 clients, `77.88%`).
- `1` = Borrower **defaulted** on the next monthly payment (positive class; 6,636 clients, `22.12%`).

A supervised algorithm learns a mapping **f(x) -> [0, 1]** from historical borrower attributes **x** to an estimated default probability **p_hat = P(Y = 1 | x)**, which is then converted into a binary risk alert **y_hat = 1 if p_hat >= t else 0** using an operating decision threshold **t**.

### 2.2 Dataset Schema Verification and Feature Meaning

Direct inspection of the UCI Default of Credit Card Clients Excel file (`default of credit card clients.xls`, converted to `data/raw/credit_default.csv`) confirms **30,000 records** and **25 columns**. Crucially, schema verification revealed two exact details:
1. The raw target header uses spaces (`default payment next month`), which was standardized to `default.payment.next.month` during CSV conversion to match the specification.
2. The six monthly repayment status columns are named `PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6`—there is **no `PAY_1` column** in the UCI dataset.

| Feature Group | Columns | Description |
| :--- | :--- | :--- |
| Identifier & Audit | `ID`, `SEX` | `ID` is dropped (non-predictive). `SEX` (`1`=Male, `2`=Female) is excluded from model inputs and retained strictly for Task 4 fairness auditing. |
| Borrower Demographics | `EDUCATION`, `MARRIAGE`, `AGE` | Education level (with undocumented codes `0, 5, 6`), marital status (with undocumented code `0`), and age in years (`21–79`). |
| Credit Capacity | `LIMIT_BAL` | Credit limit granted (NT dollars; range `10,000` to `1,000,000`). |
| Repayment History | `PAY_0, PAY_2..PAY_6` | Monthly repayment status from September (`PAY_0`) back to April (`PAY_6`): `-2` no consumption, `-1` paid duly, `0` revolving credit, `1..8` months delayed. |
| Bill Statements | `BILL_AMT1..BILL_AMT6` | Monthly bill statement balances (negative values represent credit/overpayments). |
| Previous Payments | `PAY_AMT1..PAY_AMT6` | Monthly amounts paid by the borrower across the prior 6 months. |

### 2.3 Business Objective and Client Questions

The business objective is to rank active borrowers by their probability of next-month default so loan officers can allocate limited outreach capacity to the highest-risk accounts. Specifically, the deployed model answers two actionable client questions:

1. **Prioritization Question:** *"Which active borrowers exceed our validated risk threshold (e.g., >27% estimated default probability) for next month and should receive immediate proactive loan-officer follow-up?"*
2. **Risk-Driver Question:** *"Which borrower financial behaviors (such as recent payment delays, bill balances, or credit limits) most strongly drive elevated default risk across our portfolio?"*

### 2.4 Primary Success Metric: PR-AUC (`average_precision_score`)

**PR-AUC** (implemented via scikit-learn's `average_precision_score`) is selected as the primary evaluation metric across model comparison, cross-validation tuning, and fairness auditing:

```text
PR-AUC = Sum_n [ (Recall_n - Recall_{n-1}) * Precision_n ]
```

where **Precision_n** and **Recall_n** denote precision and recall at the *n*-th probability threshold.

**Justification via Class Imbalance and Asymmetric Costs:**
- **False Negative (FN — Missed Defaulter):** The model predicts `0` (No Default), but the borrower actually defaults (`1`). The microfinance institution loses principal and interest, incurs recovery/collection costs, and misses the window for low-cost early intervention. **Cost: High.**
- **False Positive (FP — Unnecessary Alert):** The model predicts `1` (Default), but the borrower pays on time (`0`). A loan officer spends minor administrative time sending a courteous reminder or conducting a check-in call. **Cost: Low to Moderate** (provided outreach is supportive rather than punitive).
- **Why PR-AUC over Accuracy or ROC-AUC:** With `77.88%` non-defaulters, a trivial classifier predicting "no default" for everyone achieves `77.88%` accuracy while catching `0%` of defaults. Furthermore, ROC-AUC can appear overly optimistic under class imbalance because a large number of true negatives keeps the False Positive Rate artificially small. PR-AUC focuses exclusively on the minority default class, directly rewarding models that achieve high recall (catching true defaulters) without flooding loan officers with false alarms (maintaining precision). ROC-AUC, precision, recall, and F1-score are reported as supplementary metrics.

### 2.5 Learned Model vs. Hand-Written Rule-Based System

- **Advantage of a Learned Model:** Credit default rarely stems from a single threshold breach; it emerges from nonlinear interactions across repayment trends, bill-to-limit utilization, and payment consistency (e.g., a borrower with a single 1-month delay who still pays large installments has a very different risk profile from one with escalating balances and zero recent payments). A learned ensemble model automatically discovers these multivariate interactions from 30,000 historical cases and outputs calibrated probabilities for risk ranking.
- **When a Rule-Based System Is Preferable:** A hand-written rule-based system (e.g., *"flag any borrower more than 30 days overdue or exceeding 100% credit utilization"*) is preferable during **cold-start launches** where no labeled historical data exists, or for **strict regulatory compliance mandates** where deterministic, 100% transparent audit rules are legally required.

---

## 3. Task 2: Data Preparation and Pipeline Implementation (10 Marks)

### 3.1 Stratified Data Splitting and Test-Set Protection

The 30,000 records are partitioned into three mutually exclusive subsets using stratified random sampling (`random_state=42`):

| Split | Purpose | Rows | Share | Default Rate |
| :--- | :--- | :---: | :---: | :---: |
| **Training Set** | Model fitting and 5-fold stratified CV hyperparameter tuning | 21,000 | 70.0% | 22.12% |
| **Validation Set** | Model selection (LR vs. RF vs. GB) and decision-threshold tuning | 4,500 | 15.0% | 22.11% |
| **Held-Out Test Set** | Final unbiased performance evaluation and Fairlearn fairness audit | 4,500 | 15.0% | 22.13% |

**Why the Test Set Must Remain Untouched Until Final Evaluation:** Every modeling decision—comparing algorithms, tuning hyperparameters, or selecting a decision threshold—adapts to the data used to make that choice. If the test set is inspected during model development, performance estimates become optimistically biased because the chosen configuration has indirectly "memorized" quirks of the test set. Keeping the 4,500-row test set locked until all design choices are finalized guarantees an honest estimate of real-world generalization.

### 3.2 Preprocessing Pipeline (`Pipeline` and `ColumnTransformer`)

All preprocessing steps are encapsulated inside a scikit-learn `Pipeline` (`src/train_model.py`):

1. **Domain Cleaning (`CreditDataCleaner`):**
   - Verified `0` missing values and `0` exact duplicate rows (`ID` is unique). Although 35 rows share identical feature profiles across different IDs, they are retained because distinct borrowers can legitimately share identical demographic and zero-balance profiles. Negative bill balances (overpayments) are likewise preserved as valid financial states.
   - Undocumented `EDUCATION` codes `0` (14 rows), `5` (280 rows), and `6` (51 rows)—345 records total—are recoded into category `4` (`Other / Unknown`).
   - Undocumented `MARRIAGE` code `0` (54 rows) is recoded into category `3` (`Other / Unknown`).
2. **Feature Scaling (`StandardScaler`):**
   - Numerical features (`LIMIT_BAL`, `AGE`, `PAY_0..PAY_6`, `BILL_AMT1..6`, `PAY_AMT1..6`) pass through `SimpleImputer(strategy="median")` and, **for Logistic Regression**, `StandardScaler()`.
   - **Why scaling matters for Logistic Regression and SVMs, but not for Decision Trees:** Logistic Regression optimizes a gradient-based log-loss objective with L2 regularization (`lambda * ||w||^2`). Without scaling, features with large magnitudes (e.g., `LIMIT_BAL` up to `1,000,000`) dominate gradient steps and receive disproportionate regularization penalties relative to small-scale features (`PAY_0` in `[-2, 8]`). Similarly, Support Vector Machines (SVMs) maximize the geometric Euclidean margin between classes and compute dot products or RBF kernel distances (`exp(-gamma * ||x - x'||^2)`), which become heavily distorted when features are on vastly different numerical scales. Conversely, Decision Trees (and Random Forest / Gradient Boosting) split nodes using rank-order threshold inequalities (`x_j <= c`), which are strictly invariant to monotonic linear rescaling.
3. **Categorical Encoding (`OneHotEncoder`):**
   - Nominal categorical variables (`EDUCATION` after recoding `{0,5,6}->4`, and `MARRIAGE` after recoding `{0}->3`) pass through `SimpleImputer(strategy="most_frequent")` and `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. Setting `handle_unknown="ignore"` ensures that any unseen category encountered at deployment time is safely encoded as all zeros rather than crashing inference.

### 3.3 Preventing Data Leakage

**Data leakage** occurs when information from outside the training split—such as validation or test distributions—influences preprocessing parameters or model training. For example, fitting `StandardScaler` on the full 30,000-row dataset before splitting leaks the test set's mean and standard deviation into training features. Even more severely, applying an oversampler like SMOTE before splitting creates synthetic minority samples interpolated between training and test borrowers, producing near-duplicate records across splits and wildly over-optimistic evaluation scores.

By placing `CreditDataCleaner`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a scikit-learn `Pipeline`, `GridSearchCV` automatically calls `.fit_transform()` **only on each training fold** and `.transform()` **only on each validation fold**, eliminating preprocessing leakage by construction.

---

## 4. Exploratory Data Analysis

Exploratory analysis on `data/raw/credit_default.csv` reveals three key structural patterns that guide modeling:

![Figure 1: Target Variable Distribution showing 22.12% default class imbalance.](figures/eda_target_distribution.png)

1. **Class Imbalance (Figure 1):** Out of 30,000 borrowers, `6,636` (`22.12%`) defaulted while `23,364` (`77.88%`) did not, confirming why PR-AUC and threshold tuning are essential.

![Figure 2: Default rate by most recent repayment status (PAY_0) and credit limit density by outcome.](figures/eda_repayment_and_credit_limit.png)

2. **Strong Nonlinear Signal in Repayment Delays and Credit Limits (Figure 2):** Borrowers who paid duly (`PAY_0 = -1`) or used revolving credit without delay (`PAY_0 = 0`) default at rates below `17%`, whereas borrowers delayed by 2 months (`PAY_0 = 2`) default at `69.1%`, and those delayed 3+ months exceed `76%`. Furthermore, defaulters are heavily concentrated at lower credit limits (`LIMIT_BAL < 100,000`).

![Figure 3: Correlation matrix of selected numerical features and default target.](figures/eda_correlation_heatmap.png)

3. **Feature Correlations (Figure 3):** Recent repayment statuses (`PAY_0`, `PAY_2`, `PAY_3`) exhibit the strongest positive linear correlations with default (`r = 0.32`, `0.26`, `0.24`), while `LIMIT_BAL` correlates negatively (`r = -0.15`). Consecutive bill statements (`BILL_AMT1`, `BILL_AMT2`) are strongly collinear (`r = 0.95`), which tree-based ensembles handle gracefully.

---

## 5. Task 3: Model Development and Evaluation (30 Marks)

### 5.1 Baseline Model: Logistic Regression (Task 3A)

A regularized Logistic Regression pipeline (`C=1.0`, `max_iter=1000`, with `StandardScaler`) was trained on the 21,000-row training set and evaluated on the 4,500-row validation set at the standard `0.50` threshold:

- **Validation PR-AUC (Primary):** `0.5035` (5-fold CV PR-AUC: `0.5077`)
- **Validation ROC-AUC:** `0.7141`
- **Validation Precision @0.50:** `0.6945` | **Recall @0.50:** `0.2422` | **F1-Score @0.50:** `0.3592`
- **Validation Confusion Matrix:** `TN = 3,399`, `FP = 106`, `FN = 754`, `TP = 241`

![Figure 4: Logistic Regression validation confusion matrix and ROC curve.](figures/baseline_lr_confusion_matrix_roc.png)

Although Logistic Regression achieves respectable precision (`69.45%`) among the few accounts it flags, it misses `754` of `995` actual defaulters (`75.78%` False Negative Rate), reflecting both linear boundary limitations and the default `0.50` threshold under class imbalance.

### 5.2 Ensemble Models and 5-Fold Stratified Hyperparameter Tuning (Task 3B)

Both ensemble models were tuned on the training set using **5-fold stratified `GridSearchCV`** optimizing `scoring="average_precision"` (PR-AUC):

- **Random Forest Search Space:** `n_estimators` in `{200, 350}`, `max_depth` in `{8, 12, 16}`, `min_samples_leaf` in `{5, 10}`, `max_features="sqrt"`.
  - **Best Parameters:** `n_estimators=350`, `max_depth=16`, `min_samples_leaf=10`, `max_features="sqrt"`.
- **Gradient Boosting Search Space:** `n_estimators` in `{100, 200}`, `learning_rate` in `{0.05, 0.10}`, `max_depth` in `{3, 4}`, `subsample` in `{0.8, 1.0}`.
  - **Best Parameters:** `n_estimators=100`, `learning_rate=0.05`, `max_depth=4`, `subsample=1.0`.

| Model | 5-Fold CV PR-AUC | Train PR-AUC | Val PR-AUC (Primary) | Val ROC-AUC | Val Precision @0.50 | Val Recall @0.50 | Val F1 @0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.5077 | 0.5086 | 0.5035 | 0.7141 | 0.6945 | 0.2422 | 0.3592 |
| **Random Forest (Tuned Bagging)** | 0.5590 | 0.7620 | **0.5489** | 0.7742 | 0.6541 | 0.3477 | 0.4541 |
| **Gradient Boosting (Tuned Boosting)** | **0.5640** | 0.6157 | 0.5462 | **0.7768** | 0.6769 | 0.3538 | 0.4647 |

![Figure 5: Validation Precision-Recall curves (primary) and ROC curves (supplementary) across all three models.](figures/model_comparison_pr_roc_curves.png)

### 5.3 Theoretical Analysis: Bagging vs. Boosting (Task 3C)

- **Bootstrap Aggregating (Bagging) and Variance Reduction:** A single deep decision tree has low bias but very high variance—small perturbations in the training data yield dramatically different tree structures. Bagging draws *B* bootstrap samples (sampling with replacement) from the training set, fits an independent tree `h_b(x)` to each sample, and averages their probability predictions: `f_bag(x) = (1/B) * Sum_{b=1..B} h_b(x)`. If individual trees have variance `sigma^2` and pairwise correlation `rho`, the ensemble variance drops to `rho * sigma^2 + ((1 - rho) / B) * sigma^2`.
- **Random Forest and Random Feature Selection:** Standard bagged trees still correlate strongly because dominant predictors (like `PAY_0`) are chosen at the top of almost every tree. Random Forest decorrelates trees by restricting each split to a random subset of `m = floor(sqrt(p))` features (`max_features="sqrt"`), lowering pairwise correlation `rho` and reducing variance further without substantially increasing bias.
- **Boosting, Sequential Error Correction, and Bias Reduction:** Boosting trains shallow, high-bias "weak learners" (here `max_depth=4`) **sequentially**. At iteration *m*, Gradient Boosting fits a new tree `h_m(x)` to the negative gradient (pseudo-residuals) of the binary cross-entropy loss with respect to the current ensemble prediction `F_{m-1}(x)`, updating `F_m(x) = F_{m-1}(x) + eta * h_m(x)`, where `eta` is the learning rate (`0.05`). Because each tree directly targets the errors left behind by previous trees, boosting systematically reduces **bias**.

**Empirical Verdict on This Dataset:**
Both ensemble paradigms dramatically outperformed the linear Logistic Regression baseline (+0.0454 validation PR-AUC for Random Forest; +0.0427 for Gradient Boosting), demonstrating that nonlinear feature interactions are essential for credit default prediction. Comparing bagging vs. boosting directly:
- On **5-fold cross-validation**, Gradient Boosting slightly outperformed Random Forest (`0.5640` vs. `0.5590`, a `+0.0050` margin) with a substantially smaller train-to-CV gap (`0.6157` vs. `0.5640` compared to Random Forest's `0.7620` vs. `0.5590`), confirming boosting's strong bias reduction with controlled variance.
- On the **independent validation set**, however, **Random Forest** achieved the highest primary metric (**validation PR-AUC = `0.5489`** vs. Gradient Boosting's `0.5462`, a `+0.0027` edge). Following our pre-committed model-selection protocol (selecting strictly by validation PR-AUC without peeking at the test set), **Random Forest** is selected as the final deployed model, while noting that both ensemble methods perform within `0.003` PR-AUC of each other.

### 5.4 Class Imbalance Handling via Decision-Threshold Tuning (Task 3D)

Because default prevalence is `22.12%`, the default `0.50` probability cutoff is overly conservative for early risk detection. Using **validation probabilities only** (strictly excluding the test set), we swept decision thresholds from `0.10` to `0.90` in `0.01` increments and selected the F1-maximizing threshold **t* = 0.27**:

| Evaluation Setting (Random Forest) | Threshold | Precision | Recall | F1-Score | False Negative Rate | True Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation — Default | 0.50 | 0.6541 | 0.3477 | 0.4541 | 0.6523 | 346 | 649 |
| **Validation — Tuned** | **0.27** | **0.5168** | **0.5729** | **0.5434** | **0.4271** | **570** | **425** |
| Held-Out Test — Default | 0.50 | 0.6623 | 0.3564 | 0.4634 | 0.6436 | 355 | 641 |
| **Held-Out Test — Tuned** | **0.27** | **0.5039** | **0.5894** | **0.5433** | **0.4106** | **587** | **409** |

![Figure 6: Validation precision, recall, and F1-score across decision thresholds.](figures/threshold_tuning_precision_recall.png)

**Precision–Recall Trade-Off Interpretation:** Lowering the threshold from `0.50` to `0.27` catches **224 additional true defaulters** in the validation set (`570` vs. `346`), cutting the False Negative Rate from `65.23%` down to `42.71%` (+22.52 percentage points in recall). The trade-off is a reduction in precision from `65.41%` to `51.68%` (more false positives requiring low-cost proactive outreach). For a microfinance institution where missed defaults are far costlier than courteous reminder calls, this shift delivers substantially higher operational value while still ensuring that more than half of all flagged borrowers truly represent default risk (over 2.3x the `22.12%` base rate).

### 5.5 Top 5 Feature Importances and Practical Meaning (Task 3D)

To avoid the high-cardinality bias of impurity-based feature importance and measure impact in terms of our primary metric, **permutation importance** (`n_repeats=10`, `scoring="average_precision"`) was computed through the fitted Random Forest pipeline on the validation set:

| Rank | Original Feature | Mean Validation PR-AUC Drop | Std. Dev. | Practical Meaning for Loan Officers |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `PAY_0` | **0.17171** | 0.00380 | **Most recent repayment status (Month -1):** By far the strongest warning indicator. A borrower already 1–2 months behind on their latest payment faces an immediate risk of rolling into next-month default. |
| **2** | `PAY_2` | **0.01690** | 0.00305 | **Repayment status two months prior (Month -2):** Distinguishes isolated one-off late payments from persistent multi-month delinquency patterns. |
| **3** | `BILL_AMT1` | **0.01128** | 0.00303 | **Most recent bill statement balance:** Captures current debt exposure; high recent balances relative to repayment capacity signal liquidity stress. |
| **4** | `LIMIT_BAL` | **0.01042** | 0.00133 | **Granted credit limit:** Reflects baseline financial capacity and historical creditworthiness; borrowers with lower credit limits show higher default rates in the portfolio. |
| **5** | `PAY_AMT3` | **0.00770** | 0.00236 | **Payment amount three months prior (Month -3):** Captures medium-term repayment discipline and cash-flow stability over the prior quarter. |

![Figure 7: Top 10 features by permutation importance (validation PR-AUC drop).](figures/permutation_importance_top10.png)

> **Methodological Caution:** Permutation importance measures **predictive association**, not **causation**. A low credit limit (`LIMIT_BAL`) does not *cause* a borrower to default; rather, it correlates with underlying income constraints and prior underwriting risk assessments.

---

## 6. Final Held-Out Test Set Performance

Unlocking the 4,500-row held-out test set **once** confirms that the selected Random Forest pipeline generalizes cleanly with zero performance degradation relative to validation:

- **Held-Out Test PR-AUC (Primary):** `0.5543` (Validation: `0.5489`)
- **Held-Out Test ROC-AUC:** `0.7796` (Validation: `0.7742`)
- **Held-Out Test @ Tuned Threshold (`0.27`):** Precision = `0.5039`, Recall = `0.5894`, F1 = `0.5433`, Confusion Matrix: `TN = 2,926`, `FP = 578`, `FN = 409`, `TP = 587`.

---

## 7. Task 4: Generalisation, Fairness and Responsible AI (7 Marks)

### 7.1 Generalisation, Bias–Variance Trade-Off, and Learning Curve (Task 4A)

**Interpreting the Hypothetical 99% Training vs. 78% Test Scenario:**
A 21-percentage-point drop between `99%` training performance and `78%` test performance is a textbook signature of **overfitting (high variance)**. Under the bias–variance decomposition, expected prediction error equals `Bias^2 + Variance + Irreducible Noise`. A model scoring `99%` on training data has extremely low bias—it has memorized training noise and idiosyncratic borrower patterns—but high variance, causing its decision boundary to fail on unseen borrowers (`78%`).

**Actual Learning Curve of Our Selected Random Forest:**

![Figure 8: Stratified 5-fold learning curve for the selected Random Forest model (PR-AUC).](figures/learning_curve_best_model.png)

Across training sizes from `2,520` to `16,800` observations (Figure 8):
- Training PR-AUC eases slightly from `0.7884` to `0.7664`.
- 5-fold CV PR-AUC rises steadily from `0.5412` to `0.5590`.
- Although our tuned Random Forest (`max_depth=16, min_samples_leaf=10`) generalizes well to the test set (`0.5543`), the remaining ~`0.207` gap between training PR-AUC (`0.7664`) and CV PR-AUC (`0.5590`) still indicates moderate variance typical of deep tree ensembles.

**Two Concrete Remedies Tailored to Random Forest:**
1. **Stronger Tree Regularization:** Further constrain individual tree complexity by lowering `max_depth` (e.g., to `8–12`), increasing `min_samples_leaf` (e.g., `15–25`), or applying minimal cost-complexity pruning (`ccp_alpha > 0`) to prevent leaves from memorizing noisy borrower subgroups.
2. **Feature Engineering & Additional Representative Data:** Because the CV curve is still gently rising toward `16,800` samples, collecting additional longitudinal borrower records (and engineering domain ratios such as bill-to-limit utilization `BILL_AMT1 / LIMIT_BAL` and payment-to-bill ratios) can shrink variance while improving signal quality.

### 7.2 Fairness Audit and Responsible AI (Task 4B)

To evaluate demographic fairness without directly encoding gender into lending scores, `SEX` (`1 = Male`, `2 = Female`) was **excluded** from the model's predictive features and retained solely for post-hoc auditing on the held-out test set (`n = 4,500`: `2,734` Female, `1,766` Male) using Fairlearn's `MetricFrame`:

| Recorded `SEX` Group | Test Count | Base Default Rate | PR-AUC (Primary) | ROC-AUC | Recall @0.27 | False Negative Rate @0.27 | False Positive Rate @0.27 | Precision @0.27 | Selection Rate @0.27 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Female (2)** | 2,734 | 20.04% | **0.5621** | 0.7963 | **0.6095** | **0.3905** | 0.1519 | 0.5015 | 0.2436 |
| **Male (1)** | 1,766 | 25.37% | **0.5496** | 0.7561 | **0.5647** | **0.4353** | 0.1866 | 0.5070 | 0.2826 |
| **Overall** | 4,500 | 22.13% | 0.5543 | 0.7796 | 0.5894 | 0.4106 | 0.1650 | 0.5039 | 0.2589 |
| **Absolute Disparity** | — | 5.32% | **0.0125** | 0.0402 | **0.0448** | **0.0448** | **0.0348** | 0.0055 | 0.0390 |

![Figure 9: Fairlearn MetricFrame held-out test fairness audit across recorded SEX groups.](figures/fairness_audit_by_sex.png)

**Analysis of Observed Disparities:**
- Even though `SEX` was removed from the feature matrix, measurable group gaps persist: PR-AUC is `1.25` percentage points higher for Female borrowers (`0.5621` vs. `0.5496`), Recall is `4.48` percentage points higher for Female borrowers (`60.95%` vs. `56.47%`), and consequently the **False Negative Rate is `4.48` percentage points higher for Male borrowers** (`43.53%` vs. `39.05%`). Simultaneously, Male non-defaulters experience a `3.48` percentage point higher False Positive Rate (`18.66%` vs. `15.19%`).
- **Why Removing `SEX` Does Not Guarantee Fairness ("Fairness Through Unawareness"):** Other input variables—such as `LIMIT_BAL`, `BILL_AMT1..6`, `EDUCATION`, `MARRIAGE`, and `AGE`—correlate with gender due to socioeconomic patterns and act as **statistical proxies**. In addition, because the two groups have different historical default base rates (`25.37%` Male vs. `20.04%` Female), mathematical impossibility theorems show that a model cannot simultaneously equalize precision, false positive rates, and false negative rates across groups with unequal base rates.

**Realistic Mitigation Strategies:**
1. **Supportive Intervention Design (Harm Reduction):** Ensure that a positive risk flag triggers *beneficial* outreach (friendly reminders, repayment restructuring) rather than punitive credit denial, reducing the harm of False Positive Rate gaps.
2. **Post-Processing Threshold Calibration & Continuous Monitoring:** Where legally permissible, evaluate Fairlearn's `ThresholdOptimizer` (e.g., targeting equalized odds or equal opportunity) on validation data, and establish quarterly fairness audits across gender, age, and regional branches once deployed on Ghanaian microfinance data.
3. **Human-in-the-Loop Governance:** Require loan officers to review contextual borrower circumstances before acting on model probabilities.

---

## 8. Task 5: Deployment and Showcase (5 Marks)

The fitted end-to-end Random Forest `Pipeline` (`CreditDataCleaner` -> `ColumnTransformer` -> `RandomForestClassifier`) is serialized to `artifacts/credit_risk_pipeline.joblib`, accompanied by `artifacts/model_metadata.json` storing the validated threshold (`0.27`) and exact 22-feature schema.

The interactive Streamlit web application (`app.py`) satisfies all deployment requirements:
- **Exact Schema & Input Validation:** Collects all 22 borrower attributes (credit limit, age, education, marriage, 6-month repayment statuses `PAY_0, PAY_2..PAY_6`, 6 monthly bill statements, and 6 previous payments) with bounded numeric inputs and explicit descriptive dropdown labels.
- **Identical Preprocessing:** Passes the validated DataFrame directly into the loaded `joblib` pipeline, guaranteeing identical recoding, imputation, and one-hot encoding between training and live inference.
- **Clear Output Presentation:** Displays the estimated default probability (as a percentage and visual progress bar), predicted risk class using the validation-tuned `0.27` threshold, and actionable loan-officer guidance.
- **Transparency & Responsible-Use Disclaimer:** Sidebar clearly documents the selected model, held-out test PR-AUC (`0.5543`), dataset domain-shift limitations, and an explicit warning that the application is strictly for human-in-the-loop decision support.
- **Automated Verification:** End-to-end headless testing with `streamlit.testing.v1.AppTest` confirmed clean rendering, pipeline loading, and form submission without exceptions.

**Deployment to Streamlit Community Cloud:** Push the repository (including `app.py`, `src/train_model.py`, `artifacts/credit_risk_pipeline.joblib`, `artifacts/model_metadata.json`, and `requirements.txt`) to GitHub, connect the repository at `https://share.streamlit.io`, select `app.py` as the entrypoint, and click **Deploy**.

---

## 9. Discussion and Limitations

1. **Geographic and Temporal Domain Shift:** The UCI dataset reflects Taiwanese credit card clients from 2005 (denominated in NT dollars). Borrower behavior, interest structures, and informal income cycles in Ghanaian microfinance differ materially; therefore, the model must be retrained and recalibrated on local historical loan data before live credit operations.
2. **Static Snapshot vs. Macroeconomic Shocks:** The dataset covers a 6-month window without macroeconomic indicators (e.g., inflation, exchange-rate volatility, or seasonal agricultural cash flows).
3. **Residual Variance & Calibration:** Random Forest exhibited a moderate train-to-CV PR-AUC gap (`0.7664` vs. `0.5590`); probability calibration (`CalibratedClassifierCV`) should be evaluated prior to using raw probabilities for expected-loss pricing.

---

## 10. Conclusion and Recommendations

This project delivered a complete, reproducible, and academically rigorous credit default prediction system for DataHarbor Analytics' microfinance client. Using PR-AUC consistently across all five examination tasks, both ensemble methods (Random Forest and Gradient Boosting) substantially outperformed the Logistic Regression baseline. Selecting Random Forest (`Validation PR-AUC = 0.5489`, `Held-Out Test PR-AUC = 0.5543`, `Test ROC-AUC = 0.7796`) and tuning the decision threshold on validation data (`0.27`) raised test recall to `58.94%` at `50.39%` precision—catching significantly more at-risk borrowers early.

**Recommendations for DataHarbor Analytics:**
1. Pilot the Streamlit tool in **shadow mode** alongside loan officers for one quarter using local Ghanaian borrower data to verify calibration and intervention ROI.
2. Focus proactive outreach on borrowers exhibiting recent repayment delays (`PAY_0 >= 1`, `PAY_2 >= 1`) combined with high current statement balances (`BILL_AMT1`).
3. Maintain quarterly Fairlearn `MetricFrame` audits across demographic groups and never automate loan rejections based solely on model scores.

---

## 11. References

1. Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 233–240.
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
6. Bird, S., Dudík, M., Edgar, R., Horn, B., Lutz, R., Milan, V., Sameki, M., Wallach, H., & Walker, K. (2020). Fairlearn: A toolkit for assessing and improving fairness in AI. *Microsoft Technical Report MSR-TR-2020-32*.

---

## 12. Appendix: Reproducibility & Artifact Inventory

- **Fixed Random Seed:** `RANDOM_STATE = 42` across stratified splitting, 5-fold CV, model training, and permutation importance.
- **Core Code & Artifacts:**
  - `data/raw/credit_default.csv` — Verified 30,000-row CSV converted from `default of credit card clients.xls`.
  - `src/train_model.py` — End-to-end preprocessing, tuning, evaluation, and fairness auditing script.
  - `notebooks/credit_risk_analysis.ipynb` — Executed Jupyter notebook reproducing Tasks 1–5 from a fresh kernel.
  - `artifacts/credit_risk_pipeline.joblib` — Serialized fitted Random Forest pipeline.
  - `artifacts/experiment_results.json` — Complete verified experimental metrics log.
  - `app.py` — Deployed-ready Streamlit web application.
