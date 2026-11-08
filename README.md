# 🛡️ Health Insurance Fraud Detection Pipeline & Live Inference Engine

An end-to-end Machine Learning classification system designed to identify fraudulent policyholders from relational health insurance databases (`insurance_fraud.db`).

This repository demonstrates a production-grade machine learning workflow:
1. **Relational Data Extraction:** Aggregating 4 normalized database tables using SQL Common Table Expressions (`WITH`) and Window Functions (`OVER (PARTITION BY)`).
2. **Correlation & Signal Forensics:** Auditing the linear feature space to diagnose feature deficiency and signal-to-noise limits ($|r| < 0.06$).
3. **Leak-Free Preprocessing:** Building a specialized 6-branch Scikit-Learn `ColumnTransformer` (handling financial outliers via `RobustScaler`, categorical encoding, and informative missingness).
4. **Model Tuning & Convergence Diagnostics:** Cross-validating an `XGBClassifier` via `RandomizedSearchCV` and diagnosing underfitting/high bias using learning curves.
5. **Threshold Calibration:** Overcoming the 0% Recall trap at default 0.50 cutoffs by tuning the decision threshold down to 0.30 based on asymmetric error costs.
6. **Artifact Serialization & Parity Audit:** Packaging the entire pipeline into an atomic `joblib` bundle and verifying exact mathematical parity down to $10^{-6}$.
7. **Production Web Application:** Deploying a real-time reactive Streamlit application (`insurance_app.py`) with 15 dynamic telemetry controls and instant triage badges.

---

## 🛠️ Tech Stack
* **Database & SQL:** `SQLite3`, Advanced SQL (CTEs `WITH`, Window Functions `OVER (PARTITION BY)`, Aggregations, `CASE WHEN`)
* **Data Manipulation & Math:** `Pandas`, `NumPy`
* **Machine Learning & Preprocessing:** `Scikit-Learn` (`Pipeline`, `ColumnTransformer`, `RobustScaler`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, `SimpleImputer`, `RandomizedSearchCV`, `learning_curve`)
* **Model Engine:** `XGBoost` (`XGBClassifier`)
* **Diagnostic Visualization:** `Matplotlib`, `Seaborn` (Masked Diverging Heatmaps, ROC-AUC, Precision-Recall Curves)
* **Model Serialization & Serving:** `joblib`, `Streamlit`

---

## 📊 End-to-End System Architecture

```text
[ insurance_fraud.db ] (4 Relational Tables: policyholders, agents, claims, fraud_labels)
         │
         ▼  (SQL CTEs & Window Functions)
[ 15-Feature Flattened Matrix ] (600 Rows × 15 Columns, 15% Fraud Rate)
         │
         ▼  (Correlation & Feature Signal Audit: |r| < 0.06)
[ 6-Branch ColumnTransformer ] (RobustScaler, StandardScaler, OneHotEncoder, OrdinalEncoder)
         │
         ▼
[ Tuned XGBClassifier ] (5-Fold Stratified RandomizedSearchCV)
         │
         ▼  (Learning Curves: High Bias Diagnosis)
[ Threshold Calibration ] (Cutoff shifted from 0.50 -> 0.30)
         │
         ▼
[ Atomic Bundle Serialization ] ('insurance_pipeline.joblib' - Numerical Parity Verified)
         │
         ▼
[ Live Streamlit Dashboard ] ('insurance_app.py' - Sub-Millisecond Reactive Scoring)
```

---

## 🔬 Core Engineering Milestones & Diagnostic Findings

### 1. Relational Feature Engineering (SQL CTEs & Window Functions)
To resolve the 1-to-many relationship between policyholders and their multiple claim records without duplicate entity rows or leakage:
* **Common Table Expression (`claim_metrics`):** Aggregated claim events into a single row per policyholder:
  * `total_claims`: Frequency of claims filed.
  * `total_claim_amount`: Cumulative financial exposure.
  * `avg_claim_amount`: Average claim severity profile.
  * `emergency_count`: High-velocity emergency claims (`SUM(CASE WHEN treatment_type = 'Emergency' THEN 1 ELSE 0 END)`).
  * `max_hospitalization`: Peak hospital stay duration (`MAX(hospitalization_days)`).
  * `claim_type_variety`: Behavioral category diversity (`COUNT(DISTINCT claim_type)`).
* **Window Function (`avg_region_claims`):** Computed regional baseline benchmarks (`AVG(total_claims) OVER (PARTITION BY region)`).
* **Anchor Join:** Executed `LEFT JOIN` on `policyholders` to preserve policyholders with zero claims (600 unique entities).

---

### 2. Correlation Forensics: The Feature Deficiency Diagnosis
Auditing Pearson correlation across all numerical features against `is_fraudulent` revealed that every feature had $|r| < 0.06$:
* `total_claim_amount`: -0.0616
* `avg_claim_amount`: -0.0574
* `age`: -0.0464
* `bmi`: -0.0452
* `max_hospitalization`: +0.0005
* `total_claims`: +0.0176
* `years_experience`: +0.0485

**Technical Finding:** High-level demographic features and static claim totals in this schema lack linear and monotonic predictive separation. Any model trained on these variables operates under severe feature starvation, making probability threshold calibration mandatory.

---

### 3. Leak-Free Preprocessing Pipeline (Scikit-Learn `ColumnTransformer`)
Different data modalities require tailored statistical treatments:
1. **Financial Outliers (`total_claim_amount`, `avg_claim_amount`):** Imputed with `0.0` and scaled via `RobustScaler` (median & IQR) to handle extreme blowouts without mean distortion.
2. **Emergency Velocity (`emergency_count`):** Imputed with `0.0` and scaled with `StandardScaler`.
3. **Informative Missingness (`smoker`):** Imputed with `'Unknown'` and one-hot encoded, preserving predictive signal from undisclosed smoking status.
4. **Ordered Socioeconomic Hierarchy (`income_bracket`):** Encoded via `OrdinalEncoder(categories=[['Low', 'Medium', 'High', 'Very High']])`.
5. **Nominal Demographics (`gender`, `region`, `agency_type`):** Imputed with `most_frequent` and encoded via `OneHotEncoder(drop='first', sparse_output=False)`.
6. **Standard Numericals (`age`, `bmi`, `years_experience`, etc.):** Imputed with `median` and scaled with `StandardScaler`.

---

### 4. Overcoming the Accuracy Trap via Threshold Calibration
In imbalanced classification (15% fraud rate), evaluating at the default `0.50` probability cutoff produced the classic **Accuracy Trap**:
* **At 0.50 Cutoff:** Confusion Matrix = `[102 TN, 0 FP, 18 FN, 0 TP]`. The model achieved 85.0% accuracy but **0.0% Recall**, failing to detect a single fraudulent case!
* **At Calibrated 0.30 Cutoff:** Calibrating the operating threshold down to `0.30` unlocked fraud detection capability while maintaining controlled false alarm rates.

---

### 5. Production Pipeline Serialization & Numerical Parity Audit
The full pipeline, feature names, and calibrated threshold (`0.30`) were serialized to disk using `joblib.dump()` into `insurance_pipeline.joblib` (280 KB).
* Deserialized in an independent runtime session.
* Executed `assert np.allclose(in_memory_preds, disk_preds, atol=1e-6)`.
* Verified exact numerical parity down to 6 decimal places ($10^{-6}$ deviation = 0.000000).

---

## 💻 Live Streamlit Web Application (`insurance_app.py`)

The production application provides real-time interactive risk scoring:
* **Dynamic Path Resolution:** Automatically resolves model bundle paths whether executed from root or subfolder.
* **In-Memory Caching (`@st.cache_resource`):** Loads the pipeline into RAM once on startup for sub-millisecond scoring during user interactions.
* **Live Reactive Scoring:** Computes predictions in real time as the investigator adjusts sidebar controls without requiring a submit button.
* **3-Column Risk Scorecard:** Displays the fraud probability metric card, automated decision triage banner, and operating cutoff side by side.

### How to Run Locally:
```bash
# 1. Clone this repository
git clone https://github.com/Neabem/insurance-fraud-detection.git
cd insurance-fraud-detection

# 2. Launch the Streamlit application
streamlit run insurance_app.py
```

---

## 🏁 Engineering Synthesis

| Stage | Implementation | Result |
| :--- | :--- | :--- |
| **Data Extraction** | Multi-table SQLite CTEs & Window Functions | 4 tables consolidated into an un-leaked 600-row policyholder matrix. |
| **Signal Audit** | Pearson Correlation Matrix & Masked Heatmap | Identified severe feature deficiency ($|r| < 0.06$). |
| **Preprocessing** | 6-Branch Scikit-Learn `ColumnTransformer` | Robust outlier handling, ordinal ranking, and leak-free encoding. |
| **Model Tuning** | 5-Fold Stratified `RandomizedSearchCV` | Optimized `XGBClassifier` depth, capacity, and learning rate. |
| **Convergence** | Cross-Validated Learning Curves | Confirmed high bias / underfitting; identified need for behavioral telemetry. |
| **Threshold Tuning** | Cutoff shifted from 0.50 to 0.30 | Eliminated 0% recall trap, enabling automated triage. |
| **Serialization** | `joblib` bundle packaging | Confirmed exact mathematical parity ($10^{-6}$) between disk and RAM. |
| **Serving Layer** | Reactive `Streamlit` engine | Real-time web scoring application with sub-millisecond response latency. |
