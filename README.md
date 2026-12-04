# Breast Cancer Cell Classification & Prediction Service

End-to-End Machine Learning · FastAPI Backend · Streamlit Interactive Dashboard

An end-to-end machine learning project that trains and compares multiple classification algorithms (**Logistic Regression**, **Random Forest**, and **Support Vector Machine**) on Fine Needle Aspirate (FNA) breast mass measurements to classify tumors as **benign** or **malignant**, persists the top-performing model (`best_breast_cancer_model.joblib`), and serves real-time predictions and visual diagnostics through a **FastAPI** REST service and an interactive **Streamlit** dashboard.

> **Headline finding.** Cell nucleus morphology features computed from digitized FNA images exhibit strong linear and non-linear separability between benign and malignant masses. On a stratified 20% hold-out test set, an RBF-kernel **Support Vector Machine (SVM)** achieves **97.37% accuracy** (100% precision and 93% recall on malignant cases), outperforming both Logistic Regression and Random Forest. This application is an educational and research prototype, not a clinical diagnostic tool.

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Data](#3-data)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Important implementation notes](#6-important-implementation-notes)
7. [Installation and running](#7-installation-and-running)
8. [FastAPI reference](#8-fastapi-reference)
9. [Streamlit dashboard](#9-streamlit-dashboard)
10. [Deployment options](#10-deployment-options)
11. [Limitations and next steps](#11-limitations-and-next-steps)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Project overview

**Question.** Can supervised machine learning models accurately classify breast tumors as benign or malignant from digitized cell nucleus measurements, and expose those predictions through both a low-latency API and an interpretable visual interface?

**Pipeline.**

FNA biopsy CSV (data (2).csv) ──> median imputation & scaling ──> candidate classifiers
│
best model selection (SVC) ◄────────────┘
│
▼
best_breast_cancer_model.joblib
│
FastAPI (/predict) ◄──┴──► Streamlit (radar profile UI)

## 3. Data

- **Source:** Breast Cancer Wisconsin (Diagnostic) dataset (`data (2).csv`), derived from digitized images of Fine Needle Aspirate (FNA) of breast masses.
- **Sample size:** **569** patient records (**357 benign**, **212 malignant**).
- **Target variable:** `diagnosis` — mapped to binary integers during training (`M` → `1` for malignant, `B` → `0` for benign).
- **Identifier:** `id` — unique patient/sample identifier (used for sample lookup in the Streamlit sidebar, excluded from model features).
- **Feature schema (30 numeric features):** Ten real-valued characteristics are computed for each cell nucleus across three summary statistics (`_mean`, `_se` standard error, and `_worst` / largest mean of the three largest values):
  1. `radius` (mean distances from center to points on the perimeter)
  2. `texture` (standard deviation of gray-scale values)
  3. `perimeter`
  4. `area`
  5. `smoothness` (local variation in radius lengths)
  6. `compactness` ($\text{perimeter}^2 / \text{area} - 1.0$)
  7. `concavity` (severity of concave portions of the contour)
  8. `concave points` (number of concave portions of the contour)
  9. `symmetry`
  10. `fractal_dimension` ("coastline approximation" $- 1$)

---

## 4. Methodology

### 4.1 Preprocessing & Leakage Control
- **Stratified Split:** The dataset is partitioned into **80% training (455 samples)** and **20% test (114 samples)** using `train_test_split(..., stratify=y, random_state=42)` to preserve the ~62.7% / 37.3% benign-to-malignant class ratio.
- **Pipeline Encapsulation:** All preprocessing steps (`SimpleImputer` and `StandardScaler`) are bundled inside `sklearn.pipeline.Pipeline` objects. Statistics (medians, feature means, and variances) are fitted strictly on `X_train` and applied to `X_test` without data leakage.

### 4.2 Candidate Models
Three classifiers are trained and benchmarked under identical splits:

| Model | Pipeline Steps | Key Hyperparameters |
|---|---|---|
| **Logistic Regression** | `SimpleImputer(median)` → `StandardScaler()` → `LogisticRegression` | `max_iter=1000`, `random_state=42` |
| **Random Forest** | `SimpleImputer(median)` → `RandomForestClassifier` | `n_estimators=200`, `random_state=42` |
| **Support Vector Machine** | `SimpleImputer(median)` → `StandardScaler()` → `SVC` | `kernel='rbf'`, `probability=True`, `random_state=42` |

### 4.3 Interactive Inference Feature Reduction
While the underlying model expects all 30 features (`_mean`, `_se`, `_worst`), both the FastAPI endpoints and Streamlit UI expose the **8 core mean features** (`radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, `compactness_mean`, `concavity_mean`, `symmetry_mean`) for usability. Any unspecified features are automatically populated using the dataset's median values.

### 4.4 Probability Estimation
Both `main.py` and `app.py` retrieve calibrated class probabilities via `model.predict_proba(input_df)`. If a future model lacks `predict_proba` but exposes `decision_function`, a logistic sigmoid fallback $\sigma(z) = \frac{1}{1 + e^{-z}}$ is applied.

---

## 5. Results

Out-of-sample evaluation metrics on the held-out test set ($n = 114$: 72 benign, 42 malignant):

### 5.1 Model Comparison

| Model | Test Accuracy | Malignant Precision | Malignant Recall | Malignant F1-Score | Benign F1-Score |
|---|---|---|---|---|---|
| **Support Vector Machine (RBF)** | **97.37%** | **1.00** | **0.93** | **0.96** | **0.98** |
| Logistic Regression | 96.49% | 0.97 | 0.93 | 0.95 | 0.97 |
| Random Forest | 96.49% | 1.00 | 0.90 | 0.95 | 0.97 |

### 5.2 Best Model Confusion Matrix (`support_vector_machine`)

| | Predicted Benign (`0`) | Predicted Malignant (`1`) |
|---|---|---|
| **Actual Benign (`0`)** | **72** (True Negatives) | **0** (False Positives) |
| **Actual Malignant (`1`)** | **3** (False Negatives) | **39** (True Positives) |

**Takeaways:** The RBF Support Vector Machine achieves zero false positives on the test set (100% precision for malignant predictions) and correctly identifies 39 out of 42 malignant cases, making it the selected model exported to `best_breast_cancer_model.joblib`.

---

## 6. Important implementation notes

1. **8-feature interactive inputs vs. 30-feature model schema:** When testing via Streamlit or FastAPI, only 8 `_mean` features are varied interactively while the remaining 22 features (`concave points_mean`, `fractal_dimension_mean`, and all `_se` / `_worst` features) stay fixed at their dataset medians. In clinical data, `_worst` features strongly correlate with `_mean` features; holding `_worst` at the global median can dampen extreme predictions when testing synthetic values.
2. **Radar chart scale differences in `app.py`:** `area_mean` ranges roughly from `143` to `2501`, whereas `smoothness_mean` ranges from `0.05` to `0.16`. Because the Plotly radar chart plots raw unnormalized values on a single radial axis, `area_mean` visually dominates the polygon radius.
3. **Port configuration in `main.py`:** Running `uvicorn main:app --reload` defaults to port `8000`, whereas running `python main.py` directly starts Uvicorn on port `8001` (`PORT` environment variable default).

---

## 7. Installation and running

**Requirements:** Python 3.10–3.12.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# Create and activate virtual environment
python -m venv .venv
# macOS/Linux:          source .venv/bin/activate
# Windows (cmd):        .venv\Scripts\activate.bat
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install fastapi uvicorn streamlit scikit-learn pandas numpy joblib plotly
(Tip: Run .venv\Scripts\python.exe -m pip freeze > requirements.txt to lock your exact environment versions.)
1. Train and export the model (optional if best_breast_cancer_model.joblib is already present):

bash
python breast_cancer_model.py

2. Run the FastAPI backend:
bash
uvicorn main:app --reload
# Interactive Swagger docs: http://127.0.0.1:8000/docs

3. Run the Streamlit dashboard (in a second activated terminal):
bash
streamlit run app.py
# Local dashboard URL: http://localhost:8501

8. FastAPI reference


Method	Endpoint	Description
GET
	/	Health check confirming the API is running
GET
	/features	Returns the 8 active input features, dataset median defaults for all features, and total sample count
POST
	/predict	Accepts a JSON body of feature values, returns predicted class, confidence, probabilities, and a serialized Plotly trend chart
GET
	/predict	Accepts feature values as URL query parameters (missing parameters default to dataset medians)


Example POST /predict Request

bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "radius_mean": 17.99,
    "texture_mean": 10.38,
    "perimeter_mean": 122.8,
    "area_mean": 1001.0,
    "smoothness_mean": 0.1184,
    "compactness_mean": 0.2776,
    "concavity_mean": 0.3001,
    "symmetry_mean": 0.2419
  }'

Example Response

json
{
  "prediction": "malignant",
  "confidence": 0.9812,
  "probabilities": {
    "benign": 0.0188,
    "malignant": 0.9812
  },
  "chart": "{\"data\":[...],\"layout\":{...}}"
}

Example GET /predict Request

bash
curl "http://127.0.0.1:8000/predict?radius_mean=11.42&texture_mean=14.36&area_mean=386.1"

9. Streamlit dashboard

• Sidebar Input Controls (app.py):
	• Example Sample Loader: Select any patient id from data (2).csv to auto-populate the sliders with real clinical measurements, or leave as None to start from dataset medians.
	• Interactive Feature Sliders: Adjust the 8 morphological mean features across their observed dataset min/max bounds in increments of 0.01.
• Prediction Metrics: Displays the predicted class (BENIGN or MALIGNANT), overall model confidence, and class-specific probability.
• Interactive Radar Chart: Overlays the Current input profile against the Typical benign and Typical malignant median profiles using Plotly Scatterpolar.

10. Deployment options

• Streamlit Community Cloud: Push the repository (including app.py, best_breast_cancer_model.joblib, data (2).csv, and requirements.txt) to GitHub and deploy directly with app.py as the entry point.
• FastAPI on Render, Railway, or Fly.io: Deploy using the start command:bash
uvicorn main:app --host 0.0.0.0 --port

11. Limitations and next steps

• Clinical & Dataset Scope: Trained on 569 samples from a single historical cohort (WDBC). It is not validated for clinical decision-making.
• Next Steps:
	• Feature Normalization on Radar Chart: Min-max normalize the 8 features to [0, 1] before plotting the Streamlit radar chart so smaller-scale features (smoothness_mean, concavity_mean) are clearly visible alongside area_mean.
• Input Validation with Pydantic: Replace payload: dict in main.py with a typed Pydantic BaseModel to provide automatic OpenAPI schema examples and 422 validation errors for negative or non-numeric inputs.
• Feature Selection / Retraining on 8 Features: Train a dedicated 8-feature model for the UI/API so predictions do not rely on median imputation for the remaining 22 _se and _worst columns.
• Automated Testing: Add pytest unit tests for API endpoints and model inference pipelines.

12. Troubleshooting


Problem	Fix
InconsistentVersionWarning: Trying to unpickle estimator ...	Re-run python breast_cancer_model.py inside your active .venv to overwrite best_breast_cancer_model.joblib with your current scikit-learn version
FileNotFoundError: The trained model file was not found	Run python breast_cancer_model.py first to generate best_breast_cancer_model.joblib
uvicorn uses global Python instead of .venv	Activate .venv first (.venv\Scripts\activate.bat on Windows cmd) or run .venv\Scripts\python.exe -m uvicorn main:app --reload
ERR_ADDRESS_INVALID in browser	Open http://127.0.0 or http://localhost:8000/docs, not 0.0.0.0


Disclaimer

Educational and research machine learning project. This software is not a medical device and must not be used for clinical diagnosis or patient treatment decisions.
