# Customer Churn Predictor
**End-to-end Python/Streamlit project for building and serving a churn-prediction model locally.**

---

## Table of Contents
- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Data Generation](#data-generation)
- [Model Training](#model-training)
- [Dashboard](#dashboard)
- [Requirements](#requirements)
- [Usage](#usage)
- [Extending the Project](#extending-the-project)
- [License](#license)

---

## Project Overview
This repository demonstrates a complete churn-prediction workflow without any external data or cloud services:

1. **Synthetic data generation** — creates a 5,000-row `churn_data.csv` with realistic customer attributes and a churn label.
2. **Model training** — builds a baseline logistic-regression model (balanced class weights) and saves it as `churn_model.pkl`.
3. **Streamlit dashboard** — interactive web UI for single-customer predictions and visual exploration of top risk factors.

All files are pure Python (plus a CSV) and can be run on any machine with Python 3.9+.

---

## Project Structure
```
Customer Churn Predictor/
│
├─ generate_data.py          # creates churn_data.csv
├─ train_model.py            # trains baseline model → churn_model.pkl
├─ dashboard.py              # Streamlit UI (sidebar prediction + charts)
├─ requirements.txt          # pip dependencies
├─ churn_data.csv            # synthetic dataset (generated)
├─ churn_model.pkl           # serialized model + metadata
├─ streamlit.log             # server log (auto-generated)
└─ .git/                     # git repository (optional)
```

---

## Setup
1. **Clone / copy the project** to a local directory.
2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Data Generation
```bash
cd Customer Churn Predictor
python generate_data.py
```
**Result:** `churn_data.csv` (5,000 rows) with columns:  
`customer_id, tenure_months, monthly_charges, contract, internet_service, tech_support, payment_method, gender, churn`

---

## Model Training
```bash
python train_model.py
```
**What it does:**
- Loads `churn_data.csv`.
- Splits into train/test (80/20).
- Trains a `Pipeline` (StandardScaler + OneHotEncoder + LogisticRegression with `class_weight='balanced'`).
- Saves the pipeline and feature metadata to `churn_model.pkl`.

**Typical metrics on the synthetic test set:**
- Accuracy ≈ 51%
- Churn recall ≈ 0.57
- ROC-AUC ≈ 0.56

---

## Dashboard
```bash
streamlit run dashboard.py
```
The app launches on **http://localhost:8502** (or another port if 8502 is occupied).

**Features:**
- **Sidebar:** enter customer attributes → **Predict churn** → probability & risk label.
- **Main view:**
  - Coefficient-based risk-factor bar chart (features that increase vs. decrease churn).
  - Churn rate by contract type.
  - Churn rate by tech-support status.
  - Dataset preview (first 5 rows).

---

## Requirements
| Package | Purpose |
|---------|---------|
| pandas | Data handling |
| numpy | Numerical operations |
| scikit-learn | Modeling & evaluation |
| joblib | Model serialization |
| streamlit | Interactive web UI |
| plotly | Interactive charts in dashboard |

---

## Usage
1. **Generate data** (if you need a fresh dataset).
2. **Train the model** (creates/updates `churn_model.pkl`).
3. **Launch the dashboard** with `streamlit run dashboard.py`.
4. Interact with the sidebar to test predictions or explore the risk-factor visualizations.

---

## Extending the Project
- **Swap the model** — replace logistic regression with RandomForest, XGBoost, LightGBM, etc., and retrain.
- **Use real data** — load your own CSV, adjust column names, and rerun `train_model.py`.
- **Add more visualizations** — e.g., ROC curve, confusion matrix, SHAP values.
- **Package for deployment** — create a `Dockerfile`, containerize, or expose via a cloud endpoint.

---

## License
This project is released under the **MIT License** — feel free to use, modify, and distribute.

---

*Happy churn hunting!*
