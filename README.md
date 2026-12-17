# 🎓 EduPredict AI — Student Performance Prediction System

EduPredict AI is an end-to-end Machine Learning web application that predicts student final grades (`G3`, on a `0–20` scale) and provides personalized, explainable study recommendations. Built with **Python, Pandas, NumPy, Scikit-learn, Plotly, and Streamlit**, it demonstrates clean ML engineering with strict data-leakage prevention and a responsive analytics dashboard.

---

## 🎯 Project Objectives
- Build an accessible, beginner-friendly Machine Learning project using **real student records** (no synthetic data).
- Support two realistic academic forecasting scenarios:
  1. **Early Prediction (No `G1` or `G2`)**: Forecast performance early in the term using study habits, attendance, past failures, and background details.
  2. **Mid-Semester Prediction (With `G1` and `G2`)**: Forecast final marks using first- and second-period grades alongside study and attendance factors.
- Prevent student-level data leakage across train/test splits and cross-validation.
- Deliver an intuitive, responsive web dashboard with interactive data visualizations, model evaluation metrics, and actionable student advice.

---

## ✨ Key Features
- **Dual ML Pipelines**: Separate Scikit-learn pipelines (`ColumnTransformer` + `StandardScaler` + `OneHotEncoder` + Regressor) for Early and Mid-Semester prediction.
- **Interactive Grade Predictor**:
  - Mode toggle between Early and Mid-Semester prediction.
  - One-click sample student profiles (*At-Risk*, *Average*, *High Achiever*, *Reset*).
  - Visual Plotly score gauge (`0–20`), percentage (`0–100%`), and performance tier.
  - Safe input validation & sanitization for missing or out-of-range fields.
- **Personalized Advisor (`src/advisor.py`)**: Explains **why** each recommendation is triggered from the student's inputs and suggests practical **actions** tailored separately to Early or Mid-Semester mode.
- **Dataset Explorer**: Interactive Plotly charts (grade distribution, weekly study time vs. `G3`, absences vs. `G3`, past failures impact) with subject and school filters.
- **Model Performance Page**: Real measured 5-fold `GroupKFold` CV and held-out test metrics (`MAE`, `RMSE`, `R²`), Actual vs. Predicted scatter plot, and top feature importances.
- **Light & Dark Theme + Responsive Layout**: Clean styling tailored for desktop, laptop, tablet, and mobile screens.

---

## 🛠️ Technologies Used
- **Python** (`3.14.3`)
- **Pandas** & **NumPy** — data loading, cleaning, and numerical operations
- **Scikit-learn** — preprocessing pipelines, `GroupShuffleSplit`, `GroupKFold`, Ridge Regression, Random Forest, Gradient Boosting, and regression metrics
- **Joblib** — saving and loading trained ML pipelines
- **Plotly** — interactive gauges and charts
- **Streamlit** — responsive web dashboard

---

## 📁 Project Structure
```text
EduPredict-AI/
├── .streamlit/
│   └── config.toml                   # Streamlit theme and browser defaults
├── data/
│   ├── student-mat.csv               # UCI Math course records (395 rows, 33 columns)
│   ├── student-por.csv               # UCI Portuguese course records (649 rows, 33 columns)
│   └── student.txt                   # Official UCI attribute descriptions
├── docs/
│   └── EduPredict_AI_Project_Report.pdf  # Project report with real metrics & screenshots
├── models/
│   ├── early_pipeline.pkl            # Trained Early Prediction pipeline (Random Forest)
│   ├── midterm_pipeline.pkl          # Trained Mid-Semester pipeline (Gradient Boosting)
│   ├── metrics.json                  # Measured CV & test metrics + feature importances
│   └── test_predictions.csv          # Held-out test predictions (210 unseen rows)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                # Downloads, loads, and summarizes UCI datasets
│   ├── train_model.py                # Leakage-free training & evaluation for both modes
│   └── advisor.py                    # Input sanitization + personalized study advisor
├── .gitignore                        # Excludes .venv and Python cache files
├── app.py                            # Streamlit analytics & prediction dashboard
├── requirements.txt                  # Project dependencies
└── README.md                         # Project documentation
```

---

## ⚙️ Installation & Setup

1. **Clone the repository and navigate to the project directory**:
   ```powershell
   git clone https://github.com/khushbuchotara34/EduPredict-AI.git
   cd EduPredict-AI
   ```

2. **Create and activate a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

---

## 🚀 How to Run the Application

If you want to refresh the dataset or retrain models (already pre-trained in `models/`):
```powershell
.\.venv\Scripts\python.exe -m src.data_loader
.\.venv\Scripts\python.exe -m src.train_model
```

To launch the **EduPredict AI** web dashboard:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Then open the local URL printed in your terminal (usually `http://localhost:8501`).

---

## 📊 Dataset Information
- **Source**: [UCI Machine Learning Repository — Student Performance Dataset (ID 320)](https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip), collected by Paulo Cortez & Alice Silva from two Portuguese secondary schools (`GP` and `MS`).
- **Files**:
  - `student-mat.csv` (Math): `395` rows × `33` columns (`0` missing values; `G3` mean `10.42`, median `11.0`)
  - `student-por.csv` (Portuguese): `649` rows × `33` columns (`0` missing values; `G3` mean `11.91`, median `12.0`)
- **Combined Dataset**: `1,044` rows across `662` unique students (`382` students appear in both Math and Portuguese).
- **Target Variable**: `G3` (final grade from `0` to `20`, where `10/20` is the passing mark).

---

## 🧠 ML Methodology & Leakage Prevention
1. **Student Grouping**: Because `382` students appear in both courses, a plain random row split would leak student background attributes between training and testing. We group rows using the 13 UCI student identity columns (`school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `nursery`, `internet`).
2. **GroupShuffleSplit (80 / 20)**: Splits into `834` training rows (`529` students) and `210` unseen test rows (`133` students) with **`0` student overlap**.
3. **Pipeline Isolation**: `StandardScaler` and `OneHotEncoder` sit inside `sklearn.pipeline.Pipeline` so scaling and encoding statistics are learned strictly from training folds.
4. **Model Selection via 5-Fold `GroupKFold`**: Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor are ranked strictly by 5-fold `GroupKFold` CV RMSE on the training split—never peeking at test scores.

---

## 📈 Actual Measured Evaluation Results

### 1. Early Prediction (20 Features — Excludes `G1` & `G2`)
| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| Ridge Regression | 2.5662 | 3.4790 | 0.2205 | 2.4470 | 3.4152 | 0.0304 |
| **Random Forest (Selected)** | **2.3682** | **3.2577** | **0.3122** | **2.3580** | **3.3136** | **0.0872** |
| Gradient Boosting | 2.4834 | 3.3463 | 0.2750 | 2.3509 | 3.3182 | 0.0846 |

- **Top Early Drivers**: `failures` (`28.27%`), `absences` (`18.48%`), `studytime` (`5.12%`).

### 2. Mid-Semester Prediction (22 Features — Includes `G1` & `G2`)
| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| Ridge Regression | 1.0183 | 1.6203 | 0.8315 | 0.9158 | 1.4305 | 0.8299 |
| Random Forest | 0.8969 | 1.4782 | 0.8576 | 0.8433 | 1.3949 | 0.8382 |
| **Gradient Boosting (Selected)** | **0.9034** | **1.4377** | **0.8657** | **0.8933** | **1.4234** | **0.8316** |

- **Top Mid-Semester Drivers**: `G2` (`85.79%`), `absences` (`7.17%`), `G1` (`3.10%`).

---

## ⚠️ Limitations & Scope
- **Regional & Institutional Scope**: Trained exclusively on historical records from **two Portuguese secondary schools** (`0–20` grading scale). It is **not validated** for Indian college students, universities, or other national curricula.
- **Statistical Estimates, Not Guarantees**: Predictions reflect historical patterns and cannot capture sudden personal events, exam-day anxiety, or unmeasured classroom factors (especially in Early mode, where test $R^2$ is `0.0872`).
- **Advisory Support Only**: Recommendations are educational guidance—not automated academic decisions.

---

## 🔮 Future Scope
- Retrain or calibrate on local college/university institutional datasets (with appropriate consent and grading scales).
- Add batch CSV upload for teachers to screen an entire class for early-warning support.
- Add SHAP-based per-student local feature explanations alongside rule-based tips.
- Export downloadable PDF/Markdown student progress reports.
