# UK Road Accident Severity Prediction — STATS19 Dataset (2020–2024)

A machine learning project that predicts the severity of road traffic accidents in the UK using the official STATS19 dataset published by the UK Department for Transport.

---

## Problem Statement

Road accident severity prediction is a critical task for road safety planning and emergency response prioritization. This project builds a classification pipeline to predict whether a given accident results in a **Fatal**, **Serious**, or **Slight** injury, based on factors recorded at the time of the collision.

---

## Dataset

- **Source:** [UK Department for Transport — STATS19](https://www.data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f/road-safety-data)
- **Period:** 2020–2024 (last 5 years)
- **Records:** ~503,475 collisions
- **Raw files:**
  - `dft-road-casualty-statistics-collision-last-5-years.csv` — 44 attributes per collision
  - `dft-road-casualty-statistics-casualty-last-5-years.csv` — 23 attributes per casualty
  - `dft-road-casualty-statistics-vehicle-last-5-years.csv` — 32 attributes per vehicle

> **Note:** Raw data files are not included in this repository due to size. Download them directly from the DfT link above.

---

## Project Structure

```
├── 01_merge_data.py                  # Merges the 3 raw CSV files into a single dataset
├── 02_preprocess_data.py             # Feature engineering, encoding, train/test split
├── 01_decision_tree_baseline.ipynb   # Baseline Decision Tree classifier
├── 02_feature_selection_evaluation.ipynb  # Feature importance and selection analysis
├── 03_hyperparameter_tuning.ipynb    # GridSearchCV hyperparameter optimization
├── 04_final_optimized_model.ipynb    # Final optimized model and evaluation
└── README.md
```

---

## Pipeline Overview

### Step 1 — Data Merging (`01_merge_data.py`)
The three raw files are merged on `collision_index`. Since multiple vehicles and casualties can be involved in a single collision, vehicle and casualty records are aggregated per collision using:
- Count features (e.g., `vehicle_type_car_count`, `casualty_severity_fatal_count`)
- Statistical features (e.g., `age_of_driver_mean`, `age_of_driver_max`)
- Binary flags (e.g., `any_escooter_involved`, `any_vehicle_skidded_overturned`)

**Output:** A single flat file with one row per collision and ~150+ engineered features.

### Step 2 — Preprocessing (`02_preprocess_data.py`)
- Missing value handling
- Categorical encoding
- Feature selection
- Train/test split

### Steps 3–4 — Modelling (Notebooks)
- Baseline Decision Tree classifier
- Feature importance analysis
- Hyperparameter tuning via GridSearchCV
- Final optimized model evaluation

---

## Results (Baseline)

| Metric | Value |
|--------|-------|
| Model | Decision Tree Classifier |
| Accuracy | ~78% |
| Target Classes | Fatal / Serious / Slight |

> **Note:** Accuracy is affected by class imbalance (~80% of records are Slight injuries). Improvements planned include SMOTE resampling, ensemble models (Random Forest, XGBoost), and macro F1-score as the primary evaluation metric.

---

## Identified Limitations & Planned Improvements

- [ ] Handle class imbalance using SMOTE or `class_weight='balanced'`
- [ ] Evaluate ensemble models: Random Forest, XGBoost, LightGBM
- [ ] Switch primary metric to macro F1-score and Fatal class recall
- [ ] Add SHAP feature importance analysis
- [ ] Temporal analysis: COVID-19 impact on accident patterns (2020–2021)

---

## Requirements

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## How to Run

1. Download the STATS19 dataset from the DfT link above and place the 3 CSV files in a folder named `last 5 years dataset/` at the project root.
2. Run `01_merge_data.py` to generate the merged dataset.
3. Run `02_preprocess_data.py` to preprocess and prepare the data.
4. Open and run the notebooks in order (01 → 04).

---

## Author

**Khaled Abdennour**  
3rd Year Engineering Student — Artificial Intelligence  
École Nationale Supérieure de l'Intelligence Artificielle (ENSIA), Algeria
