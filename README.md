# Veterinary Clinical Diagnosis Classifier

**Course:** Programming for Data Science — Istanbul University, Management Information Systems (MIS)  
**Author / Developer:** Hakan URAL  
**Student Number:** `[INSERT STUDENT NUMBER]`  
**Live Streamlit App:** `[INSERT STREAMLIT APP URL]`  
**Dataset Source:** `[INSERT DATASET SOURCE URL]`  

---

## 1. Project Overview

Dermatological and otic (ear) disorders are among the most frequent reasons companion animals (dogs and cats) are brought to veterinary clinics. Because conditions such as bacterial dermatitis, Malassezia (yeast) otitis, ringworm, ear mites, and comorbid allergic presentations often share overlapping signs—including pruritus, erythema, alopecia, and abnormal discharge—rapid and consistent diagnostic triage can be challenging during busy clinical visits.

In this project, I developed an end-to-end, leakage-free machine learning classification web application using **Python**, **scikit-learn**, and **Streamlit** to support clinical decision-making on `data/vet_clinical_dataset.csv`. Each row in the dataset represents a canine or feline clinical examination record containing patient demographics, vital signs, environmental context, and physical examination findings.

---

## 2. Dataset & Key Methodological Decisions

- **Dataset Size:** 2,143 clinical examination records across 36 columns (1 patient identifier `animal_id`, 4 numerical vital/demographic variables, 30 categorical clinical/environmental predictors, and 1 raw diagnosis column `final_diagnosis`).
- **Clinical Target Grouping (`final_diagnosis` → `diagnosis_group`):** The raw `final_diagnosis` column contains 21 classes, including single-record combinations (`ear mites + bacterial otitis` and `yeast dermatitis + bacterial otitis`) that prevent stratified splitting and hinder interpretability. To address this, I grouped the 21 raw labels into **5 clinically meaningful categories**:
  1. `Healthy` (`ah`, n = 643)
  2. `Mixed / Comorbid` (any diagnosis containing `+`, n = 570)
  3. `Ear Condition (Otitis / Mites)` (single otitis or ear mite diagnoses, n = 407)
  4. `Dermatitis (Skin)` (single bacterial, yeast, or atopic dermatitis, n = 278)
  5. `Ringworm (Fungal)` (single ringworm diagnosis, n = 245)
- **Zero Patient-Level Data Leakage (`GroupShuffleSplit`):** Because the 2,143 rows correspond to 1,857 unique patients (`animal_id`) with 260 animals appearing across multiple visits, I excluded `animal_id` from the feature set and used `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` grouped by `animal_id`. This guarantees **0 overlapping patients** between the training set (1,711 records, 1,485 unique patients) and test set (432 records, 372 unique patients).
- **Zero Preprocessing Leakage (`ColumnTransformer` + `Pipeline`):** All data-dependent steps (`SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, and `StandardScaler` for the kNN benchmark) are encapsulated inside `scikit-learn` `Pipeline` objects fitted exclusively on `X_train`. Feature importance (Random Forest and Chi-Squared) is likewise computed strictly on `(X_train, y_train)`.
- **Semantic Missingness & Clinical Transparency:** Although the dataset contains `0` technical `NaN` values, `ectoparasite_preventative` contains 1,022 `"unknown"` entries (47.7% of records). Rather than dropping nearly half the dataset or distorting it with mode imputation, `"unknown"` is preserved as an explicit informative category. Additionally, all 643 records with `primary_location == "none"` correspond to `Healthy` patients, which is transparently documented in the application.

---

## 3. Application Structure (6 Tabs + Persistent Sidebar)

The Streamlit application (`app.py`) provides a persistent sidebar showing the active model, Train/Test split sizes, zero patient-overlap check, and Test Set `Accuracy` and `Error Rate (1 - Accuracy)` across six structured tabs:

1. **Tab 1 — Data Overview:** Problem framing, dataset schema, interactive preview (`head(15)`), summary statistics, and 5-class target distribution.
2. **Tab 2 — Data Visualization:** Interactive Scatter Plot, Histogram, and Box Plot paired with statistical and clinical interpretations.
3. **Tab 3 — Data Pre-processing:** Numerical correlation heatmap, technical vs. semantic missingness audit, domain-based age discretization (`age_years`), One-Hot Encoding dimensionality comparison, and numerical scale check motivating normalization decisions.
4. **Tab 4 — Feature Importance & Selection:** Aggregated Random Forest feature importance and Chi-Squared (`chi2`) test on `X_train`, clinical alignment analysis, and Full (34-feature) vs. Top-10 feature selection comparison.
5. **Tab 5 — Classification Model:** Patient-grouped Train/Test verification, Random Forest (`n_estimators=200`) vs. scaled kNN (`n_neighbors=7`) benchmark, test Accuracy/Error Rate, and Confusion Matrix analysis.
6. **Tab 6 — Make a Prediction:** Interactive `st.form` powered by the exact trained 34-feature `Pipeline` (Top-10 clinical inputs prominently displayed, remaining 24 pre-filled with training median/mode inside an optional expander) outputting predicted diagnosis and full 5-class probability distribution.

---

## 4. Repository Structure

```text
.
├── app.py                        # Main Streamlit web application
├── requirements.txt              # Python dependencies for local & cloud deployment
├── README.md                     # Project documentation, references, and AI use statement
└── data/
    └── vet_clinical_dataset.csv  # Veterinary clinical dermatology & otitis dataset
```

---

## 5. How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <YOUR_REPOSITORY_URL>
   cd pds-streamlit-0515240030
   ```
2. **Create and activate a virtual environment (recommended):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```
3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
5. Open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## 6. References

- **Dataset:** Veterinary Clinical Dermatology and Otitis Dataset (`data/vet_clinical_dataset.csv`) — Source: `[INSERT DATASET SOURCE URL]`
- **Streamlit:** Streamlit Documentation. https://docs.streamlit.io/
- **scikit-learn:** Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. https://scikit-learn.org/
- **Pandas:** McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference. https://pandas.pydata.org/
- **Matplotlib:** Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, 9(3), 90–95. https://matplotlib.org/
- **Seaborn:** Waskom, M. L. (2021). *seaborn: statistical data visualization*. Journal of Open Source Software, 6(60), 3021. https://seaborn.pydata.org/

---

## 7. AI Use Statement

All project design decisions—including problem framing, dataset selection, grouping the 21 raw diagnoses into 5 clinical categories, preventing patient-level data leakage via `GroupShuffleSplit`, selecting evaluation metrics, and interpreting the charts—were made by **Hakan URAL**. Generative AI tools (**Gemini** and **Antigravity**) were used strictly as coding and debugging assistants for structuring Streamlit layout boilerplate (`st.tabs`, `st.columns`, `st.form`), verifying `scikit-learn` `ColumnTransformer`/`Pipeline` syntax, and resolving minor Python/Matplotlib formatting warnings. Every line of code was reviewed and understood by the author, tested locally via `streamlit run app.py`, checked for zero `animal_id` overlap between training and test sets, and verified on Streamlit Community Cloud in an incognito browser session.
