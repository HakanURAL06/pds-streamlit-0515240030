# 🩺 Veterinary Clinical Dermatology & Otitis Triage Classifier

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-2EA44F?logo=streamlit&logoColor=white)](#)

An end-to-end, leakage-free multi-class clinical decision-support web application built with **Python**, **scikit-learn**, and **Streamlit** to triage canine and feline dermatology and otitis cases into five clinically actionable diagnostic groups. Designed around strict patient-grouped validation (`GroupShuffleSplit`) and unified `ColumnTransformer` pipelines, the deployed Random Forest classifier achieves **92.13% holdout test accuracy** (**7.87% error rate**) across **372 completely unseen patients** with **zero patient-level data leakage**.

**Live Application Link:** `[INSERT STREAMLIT APP URL]`

| Project Metadata | Details |
| :--- | :--- |
| **Author** | **Hakan URAL** *(Sole Author, Data Scientist & ML Application Architect)* |
| **Student Number** | `0515240030` |
| **Institution** | Istanbul University, Faculty of Economics, Department of Management Information Systems (MIS) |
| **Course** | Programming for Data Science (`YBSB3003`) — Assoc. Prof. Elif Kartal |
| **Repository** | https://github.com/HakanURAL06/pds-streamlit-0515240030 |

---

## 🎯 Business Problem & Real-World Relevance

Dermatological and otic (ear) disorders—including bacterial and Malassezia (yeast) dermatitis, otitis externa, ear mites, fungal ringworm, and mixed comorbid infections—represent one of the highest-volume caseloads in small-animal veterinary practice. Because distinct etiologies frequently present with overlapping physical signs such as pruritus, erythema, crusting, alopecia, and abnormal ear discharge, inconsistent initial triage can delay targeted diagnostic workups (e.g., ear cytology, Wood's lamp screening, or fungal culture) and prolong patient discomfort. By synthesizing structured vital signs, patient demographics, and physical examination findings into calibrated five-class probability estimates, this application supports **veterinarians**, **veterinary clinical assistants**, and **animal hospitals** in standardizing case intake, flagging complex comorbid presentations early, and prioritizing confirmatory laboratory tests.

---

## 🧭 My Role & End-to-End Contributions (CRISP-DM Ownership)

As the **Sole Author, Data Scientist & ML Application Architect**, I led every analytical, engineering, and deployment decision in this project—from selecting a clinically grounded dataset over standard textbook benchmarks to diagnosing subtle patient-level data leakage and shipping an interactive cloud web application. My contributions map directly to the **CRISP-DM** lifecycle:

| CRISP-DM Phase | Ownership & Technical Decisions by Hakan URAL |
| :--- | :--- |
| **1. Business Understanding** | Deliberately moved beyond cliché course datasets (Iris, Titanic, Wine) to frame a realistic veterinary clinical triage problem where accurate multi-class screening has tangible operational value. |
| **2. Data Understanding & Clinical Taxonomy Design** | Audited all **2,143 examination records** across 36 columns; identified **21 imbalanced raw `final_diagnosis` labels**—including singleton classes (`ear mites + bacterial otitis`, `yeast dermatitis + bacterial otitis`, `n = 1` each) that break stratified splitting—and engineered **5 clinically coherent target groups** (`diagnosis_group`). Uncovered hidden semantic missingness (`1,022` `"unknown"` records, 47.7%, in `ectoparasite_preventative` despite `0` technical `NaN`s) and transparently documented that all `643` records with `primary_location == "none"` correspond to `Healthy` check-ups. |
| **3. Data Preparation & Leakage Prevention** | Discovered that `2,143` visits belong to `1,857` unique patients (`animal_id`), with **260 animals appearing across multiple visits**. Replaced naive random splitting with `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` grouped by `animal_id` to guarantee **0% patient overlap** (`0` shared IDs). Excluded `animal_id` and raw `final_diagnosis` from `X`, and encapsulated `SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, and kNN `StandardScaler` inside `ColumnTransformer` + `Pipeline` objects fitted strictly on `X_train`. |
| **4. Modeling & Feature Analysis** | Computed both aggregated **Random Forest Gini importance** and **Chi-Squared (`chi2`)** statistics exclusively on `(X_train, y_train)` to validate clinical signal alignment. Benchmarked scale-invariant **Random Forest (`n_estimators=200`)** against a properly scaled **kNN (`k=7`)** pipeline and evaluated a **Top-10 feature** subset vs. the full **34-feature** model before selecting the optimal architecture. |
| **5. Evaluation & Clinical Interpretation** | Evaluated models on the unseen patient holdout set (`n = 432`) using **Accuracy**, **Error Rate (`1 - Accuracy`)**, and a **5×5 Confusion Matrix**, interpreting primary misclassification pairs (`Dermatitis (Skin)` vs. `Mixed / Comorbid`) from a clinical perspective. |
| **6. UX Architecture & Cloud Deployment** | Architected a clean **6-tab Streamlit application** with a persistent model-monitoring sidebar (`st.sidebar`), `@st.cache_data`/`@st.cache_resource` caching, leak-free Matplotlib/Seaborn rendering, and a clinician-friendly Tab 6 prediction form (Top-10 primary findings upfront + 24 secondary findings pre-filled with training medians/modes inside `st.expander`), then verified and deployed on Streamlit Community Cloud. |

**Key Engineering Highlights:**
- **Zero Patient Leakage Verified:** `1,485` unique patients in training (`1,711` visits) and `372` unique patients in testing (`432` visits) with **`0` overlapping `animal_id` values**.
- **Single Source of Truth for Inference:** Tab 6 passes live clinician inputs through the exact same trained 34-feature `scikit-learn` `Pipeline` evaluated in Tab 5—eliminating train/serve skew.
- **Scale-Aware Modeling Rationale:** Demonstrated a ~70× standard-deviation disparity between `temperature_celsius` (SD = `0.58`) and `heart_rate_bpm` (SD = `39.98`), justifying `StandardScaler` for distance-based kNN while leveraging Random Forest's scale invariance.

---

## 📊 Dataset Description & Source

Each row in `data/vet_clinical_dataset.csv` represents **one canine or feline clinical dermatology/ear examination visit**.

| Dataset Attribute | Verified Value |
| :--- | :--- |
| **Dataset Name** | Veterinary Clinical Dermatology & Otitis Dataset (`vet_clinical_dataset.csv`) |
| **Creator / Owner** | `[INSERT DATASET CREATOR / OWNER]` |
| **Source URL** | `[INSERT DATASET SOURCE URL]` |
| **License & Ethics Note** | Publicly available anonymized veterinary clinical dataset; contains no personally identifiable human or owner data. |
| **Dimensions** | `2,143` rows × `36` raw columns |
| **Patient Cardinality** | `1,857` unique `animal_id` patients (`260` repeat-visit patients; `animal_id` used strictly for grouping and excluded from `X`) |
| **Model Predictors (`X`)** | `34` features: **4 numerical** (`age_years`, `weight_kg`, `temperature_celsius`, `heart_rate_bpm`) + **30 categorical** clinical, anatomical, and environmental findings (`113` total features after training-only One-Hot Encoding: `4` numeric + `109` binary indicators) |
| **Missingness Audit** | `0` technical `NaN` cells (`isnull().sum() == 0`); `1,022` `"unknown"` entries (`47.7%`) in `ectoparasite_preventative` retained explicitly as semantic missingness |
| **Strongest Numeric Correlation** | `weight_kg` vs. `heart_rate_bpm`: `r = -0.555` (species & body-size physiology: felines avg. `4.08 kg` / `181.1 bpm` vs. canines avg. `12.60 kg` / `118.3 bpm`) |

### Clinical Target Grouping (`final_diagnosis` → `diagnosis_group`)

To resolve extreme sparsity among the 21 raw diagnosis strings and produce clinically actionable triage categories, the target variable `diagnosis_group` was constructed as follows (with raw `final_diagnosis` dropped from `X` to prevent target leakage):

| Clinical Group (`diagnosis_group`) | Mapping Rule from Raw `final_diagnosis` | Records | Share (%) |
| :--- | :--- | :---: | :---: |
| **Healthy** | `final_diagnosis == "ah"` *(also matches all 643 `primary_location == "none"` visits)* | 643 | 30.00% |
| **Mixed / Comorbid** | Contains `"+"` *(any co-occurring skin and/or ear conditions)* | 570 | 26.60% |
| **Ear Condition (Otitis / Mites)** | Single diagnosis containing `"otitis"` or `"ear mites"` | 407 | 18.99% |
| **Dermatitis (Skin)** | Single bacterial, yeast, or atopic dermatitis diagnosis | 278 | 12.97% |
| **Ringworm (Fungal)** | Single diagnosis containing `"ringworm"` | 245 | 11.43% |
| **Total** | **21 raw diagnoses → 5 clinical triage classes** | **2,143** | **100.00%** |

---

## 🧩 Application Architecture (6-Tab Workflow) & Model Performance

A **persistent sidebar (`st.sidebar`)** remains visible across all six tabs, continuously reporting the active classifier (`Random Forest Classifier`, 34 features), holdout **Test Accuracy**, **Test Error Rate (`1 - Accuracy`)**, Train/Test split counts, and the `0`-overlap patient integrity check.

- **Tab 1 — Data Overview:** Presents the clinical problem statement, dataset schema, `head(15)` table, column data types and roles, numerical `describe()` statistics, and the 5-class target distribution chart with grouping rationale.
- **Tab 2 — Data Visualization:** Provides interactive **Scatter Plot**, **Histogram**, and **Box Plot** views paired with structured statistical and veterinary interpretations showing why vital signs alone overlap across classes.
- **Tab 3 — Data Pre-processing:** Documents five leakage-free preprocessing analyses with before/after evidence: numerical correlation heatmap, technical vs. semantic missingness (`ectoparasite_preventative`), domain-based age discretization (`age_years` into 4 veterinary life stages), training-only One-Hot Encoding dimensionality (`30 → 109` categorical indicators), and numerical scale comparison.
- **Tab 4 — Feature Importance & Selection:** Computes training-only aggregated **Random Forest importance** and **Chi-Squared (`chi2`)** rankings (both agreeing on the exact same top 4 clinical features: `primary_location`, `odor_profile`, `pruritus_level`, `erythema_level`) and benchmarks all 34 features against the Top-10 subset.
- **Tab 5 — Classification Model:** Verifies the `GroupShuffleSplit` (`1,711` train / `432` test, `0` shared `animal_id`), justifies the Random Forest pipeline against a scaled kNN benchmark, reports Accuracy and Error Rate, and analyzes the holdout **Confusion Matrix**.
- **Tab 6 — Make a Prediction:** Offers an interactive `st.form` surfacing the **Top 10 clinical predictors** (`primary_location`, `odor_profile`, `pruritus_level`, `erythema_level`, `alopecia`, `papules_pustules`, `greasy_seborrhea`, `annular_lesions`, `crusts_scale`, `black_greasy`) upfront and 24 pre-filled secondary findings inside an optional expander, outputting the predicted class and all 5 class probabilities (`predict_proba`).

### Verified Holdout Test Set Performance (`n = 432` Visits, `372` Unseen Patients)

All models below were trained and evaluated on the **exact same patient-grouped 80/20 split** (`random_state=42`, `0` overlapping `animal_id`) inside leakage-free `scikit-learn` `Pipeline` objects:

| Model Configuration | Features Used | Numerical Scaling | Test Accuracy (%) | Test Error Rate (`1 - Acc`) | Role in App |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Random Forest (`n_estimators=200`)** | **34** *(113 encoded)* | Not required (tree-based) | **92.13%** | **7.87%** | **Primary Deployed Model** |
| Random Forest (`n_estimators=200`) | 10 *(Top-10 from `X_train`)* | Not required (tree-based) | 88.43% | 11.57% | Feature Selection Comparison |
| k-Nearest Neighbors (`n_neighbors=7`) | 34 *(113 encoded)* | `StandardScaler` (fit on `X_train`) | 80.09% | 19.91% | Distance-Based Benchmark |

> **Confusion Matrix Highlight:** On the holdout test set, the primary Random Forest achieves **100% recall** on `Healthy` (`116/116`), **98.8% recall** on `Ear Condition (Otitis / Mites)` (`82/83`), and **94.2% recall** on `Ringworm (Fungal)` (`49/52`). Residual errors occur predominantly between `Dermatitis (Skin)` and `Mixed / Comorbid`, reflecting clinical presentations where one infection dominates milder secondary signs.

---

## 📁 Repository Structure & Running Locally

```text
pds-streamlit-0515240030/
├── app.py                        # Main 6-tab Streamlit web application (relative paths only)
├── requirements.txt              # Minimal production dependencies
├── README.md                     # Project documentation, methodology, references & AI statement
├── .gitignore                    # Excludes local virtual environments and cache artifacts
└── data/
    └── vet_clinical_dataset.csv  # Veterinary clinical dermatology & otitis dataset (2,143 rows)
```

### Run Locally in 4 Steps

```bash
# 1. Clone the repository
git clone https://github.com/HakanURAL06/pds-streamlit-0515240030.git
cd pds-streamlit-0515240030

# 2. Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit web application
streamlit run app.py
```

The application will open automatically in your default browser at `http://localhost:8501`.

---

## 📚 References

- **Dataset:** `[INSERT DATASET CREATOR / OWNER]`. *Veterinary Clinical Dermatology & Otitis Dataset (`vet_clinical_dataset.csv`)*. Available at: `[INSERT DATASET SOURCE URL]`
- **CRISP-DM Methodology:**
  - Shearer, C. (2000). *The CRISP-DM Model: The New Blueprint for Data Mining*. Journal of Data Warehousing, 5(4), 13–22.
  - Wirth, R., & Hipp, J. (2000). *CRISP-DM: Towards a Standard Process Model for Data Mining*. Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining, 29–39.
- **Open-Source Software & Documentation:**
  - Streamlit Inc. *Streamlit Documentation*. https://docs.streamlit.io/
  - Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. https://scikit-learn.org/
  - McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference (Pandas). https://pandas.pydata.org/
  - Harris, C. R., et al. (2020). *Array Programming with NumPy*. Nature, 585, 357–362. https://numpy.org/
  - Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, 9(3), 90–95. https://matplotlib.org/
  - Waskom, M. L. (2021). *seaborn: statistical data visualization*. Journal of Open Source Software, 6(60), 3021. https://seaborn.pydata.org/

---

## 🤖 AI Use Statement (Academic Integrity & Verification)

In accordance with course academic integrity guidelines, generative AI tools were used strictly as **coding and debugging assistants**, while all scientific, methodological, and architectural ownership remained with the author:

- **Tools Used:** **Gemini** and **Antigravity**.
- **Scope of Assistance:** Accelerating Streamlit UI layout boilerplate (`st.tabs`, `st.columns`, `st.form`, `st.expander`), verifying `scikit-learn` `ColumnTransformer` and `Pipeline` syntax, and resolving minor Python/Matplotlib formatting warnings.
- **Author Ownership & Verification Process:** All core project decisions—including problem framing, dataset selection, consolidating the 21 raw diagnoses into 5 clinical categories (`diagnosis_group`), identifying repeat visits and preventing patient-level data leakage via `GroupShuffleSplit`, selecting evaluation metrics, benchmarking Random Forest against scaled kNN, and interpreting every visualization and confusion matrix—were authored and directed by **Hakan URAL**. Every line of code in `app.py` was reviewed and understood by the author, executed locally via `streamlit run app.py`, verified programmatically for **`0` shared `animal_id` overlap** between training and test sets, and tested end-to-end on **Streamlit Community Cloud** in an incognito browser session.
