# 🐾 Veterinary Clinical Dermatology & Otitis Triage Classifier

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-E07A5F?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-6B9E78?logo=streamlit&logoColor=white)](https://pds-app-0515240030.streamlit.app)

An end-to-end, leakage-free multi-class clinical decision-support web application built with **Python**, **scikit-learn**, and **Streamlit** to triage canine and feline dermatology and otitis cases into five clinically actionable diagnostic groups. Powered by patient-grouped validation (`GroupShuffleSplit`) and unified `ColumnTransformer` pipelines, the deployed 34-feature Random Forest classifier achieves **92.13% holdout test accuracy** (**7.87% error rate**) across **372 completely unseen patients** with **zero patient-level data leakage**.

| Project Metadata | Details |
| :--- | :--- |
| **Author & Project Lead** | **Hakan URAL** |
| **Student Number** | `0515240030` |
| **Department / University** | Department of Management Information Systems (MIS), Faculty of Economics, Istanbul University |
| **Course & Instructor** | Programming for Data Science (`YBSB3003`) — Assoc. Prof. Elif Kartal |
| **Live Streamlit App** | https://pds-app-0515240030.streamlit.app |
| **GitHub Repository** | https://github.com/HakanURAL06/pds-streamlit-0515240030 |
| **Dataset Source** | [Veterinary Health Dataset — Kaggle](https://www.kaggle.com/datasets/blaineee/veterinary-health-and-parasitology-dataset) *(Version 6, `vet_clinical_dataset.csv`)* |
| **Dataset Author & Owner** | **Author:** Lai Pili · **Owner:** Mekusmekus (`@blaineee`) · **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

---

## 1. Problem Definition, Dataset Summary & 6-Tab Application Architecture

### Business & Clinical Problem Statement

Dermatological and otic (ear) conditions—including bacterial and yeast (*Malassezia*) dermatitis, otitis externa, ear mites, fungal ringworm (dermatophytosis), and mixed comorbid infections—constitute one of the most frequent reasons companion animals present to small-animal clinics. In daily veterinary practice, distinct etiologies share heavily overlapping clinical signs such as itching (pruritus), skin redness (erythema), crusts, hair loss (alopecia), and abnormal odor or discharge. Without structured triage, single versus comorbid infections can easily be confused during initial intake, delaying targeted diagnostic tests such as ear cytology, Wood's lamp examination, skin scrapings, or fungal cultures.

This application translates structured physical examination records into calibrated five-class probability estimates to support:
- **Veterinarians:** Rapid preliminary triage and probability-backed prioritization of confirmatory laboratory tests, especially when comorbid infections are suspected.
- **Veterinary Clinical Assistants & Technicians:** Standardized intake documentation of lesion sites, odor profiles, and discharge types before the doctor enters the exam room.
- **Animal Hospitals & Clinics:** Consistent clinical decision-support workflows that surface the highest-signal physical signs upfront without sacrificing full-feature predictive power.

### Dataset Summary

Each row in [`data/vet_clinical_dataset.csv`](data/vet_clinical_dataset.csv) represents **one clinical dermatology/ear examination visit** for a canine or feline patient.

| Dataset Property | Verified Value (Directly Audited from Kaggle, CSV & `app.py`) |
| :--- | :--- |
| **Dataset Title & Subtitle** | **Veterinary Health Dataset** — *Veterinary dataset on pet and stray dermatological health in Metro Manila* (`vet_clinical_dataset.csv`, Version 6, `417.97 kB`) |
| **Author, Owner & License** | **Author:** Lai Pili *(researcher focused on tropical veterinary healthcare, animal welfare analytics, and applying machine learning to real-world clinical datasets)* · **Owner:** Mekusmekus (`@blaineee`) · **License:** Attribution 4.0 International (**CC BY 4.0**) |
| **Geographic, Temporal & Provenance Context** | Makati City, Metro Manila (NCR), Philippines (`09/30/2023 – 09/29/2026`); anonymized, augmented clinical records designed to mirror the statistical distributions, diagnostic correlations, and clinical features of real-world owned-pet and rescued-stray veterinary cases (no personally identifiable human/owner data) |
| **Total Examination Records (Rows)** | `2,143` visits (`1,500` canine / `70.00%`; `643` feline / `30.00%`) |
| **Unique Patients (`animal_id`)** | `1,857` unique animals (`1,597` single-visit + `260` repeat-visit animals with `2–4` visits: `237` with 2 visits, `20` with 3 visits, `3` with 4 visits) |
| **Raw Columns** | `36` columns total: `4` numerical vital/demographic measurements + `30` categorical clinical/environmental attributes + `1` patient identifier (`animal_id`) + `1` raw diagnosis (`final_diagnosis`) |
| **Model Predictors (`X`)** | `34` features (`4` numerical: `age_years`, `weight_kg`, `temperature_celsius`, `heart_rate_bpm`; `30` categorical attributes covering demographics, ear/skin anatomy, environment, preventative history, lesion site, odor, discharge, and lesions). Expands to `113` features (`4` numeric + `109` one-hot binary indicators) inside the training `Pipeline` |
| **Target Variable (`y`)** | `diagnosis_group` — `5` clinically consolidated classes engineered from `21` raw `final_diagnosis` labels |
| **Missing Values** | `0` technical `NaN` cells (`df.isnull().sum().sum() == 0`); `1,022` `"unknown"` records (`47.69%`) in `ectoparasite_preventative` documented and preserved as semantic missingness |
| **Train / Test Split (`GroupShuffleSplit`)** | `1,711` training visits (`79.84%`, `1,485` unique patients) / `432` holdout test visits (`20.16%`, `372` unique patients) / **`0` shared `animal_id` overlap** |

### 6-Tab Application Architecture

A **persistent sidebar (`st.sidebar`)** remains visible across every tab, displaying a boutique veterinary mascot badge alongside live metrics for the active 34-feature **Random Forest Classifier** (`92.13%` Test Accuracy, `7.87%` Test Error Rate), patient-grouped split dimensions, and the `0`-overlap leakage check.

| Tab | Module & Analytical Scope |
| :--- | :--- |
| **🐾 Tab 1 — Data Overview** | Clinical problem framing, dataset structure metrics, `head(15)` data preview, column data types and modeling roles, numerical `describe()` statistics, transparent note on `primary_location == "none"` (`643/643` Healthy), and 5-class target distribution chart. |
| **📊 Tab 2 — Data Visualization** | Interactive **Scatter Plot** (selectable X/Y axes and grouping by diagnosis or species), **Histogram + KDE** (with mean/median lines and skewness), and **Box Plot** across all 5 clinical classes, each paired with biological and diagnostic interpretations. |
| **🧼 Tab 3 — Data Pre-processing** | Before-and-after documentation of 5 leakage-free checks: numerical Pearson correlation heatmap, technical `NaN` vs. semantic `"unknown"` missingness audit, domain-based `age_years` life-stage binning, training-only `OneHotEncoder` dimensionality expansion (`30 → 109`), and numerical scale comparison (`StandardScaler` rationale). |
| **⭐ Tab 4 — Feature Importance & Selection** | Training-set-only aggregated **Random Forest Gini importance** (top 15 horizontal bar chart + full 34-feature table), **Chi-Squared (`chi2`)** statistical cross-check on categorical predictors, and a controlled **All-34 vs. Top-10** holdout experiment. |
| **🤖 Tab 5 — Classification Model** | Patient-grouped `GroupShuffleSplit` verification (`0` patient overlap), Random Forest vs. scaled kNN benchmark comparison, Test Accuracy & Test Error Rate reporting, and a 5×5 holdout **Confusion Matrix** with clinical error analysis. |
| **🩺 Tab 6 — Make a Prediction** | Clinician-friendly `st.form` presenting the **Top-10 clinical predictors** upfront and the remaining **24 secondary attributes** pre-filled with training medians/modes inside `st.expander`, generating live class predictions, species-specific Cat/Dog SVG triage cards, and full 5-class probability bars (`predict_proba`). |

### Verified Holdout Test Set Performance (`n = 432` Visits, `372` Unseen Patients)

All three configurations below were trained and evaluated on the **exact same patient-grouped 80/20 split** (`random_state=42`, `0` shared `animal_id`) inside leakage-free `scikit-learn` `Pipeline` objects:

| Model Configuration | Input Features | Numerical Scaling | Test Accuracy (%) | Test Error Rate (`1 - Acc`) | Role in Application |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Random Forest (`n_estimators=200`)** | **34** *(113 encoded)* | Not required (tree-based) | **92.13%** | **7.87%** | **Selected Main Deployed Model** |
| Random Forest (`n_estimators=200`) | 10 *(Top-10 from `X_train`)* | Not required (tree-based) | 88.43% | 11.57% | Feature Selection Comparison (Tab 4) |
| k-Nearest Neighbors (`n_neighbors=7`) | 34 *(113 encoded)* | `StandardScaler` (fit on `X_train`) | 80.09% | 19.91% | Distance-Based Benchmark (Tab 5) |

> **Holdout Confusion Matrix Breakdown (`398 / 432` correct):** The deployed Random Forest achieves **100.00% recall** on `Healthy` (`116/116`), **98.80% recall** on `Ear Condition (Otitis / Mites)` (`82/83`), **94.23% recall** on `Ringworm (Fungal)` (`49/52`), **86.32% recall** on `Mixed / Comorbid` (`101/117`), and **78.12% recall** on `Dermatitis (Skin)` (`50/64`). Residual misclassifications occur primarily between `Dermatitis (Skin)` and `Mixed / Comorbid` (`12` Dermatitis → Mixed/Comorbid; `4` Mixed/Comorbid → Dermatitis) and between `Mixed / Comorbid` and `Ear Condition` (`8` cases), reflecting clinical cases where one primary infection masks milder secondary symptoms.

---

## 2. Methodology & Design Rationale — What Was Done and Why

Every modeling, preprocessing, validation, and UX choice in this project was grounded in empirical inspection of `data/vet_clinical_dataset.csv` and strict adherence to zero-leakage machine learning practices.

### 2.1. Non-Cliché Topic & Multi-Class Triage Framing

- **What Was Done:** Selected a realistic 36-column companion-animal clinical dermatology and otitis dataset instead of canonical textbook datasets (Iris, Titanic, Wine, Breast Cancer), and formulated the problem as **5-class clinical triage** (`diagnosis_group`) rather than binary "Healthy vs. Sick" classification.
- **Why It Was Necessary:** Exploratory auditing revealed that all **`643`** visits with `primary_location == "none"` correspond **100% identically** to the `Healthy` (`ah`) class. A binary Healthy-vs.-Sick classifier would therefore reduce to a trivial single-feature rule (`primary_location == "none"` → 100% accuracy) with zero clinical decision-support value.
- **Technical & Clinical Impact:** Framing the task as a 5-class problem forces the classifier to learn nuanced combinations of odor profiles, discharge textures, lesion morphologies, and anatomical distributions to distinguish **single-etiology diseases** (ear conditions, skin dermatitis, fungal ringworm) from **complex comorbid infections**, delivering genuine clinical utility.

### 2.2. Clinical Target Grouping (`final_diagnosis` → `diagnosis_group`)

- **What Was Done:** Consolidated the **21 raw `final_diagnosis` strings** into **5 clinically meaningful diagnostic groups** (`diagnosis_group`) via deterministic domain rules in `map_diagnosis_group()`, and strictly excluded raw `final_diagnosis` from the predictor matrix `X`.

| Priority | Mapping Rule on Raw `final_diagnosis` | Engineered Target (`diagnosis_group`) | Records | Share (%) |
| :---: | :--- | :--- | :---: | :---: |
| 1 | `final_diagnosis == "ah"` | **Healthy** | 643 | 30.00% |
| 2 | `"+" in final_diagnosis` | **Mixed / Comorbid** | 570 | 26.60% |
| 3 | `"otitis" in final_diagnosis or "ear mites" in final_diagnosis` | **Ear Condition (Otitis / Mites)** | 407 | 18.99% |
| 4 | `"ringworm" in final_diagnosis` | **Ringworm (Fungal)** | 245 | 11.43% |
| 5 | All remaining single skin diagnoses (bacterial, yeast, atopic dermatitis) | **Dermatitis (Skin)** | 278 | 12.97% |
| — | **Total** | **5 Clinically Actionable Triage Groups** | **2,143** | **100.00%** |

- **Why It Was Necessary:** The raw `final_diagnosis` column contains extreme class fragmentation, including **singleton classes with only 1 observation each**—`ear mites + bacterial otitis` (`n = 1`) and `yeast dermatitis + bacterial otitis` (`n = 1`)—as well as sparse comorbid combinations such as `ringworm + ear mites` (`n = 6`). Keeping 21 raw labels crashes stratified splitting (`stratify=y` fails on single-row classes), produces a 21×21 unreadable confusion matrix, and renders evaluation metrics statistically unstable. Furthermore, leaving `final_diagnosis` inside `X` would create direct **target leakage**.
- **Technical & Clinical Impact:** Creates a statistically well-populated 5-class target (smallest class `n = 245`, `11.43%`), produces interpretable 5×5 confusion matrices and probability charts, aligns with real veterinary diagnostic pathways (ear cytology vs. skin scraping vs. fungal Wood's lamp/culture vs. multi-system workup), and guarantees zero target leakage.

### 2.3. Removing `animal_id` & Patient-Level Splitting (`GroupShuffleSplit`)

- **What Was Done:** Excluded `animal_id` from all predictor matrices `X` and replaced standard row-wise `train_test_split` with `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` grouped by `groups=df["animal_id"]`. Programmatically verified `len(train_animals.intersection(test_animals)) == 0` and surfaced this audit check directly in both the persistent sidebar and Tab 5.
- **Why It Was Necessary:** Data auditing uncovered that the `2,143` visits come from only **`1,857` unique `animal_id` patients**, with **`260` animals visiting the clinic between 2 and 4 times** (`237` with 2 visits, `20` with 3 visits, `3` with 4 visits). Under a naive random row split, repeat visits from the exact same pet (sharing identical breed, species, ear/skin anatomy, environment, and baseline physiology) would land in both training and test sets, allowing models to memorize individual animals and report artificially inflated accuracy.
- **Technical & Clinical Impact:** Produces a clean holdout split of **`1,711` training rows (`1,485` unique patients)** and **`432` test rows (`372` unique patients)** with **0% patient overlap**, ensuring that reported test accuracy (`92.13%`) genuinely measures generalization to **brand-new patients** entering the clinic.

### 2.4. Exploratory Visualization Strategy (Tab 2 — Scatter, Histogram, Box Plot)

- **What Was Done:** Paired three complementary interactive chart families—**Scatter Plot** (bivariate relationships colored by diagnosis or species), **Histogram with KDE & Mean/Median markers** (univariate shape and skewness), and **Box Plot across all 5 classes** (inter-class separation and outliers)—to examine the four numerical patient variables (`age_years`, `weight_kg`, `temperature_celsius`, `heart_rate_bpm`).
- **Why It Was Necessary:** Each chart answers a distinct diagnostic question:
  1. The **Scatter Plot** exposes the strong negative correlation between `weight_kg` and `heart_rate_bpm` (`r = -0.555`), which when colored by `species` reveals physiological allometry rather than disease status: felines (`n = 643`) average **`4.08 kg`** and **`181.09 bpm`**, whereas canines (`n = 1,500`) average **`12.60 kg`** and **`118.34 bpm`**.
  2. The **Histogram** documents distribution asymmetry—strongly right-skewed `weight_kg` (`skew = 1.63`, median `6.70 kg` vs. mean `10.05 kg`), moderately right-skewed `age_years` (`skew = 0.79`), nearly symmetric `temperature_celsius` (`skew = -0.19`, centered at `38.55 °C`), and bimodal-tending `heart_rate_bpm` (`skew = 0.36`, canine vs. feline pulse bands).
  3. The **Box Plots** prove that medians and interquartile ranges (IQRs) overlap heavily across all 5 clinical classes for every numerical variable.
- **Technical & Clinical Impact:** Empirically proves early in the EDA phase that **vital signs and basic demographics alone cannot classify skin and ear conditions**—directly explaining why categorical physical examination signs dominate Tab 4 feature importance and motivating a tree-based ensemble capable of leveraging high-dimensional categorical symptom interactions.

### 2.5. Technical vs. Semantic Missing Value Analysis

- **What Was Done:** Audited the dataset for both technical missingness (`df.isnull().sum().sum()`) and domain-level **semantic missingness**, displaying side-by-side before/after audit tables and charts in Tab 3. Explicitly preserved `"unknown"` in `ectoparasite_preventative` as its own one-hot encoded category while still retaining a training-fitted `SimpleImputer` inside the `Pipeline`.
- **Why It Was Necessary:** A superficial `.isnull().sum()` check returns **`0` missing cells across all 36 columns**. However, deep inspection of categorical values revealed that **`1,022` out of `2,143` records (`47.69%`)** record `ectoparasite_preventative == "unknown"` (compared to `474` confirmed `"none"` / `22.12%` and `647` known products across `9` brands / `30.19%`). Dropping `"unknown"` rows would erase nearly half the dataset, whereas blindly imputing them with the mode would fabricate unverified medical history.
- **Technical & Clinical Impact:** Preserves full sample size (`2,143` visits) and retains informative clinical missingness signal (an owner unsure of flea/tick preventative history differs clinically from an owner confirming `"none"` or a specific brand), while the pipeline's `SimpleImputer` (median for numeric, most frequent for categorical) safeguards production inference against any future null inputs.

### 2.6. Leakage-Free Domain Discretization (`age_years` Binning)

- **What Was Done:** Discretized continuous `age_years` (`0.10–14.70` years) into **4 standard veterinary life stages** using fixed clinical cutoffs (`[0, 1, 3, 7, 100]` with `right=False`): `Puppy/Kitten (<1 yr)` (`539` / `25.15%`), `Young Adult (1–3 yrs)` (`450` / `21.00%`), `Adult (3–7 yrs)` (`625` / `29.16%`), and `Senior (7+ yrs)` (`529` / `24.69%`), while keeping raw continuous `age_years` for tree splits in the Random Forest model.
- **Why It Was Necessary:** Data-driven binning methods (such as `pd.qcut` or `KBinsDiscretizer` fitted on the full dataset) compute quantile boundaries from all rows, silently leaking test-set distribution statistics if applied before splitting. Fixed veterinary age thresholds depend solely on domain knowledge, never on sample quantiles or target labels.
- **Technical & Clinical Impact:** Guarantees **100% leakage-free discretization** with well-balanced cohort sizes (`450–625` records per life stage) for clinical reporting (e.g., juvenile susceptibility to ringworm and ear mites) without discarding fine-grained numeric split thresholds for the classifier.

### 2.7. Categorical Encoding, Scale Check & Normalization Decision

- **What Was Done:** Encoded all **30 nominal/categorical predictors** using `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` fitted strictly on `X_train`, expanding `30` raw categorical columns into **`109` binary indicator columns** (`113` total features including the `4` numerical variables). Audited all 4 numerical feature scales (`temperature_celsius`: `36.30–41.00 °C`, range `4.70`, SD `0.58`; `age_years`: `0.10–14.70 yrs`, range `14.60`, SD `3.58`; `weight_kg`: `0.70–47.20 kg`, range `46.50`, SD `8.63`; `heart_rate_bpm`: `60.00–250.00 bpm`, range `190.00`, SD `39.98`).
- **Why It Was Necessary:** Nominal clinical categories (e.g., `breed`, `odor_profile`, `primary_location`) have no mathematical ordering, so label-encoding them as integers would impose artificial ordinal distances. Moreover, `heart_rate_bpm` has a **~69× larger standard deviation** (`39.98`) than `temperature_celsius` (`0.58`):
  - For **distance-based models (`kNN`)**, unscaled Euclidean distances would be completely dominated by heart rate and drown out body temperature and age; therefore, `StandardScaler()` fitted on `X_train` is **mandatory**.
  - For **tree-based models (`RandomForestClassifier`)**, splits evaluate one feature at a time using monotonic thresholds, making Random Forest **mathematically scale-invariant**—so numerical scaling is unnecessary and omitted to preserve interpretable native units.
- **Technical & Clinical Impact:** Prevents arbitrary ordinal distortion, gracefully handles unseen categories at inference time (`handle_unknown="ignore"`), and ensures a methodologically fair comparison between scaled kNN and scale-invariant Random Forest.

### 2.8. Strict No-Data-Leakage Pipeline Architecture (`ColumnTransformer` + `Pipeline`)

- **What Was Done:** Encapsulated all data-dependent transformations (`SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, and kNN `StandardScaler`) together with the estimator inside unified `scikit-learn` `ColumnTransformer` + `Pipeline` objects (`build_rf_pipeline()` and `build_knn_pipeline()`).
- **Why It Was Necessary:** Performing imputation, scaling, or one-hot encoding on the full dataset prior to `GroupShuffleSplit` leaks test-set medians, modes, means, standard deviations, and rare category vocabularies into the training phase. Separately preprocessing Tab 6 user inputs would also risk train/serve skew.
- **Technical & Clinical Impact:** Every transformer is fitted **exclusively on `X_train` (`n = 1,711`)** via `.fit(X_train, y_train)` and applied identically via `.predict()` / `.predict_proba()` to both the holdout `X_test` (`n = 432`) and live Tab 6 patient submissions—establishing a single, auditable, leakage-free inference pipeline.

### 2.9. Training-Set-Only Feature Importance & Dual Validation (Tab 4)

- **What Was Done:** Computed **aggregated Random Forest Gini importance** (summing the importances of each categorical predictor's one-hot child columns back to the `34` original feature names) and cross-validated categorical signal using an independent filter-based **Chi-Squared (`chi2`)** test—both strictly on `(X_train, y_train)`. Benchmarked a compact **Top-10 feature Random Forest** against the **full 34-feature Random Forest** on the unseen holdout set.
- **Why It Was Necessary:** Computing feature importance on the full dataset leaks test labels into feature selection. Furthermore, raw Gini importance on one-hot encoded matrices fragments categorical importance across 109 dummy columns, hiding the true importance of multi-category clinical attributes like `primary_location` and `odor_profile`.
- **Technical & Clinical Impact:**
  - **Strong Cross-Method Agreement:** Both Random Forest and Chi-Squared rank the **exact same Top 4 clinical features in identical order**—`primary_location` (RF `0.2788`, χ² `3,400.58`, `p = 4.69e-255`), `odor_profile` (RF `0.0888`, χ² `1,207.07`, `p = 3.86e-71`), `pruritus_level` (RF `0.0804`, χ² `1,131.87`, `p = 1.83e-111`), and `erythema_level` (RF `0.0712`, χ² `1,091.28`, `p = 5.42e-104`)—and **9 of the Top 10** RF features appear in the Chi-Squared Top 12. Consistent with Tab 2 box plots, all 4 numerical vitals fall outside the Top 14 (`temperature_celsius` is #15 at `0.0157`).
  - **Evidence-Based Retention Decision:** While the compact Top-10 model achieves **`88.43%`** accuracy (`11.57%` error), retaining all **34 features** raises holdout accuracy by **`+3.70` percentage points** to **`92.13%`** (`7.87%` error) because secondary signs (`hyperpigmentation`, `excoriations`, `broken_hairs`, `dry_coffee_ground`, `purulent_yellow_green`) sharpen boundaries between single and `Mixed / Comorbid` cases.

### 2.10. Model Selection (Random Forest vs. kNN) & Clinician-Friendly Tab 6 UX / Theme Design

- **What Was Done:**
  1. **Model Selection:** Selected `RandomForestClassifier(n_estimators=200, random_state=42)` over the distance-based benchmark `KNeighborsClassifier(n_neighbors=7)` with `StandardScaler`.
  2. **Tab 6 Form UX:** Surfaced the **Top-10 most important clinical features** (`primary_location`, `odor_profile`, `pruritus_level`, `erythema_level`, `alopecia`, `papules_pustules`, `greasy_seborrhea`, `annular_lesions`, `crusts_scale`, `black_greasy`) at the top of `st.form("prediction_form")`, while placing the remaining **24 secondary clinical/demographic inputs** inside a collapsible `st.expander` pre-populated with **training-set medians/modes**.
  3. **Boutique Vet Frontend Theme:** Configured `.streamlit/config.toml` with a warm, high-contrast pastel veterinary palette (`#FFFBF5` ivory background, `#F4EDE4` warm latte sidebar, `#E07A5F` terracotta accent, `#3D342F` dark espresso text), unified all Matplotlib/Seaborn charts around a consistent 5-class palette (`#6B9E78`, `#E07A5F`, `#6C8EAD`, `#E9B872`, `#B56576`), and embedded **self-contained inline SVGs** for the hero banner, subtle background paw pattern, sidebar mascot, and species-specific (`feline` vs. `canine`) Tab 6 prediction cards.
- **Why It Was Necessary:** High-dimensional one-hot clinical spaces (113 features) degrade Euclidean distance neighborhoods (curse of dimensionality), whereas Random Forest naturally captures non-linear rule conjunctions (e.g., `primary_location == 'ears'` + `odor_profile == 'yeasty|foul'` + `purulent_yellow_green == 'yes'` → `Mixed / Comorbid`). On the UX side, forcing clinicians to fill 34 inputs every visit causes form fatigue, whereas dropping 24 features sacrifices `3.70%` accuracy. Finally, external image URLs (Unsplash/Imgur) risk broken links or slow loading in cloud deployments.
- **Technical & Clinical Impact:** Random Forest outperforms scaled kNN by **`+12.04` percentage points** (`92.13%` vs. `80.09%`, cutting error rate from `19.91%` to `7.87%`). The two-tier Tab 6 form delivers **fast 10-field screening with full 34-feature accuracy**, and the inline-SVG warm theme ensures instant, zero-broken-link rendering and calm clinical readability on Streamlit Community Cloud.

---

## 3. Division of Work & AI Use Transparency

In full accordance with Istanbul University MIS academic integrity standards and Section 6 (*AI Use Statement*) of the course project guidelines, the table below transparently documents each stage of the project—clearly distinguishing **my analytical decisions and project ownership**, **the technical assistance provided by AI tools (Gemini & Antigravity)**, and **the verification steps performed on every output**.

### 3.1. Item-by-Item Responsibility Matrix

| Project Stage & Task | My Decisions & Project Ownership | AI Tool Assistance (Gemini & Antigravity) | Verification & Validation Performed |
| :--- | :--- | :--- | :--- |
| **1. Topic Ideation & Dataset Selection** | Rejected cliché textbook datasets, framed a realistic veterinary dermatology/otitis triage problem, sourced and selected `vet_clinical_dataset.csv`, and confirmed compliance with course rubrics and data ethics. | **Gemini** reviewed dataset eligibility against course requirements and flagged potential structural risks (high raw class count, repeat patient IDs, semantic `"unknown"` strings). | Inspected raw columns, species composition (`1,500` canine / `643` feline), class counts, and ethical anonymization directly in the CSV. |
| **2. Clinical Taxonomy & Target Grouping (`21 → 5` Classes)** | Identified that 21 raw labels with singleton classes (`n = 1`) would break stratification and clinical clarity; designed and approved the 5-class clinical consolidation hierarchy (`diagnosis_group`) and mandated dropping `final_diagnosis` from `X`. | **Gemini & Antigravity** drafted the `map_diagnosis_group()` Python mapping function and summary distribution script. | Cross-checked all 21 raw diagnoses against the 5 engineered groups to confirm 100% coverage (`2,143` rows) and medical coherence. |
| **3. Data Auditing & Leakage Prevention (`GroupShuffleSplit`)** | Established zero patient-level leakage as a strict architectural rule upon discovering `260` repeat-visit animals (`2,143` visits / `1,857` unique IDs); mandated `animal_id` exclusion, `GroupShuffleSplit`, and `ColumnTransformer` + `Pipeline` encapsulation. | **Gemini & Antigravity** implemented the `GroupShuffleSplit(test_size=0.2, random_state=42)` integration and unified `Pipeline` constructors (`build_rf_pipeline`, `build_knn_pipeline`). | Executed local runtime checks confirming `1,711` train / `432` test rows, `1,485` / `372` unique patients, and **`0` shared `animal_id` overlap**. |
| **4. Exploratory Data Visualization (Tab 2)** | Selected the 3 complementary chart families (Scatter, Histogram, Box Plot), defined default axes (`weight_kg` vs. `heart_rate_bpm`) and grouping selectors (`diagnosis_group` vs. `species`), and directed the physiological/clinical narrative. | **Antigravity & Gemini** generated Matplotlib/Seaborn plotting code, `st.selectbox` interactive widget templates, and clean figure lifecycle handling (`plt.close(fig)`). | Reviewed every plot interactively for axis labels, legend clarity, skewness/correlation accuracy (`r = -0.555`), and alignment with Tab 4 rankings. |
| **5. Data Pre-processing & Scale Check (Tab 3)** | Decided to distinguish technical `NaN`s (`0`) from semantic `"unknown"` (`1,022` / `47.69%`), selected fixed veterinary age cutoffs (`<1`, `1–3`, `3–7`, `7+`), and defined the normalization rationale (`StandardScaler` for kNN vs. scale-invariant RF). | **Antigravity & Gemini** coded the before/after audit tables, Pearson correlation heatmap, life-stage binning chart, and encoding dimensionality summary (`30 → 109`). | Cross-verified all pre/post counts, min/max/SD statistics, and life-stage totals directly against `data/vet_clinical_dataset.csv`. |
| **6. Feature Importance & Selection (Tab 4)** | Mandated training-set-only importance computation (`X_train`, `y_train`), requested dual validation via aggregated RF Gini importance + Chi-Squared (`chi2`), and designed the Top-10 vs. All-34 ablation experiment. | **Antigravity & Gemini** wrote the one-hot importance aggregation loop back to original column names, `chi2` computation, and horizontal bar visualization. | Validated clinical plausibility (top 4 exact agreement across both methods) and verified the `+3.70%` accuracy gain justifying retention of all 34 predictors. |
| **7. Model Training & Evaluation (Tab 5)** | Chose Random Forest (`n_estimators=200`) as the primary model and scaled kNN (`k=7`) as the comparative benchmark; specified Accuracy, Error Rate (`1 - Accuracy`), and 5×5 Confusion Matrix reporting without cherry-picking. | **Antigravity & Gemini** implemented `@st.cache_resource` model caching, evaluation metric computation, benchmark table rendering, and the Confusion Matrix heatmap. | Verified that metrics (`92.13%` RF vs. `80.09%` kNN) were computed strictly on unseen patients (`n = 432`) and inspected class-level recalls and error pairs. |
| **8. Prediction Interface & Boutique Vet Frontend Theme (Tab 6 & UI/UX)** | Directed the warm, pet-friendly boutique veterinary clinic aesthetic, specified the Top-10 primary + 24 pre-filled `st.expander` form UX, requested species-aware Cat/Dog result cards, and required persistent sidebar monitoring. | **Antigravity & Gemini** created `.streamlit/config.toml`, custom CSS metric/tab styling, zero-external-link inline SVGs (hero pets, paw background, mascot, species avatars), and unified Matplotlib palettes. | Launched the app locally across screen sizes and ran automated `AppTest` checks to verify all 6 tabs, live form predictions, dynamic SVG cards, and text contrast. |
| **9. Documentation, GitHub Management & Cloud Deployment** | Managed the public `pds-streamlit-0515240030` GitHub repository, organized project structure, verified dependency hygiene, deployed the live application to Streamlit Community Cloud, and took full academic responsibility for the submission. | **Gemini & Antigravity** assisted in structuring `README.md` sections, Markdown tables, and `requirements.txt` verification checks. | Audited every metric in `README.md` against `app.py` and raw CSV outputs, reviewed the AI Use Statement, and tested the live deployed app in an incognito browser window. |

### 3.2. Formal AI Use Statement

In strict compliance with Istanbul University's academic integrity policies and the *Programming for Data Science (YBSB3003)* project guidelines, I used generative AI tools strictly as **technical, coding, and documentation assistants** under my direct supervision:
- **Gemini** was used for architectural brainstorming, methodological risk checks (identifying data-leakage vectors and rare-class constraints), and structuring technical documentation.
- **Antigravity** was used for Python/Streamlit implementation acceleration, `scikit-learn` `ColumnTransformer`/`Pipeline` syntax assembly, `.streamlit/config.toml` theming, custom CSS/inline-SVG frontend styling, and automated debugging.

All **problem framing, clinical taxonomy rules, leakage-prevention mandates (`GroupShuffleSplit`), model selection criteria, evaluation interpretation, and final deployment decisions** were made, directed, and validated by me. I reviewed and understood every line of code in [`app.py`](app.py), verified all outputs locally against the raw dataset with zero metric manipulation, and confirmed that the application runs end-to-end without errors.

---

## 4. Repository Structure, Local Setup & References

### Repository Structure

```text
pds-streamlit-0515240030/
├── .streamlit/
│   └── config.toml               # Warm Boutique Vet Clinic pastel theme configuration
├── data/
│   └── vet_clinical_dataset.csv  # Veterinary clinical dermatology & otitis dataset (2,143 × 36)
├── app.py                        # Main 6-tab Streamlit application (strictly relative paths)
├── requirements.txt              # Minimal production dependencies (6 core libraries)
├── README.md                     # Comprehensive documentation, methodology, division of work & references
└── .gitignore                    # Excludes local virtual environments and cache files
```

### Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/HakanURAL06/pds-streamlit-0515240030.git
cd pds-streamlit-0515240030

# 2. Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install required packages
pip install -r requirements.txt

# 4. Launch the Streamlit web application
streamlit run app.py
```

The application opens automatically in your browser at `http://localhost:8501`.

### References

- **Dataset Source:**
  - Pili, L. (Author), & Mekusmekus [`@blaineee`] (Owner). (2026). *Veterinary Health Dataset: Veterinary dataset on pet and stray dermatological health in Metro Manila* (`vet_clinical_dataset.csv`, Version 6) [Dataset]. Kaggle. https://www.kaggle.com/datasets/blaineee/veterinary-health-and-parasitology-dataset *(License: Attribution 4.0 International, CC BY 4.0)*
- **Course & Data Mining Methodology:**
  - Kartal, E. *Programming for Data Science (YBSB3003) Lecture Notes*. Department of Management Information Systems, Faculty of Economics, Istanbul University.
  - Shearer, C. (2000). *The CRISP-DM Model: The New Blueprint for Data Mining*. Journal of Data Warehousing, 5(4), 13–22.
  - Wirth, R., & Hipp, J. (2000). *CRISP-DM: Towards a Standard Process Model for Data Mining*. Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining, 29–39.
- **Official Library Documentation & Software Papers:**
  - Streamlit Inc. *Streamlit Documentation*. https://docs.streamlit.io/
  - Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. https://scikit-learn.org/stable/
  - McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference (Pandas), 56–61. https://pandas.pydata.org/docs/
  - Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). *Array Programming with NumPy*. Nature, 585, 357–362. https://numpy.org/doc/
  - Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, 9(3), 90–95. https://matplotlib.org/stable/
  - Waskom, M. L. (2021). *seaborn: statistical data visualization*. Journal of Open Source Software, 6(60), 3021. https://seaborn.pydata.org/
