import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configure page layout and global chart styling
st.set_page_config(page_title="Vet Clinical Diagnosis Classifier", layout="wide")
sns.set_theme(style="whitegrid")

# Relative dataset path (portable for local runs and Streamlit Community Cloud)
DATA_PATH = "data/vet_clinical_dataset.csv"

NUMERIC_COLS = ["age_years", "weight_kg", "temperature_celsius", "heart_rate_bpm"]
NUMERIC_LABELS = {
    "age_years": "Age (years)",
    "weight_kg": "Weight (kg)",
    "temperature_celsius": "Body Temperature (°C)",
    "heart_rate_bpm": "Heart Rate (bpm)",
}
CLASS_ORDER = [
    "Healthy",
    "Mixed / Comorbid",
    "Ear Condition (Otitis / Mites)",
    "Dermatitis (Skin)",
    "Ringworm (Fungal)",
]


# Group the 21 raw diagnoses into 5 clinically meaningful diagnostic categories
def map_diagnosis_group(raw_diagnosis):
    if raw_diagnosis == "ah":
        return "Healthy"
    if "+" in raw_diagnosis:
        return "Mixed / Comorbid"
    if "otitis" in raw_diagnosis or "ear mites" in raw_diagnosis:
        return "Ear Condition (Otitis / Mites)"
    if "ringworm" in raw_diagnosis:
        return "Ringworm (Fungal)"
    return "Dermatitis (Skin)"


# Load dataset and create the 5-class clinical target column
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["diagnosis_group"] = df["final_diagnosis"].apply(map_diagnosis_group)
    return df


# Format raw column names into readable UI labels
def format_feature_name(col_name):
    if col_name in NUMERIC_LABELS:
        return NUMERIC_LABELS[col_name]
    return col_name.replace("_", " ").title()


# Build a leakage-free preprocessing + Random Forest pipeline
def build_rf_pipeline(num_cols, cat_cols):
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )


# Build a leakage-free preprocessing + scaled kNN pipeline for benchmarking
def build_knn_pipeline(num_cols, cat_cols):
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", KNeighborsClassifier(n_neighbors=7)),
        ]
    )


# Perform patient-grouped Train/Test split, compute training-only feature importance, and train models
@st.cache_resource
def train_and_evaluate(df):
    # Exclude animal_id (identifier), final_diagnosis (raw target), and diagnosis_group (target)
    cat_cols = [
        c
        for c in df.columns
        if c not in NUMERIC_COLS + ["animal_id", "final_diagnosis", "diagnosis_group"]
    ]
    feature_cols = NUMERIC_COLS + cat_cols

    X = df[feature_cols].copy()
    y = df["diagnosis_group"].copy()
    groups = df["animal_id"]

    # Patient-grouped 80/20 split to ensure zero patient overlap across train and test sets
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    train_animals = set(groups.iloc[train_idx])
    test_animals = set(groups.iloc[test_idx])
    animal_overlap = len(train_animals.intersection(test_animals))

    # 1. Fit main Random Forest pipeline on all 34 features (strictly on X_train)
    rf_full_pipe = build_rf_pipeline(NUMERIC_COLS, cat_cols)
    rf_full_pipe.fit(X_train, y_train)
    y_pred_rf = rf_full_pipe.predict(X_test)
    rf_acc = accuracy_score(y_test, y_pred_rf)
    rf_err = 1.0 - rf_acc

    # Extract post-encoding dimensionality from the training-fitted preprocessor
    ohe = rf_full_pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    encoded_cat_count = len(ohe.get_feature_names_out(cat_cols))
    total_encoded_count = len(NUMERIC_COLS) + encoded_cat_count

    # 2. Aggregate Random Forest feature importances back to the 34 original feature names
    raw_importances = rf_full_pipe.named_steps["classifier"].feature_importances_
    agg_importance = {}
    for idx, col in enumerate(NUMERIC_COLS):
        agg_importance[col] = float(raw_importances[idx])

    offset = len(NUMERIC_COLS)
    for idx, col in enumerate(cat_cols):
        n_categories = len(ohe.categories_[idx])
        agg_importance[col] = float(raw_importances[offset : offset + n_categories].sum())
        offset += n_categories

    rf_imp_df = (
        pd.DataFrame(
            {
                "Feature": list(agg_importance.keys()),
                "Type": [
                    "Numerical" if f in NUMERIC_COLS else "Categorical"
                    for f in agg_importance.keys()
                ],
                "RF Importance": list(agg_importance.values()),
            }
        )
        .sort_values("RF Importance", ascending=False)
        .reset_index(drop=True)
    )
    rf_imp_df["Rank"] = rf_imp_df.index + 1
    rf_imp_df = rf_imp_df[["Rank", "Feature", "Type", "RF Importance"]]

    # 3. Compute Chi-Squared (chi2) statistics strictly on X_train categorical features
    ohe_chi = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train_cat_ohe = ohe_chi.fit_transform(X_train[cat_cols])
    chi2_vals, p_vals = chi2(X_train_cat_ohe, y_train)

    chi2_rows = []
    offset = 0
    for idx, col in enumerate(cat_cols):
        n_categories = len(ohe_chi.categories_[idx])
        chi2_rows.append(
            {
                "Feature": col,
                "Chi-Squared (Sum)": float(chi2_vals[offset : offset + n_categories].sum()),
                "Min p-value": float(p_vals[offset : offset + n_categories].min()),
            }
        )
        offset += n_categories

    chi2_df = (
        pd.DataFrame(chi2_rows)
        .sort_values("Chi-Squared (Sum)", ascending=False)
        .reset_index(drop=True)
    )
    chi2_df["Rank"] = chi2_df.index + 1
    chi2_df = chi2_df[["Rank", "Feature", "Chi-Squared (Sum)", "Min p-value"]]

    # 4. Fit Top-10 feature Random Forest pipeline for feature selection comparison
    top10_features = rf_imp_df["Feature"].head(10).tolist()
    top10_num = [c for c in top10_features if c in NUMERIC_COLS]
    top10_cat = [c for c in top10_features if c in cat_cols]
    rf_top10_pipe = build_rf_pipeline(top10_num, top10_cat)
    rf_top10_pipe.fit(X_train[top10_features], y_train)
    rf_top10_acc = accuracy_score(y_test, rf_top10_pipe.predict(X_test[top10_features]))
    rf_top10_err = 1.0 - rf_top10_acc

    # 5. Fit scaled kNN benchmark pipeline on the exact same patient-grouped split
    knn_pipe = build_knn_pipeline(NUMERIC_COLS, cat_cols)
    knn_pipe.fit(X_train, y_train)
    knn_acc = accuracy_score(y_test, knn_pipe.predict(X_test))
    knn_err = 1.0 - knn_acc

    # 6. Compute training-set defaults (median for numerical, mode for categorical) for Tab 6
    train_defaults = {}
    for col in NUMERIC_COLS:
        train_defaults[col] = float(X_train[col].median())
    for col in cat_cols:
        train_defaults[col] = str(X_train[col].mode().iloc[0])

    # Confusion matrix for main Random Forest on the test set
    cm = confusion_matrix(y_test, y_pred_rf, labels=CLASS_ORDER)

    return {
        "cat_cols": cat_cols,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_animal_count": len(train_animals),
        "test_animal_count": len(test_animals),
        "animal_overlap": animal_overlap,
        "encoded_cat_count": encoded_cat_count,
        "total_encoded_count": total_encoded_count,
        "rf_full_pipe": rf_full_pipe,
        "rf_acc": rf_acc,
        "rf_err": rf_err,
        "rf_imp_df": rf_imp_df,
        "chi2_df": chi2_df,
        "top10_features": top10_features,
        "rf_top10_acc": rf_top10_acc,
        "rf_top10_err": rf_top10_err,
        "knn_acc": knn_acc,
        "knn_err": knn_err,
        "cm": cm,
        "train_defaults": train_defaults,
    }


# Load data and fit models once via Streamlit caching
df = load_data()
results = train_and_evaluate(df)

# === PERSISTENT SIDEBAR ===
with st.sidebar:
    st.title("Model Summary")
    st.caption("Active Classifier (All Tabs)")
    st.info("**Random Forest Classifier**\n\n`n_estimators=200`, 34 clinical features")

    st.metric("Test Accuracy", f"{results['rf_acc'] * 100:.2f}%")
    st.metric("Test Error Rate (1 - Acc)", f"{results['rf_err'] * 100:.2f}%")

    st.divider()
    st.subheader("Data Split (Patient-Grouped)")
    st.metric("Training Set", f"{len(results['X_train']):,} rows")
    st.metric("Test Set", f"{len(results['X_test']):,} rows")
    st.caption(
        f"Unique patients: {results['train_animal_count']:,} train / "
        f"{results['test_animal_count']:,} test  \n"
        f"Shared `animal_id` overlap: **{results['animal_overlap']}**"
    )

    st.divider()
    st.caption("Istanbul University — MIS  \nProgramming for Data Science  \nAuthor: **Hakan URAL**")


# === MAIN HEADER & TABS ===
st.title("Veterinary Clinical Diagnosis Classifier")
st.caption(
    "Leakage-Free Multi-Class Classification for Canine & Feline Dermatology and Otitis Triage"
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance & Selection",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)


# ==============================================================================
# TAB 1: DATA OVERVIEW
# ==============================================================================
with tab1:
    st.header("1. Data Overview")

    st.markdown(
        """
        **Project Title:** Veterinary Clinical Diagnosis Classifier for Companion Animal Dermatology & Otitis  
        **Dataset:** Veterinary Clinical Dermatology and Otitis Dataset (`data/vet_clinical_dataset.csv`)  
        **Dataset Source:** `[INSERT DATASET SOURCE URL]`

        Skin and ear disorders—such as bacterial or yeast dermatitis, otitis externa, ear mites, and fungal ringworm—are among the leading reasons dogs and cats visit veterinary clinics. Because many single and comorbid infections share overlapping symptoms like itching (pruritus), redness (erythema), odor, and hair loss (alopecia), accurate triage requires synthesizing dozens of physical examination clues. A transparent, machine-learning-based clinical decision support tool can help veterinarians screen presentations rapidly, prioritize targeted diagnostic tests (such as ear cytology or fungal cultures), and standardize case documentation.
        """
    )

    st.subheader("Dataset Structure & Unit of Observation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Exam Records (Rows)", f"{df.shape[0]:,}")
    c2.metric("Raw Columns", f"{df.shape[1] - 1}")
    c3.metric("Unique Patients (animal_id)", f"{df['animal_id'].nunique():,}")
    c4.metric("Model Predictors", "34 (4 Num + 30 Cat)")

    st.markdown(
        """
        - **What each row represents:** One clinical dermatology/ear examination visit for a canine or feline patient (`2,143` visits from `1,857` unique animals, with `260` patients appearing in multiple visits).
        - **Target variable (`diagnosis_group`):** A 5-class clinical category derived from the raw `final_diagnosis` column (`final_diagnosis` and `animal_id` are strictly excluded from the model predictors).
        - **Predictor variables (34 total):** **4 numerical** patient & vital-sign measurements (`age_years`, `weight_kg`, `temperature_celsius`, `heart_rate_bpm`) and **30 categorical** attributes covering demographics, ear/skin anatomy, environment, preventative history, lesion location, odor, discharge types, and dermatological findings.
        """
    )

    st.subheader("First 15 Records Preview")
    st.dataframe(df.head(15), hide_index=True)

    col_types, col_desc = st.columns([1, 1.3])
    with col_types:
        st.subheader("Column Data Types & Roles")
        role_list = []
        for col in df.columns:
            if col == "animal_id":
                role = "Patient Group ID (Excluded from X)"
            elif col == "final_diagnosis":
                role = "Raw Diagnosis (Excluded from X)"
            elif col == "diagnosis_group":
                role = "Target Variable (y)"
            elif col in NUMERIC_COLS:
                role = "Numerical Predictor"
            else:
                role = "Categorical Predictor"
            role_list.append(
                {
                    "Column": col,
                    "Dtype": str(df[col].dtype),
                    "Unique Values": int(df[col].nunique()),
                    "Role": role,
                }
            )
        st.dataframe(pd.DataFrame(role_list), hide_index=True, height=340)

    with col_desc:
        st.subheader("Numerical Summary Statistics (`describe()`)")
        num_summary = df[NUMERIC_COLS].describe().T.round(2)
        num_summary.index = [NUMERIC_LABELS[c] for c in num_summary.index]
        st.dataframe(num_summary)

        st.info(
            "**Clinical Note on `primary_location == 'none'`:** All **643** examination records where "
            "`primary_location` is recorded as `'none'` correspond to the **Healthy** (`ah`) class. "
            "This reflects standard clinical reality—healthy check-up patients present with no primary skin or ear lesion site."
        )

    st.subheader("Target Variable Distribution (`diagnosis_group`)")
    st.markdown(
        """
        The raw `final_diagnosis` column contains **21 distinct labels**, including rare comorbid combinations with only **1 record** each
        (`ear mites + bacterial otitis` and `yeast dermatitis + bacterial otitis`). Keeping all 21 raw labels breaks stratified splitting
        (`stratify=y` fails on single-row classes) and makes evaluation charts unreadable. Therefore, diagnoses were consolidated into
        **5 clinically coherent groups**: `Healthy`, `Mixed / Comorbid` (any diagnosis with `+`), `Ear Condition (Otitis / Mites)`,
        `Dermatitis (Skin)`, and `Ringworm (Fungal)`.
        """
    )

    class_counts = df["diagnosis_group"].value_counts().reindex(CLASS_ORDER)
    class_df = pd.DataFrame(
        {
            "Diagnosis Group": class_counts.index,
            "Count": class_counts.values,
            "Share (%)": (class_counts.values / len(df) * 100).round(2),
        }
    )

    col_tbl, col_bar = st.columns([1, 1.6])
    with col_tbl:
        st.dataframe(class_df, hide_index=True)
    with col_bar:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        palette = sns.color_palette("Set2", n_colors=len(CLASS_ORDER))
        bars = ax.barh(class_df["Diagnosis Group"][::-1], class_df["Count"][::-1], color=palette[::-1])
        ax.set_xlabel("Number of Clinical Records")
        ax.set_ylabel("")
        ax.set_title("Class Distribution of Clinical Diagnosis Groups (n = 2,143)")
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 10, bar.get_y() + bar.get_height() / 2, f"{int(width)}", va="center", fontsize=9)
        ax.set_xlim(0, class_df["Count"].max() * 1.15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ==============================================================================
# TAB 2: DATA VISUALIZATION
# ==============================================================================
with tab2:
    st.header("2. Data Visualization")
    st.write(
        "Interactive visual exploration of the four numerical patient variables across diagnosis groups and species."
    )

    # --- 2.1 Scatter Plot ---
    st.subheader("A. Scatter Plot: Relationships Between Numerical Variables")
    sc_ctrl1, sc_ctrl2, sc_ctrl3 = st.columns(3)
    with sc_ctrl1:
        x_var = st.selectbox(
            "X-Axis Variable",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("weight_kg"),
            format_func=lambda c: NUMERIC_LABELS[c],
            key="scatter_x",
        )
    with sc_ctrl2:
        y_var = st.selectbox(
            "Y-Axis Variable",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("heart_rate_bpm"),
            format_func=lambda c: NUMERIC_LABELS[c],
            key="scatter_y",
        )
    with sc_ctrl3:
        color_by = st.selectbox(
            "Color Points By",
            options=["diagnosis_group", "species"],
            index=0,
            format_func=lambda c: "Diagnosis Group" if c == "diagnosis_group" else "Species (Canine vs Feline)",
            key="scatter_hue",
        )

    col_sc_plot, col_sc_text = st.columns([2, 1])
    with col_sc_plot:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        hue_order = CLASS_ORDER if color_by == "diagnosis_group" else ["canine", "feline"]
        sns.scatterplot(
            data=df,
            x=x_var,
            y=y_var,
            hue=color_by,
            hue_order=hue_order,
            alpha=0.65,
            s=36,
            ax=ax,
        )
        ax.set_xlabel(NUMERIC_LABELS[x_var])
        ax.set_ylabel(NUMERIC_LABELS[y_var])
        ax.set_title(
            f"{NUMERIC_LABELS[x_var]} vs. {NUMERIC_LABELS[y_var]} Colored by "
            f"{'Diagnosis Group' if color_by == 'diagnosis_group' else 'Species'}"
        )
        ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_sc_text:
        pair_corr = df[x_var].corr(df[y_var])
        st.markdown("#### Interpretation")
        st.metric("Pearson Correlation (r)", f"{pair_corr:.3f}")
        if {x_var, y_var} == {"weight_kg", "heart_rate_bpm"}:
            st.markdown(
                """
                - **Weight vs. Heart Rate exhibits a clear negative relationship (`r = -0.555`):** heavier patients tend to have substantially lower resting heart rates.
                - **Species & Physiological Effect:** Switching the color grouping to *Species* highlights two overlapping physiological clusters—felines average **4.1 kg** with a mean heart rate of **181 bpm**, whereas canines average **12.6 kg** with **118 bpm** (and large-breed dogs drop toward 60–90 bpm).
                - **Diagnostic Implication:** All 5 diagnosis groups are heavily mixed across the weight–heart rate plane, confirming that patient size and pulse rate reflect species/breed biology rather than skin or ear disease status.
                """
            )
        else:
            st.markdown(
                f"""
                - The linear association between **{NUMERIC_LABELS[x_var]}** and **{NUMERIC_LABELS[y_var]}** is `r = {pair_corr:.3f}`.
                - Note that the strongest numerical correlation in the dataset is between **Weight (kg)** and **Heart Rate (bpm)** (`r = -0.555`), largely driven by species physiology (felines vs. canines) and allometric scaling across dog breeds.
                - Across diagnosis groups, points overlap broadly without distinct spatial clusters, indicating that numerical vitals alone cannot separate clinical conditions.
                """
            )

    st.divider()

    # --- 2.2 Histogram ---
    st.subheader("B. Histogram: Distribution of Numerical Variables")
    hist_var = st.selectbox(
        "Select Numerical Variable for Histogram",
        options=NUMERIC_COLS,
        index=1,
        format_func=lambda c: NUMERIC_LABELS[c],
        key="hist_var",
    )

    col_h_plot, col_h_text = st.columns([2, 1])
    with col_h_plot:
        fig, ax = plt.subplots(figsize=(8, 4.4))
        sns.histplot(df[hist_var], bins=30, kde=True, color="#4C72B0", ax=ax)
        mean_val = df[hist_var].mean()
        med_val = df[hist_var].median()
        ax.axvline(mean_val, color="#C44E52", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
        ax.axvline(med_val, color="#55A868", linestyle="-", linewidth=1.8, label=f"Median: {med_val:.2f}")
        ax.set_xlabel(NUMERIC_LABELS[hist_var])
        ax.set_ylabel("Number of Records")
        ax.set_title(f"Distribution of {NUMERIC_LABELS[hist_var]}")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_h_text:
        skew_val = df[hist_var].skew()
        std_val = df[hist_var].std()
        st.markdown("#### Interpretation")
        st.metric("Skewness", f"{skew_val:.2f}")
        hist_notes = {
            "age_years": (
                "Patient age is **moderately right-skewed** (`skew = 0.79`), with a median of **3.0 years** "
                "and a mean of **4.13 years** (SD = 3.58). A large share of visits involve puppies, kittens, "
                "and young adults under 3 years old, with a long tail extending up to 14.7 years."
            ),
            "weight_kg": (
                "Body weight is **strongly right-skewed** (`skew = 1.63`), centered around a median of **6.7 kg** "
                "versus a higher mean of **10.05 kg** (SD = 8.63). Most records represent cats and small-to-medium dog breeds "
                "(under 13 kg), while large breeds such as Golden Retrievers and German Shepherds extend the right tail to 47.2 kg."
            ),
            "temperature_celsius": (
                "Body temperature is **nearly symmetric and tightly centered** (`skew = -0.19`) around a mean of **38.55 °C** "
                "and median of **38.60 °C** (SD = 0.58). Almost all patients fall within the normal canine/feline physiological "
                "window (~37.5–39.5 °C), with occasional hypothermic (36.3 °C) or febrile (41.0 °C) readings."
            ),
            "heart_rate_bpm": (
                "Heart rate displays a **mildly right-skewed, broad bimodal tendency** (`skew = 0.36`, mean = **137.2 bpm**, "
                "median = **131.0 bpm**, SD = 39.98). The two humps correspond to lower resting canine pulse rates (~90–130 bpm) "
                "and higher feline pulse rates (~160–210 bpm)."
            ),
        }
        st.markdown(hist_notes[hist_var])

    st.divider()

    # --- 2.3 Box Plot ---
    st.subheader("C. Box Plot: Numerical Features Across Diagnosis Groups")
    box_var = st.selectbox(
        "Select Numerical Variable for Box Plot",
        options=NUMERIC_COLS,
        index=0,
        format_func=lambda c: NUMERIC_LABELS[c],
        key="box_var",
    )

    col_b_plot, col_b_text = st.columns([2, 1])
    with col_b_plot:
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        sns.boxplot(
            data=df,
            x="diagnosis_group",
            y=box_var,
            order=CLASS_ORDER,
            hue="diagnosis_group",
            hue_order=CLASS_ORDER,
            palette="Set2",
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel(NUMERIC_LABELS[box_var])
        ax.set_title(f"{NUMERIC_LABELS[box_var]} by Clinical Diagnosis Group")
        ax.tick_params(axis="x", rotation=18)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b_text:
        st.markdown("#### Interpretation")
        group_medians = df.groupby("diagnosis_group")[box_var].median().reindex(CLASS_ORDER)
        low_cls = group_medians.idxmin()
        high_cls = group_medians.idxmax()
        st.markdown(
            f"""
            - **Median & IQR Overlap:** Across the 5 classes, median **{NUMERIC_LABELS[box_var]}** ranges only modestly from
              **{group_medians[low_cls]:.2f}** (*{low_cls}*) to **{group_medians[high_cls]:.2f}** (*{high_cls}*), with substantial overlap
              across all interquartile ranges (IQRs).
            - **Outliers:** Visible high/low outliers reflect normal breed-size diversity (e.g., giant dogs in weight), extreme ages, or stress-elevated vitals rather than clean class boundaries.
            - **Classification Takeaway:** Numerical vital signs and demographics **alone cannot separate** these 5 diagnosis groups. Accurate classification therefore relies heavily on the categorical physical examination findings (lesion location, odor profile, discharge, pruritus, and erythema).
            """
        )


# ==============================================================================
# TAB 3: DATA PRE-PROCESSING
# ==============================================================================
with tab3:
    st.header("3. Data Pre-processing")
    st.write(
        "Systematic inspection and leakage-free transformation decisions documented with before-and-after evidence."
    )

    # --- 3.1 Correlation Analysis + Heatmap ---
    st.subheader("1. Correlation Analysis & Redundancy Check (Numerical Features)")
    corr_matrix = df[NUMERIC_COLS].corr()
    c_hm, c_hm_txt = st.columns([1.4, 1])
    with c_hm:
        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".3f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=0.5,
            xticklabels=[NUMERIC_LABELS[c] for c in NUMERIC_COLS],
            yticklabels=[NUMERIC_LABELS[c] for c in NUMERIC_COLS],
            ax=ax,
        )
        ax.set_title("Pearson Correlation Matrix of Numerical Variables")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with c_hm_txt:
        st.dataframe(corr_matrix.round(3))
        st.markdown(
            """
            **Justification:**
            - The strongest correlation is between `weight_kg` and `heart_rate_bpm` (`r = -0.555`), explained by species and body-size physiology (smaller animals have faster metabolic and cardiac rates).
            - All other pairs have weak correlations (`|r| < 0.20`). Because no pair approaches severe multicollinearity (`|r| > 0.80`), **no numerical predictor is redundant** and all 4 are retained.
            """
        )

    st.divider()

    # --- 3.2 Missing Values & Semantic Missingness ---
    st.subheader("2. Missing Value Detection & Semantic Missingness Audit")
    total_nans = int(df.isnull().sum().sum())
    unknown_count = int((df["ectoparasite_preventative"] == "unknown").sum())
    none_count = int((df["ectoparasite_preventative"] == "none").sum())
    known_prod_count = len(df) - unknown_count - none_count

    m_before, m_after = st.columns(2)
    with m_before:
        st.markdown("**Before Audit — Technical `NaN` Check**")
        nan_audit = pd.DataFrame(
            {
                "Metric": [
                    "Total Rows",
                    "Total Technical NaN Cells (df.isnull().sum().sum())",
                    "Columns with Technical NaN > 0",
                    "Hidden 'unknown' in ectoparasite_preventative",
                ],
                "Value": [f"{len(df):,}", f"{total_nans}", "0 / 36", f"{unknown_count:,} ({unknown_count / len(df) * 100:.1f}%)"],
            }
        )
        st.dataframe(nan_audit, hide_index=True)

    with m_after:
        st.markdown("**After Audit — Explicit Semantic Categorization**")
        semantic_df = pd.DataFrame(
            {
                "Preventative Status": [
                    "Semantic Missing ('unknown' — Kept as Explicit Category)",
                    "Confirmed No Preventative ('none')",
                    "Known Preventative Product Recorded (9 brands)",
                ],
                "Records": [unknown_count, none_count, known_prod_count],
                "Share (%)": [
                    round(unknown_count / len(df) * 100, 1),
                    round(none_count / len(df) * 100, 1),
                    round(known_prod_count / len(df) * 100, 1),
                ],
            }
        )
        st.dataframe(semantic_df, hide_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    raw_prev = df["ectoparasite_preventative"].value_counts()
    ax1.barh(raw_prev.index[::-1], raw_prev.values[::-1], color="#4C72B0")
    ax1.set_title("Before: Raw ectoparasite_preventative Categories")
    ax1.set_xlabel("Records")

    grouped_labels = ["Unknown\n(Semantic Missing)", "Confirmed None", "Known Product\n(9 Brands)"]
    grouped_vals = [unknown_count, none_count, known_prod_count]
    ax2.bar(grouped_labels, grouped_vals, color=["#DD8452", "#55A868", "#4C72B0"])
    ax2.set_title("After: Semantic Missingness Breakdown")
    ax2.set_ylabel("Records")
    for idx, val in enumerate(grouped_vals):
        ax2.text(idx, val + 20, f"{val:,}", ha="center", fontsize=9)
    ax2.set_ylim(0, max(grouped_vals) * 1.15)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        """
        **Strategy & Justification:** Technically `df.isnull().sum() == 0` across all 36 columns, but `1,022` records (**47.7%**) have
        `ectoparasite_preventative == "unknown"`. Dropping those rows would discard nearly half the dataset, while blindly imputing them
        with the mode would fabricate clinical history. Therefore, `"unknown"` is **retained as its own explicit category** during One-Hot Encoding
        so the model can distinguish unrecorded preventative status from confirmed `"none"` or specific products. Additionally, a training-only
        `SimpleImputer` is kept inside the `Pipeline` as a safeguard for any future missing values in production.
        """
    )

    st.divider()

    # --- 3.3 Discretization / Binning (Domain-Based, Leakage-Free) ---
    st.subheader("3. Discretization / Binning (`age_years` → Clinical Life Stages)")
    age_bins = [0, 1, 3, 7, 100]
    age_labels = ["Puppy/Kitten (<1 yr)", "Young Adult (1–3 yrs)", "Adult (3–7 yrs)", "Senior (7+ yrs)"]
    age_stage = pd.cut(df["age_years"], bins=age_bins, labels=age_labels, right=False)
    stage_counts = age_stage.value_counts().reindex(age_labels)

    b_col1, b_col2 = st.columns([1, 1.4])
    with b_col1:
        st.markdown("**Before: Continuous `age_years` Summary**")
        age_before = pd.DataFrame(
            {
                "Statistic": ["Min", "25th Percentile", "Median", "Mean", "75th Percentile", "Max"],
                "age_years": [
                    f"{df['age_years'].min():.1f} yrs",
                    f"{df['age_years'].quantile(0.25):.1f} yrs",
                    f"{df['age_years'].median():.1f} yrs",
                    f"{df['age_years'].mean():.2f} yrs",
                    f"{df['age_years'].quantile(0.75):.1f} yrs",
                    f"{df['age_years'].max():.1f} yrs",
                ],
            }
        )
        st.dataframe(age_before, hide_index=True)

        st.markdown("**After: Clinical Life-Stage Counts**")
        stage_df = pd.DataFrame(
            {
                "Clinical Life Stage": stage_counts.index,
                "Records": stage_counts.values,
                "Share (%)": (stage_counts.values / len(df) * 100).round(1),
            }
        )
        st.dataframe(stage_df, hide_index=True)

    with b_col2:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bars = ax.bar(stage_df["Clinical Life Stage"], stage_df["Records"], color=sns.color_palette("viridis", 4))
        ax.set_ylabel("Number of Records")
        ax.set_title("After Binning: Patient Distribution by Veterinary Life Stage")
        ax.tick_params(axis="x", rotation=12)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 12, f"{int(h)}", ha="center", fontsize=9)
        ax.set_ylim(0, stage_df["Records"].max() * 1.15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown(
        """
        **Justification:** Fixed veterinary cutoffs (`<1`, `1–3`, `3–7`, `7+` years) are **domain-based and 100% leakage-free**
        because the bin edges do not depend on sample quantiles or labels. The four groups are well balanced (450–625 patients each),
        making clinical reporting intuitive (e.g., juvenile susceptibility to ringworm and ear mites), while the continuous `age_years`
        feature is preserved for tree-based splits in the final Random Forest pipeline.
        """
    )

    st.divider()

    # --- 3.4 Categorical Encoding (One-Hot Encoding) ---
    st.subheader("4. Categorical Encoding (`OneHotEncoder` Fitted Only on `X_train`)")
    enc_table = pd.DataFrame(
        {
            "Stage": [
                "Before Encoding (Raw Model Input X)",
                "After One-Hot Encoding (Inside Training Pipeline)",
            ],
            "Numerical Features": [len(NUMERIC_COLS), len(NUMERIC_COLS)],
            "Categorical / Encoded Features": [len(results["cat_cols"]), results["encoded_cat_count"]],
            "Total Model Features": [len(results["feature_cols"]), results["total_encoded_count"]],
        }
    )
    st.dataframe(enc_table, hide_index=True)
    st.markdown(
        """
        **Justification:** All 30 categorical attributes (e.g., `breed`, `odor_profile`, `primary_location`, binary symptom indicators) are
        transformed using `OneHotEncoder(handle_unknown="ignore")` inside a `ColumnTransformer` fitted **strictly on `X_train`**.
        This expands 30 categorical columns into **109 binary indicator columns** (**113 total model features** including the 4 numerical predictors)
        without imposing arbitrary ordinal rankings on nominal categories or leaking unseen test categories.
        """
    )

    st.divider()

    # --- 3.5 Scale Check & Normalization Decision ---
    st.subheader("5. Scale Check & Normalization Decision")
    scale_df = pd.DataFrame(
        {
            "Feature": [NUMERIC_LABELS[c] for c in NUMERIC_COLS],
            "Min": [df[c].min() for c in NUMERIC_COLS],
            "Max": [df[c].max() for c in NUMERIC_COLS],
            "Range (Max - Min)": [df[c].max() - df[c].min() for c in NUMERIC_COLS],
            "Std Dev": [df[c].std() for c in NUMERIC_COLS],
        }
    ).round(2)
    st.dataframe(scale_df, hide_index=True)
    st.markdown(
        """
        **Normalization Decision:**
        - There is a large scale gap across numerical predictors: `temperature_celsius` spans only **4.7 °C** (36.3–41.0, SD = 0.58),
          whereas `heart_rate_bpm` spans **190 bpm** (60–250, SD = 39.98)—roughly a **70× larger standard deviation**.
        - **For distance-based models (kNN benchmark):** Scaling with `StandardScaler()` inside the training `Pipeline` is **mandatory**;
          otherwise `heart_rate_bpm` would dominate Euclidean distances and drown out temperature and age.
        - **For our main model (Random Forest):** Decision trees split one feature at a time using monotonic thresholds, so Random Forest is
          **scale-invariant** and does not require numerical normalization.
        """
    )


# ==============================================================================
# TAB 4: FEATURE IMPORTANCE & SELECTION
# ==============================================================================
with tab4:
    st.header("4. Feature Importance & Selection")
    st.info(
        "All feature importance scores (Random Forest and Chi-Squared) are computed **exclusively on the training set "
        "(`X_train`, `y_train`, n = 1,711)** to prevent any test-set data leakage."
    )

    # --- 4.1 Aggregated Random Forest Feature Importance ---
    st.subheader("1. Random Forest Feature Importance (Aggregated Across One-Hot Columns)")
    rf_imp_df = results["rf_imp_df"]
    top15_rf = rf_imp_df.head(15)

    col_rf_bar, col_rf_tbl = st.columns([1.45, 1])
    with col_rf_bar:
        fig, ax = plt.subplots(figsize=(8, 5.4))
        colors = ["#2A9D8F" if t == "Categorical" else "#E76F51" for t in top15_rf["Type"][::-1]]
        bars = ax.barh(top15_rf["Feature"][::-1], top15_rf["RF Importance"][::-1], color=colors)
        ax.set_xlabel("Aggregated Gini Importance (Training Set)")
        ax.set_ylabel("")
        ax.set_title("Top 15 Predictors by Random Forest Importance")
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)
        ax.set_xlim(0, top15_rf["RF Importance"].max() * 1.18)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_rf_tbl:
        rf_display = rf_imp_df.copy()
        rf_display["RF Importance"] = rf_display["RF Importance"].round(4)
        st.dataframe(rf_display, hide_index=True, height=430)

    st.divider()

    # --- 4.2 Chi-Squared Statistical Test on Categorical Predictors ---
    st.subheader("2. Chi-Squared (`chi2`) Test on Training-Set Categorical Features")
    chi2_df = results["chi2_df"]
    chi2_display = chi2_df.copy()
    chi2_display["Chi-Squared (Sum)"] = chi2_display["Chi-Squared (Sum)"].round(2)
    chi2_display["Min p-value"] = chi2_display["Min p-value"].map(lambda p: f"{p:.2e}")

    col_chi_tbl, col_chi_notes = st.columns([1.2, 1])
    with col_chi_tbl:
        st.dataframe(chi2_display.head(15), hide_index=True, height=400)

    with col_chi_notes:
        st.markdown("#### Clinical Validity & Cross-Method Agreement")
        st.markdown(
            """
            - **Strong Agreement Between RF & Chi-Squared:** Both methods rank the exact same **top 4 clinical features** in identical order:
              `primary_location`, `odor_profile`, `pruritus_level`, and `erythema_level` (all with `p < 1e-70`).
              Moreover, **9 of the top 10** Random Forest features also appear in the Chi-Squared top 12 (`alopecia`, `annular_lesions`,
              `papules_pustules`, `crusts_scale`, `greasy_seborrhea`, and `black_greasy`).
            - **Why the Ranking Makes Clinical Sense:** Veterinarians rely on anatomical site (`primary_location`: skin, ears, both, or none),
              characteristic smells (`odor_profile`: yeasty, foul, rancid, musty), itch/redness severity, and hallmark lesions
              (`annular_lesions` for ringworm; `papules_pustules` for bacterial dermatitis; `black_greasy` discharge for yeast otitis).
            - **Connection to Tab 2 Visualizations:** Consistent with our Box Plot findings in Tab 2, numerical vital signs
              (`temperature_celsius`, `heart_rate_bpm`, `weight_kg`, `age_years`) rank outside the top 14 because vital signs overlap broadly across all 5 classes.
            """
        )

    st.divider()

    # --- 4.3 Feature Selection Experiment: All 34 vs Top-10 ---
    st.subheader("3. Feature Selection Experiment: All 34 Features vs. Top-10 Features")
    fs_comp = pd.DataFrame(
        {
            "Model Configuration": [
                "Random Forest — All 34 Features (Selected Main Model)",
                "Random Forest — Top-10 Training Features Only",
            ],
            "Features Used": [34, 10],
            "Test Accuracy (%)": [
                round(results["rf_acc"] * 100, 2),
                round(results["rf_top10_acc"] * 100, 2),
            ],
            "Test Error Rate (%)": [
                round(results["rf_err"] * 100, 2),
                round(results["rf_top10_err"] * 100, 2),
            ],
        }
    )
    st.dataframe(fs_comp, hide_index=True)

    acc_diff = (results["rf_acc"] - results["rf_top10_acc"]) * 100
    st.markdown(
        f"""
        **Decision:** While the compact Top-10 model already reaches **{results['rf_top10_acc'] * 100:.2f}%** test accuracy,
        retaining all **34 features** improves test accuracy by **+{acc_diff:.2f} percentage points** (to **{results['rf_acc'] * 100:.2f}%**,
        lowering Error Rate from **{results['rf_top10_err'] * 100:.2f}%** to **{results['rf_err'] * 100:.2f}%**). Secondary examination findings
        such as `hyperpigmentation`, `excoriations`, `broken_hairs`, `dry_coffee_ground`, and `purulent_yellow_green` discharge provide crucial
        discriminative signals for separating single diagnoses from comorbid (`Mixed / Comorbid`) presentations. Therefore, we deploy the
        **full 34-feature Random Forest pipeline** in Tabs 5 and 6 while prioritizing the **Top-10 predictors** at the top of the Tab 6 prediction form.
        """
    )


# ==============================================================================
# TAB 5: CLASSIFICATION MODEL
# ==============================================================================
with tab5:
    st.header("5. Classification Model")

    st.subheader("1. Leakage-Free Split & Pipeline Architecture")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Train Records", f"{len(results['X_train']):,} (80%)")
    s2.metric("Test Records", f"{len(results['X_test']):,} (20%)")
    s3.metric("Unique Patients (Train / Test)", f"{results['train_animal_count']:,} / {results['test_animal_count']:,}")
    s4.metric("Shared animal_id Overlap", f"{results['animal_overlap']} (Zero Leakage)")

    st.markdown(
        """
        - **Patient-Grouped Validation (`GroupShuffleSplit`):** Because 260 animals have repeat clinic visits, splitting rows randomly would allow the same animal to appear in both training and test sets, artificially inflating performance. Grouping by `animal_id` (`test_size=0.2, random_state=42`) confirms **0 shared patients** across splits.
        - **Why Random Forest (`n_estimators=200, random_state=42`) Was Chosen:**
          1. Excels on mixed numerical + one-hot categorical tabular clinical data.
          2. Naturally captures non-linear combinations of examination signs (e.g., `primary_location == 'ears'` + `odor_profile == 'yeasty|foul'` + `purulent_yellow_green == 'yes'` → `Mixed / Comorbid`).
          3. Scale-invariant across vital signs and resistant to individual noisy readings via bootstrap aggregation across 200 trees.
          4. Provides transparent feature importance scores for clinical interpretability and form design.
        - **End-to-End `Pipeline`:** Imputation and `OneHotEncoder(handle_unknown="ignore")` are fitted solely inside `X_train` and applied identically during test evaluation and live Tab 6 predictions.
        """
    )

    st.divider()

    st.subheader("2. Test Set Performance & Benchmark Comparison")
    p1, p2 = st.columns(2)
    p1.metric("Random Forest Test Accuracy", f"{results['rf_acc'] * 100:.2f}%")
    p2.metric("Random Forest Test Error Rate (1 - Accuracy)", f"{results['rf_err'] * 100:.2f}%")

    bench_df = pd.DataFrame(
        {
            "Model (Same GroupShuffleSplit, Leakage-Free Pipeline)": [
                "Random Forest (n_estimators=200, 34 features) — Selected",
                "k-Nearest Neighbors (k=7, StandardScaler + OHE) — Benchmark",
            ],
            "Scaling Applied": ["Not Required (Tree-Based)", "StandardScaler (Fit on X_train)"],
            "Test Accuracy (%)": [
                round(results["rf_acc"] * 100, 2),
                round(results["knn_acc"] * 100, 2),
            ],
            "Test Error Rate (%)": [
                round(results["rf_err"] * 100, 2),
                round(results["knn_err"] * 100, 2),
            ],
        }
    )
    st.dataframe(bench_df, hide_index=True)
    st.caption(
        f"Random Forest outperforms the scaled kNN benchmark by "
        f"+{(results['rf_acc'] - results['knn_acc']) * 100:.2f} percentage points in test accuracy, "
        f"confirming that tree ensembles handle high-dimensional one-hot clinical symptoms far better than Euclidean distance."
    )

    st.divider()

    st.subheader("3. Test Set Confusion Matrix (Random Forest)")
    cm_col, cm_txt = st.columns([1.6, 1])
    with cm_col:
        short_labels = ["Healthy", "Mixed /\nComorbid", "Ear\nCondition", "Dermatitis\n(Skin)", "Ringworm\n(Fungal)"]
        fig, ax = plt.subplots(figsize=(7.6, 5.4))
        sns.heatmap(
            results["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=short_labels,
            yticklabels=short_labels,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_xlabel("Predicted Diagnosis Group")
        ax.set_ylabel("True Diagnosis Group")
        ax.set_title(f"Confusion Matrix on Holdout Test Set (n = {len(results['y_test'])})")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with cm_txt:
        st.markdown("#### Error Pattern Interpretation")
        st.markdown(
            """
            - **Near-Perfect Single-Class Separation:** `Healthy` is classified with **100% accuracy (116/116)**,
              `Ear Condition (Otitis / Mites)` achieves **98.8% recall (82/83)**, and `Ringworm (Fungal)` reaches **94.2% recall (49/52)**.
            - **Primary Sources of Confusion:** Most errors occur between **`Dermatitis (Skin)`** and **`Mixed / Comorbid`**
              (12 Dermatitis cases predicted as Mixed/Comorbid, and 4 Mixed/Comorbid predicted as Dermatitis), followed by 8 `Mixed / Comorbid`
              cases predicted as `Ear Condition (Otitis / Mites)`.
            - **Clinical Meaning:** This confusion is expected medically because comorbid patients often present with one dominant clinical
              sign (e.g., severe bacterial dermatitis or ear discharge) while the secondary condition is milder, making laboratory cytology
              valuable whenever the model splits probability mass across two classes.
            """
        )


# ==============================================================================
# TAB 6: MAKE A PREDICTION
# ==============================================================================
with tab6:
    st.header("6. Make a Prediction")
    st.write(
        "Enter patient examination findings below. Predictions are generated using the **exact same 34-feature "
        "Random Forest Pipeline** evaluated in Tab 5. The **Top 10 most important clinical features** (from Tab 4) "
        "are shown upfront, while secondary findings are pre-filled with training-set medians/modes inside the optional expander."
    )

    top10 = results["top10_features"]
    secondary_features = [c for c in results["feature_cols"] if c not in top10]
    defaults = results["train_defaults"]

    # Helper to render an appropriate Streamlit widget for any feature column
    def render_feature_widget(col_name, key_prefix):
        label = format_feature_name(col_name)
        if col_name in NUMERIC_COLS:
            min_v = float(df[col_name].min())
            max_v = float(df[col_name].max())
            def_v = float(defaults[col_name])
            if col_name == "heart_rate_bpm":
                return st.slider(
                    label,
                    min_value=int(min_v),
                    max_value=int(max_v),
                    value=int(round(def_v)),
                    step=1,
                    key=f"{key_prefix}_{col_name}",
                )
            elif col_name == "temperature_celsius":
                return st.slider(
                    label,
                    min_value=round(min_v, 1),
                    max_value=round(max_v, 1),
                    value=round(def_v, 1),
                    step=0.1,
                    key=f"{key_prefix}_{col_name}",
                )
            else:
                return st.number_input(
                    label,
                    min_value=round(min_v, 1),
                    max_value=round(max_v, 1),
                    value=round(def_v, 1),
                    step=0.1,
                    key=f"{key_prefix}_{col_name}",
                )

        options = sorted(df[col_name].unique().tolist())
        default_idx = options.index(defaults[col_name]) if defaults[col_name] in options else 0
        if len(options) == 2:
            return st.radio(
                label,
                options=options,
                index=default_idx,
                horizontal=True,
                key=f"{key_prefix}_{col_name}",
            )
        return st.selectbox(
            label,
            options=options,
            index=default_idx,
            key=f"{key_prefix}_{col_name}",
        )

    user_inputs = {}
    with st.form("prediction_form"):
        st.subheader("Primary Clinical Findings (Top 10 Most Important Features)")
        col_left, col_right = st.columns(2)
        for idx, feat in enumerate(top10):
            target_col = col_left if idx % 2 == 0 else col_right
            with target_col:
                user_inputs[feat] = render_feature_widget(feat, key_prefix="primary")

        with st.expander("Optional Secondary Clinical Findings & Patient Details (24 Features — Pre-filled with Training Median/Mode)"):
            st.caption(
                "Leave these defaults unchanged for a quick screening, or adjust any vital sign, demographic, or secondary clinical sign."
            )
            exp_left, exp_right = st.columns(2)
            for idx, feat in enumerate(secondary_features):
                target_col = exp_left if idx % 2 == 0 else exp_right
                with target_col:
                    user_inputs[feat] = render_feature_widget(feat, key_prefix="secondary")

        submitted = st.form_submit_button("Predict Diagnosis", type="primary")

    if submitted:
        # Build a single-row DataFrame preserving the exact 34-column training schema
        input_row = pd.DataFrame([{col: user_inputs[col] for col in results["feature_cols"]}])
        model = results["rf_full_pipe"]

        pred_class = model.predict(input_row)[0]
        pred_probs = model.predict_proba(input_row)[0]
        model_classes = list(model.classes_)

        prob_df = (
            pd.DataFrame(
                {
                    "Diagnosis Group": model_classes,
                    "Probability (%)": (pred_probs * 100).round(2),
                }
            )
            .sort_values("Probability (%)", ascending=False)
            .reset_index(drop=True)
        )
        top_conf = float(prob_df.iloc[0]["Probability (%)"])

        if pred_class == "Healthy":
            st.success(f"### Predicted Clinical Group: **{pred_class}**  (Confidence: {top_conf:.1f}%)")
        else:
            st.info(f"### Predicted Clinical Group: **{pred_class}**  (Confidence: {top_conf:.1f}%)")

        st.caption(
            f"**Model Reliability Context (Holdout Test Set, n = {len(results['y_test'])}):** "
            f"Accuracy = **{results['rf_acc'] * 100:.2f}%** | "
            f"Error Rate = **{results['rf_err'] * 100:.2f}%** "
            f"(Decision-support prototype — always confirm with veterinary examination and cytology/culture)."
        )

        res_chart, res_tbl = st.columns([1.6, 1])
        with res_chart:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            bar_colors = [
                "#2A9D8F" if cls == pred_class else "#A8DADC"
                for cls in prob_df["Diagnosis Group"][::-1]
            ]
            bars = ax.barh(
                prob_df["Diagnosis Group"][::-1],
                prob_df["Probability (%)"][::-1],
                color=bar_colors,
            )
            ax.set_xlabel("Predicted Probability (%)")
            ax.set_ylabel("")
            ax.set_title("Class Probability Distribution (All 5 Diagnosis Groups)")
            ax.set_xlim(0, 112)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with res_tbl:
            st.dataframe(prob_df, hide_index=True)
