import urllib.parse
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
st.set_page_config(
    page_title="Veterinary Clinical Diagnosis Classifier",
    page_icon="🐾",
    layout="wide",
)

# Pastel Natural Vet Clinic 5-Class Palette
CLASS_PALETTE = {
    "Healthy": "#6B9E78",
    "Ear Condition (Otitis / Mites)": "#E07A5F",
    "Dermatitis (Skin)": "#6C8EAD",
    "Ringworm (Fungal)": "#E9B872",
    "Mixed / Comorbid": "#B56576",
}

# Unified Matplotlib & Seaborn Warm Aesthetic
plt.rcParams.update({
    "figure.facecolor": "#FFFBF5",
    "axes.facecolor": "#FFFBF5",
    "axes.edgecolor": "#E8DDD0",
    "axes.labelcolor": "#3D342F",
    "xtick.color": "#3D342F",
    "ytick.color": "#3D342F",
    "text.color": "#3D342F",
    "grid.color": "#E8DDD0",
    "grid.alpha": 0.6,
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
})

# ==============================================================================
# INLINE SVG ASSETS (Zero external URLs - fast, crisp, responsive)
# ==============================================================================
PAW_BG_SVG = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100' width='36' height='36'>
<ellipse cx='50' cy='65' rx='20' ry='16' fill='%23E07A5F' fill-opacity='0.045'/>
<circle cx='30' cy='40' r='8' fill='%23E07A5F' fill-opacity='0.045'/>
<circle cx='43' cy='30' r='8' fill='%23E07A5F' fill-opacity='0.045'/>
<circle cx='57' cy='30' r='8' fill='%23E07A5F' fill-opacity='0.045'/>
<circle cx='70' cy='40' r='8' fill='%23E07A5F' fill-opacity='0.045'/>
</svg>"""
PAW_BG_DATA_URI = "data:image/svg+xml;utf8," + urllib.parse.quote(PAW_BG_SVG)

CAT_HERO_SVG = """<svg viewBox="0 0 120 120" width="85" height="85" xmlns="http://www.w3.org/2000/svg">
  <circle cx="60" cy="65" r="42" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3"/>
  <polygon points="26,45 18,12 50,30" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3" stroke-linejoin="round"/>
  <polygon points="27,40 22,18 45,30" fill="#F9DCC4"/>
  <polygon points="94,45 102,12 70,30" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3" stroke-linejoin="round"/>
  <polygon points="93,40 98,18 75,30" fill="#F9DCC4"/>
  <ellipse cx="45" cy="62" rx="5" ry="6" fill="#3D342F"/>
  <circle cx="43" cy="60" r="1.8" fill="#FFF"/>
  <ellipse cx="75" cy="62" rx="5" ry="6" fill="#3D342F"/>
  <circle cx="73" cy="60" r="1.8" fill="#FFF"/>
  <polygon points="56,72 64,72 60,76" fill="#E07A5F"/>
  <path d="M56,77 Q60,81 60,83 Q60,81 64,77" fill="none" stroke="#3D342F" stroke-width="2" stroke-linecap="round"/>
  <circle cx="35" cy="70" r="5" fill="#E07A5F" fill-opacity="0.2"/>
  <circle cx="85" cy="70" r="5" fill="#E07A5F" fill-opacity="0.2"/>
  <line x1="22" y1="66" x2="36" y2="68" stroke="#3D342F" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="20" y1="74" x2="35" y2="73" stroke="#3D342F" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="98" y1="66" x2="84" y2="68" stroke="#3D342F" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="100" y1="74" x2="85" y2="73" stroke="#3D342F" stroke-width="1.8" stroke-linecap="round"/>
</svg>"""

DOG_HERO_SVG = """<svg viewBox="0 0 120 120" width="85" height="85" xmlns="http://www.w3.org/2000/svg">
  <ellipse cx="24" cy="52" rx="14" ry="26" transform="rotate(18 24 52)" fill="#E9B872" stroke="#E07A5F" stroke-width="2.5"/>
  <ellipse cx="96" cy="52" rx="14" ry="26" transform="rotate(-18 96 52)" fill="#E9B872" stroke="#E07A5F" stroke-width="2.5"/>
  <circle cx="60" cy="64" r="42" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3"/>
  <circle cx="44" cy="60" r="5.5" fill="#3D342F"/>
  <circle cx="42" cy="58" r="1.8" fill="#FFF"/>
  <circle cx="76" cy="60" r="5.5" fill="#3D342F"/>
  <circle cx="74" cy="58" r="1.8" fill="#FFF"/>
  <ellipse cx="60" cy="74" rx="16" ry="12" fill="#FFFBF5" stroke="#E8DDD0" stroke-width="1.5"/>
  <ellipse cx="60" cy="70" rx="7" ry="5" fill="#3D342F"/>
  <path d="M60,75 L60,81 M55,80 Q60,84 65,80" fill="none" stroke="#3D342F" stroke-width="2" stroke-linecap="round"/>
  <path d="M57,82 Q60,89 63,82" fill="#E07A5F" stroke="#C86449" stroke-width="1"/>
  <circle cx="36" cy="68" r="5" fill="#E07A5F" fill-opacity="0.2"/>
  <circle cx="84" cy="68" r="5" fill="#E07A5F" fill-opacity="0.2"/>
</svg>"""

MASCOT_PAIR_SVG = """<svg viewBox="0 0 160 90" width="125" height="70" xmlns="http://www.w3.org/2000/svg">
  <rect x="5" y="10" width="150" height="70" rx="35" fill="#FFFBF5" stroke="#E8DDD0" stroke-width="2"/>
  <g transform="translate(25, 18) scale(0.44)">
    <polygon points="26,45 18,12 50,30" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3" stroke-linejoin="round"/>
    <polygon points="94,45 102,12 70,30" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="60" cy="65" r="40" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3"/>
    <path d="M40,62 Q45,58 50,62" fill="none" stroke="#3D342F" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M70,62 Q75,58 80,62" fill="none" stroke="#3D342F" stroke-width="2.5" stroke-linecap="round"/>
    <polygon points="57,70 63,70 60,74" fill="#E07A5F"/>
    <path d="M57,75 Q60,78 63,75" fill="none" stroke="#3D342F" stroke-width="2"/>
  </g>
  <g transform="translate(85, 18) scale(0.44)">
    <ellipse cx="24" cy="52" rx="14" ry="26" transform="rotate(18 24 52)" fill="#E9B872" stroke="#E07A5F" stroke-width="2.5"/>
    <ellipse cx="96" cy="52" rx="14" ry="26" transform="rotate(-18 96 52)" fill="#E9B872" stroke="#E07A5F" stroke-width="2.5"/>
    <circle cx="60" cy="64" r="40" fill="#F4EDE4" stroke="#E07A5F" stroke-width="3"/>
    <circle cx="44" cy="60" r="4.5" fill="#3D342F"/>
    <circle cx="76" cy="60" r="4.5" fill="#3D342F"/>
    <ellipse cx="60" cy="73" rx="14" ry="10" fill="#FFFBF5"/>
    <ellipse cx="60" cy="70" rx="6" ry="4" fill="#3D342F"/>
    <path d="M60,74 L60,78 M56,77 Q60,81 64,77" fill="none" stroke="#3D342F" stroke-width="1.8"/>
  </g>
  <path d="M80,56 C80,51 74,48 71,52 C68,48 62,51 62,56 C62,63 71,68 71,68 C71,68 80,63 80,56 Z" fill="#E07A5F" opacity="0.85" transform="translate(9, -4) scale(0.85)"/>
</svg>"""

CAT_AVATAR_SVG = """<svg viewBox="0 0 120 120" width="64" height="64" xmlns="http://www.w3.org/2000/svg">
  <circle cx="60" cy="60" r="56" fill="#F4EDE4" stroke="#E07A5F" stroke-width="2.5"/>
  <polygon points="32,46 25,18 52,34" fill="#F4EDE4" stroke="#E07A5F" stroke-width="2.5" stroke-linejoin="round"/>
  <polygon points="33,42 28,24 48,34" fill="#F9DCC4"/>
  <polygon points="88,46 95,18 68,34" fill="#F4EDE4" stroke="#E07A5F" stroke-width="2.5" stroke-linejoin="round"/>
  <polygon points="87,42 92,24 72,34" fill="#F9DCC4"/>
  <circle cx="60" cy="66" r="36" fill="#F4EDE4" stroke="#E07A5F" stroke-width="2.5"/>
  <ellipse cx="46" cy="62" rx="4.5" ry="5.5" fill="#3D342F"/>
  <circle cx="44" cy="60" r="1.5" fill="#FFF"/>
  <ellipse cx="74" cy="62" rx="4.5" ry="5.5" fill="#3D342F"/>
  <circle cx="72" cy="60" r="1.5" fill="#FFF"/>
  <polygon points="56,70 64,70 60,74" fill="#E07A5F"/>
  <path d="M56,75 Q60,78 60,80 Q60,78 64,75" fill="none" stroke="#3D342F" stroke-width="1.8" stroke-linecap="round"/>
  <circle cx="38" cy="68" r="4" fill="#E07A5F" fill-opacity="0.2"/>
  <circle cx="82" cy="68" r="4" fill="#E07A5F" fill-opacity="0.2"/>
  <line x1="26" y1="65" x2="38" y2="67" stroke="#3D342F" stroke-width="1.5" stroke-linecap="round"/>
  <line x1="24" y1="72" x2="37" y2="71" stroke="#3D342F" stroke-width="1.5" stroke-linecap="round"/>
  <line x1="94" y1="65" x2="82" y2="67" stroke="#3D342F" stroke-width="1.5" stroke-linecap="round"/>
  <line x1="96" y1="72" x2="83" y2="71" stroke="#3D342F" stroke-width="1.5" stroke-linecap="round"/>
</svg>"""

DOG_AVATAR_SVG = """<svg viewBox="0 0 120 120" width="64" height="64" xmlns="http://www.w3.org/2000/svg">
  <circle cx="60" cy="60" r="56" fill="#F4EDE4" stroke="#E07A5F" stroke-width="2.5"/>
  <ellipse cx="28" cy="52" rx="12" ry="24" transform="rotate(18 28 52)" fill="#E9B872" stroke="#E07A5F" stroke-width="2"/>
  <ellipse cx="92" cy="52" rx="12" ry="24" transform="rotate(-18 92 52)" fill="#E9B872" stroke="#E07A5F" stroke-width="2"/>
  <circle cx="60" cy="64" r="36" fill="#F4EDE4" stroke="#E07A5F" stroke-width="2.5"/>
  <circle cx="46" cy="60" r="4.5" fill="#3D342F"/>
  <circle cx="44" cy="58" r="1.5" fill="#FFF"/>
  <circle cx="74" cy="60" r="4.5" fill="#3D342F"/>
  <circle cx="72" cy="58" r="1.5" fill="#FFF"/>
  <ellipse cx="60" cy="72" rx="14" ry="10" fill="#FFFBF5" stroke="#E8DDD0" stroke-width="1.2"/>
  <ellipse cx="60" cy="68" rx="6" ry="4" fill="#3D342F"/>
  <path d="M60,72 L60,77 M56,76 Q60,80 64,76" fill="none" stroke="#3D342F" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M57,78 Q60,84 63,78" fill="#E07A5F" stroke="#C86449" stroke-width="1"/>
  <circle cx="38" cy="66" r="4" fill="#E07A5F" fill-opacity="0.2"/>
  <circle cx="82" cy="66" r="4" fill="#E07A5F" fill-opacity="0.2"/>
</svg>"""

# ==============================================================================
# CUSTOM CSS INJECTION (Warm Boutique Vet Aesthetic)
# ==============================================================================
CUSTOM_CSS = f"""
<style>
/* Main app styling and subtle paw print background pattern */
.stApp {{
    background-color: #FFFBF5;
    background-image: url('{PAW_BG_DATA_URI}');
    background-repeat: repeat;
    background-size: 150px 150px;
    color: #3D342F;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}

/* Sidebar styling */
[data-testid="stSidebar"] {{
    background-color: #F4EDE4;
    border-right: 1px solid #E8DDD0;
}}
[data-testid="stSidebar"] [data-testid="stMetric"] {{
    background-color: #FFFFFF;
    border: 1px solid #E8DDD0;
    border-radius: 14px;
    padding: 10px 14px;
    box-shadow: 0 1px 4px rgba(61, 52, 47, 0.04);
}}

/* Metric Cards */
[data-testid="stMetric"] {{
    background-color: #FFFFFF;
    border: 1.5px solid #E8DDD0;
    border-radius: 14px;
    padding: 12px 18px;
    box-shadow: 0 2px 6px rgba(61, 52, 47, 0.03);
}}
[data-testid="stMetricLabel"] p {{
    color: #6C5E55 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}}
[data-testid="stMetricValue"] div {{
    color: #3D342F !important;
    font-weight: 700 !important;
}}

/* Tab bar modern warm pill styling */
.stTabs [data-baseweb="tab-list"] {{
    gap: 8px;
    background-color: #F4EDE4;
    padding: 6px 10px;
    border-radius: 16px;
    border: 1px solid #E8DDD0;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 12px;
    padding: 8px 16px;
    color: #6C5E55;
    font-weight: 600;
    transition: all 0.2s ease-in-out;
}}
.stTabs [aria-selected="true"] {{
    background-color: #FFFFFF !important;
    color: #E07A5F !important;
    box-shadow: 0 2px 6px rgba(61, 52, 47, 0.08);
}}

/* Primary Buttons */
button[kind="primary"] {{
    background-color: #E07A5F !important;
    border-color: #E07A5F !important;
    color: #FFFFFF !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 8px 24px !important;
    box-shadow: 0 2px 6px rgba(224, 122, 95, 0.3) !important;
    transition: all 0.2s ease;
}}
button[kind="primary"]:hover {{
    background-color: #C86449 !important;
    border-color: #C86449 !important;
    box-shadow: 0 4px 10px rgba(200, 100, 73, 0.4) !important;
}}

/* Streamlit Expander styling */
[data-testid="stExpander"] {{
    background-color: #FFFFFF;
    border: 1px solid #E8DDD0;
    border-radius: 14px;
    box-shadow: 0 1px 4px rgba(61, 52, 47, 0.03);
}}

/* Clean typography */
h1, h2, h3, h4 {{
    color: #3D342F !important;
    font-weight: 700 !important;
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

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
    st.markdown(
        f"""
        <div style="background-color: #FFFFFF;
                    border: 1.5px solid #E8DDD0;
                    border-radius: 16px;
                    padding: 14px 16px;
                    text-align: center;
                    margin-bottom: 16px;
                    box-shadow: 0 2px 8px rgba(61, 52, 47, 0.04);">
          <div style="margin-bottom: 6px;">{MASCOT_PAIR_SVG}</div>
          <div style="font-weight: 700; color: #3D342F; font-size: 15px;">Clinic Triage Assistant</div>
          <div style="font-size: 12px; color: #8C7E74; margin-top: 2px;">Decision Support &amp; Triage Prototype</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Model Summary")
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


# === MAIN HERO BANNER ===
st.markdown(
    f"""
    <div style="background: linear-gradient(135deg, #FFF6EC 0%, #F9EBE0 100%);
                border: 1.5px solid #F0DCD0;
                border-radius: 20px;
                padding: 22px 26px;
                margin-bottom: 22px;
                box-shadow: 0 4px 14px rgba(61, 52, 47, 0.04);
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 18px;">
      <div style="flex-shrink: 0;">{CAT_HERO_SVG}</div>
      <div style="text-align: center; flex-grow: 1;">
        <div style="display: inline-block; background-color: #E07A5F; color: #FFFFFF; font-size: 11px; font-weight: 700; letter-spacing: 0.8px; padding: 4px 12px; border-radius: 20px; text-transform: uppercase; margin-bottom: 8px;">
          🐾 Istanbul University • Management Information Systems
        </div>
        <h1 style="color: #3D342F; margin: 0 0 6px 0; font-size: 27px; font-weight: 800; line-height: 1.25;">
          Veterinary Clinical Diagnosis Classifier
        </h1>
        <p style="color: #6C5E55; margin: 0; font-size: 14px; font-weight: 500;">
          Leakage-Free Multi-Class Machine Learning for Canine &amp; Feline Dermatology and Otitis Triage
        </p>
      </div>
      <div style="flex-shrink: 0;">{DOG_HERO_SVG}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "🐾 1. Data Overview",
        "📊 2. Data Visualization",
        "🧼 3. Data Pre-processing",
        "⭐ 4. Feature Importance & Selection",
        "🤖 5. Classification Model",
        "🩺 6. Make a Prediction",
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
        **Dataset:** *Veterinary Health Dataset* — Pet & Stray Dermatological Health in Metro Manila (`data/vet_clinical_dataset.csv`, Version 6)  
        **Dataset Source:** [Kaggle — Veterinary Health Dataset](https://www.kaggle.com/datasets/blaineee/veterinary-health-and-parasitology-dataset)  
        **Author / Owner / License:** **Lai Pili** (Author) | **Mekusmekus** (`@blaineee`, Owner) | Attribution 4.0 International (**CC BY 4.0**)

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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        bar_colors = [CLASS_PALETTE[c] for c in class_df["Diagnosis Group"][::-1]]
        bars = ax.barh(
            class_df["Diagnosis Group"][::-1],
            class_df["Count"][::-1],
            color=bar_colors,
            edgecolor="#E8DDD0",
            linewidth=1,
        )
        ax.set_xlabel("Number of Clinical Records", fontweight="bold")
        ax.set_ylabel("")
        ax.set_title("Class Distribution of Clinical Diagnosis Groups (n = 2,143)", fontweight="bold", pad=12)
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + 10,
                bar.get_y() + bar.get_height() / 2,
                f"{int(width):,}",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#3D342F",
            )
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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        hue_order = CLASS_ORDER if color_by == "diagnosis_group" else ["canine", "feline"]
        scatter_palette = (
            CLASS_PALETTE
            if color_by == "diagnosis_group"
            else {"canine": "#E07A5F", "feline": "#6C8EAD"}
        )
        sns.scatterplot(
            data=df,
            x=x_var,
            y=y_var,
            hue=color_by,
            hue_order=hue_order,
            palette=scatter_palette,
            alpha=0.7,
            s=40,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            ax=ax,
        )
        ax.set_xlabel(NUMERIC_LABELS[x_var], fontweight="bold")
        ax.set_ylabel(NUMERIC_LABELS[y_var], fontweight="bold")
        ax.set_title(
            f"{NUMERIC_LABELS[x_var]} vs. {NUMERIC_LABELS[y_var]} Colored by "
            f"{'Diagnosis Group' if color_by == 'diagnosis_group' else 'Species'}",
            fontweight="bold",
            pad=10,
        )
        ax.legend(
            title="",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#E8DDD0",
            fontsize=8.5,
        )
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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        sns.histplot(df[hist_var], bins=30, kde=True, color="#E07A5F", edgecolor="#C86449", alpha=0.6, ax=ax)
        mean_val = df[hist_var].mean()
        med_val = df[hist_var].median()
        ax.axvline(mean_val, color="#B56576", linestyle="--", linewidth=2.0, label=f"Mean: {mean_val:.2f}")
        ax.axvline(med_val, color="#6B9E78", linestyle="-", linewidth=2.0, label=f"Median: {med_val:.2f}")
        ax.set_xlabel(NUMERIC_LABELS[hist_var], fontweight="bold")
        ax.set_ylabel("Number of Records", fontweight="bold")
        ax.set_title(f"Distribution of {NUMERIC_LABELS[hist_var]}", fontweight="bold", pad=10)
        ax.legend(facecolor="#FFFFFF", edgecolor="#E8DDD0")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_h_text:
        skew_val = df[hist_var].skew()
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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        sns.boxplot(
            data=df,
            x="diagnosis_group",
            y=box_var,
            order=CLASS_ORDER,
            hue="diagnosis_group",
            hue_order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel(NUMERIC_LABELS[box_var], fontweight="bold")
        ax.set_title(f"{NUMERIC_LABELS[box_var]} by Clinical Diagnosis Group", fontweight="bold", pad=10)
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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        cmap = sns.diverging_palette(20, 220, as_cmap=True)
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".3f",
            cmap=cmap,
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=0.8,
            linecolor="#FFFBF5",
            cbar_kws={"shrink": 0.8},
            xticklabels=[NUMERIC_LABELS[c] for c in NUMERIC_COLS],
            yticklabels=[NUMERIC_LABELS[c] for c in NUMERIC_COLS],
            ax=ax,
        )
        ax.set_title("Pearson Correlation Matrix of Numerical Variables", fontweight="bold", pad=10)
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
                "Value": [
                    f"{len(df):,}",
                    f"{total_nans}",
                    "0 / 36",
                    f"{unknown_count:,} ({unknown_count / len(df) * 100:.1f}%)",
                ],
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    fig.patch.set_facecolor("#FFFBF5")
    ax1.set_facecolor("#FFFBF5")
    ax2.set_facecolor("#FFFBF5")
    raw_prev = df["ectoparasite_preventative"].value_counts()
    ax1.barh(raw_prev.index[::-1], raw_prev.values[::-1], color="#6C8EAD", edgecolor="#557591")
    ax1.set_title("Before: Raw ectoparasite_preventative Categories", fontweight="bold")
    ax1.set_xlabel("Records", fontweight="bold")

    grouped_labels = ["Unknown\n(Semantic Missing)", "Confirmed None", "Known Product\n(9 Brands)"]
    grouped_vals = [unknown_count, none_count, known_prod_count]
    ax2.bar(grouped_labels, grouped_vals, color=["#E9B872", "#6B9E78", "#6C8EAD"], edgecolor="#E8DDD0")
    ax2.set_title("After: Semantic Missingness Breakdown", fontweight="bold")
    ax2.set_ylabel("Records", fontweight="bold")
    for idx, val in enumerate(grouped_vals):
        ax2.text(idx, val + 20, f"{val:,}", ha="center", fontsize=9, fontweight="bold", color="#3D342F")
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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        stage_colors = ["#E9B872", "#6B9E78", "#6C8EAD", "#B56576"]
        bars = ax.bar(stage_df["Clinical Life Stage"], stage_df["Records"], color=stage_colors, edgecolor="#E8DDD0")
        ax.set_ylabel("Number of Records", fontweight="bold")
        ax.set_title("After Binning: Patient Distribution by Veterinary Life Stage", fontweight="bold", pad=10)
        ax.tick_params(axis="x", rotation=12)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 12,
                f"{int(h):,}",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color="#3D342F",
            )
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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        colors = ["#E07A5F" if t == "Categorical" else "#6C8EAD" for t in top15_rf["Type"][::-1]]
        bars = ax.barh(top15_rf["Feature"][::-1], top15_rf["RF Importance"][::-1], color=colors, edgecolor="#E8DDD0")
        ax.set_xlabel("Aggregated Gini Importance (Training Set)", fontweight="bold")
        ax.set_ylabel("")
        ax.set_title("Top 15 Predictors by Random Forest Importance", fontweight="bold", pad=10)
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.3f}",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#3D342F",
            )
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
        fig.patch.set_facecolor("#FFFBF5")
        ax.set_facecolor("#FFFBF5")
        warm_cm_cmap = sns.light_palette("#E07A5F", as_cmap=True)
        sns.heatmap(
            results["cm"],
            annot=True,
            fmt="d",
            cmap=warm_cm_cmap,
            xticklabels=short_labels,
            yticklabels=short_labels,
            linewidths=0.8,
            linecolor="#FFFBF5",
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_xlabel("Predicted Diagnosis Group", fontweight="bold")
        ax.set_ylabel("True Diagnosis Group", fontweight="bold")
        ax.set_title(f"Confusion Matrix on Holdout Test Set (n = {len(results['y_test'])})", fontweight="bold", pad=10)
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

        submitted = st.form_submit_button("🐾 Predict Diagnosis", type="primary")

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

        # Determine species avatar (feline vs canine)
        chosen_species = user_inputs.get("species", "canine")
        avatar_svg = CAT_AVATAR_SVG if chosen_species == "feline" else DOG_AVATAR_SVG

        if pred_class == "Healthy":
            st.markdown(
                f"""
                <div style="background-color: #EDF5F0;
                            border: 1.5px solid #BDDAC5;
                            border-radius: 16px;
                            padding: 18px 22px;
                            margin-bottom: 20px;
                            display: flex;
                            align-items: center;
                            gap: 18px;
                            box-shadow: 0 4px 12px rgba(107, 158, 120, 0.1);">
                  <div style="flex-shrink: 0;">{avatar_svg}</div>
                  <div style="flex-grow: 1;">
                    <div style="display: inline-block; background-color: #6B9E78; color: #FFFFFF; font-size: 11px; font-weight: 700; letter-spacing: 0.6px; padding: 3px 10px; border-radius: 12px; text-transform: uppercase; margin-bottom: 6px;">
                      🌿 Mutlu ve Sağlıklı Pati • Normal Muayene Bulgusu
                    </div>
                    <div style="font-size: 22px; font-weight: 800; color: #2D5A38; line-height: 1.2;">
                      Tahmini Klinik Durum: {pred_class} <span style="font-size: 16px; font-weight: 600; color: #4A7A55;">(Güven: {top_conf:.1f}%)</span>
                    </div>
                    <div style="font-size: 13.5px; color: #4A5D4E; margin-top: 6px; line-height: 1.4;">
                      Fiziksel muayene bulguları (lezyon yokluğu, normal koku ve kaşıntı seviyesi) sağlıklı kontrol hastası profiliyle tam uyumludur. Rutin koruyucu hekimlik takvimine devam edilmesi önerilir.
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            guidance_map = {
                "Ear Condition (Otitis / Mites)": "Kulak anatomisi ve akıntı bulguları otitis veya kulak uyuzu şüphesine işaret ediyor. Kulak sitolojisi (ear cytology) ve otoskopik muayene ile patojen türünün (bakteriyel, maya veya paraziter) netleştirilmesi önerilir.",
                "Dermatitis (Skin)": "Deri yüzeyinde papül/püstül, eritem veya kaşıntı bulguları dermatolojik reaksiyon düşündürüyor. Deri kazıntısı, sitolojik bant örneği ve gerekirse atopik/alerjik etken taraması yapılması önerilir.",
                "Ringworm (Fungal)": "Halka lezyonlar (annular lesions) ve alopesi alanları fungal ringworm (dermatofitoz) şüphesini destekliyor. Wood lambası muayenesi ve fungal kültür/PCR testi ile doğrulanması, zoonoz riskine karşı izolasyon önerilir.",
                "Mixed / Comorbid": "Hem kulak hem deri semptomlarının veya birden fazla patojenin bir arada bulunduğu karma/komorbid tablo tespit edildi. Eşzamanlı kulak ve deri sitolojisi yapılarak kombine tedavi protokolü planlanması önerilir.",
            }
            guidance = guidance_map.get(
                pred_class,
                "Detaylı klinik muayene ve sitolojik laboratuvar testleriyle tanının teyit edilmesi önerilir.",
            )
            st.markdown(
                f"""
                <div style="background-color: #FDF5F2;
                            border: 1.5px solid #F5C6BA;
                            border-radius: 16px;
                            padding: 18px 22px;
                            margin-bottom: 20px;
                            display: flex;
                            align-items: center;
                            gap: 18px;
                            box-shadow: 0 4px 12px rgba(224, 122, 95, 0.1);">
                  <div style="flex-shrink: 0;">{avatar_svg}</div>
                  <div style="flex-grow: 1;">
                    <div style="display: inline-block; background-color: #E07A5F; color: #FFFFFF; font-size: 11px; font-weight: 700; letter-spacing: 0.6px; padding: 3px 10px; border-radius: 12px; text-transform: uppercase; margin-bottom: 6px;">
                      🩺 Veteriner Ön Değerlendirme • Klinik Triage Uyarısı
                    </div>
                    <div style="font-size: 22px; font-weight: 800; color: #8A3E2A; line-height: 1.2;">
                      Tahmini Klinik Durum: {pred_class} <span style="font-size: 16px; font-weight: 600; color: #B0533B;">(Güven: {top_conf:.1f}%)</span>
                    </div>
                    <div style="font-size: 13.5px; color: #6C4E44; margin-top: 6px; line-height: 1.4;">
                      {guidance}
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            f"**Model Reliability Context (Holdout Test Set, n = {len(results['y_test'])}):** "
            f"Accuracy = **{results['rf_acc'] * 100:.2f}%** | "
            f"Error Rate = **{results['rf_err'] * 100:.2f}%** "
            f"(Decision-support prototype — always confirm with veterinary examination and cytology/culture)."
        )

        res_chart, res_tbl = st.columns([1.6, 1])
        with res_chart:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            fig.patch.set_facecolor("#FFFBF5")
            ax.set_facecolor("#FFFBF5")
            bar_colors = [
                CLASS_PALETTE.get(cls, "#E07A5F") if cls == pred_class else "#D8CEBE"
                for cls in prob_df["Diagnosis Group"][::-1]
            ]
            bars = ax.barh(
                prob_df["Diagnosis Group"][::-1],
                prob_df["Probability (%)"][::-1],
                color=bar_colors,
                edgecolor="#E8DDD0",
                linewidth=1,
            )
            ax.set_xlabel("Predicted Probability (%)", fontweight="bold")
            ax.set_ylabel("")
            ax.set_title("Class Probability Distribution (All 5 Diagnosis Groups)", fontweight="bold", pad=10)
            ax.set_xlim(0, 112)
            for bar in bars:
                w = bar.get_width()
                ax.text(
                    w + 1.5,
                    bar.get_y() + bar.get_height() / 2,
                    f"{w:.1f}%",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="#3D342F",
                )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with res_tbl:
            st.dataframe(prob_df, hide_index=True)

# === FOOTER ===
st.markdown(
    """
    <div style="margin-top: 48px; padding-top: 24px; border-top: 1.5px dashed #E8DDD0; text-align: center; color: #8C7E74; font-size: 13px;">
      <div style="margin-bottom: 6px; font-size: 18px;">🐾 🩺 🐱 🐶 🐾</div>
      <strong>Veterinary Clinical Diagnosis Classifier</strong> • Programming for Data Science (YBSB3003) Project<br/>
      Developed by <strong>Hakan URAL</strong> (Student ID: <code>0515240030</code>) • Istanbul University, Faculty of Economics, Department of Management Information Systems
    </div>
    """,
    unsafe_allow_html=True,
)
