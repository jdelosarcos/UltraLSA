
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Student Degree Outcome Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Degree Outcome Prediction Dashboard")
st.caption("Stop, Shift, and Complete Degree Prediction using Educational Data Mining")

st.info(
    "Upload your Excel dataset first. The app will not train any model until you click "
    "**Run Analysis**. This prevents non-stop loading during deployment."
)

def clean_colname(col):
    col = str(col).strip().lower()
    col = re.sub(r"[^a-z0-9]+", "_", col)
    return col.strip("_")

def midpoint_from_range(value):
    if pd.isna(value):
        return np.nan
    text = str(value).lower().strip()
    nums = re.findall(r"\d+\.?\d*", text)
    if len(nums) >= 2:
        return (float(nums[0]) + float(nums[1])) / 2
    if len(nums) == 1:
        return float(nums[0])
    return np.nan

def normalize_text(x):
    if pd.isna(x):
        return "Unknown"
    s = str(x).strip()
    if s == "" or s.lower() in ["nan", "none", "n/a", "na", "null"]:
        return "Unknown"
    return re.sub(r"\s+", " ", s)

def extract_year(x):
    if pd.isna(x):
        return np.nan
    m = re.findall(r"(?:19|20)\d{2}", str(x))
    return float(m[0]) if m else np.nan

def derive_degree_status(x):
    if pd.isna(x):
        return "Other/Ongoing/Unknown"
    s = str(x).strip().lower()
    if "shift" in s or "shif" in s:
        return "Shifted"
    if "stop" in s or "drop" in s or "withdraw" in s or "quit" in s:
        return "Stopped"
    if "enrolled" in s or "ongoing" in s or "currently" in s or "continuing" in s:
        return "Other/Ongoing/Unknown"
    if "graduate" in s:
        return "Completed"
    if extract_year(s) == extract_year(s):
        return "Completed"
    return "Other/Ongoing/Unknown"

def has_scholarship(x):
    s = normalize_text(x).lower()
    if s in ["unknown", "none", "no", "n/a", "na"] or "no scholar" in s:
        return "No"
    return "Yes"

def extracurricular_count(x):
    s = normalize_text(x).lower()
    if s in ["unknown", "none", "no", "no activities", "no activity"] or "no activ" in s:
        return 0
    return max(1, len([p for p in re.split(r",|;|/", s) if p.strip()]))

def income_rank(x):
    s = normalize_text(x).lower().replace(",", "")
    if "below 10000" in s or "10000 and below" in s or "10 000 and below" in s:
        return 1
    if "above 10000" in s and "below 20000" in s:
        return 2
    if "20000" in s and "30000" in s:
        return 3
    if "30000" in s and "40000" in s:
        return 4
    if "40000" in s and "50000" in s:
        return 5
    if "above 50000" in s or "50000 above" in s:
        return 6
    return np.nan

def group_occupation(x):
    s = normalize_text(x).lower()
    if s == "unknown":
        return "Unknown"
    if any(k in s for k in ["farmer", "farm", "laborer", "labour"]):
        return "Farming/Labor"
    if any(k in s for k in ["teacher", "government", "employee", "office", "clerk", "deped", "barangay"]):
        return "Employed/Government"
    if any(k in s for k in ["business", "vendor", "store", "self", "entrepreneur"]):
        return "Business/Self-employed"
    if any(k in s for k in ["house", "wife", "home"]):
        return "Homemaker"
    return "Other"

def rare_group(series, min_count=4):
    s = series.astype(str).fillna("Unknown")
    counts = s.value_counts()
    rare = counts[counts < min_count].index
    return s.where(~s.isin(rare), "Other/Rare")

@st.cache_data(show_spinner=False)
def prepare_data(uploaded_file):
    df = pd.read_excel(uploaded_file)
    df.columns = [clean_colname(c) for c in df.columns]

    rename_map = {
        "unnamed_0": "id",
        "name_for_female_if_married_already_use_your_maiden_name": "name",
        "age_when_you_are_in_first_year_college": "age_first_year",
        "name_address_of_school_attended_in_high_school": "high_school",
        "general_average_obtained_in_high_school": "hs_average_raw",
        "civil_status_when_entered_in_college_asscat": "civil_status",
        "while_studying_in_asscat_are_you_staying_in": "residence",
        "extra_curricular_activities_involvement_check_all_that_applies": "extracurricular",
        "mother_occupation_when_you_are_still_in_college": "mother_occupation",
        "father_occupation_when_you_are_still_in_college": "father_occupation",
        "family_monthly_gross_income_when_you_are_still_in_college": "family_income",
        "strand_enrolled_in_senior_high": "shs_strand",
        "scholarship_availed_in_college_just_write_none_if_no_scholarship_availed": "scholarship",
        "grade_obtained_in_intro_to_computer_fundamentals_operations_or_introduction_to_computing": "intro_computing_raw",
        "grade_obtained_in_fundamentals_of_programming": "programming_raw",
        "general_grade_average_obtained_in_1st_year_college": "gwa_1st_year_raw",
        "year_started_in_college_asscat": "year_started",
        "year_graduated_in_college_asscat_if_stopped_or_shifted_to_other_course_pls_indicate_and_also_the_year_ex_stopped_2023": "year_graduated_raw",
        "ethnicity_ex_manobo_kamayo_etc_or_surigaonon_agusanon_bol_anon_cebuano_etc": "ethnicity",
        "course": "course",
    }
    df = df.rename(columns=rename_map)

    for raw_col in ["hs_average_raw", "intro_computing_raw", "programming_raw", "gwa_1st_year_raw"]:
        if raw_col in df.columns:
            df[raw_col.replace("_raw", "")] = df[raw_col].apply(midpoint_from_range)

    if "age_first_year" in df.columns:
        df["age_first_year"] = pd.to_numeric(df["age_first_year"], errors="coerce")

    if "year_started" in df.columns:
        df["year_started"] = pd.to_numeric(df["year_started"], errors="coerce")

    if "year_graduated_raw" in df.columns:
        df["year_graduated_numeric"] = df["year_graduated_raw"].apply(extract_year)
        df["degree_status"] = df["year_graduated_raw"].apply(derive_degree_status)
    else:
        df["degree_status"] = "Other/Ongoing/Unknown"

    df["income_rank"] = df["family_income"].apply(income_rank) if "family_income" in df.columns else np.nan
    df["has_scholarship"] = df["scholarship"].apply(has_scholarship) if "scholarship" in df.columns else "Unknown"
    df["extracurricular_count"] = df["extracurricular"].apply(extracurricular_count) if "extracurricular" in df.columns else 0
    df["has_extracurricular"] = np.where(df["extracurricular_count"] > 0, "Yes", "No")

    if "mother_occupation" in df.columns:
        df["mother_occ_group"] = df["mother_occupation"].apply(group_occupation)
    else:
        df["mother_occ_group"] = "Unknown"

    if "father_occupation" in df.columns:
        df["father_occ_group"] = df["father_occupation"].apply(group_occupation)
    else:
        df["father_occ_group"] = "Unknown"

    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].apply(normalize_text)

    for c in ["shs_strand", "ethnicity", "residence", "family_income", "mother_occ_group", "father_occ_group", "course"]:
        if c in df.columns:
            df[c] = rare_group(df[c], min_count=4)

    return df

def train_and_evaluate(df):
    classes = ["Completed", "Stopped", "Shifted"]
    model_df = df[df["degree_status"].isin(classes)].copy()

    counts = model_df["degree_status"].value_counts()
    available_classes = counts[counts >= 2].index.tolist()
    model_df = model_df[model_df["degree_status"].isin(available_classes)].copy()

    features = [
        "age_first_year", "hs_average", "income_rank", "extracurricular_count",
        "civil_status", "residence", "family_income", "shs_strand",
        "has_scholarship", "has_extracurricular", "ethnicity", "course",
        "mother_occ_group", "father_occ_group"
    ]
    features = [f for f in features if f in model_df.columns]

    if len(model_df) < 10 or model_df["degree_status"].nunique() < 2:
        return None, model_df, features

    X = model_df[features]
    y = model_df["degree_status"]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), cat_cols)
        ]
    )

    models = {
        "Logistic Regression Balanced": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest Balanced": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=2,
            n_jobs=-1
        )
    }

    results = []
    fitted = {}

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=stratify
    )

    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision Macro": precision_score(y_test, pred, average="macro", zero_division=0),
            "Recall Macro": recall_score(y_test, pred, average="macro", zero_division=0),
            "F1 Macro": f1_score(y_test, pred, average="macro", zero_division=0)
        })
        fitted[name] = (pipe, X_test, y_test, pred)

    results_df = pd.DataFrame(results).sort_values("F1 Macro", ascending=False)
    return (results_df, fitted), model_df, features

uploaded_file = st.file_uploader("Upload Excel file", type=["xlsx"])

if uploaded_file is None:
    st.warning("Please upload your student profile Excel file to begin.")
    st.stop()

try:
    df = prepare_data(uploaded_file)
except Exception as e:
    st.error("The file could not be read. Please check if it is a valid Excel file.")
    st.exception(e)
    st.stop()

st.success("Dataset loaded successfully.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Dataset Overview",
    "Outcome Distribution",
    "Modeling",
    "Interpretation"
])

with tab1:
    st.subheader("Dataset Preview")
    st.write(f"Rows: **{df.shape[0]}** | Columns: **{df.shape[1]}**")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Missing Values")
    missing = (df.isna().mean() * 100).sort_values(ascending=False).head(15).reset_index()
    missing.columns = ["Variable", "Missing (%)"]
    st.dataframe(missing, use_container_width=True)

with tab2:
    st.subheader("Degree Status Distribution")
    status_counts = df["degree_status"].value_counts().reset_index()
    status_counts.columns = ["Degree Status", "Count"]
    fig = px.bar(status_counts, x="Degree Status", y="Count", text="Count")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Outcome by SHS Strand")
    if "shs_strand" in df.columns:
        fig2 = px.histogram(df, x="shs_strand", color="degree_status", barmode="group")
        st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Prediction Model")
    st.write("Click the button below to train lightweight models.")

    if st.button("Run Analysis"):
        with st.spinner("Training models. Please wait..."):
            output, model_df, features = train_and_evaluate(df)

        st.write("Classes used for modeling:")
        st.write(model_df["degree_status"].value_counts())

        if output is None:
            st.error("Not enough valid samples/classes for model training.")
        else:
            results_df, fitted = output
            st.subheader("Model Comparison")
            st.dataframe(results_df, use_container_width=True)

            fig3 = px.bar(
                results_df,
                x="Model",
                y="F1 Macro",
                text=results_df["F1 Macro"].round(3),
                title="Model Comparison by F1 Macro"
            )
            st.plotly_chart(fig3, use_container_width=True)

            best_name = results_df.iloc[0]["Model"]
            pipe, X_test, y_test, pred = fitted[best_name]

            st.subheader(f"Best Model: {best_name}")
            st.text(classification_report(y_test, pred, zero_division=0))

            cm = confusion_matrix(y_test, pred, labels=pipe.classes_)
            cm_df = pd.DataFrame(cm, index=pipe.classes_, columns=pipe.classes_)
            fig4 = px.imshow(cm_df, text_auto=True, title="Confusion Matrix")
            st.plotly_chart(fig4, use_container_width=True)

with tab4:
    st.subheader("Research Interpretation")
    st.markdown("""
    This dashboard supports the study objectives by:

    1. Identifying features associated with stopping, shifting, and completing the degree.
    2. Building predictive models using enrollment/profile data.
    3. Visualizing relationships between selected features and degree outcomes.

    If the accuracy or F1-score remains low, this may be due to:
    - small sample size,
    - imbalanced target classes,
    - overlapping student characteristics,
    - weak predictors in the available dataset.

    In research reporting, emphasize **F1-macro**, **balanced interpretation**, and **exploratory decision support**, not accuracy alone.
    """)
