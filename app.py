from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Default Risk Prototype",
    page_icon="🏦",
    layout="centered",
)

MODEL_PATHS = {
    "Random Forest (Comparison — Best ROC-AUC 0.7216)": Path("models/rf_full_pipeline.joblib"),
    "Logistic Regression (Primary Baseline — ROC-AUC 0.6244)": Path("models/logreg_full_pipeline.joblib"),
}

MARRIED_OPTIONS = ["single", "married"]
HOUSE_OPTIONS = ["norent_noown", "rented", "owned"]
CAR_OPTIONS = ["no", "yes"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Identical pre-decision feature engineering used in Tasks 5-7."""
    out = df.copy()
    exp_safe = pd.to_numeric(out["Experience"], errors="coerce").clip(lower=0)
    job_yrs_safe = pd.to_numeric(out["CURRENT_JOB_YRS"], errors="coerce").clip(lower=0)
    income_safe = pd.to_numeric(out["Income"], errors="coerce").clip(lower=0)

    out["job_tenure_share"] = job_yrs_safe / (exp_safe + 1.0)
    out["income_per_exp_year"] = income_safe / (exp_safe + 1.0)
    return out


@st.cache_resource
def load_pipeline(path_str: str):
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    return joblib.load(path)


def risk_tier(prob: float, threshold: float) -> tuple[str, str]:
    if prob >= max(threshold + 0.15, 0.65):
        return "High Risk", "Elevated estimated default risk; recommend senior underwriting review or additional verification."
    if prob >= threshold:
        return "Moderate / Elevated Risk", "Above decision threshold; flag for analyst review rather than automatic rejection."
    return "Lower Risk", "Below decision threshold under current prototype weights; still subject to standard credit policy."


def validate_inputs(age: int, income: float, experience: int, curr_job_yrs: int, curr_house_yrs: int) -> list[str]:
    errors = []
    if not (18 <= age <= 100):
        errors.append("Age must be between 18 and 100.")
    if income <= 0:
        errors.append("Annual Income must be greater than 0.")
    if experience > age - 15:
        errors.append("Work Experience exceeds realistic age-minus-15 bounds (EDA anomaly check).")
    if curr_job_yrs > experience:
        errors.append("Current Job Years cannot exceed total Work Experience.")
    if curr_house_yrs > age:
        errors.append("Current House Years cannot exceed applicant Age.")
    return errors


PRESETS = {
    "Custom Input": None,
    "Scenario A — Lower-Risk Profile": {
        "Income": 8_500_000,
        "Age": 46,
        "Experience": 18,
        "Married/Single": "married",
        "House_Ownership": "owned",
        "Car_Ownership": "yes",
        "CURRENT_JOB_YRS": 9,
        "CURRENT_HOUSE_YRS": 12,
        "Profession": "Engineer",
        "CITY": "Bengaluru",
        "STATE": "Karnataka",
    },
    "Scenario B — Higher-Risk / Flagged Profile": {
        "Income": 950_000,
        "Age": 24,
        "Experience": 2,
        "Married/Single": "single",
        "House_Ownership": "rented",
        "Car_Ownership": "no",
        "CURRENT_JOB_YRS": 1,
        "CURRENT_HOUSE_YRS": 10,
        "Profession": "Analyst",
        "CITY": "Mumbai",
        "STATE": "Maharashtra",
    },
}

st.title("Loan Default Risk — Decision-Support Prototype")
st.caption(
    "Academic prototype only (not a validated production credit-scoring system). "
    "Uses synthetic/anonymized inputs only — no personal banking records are stored or exposed."
)

with st.sidebar:
    st.header("Model & Threshold Settings")
    selected_model_label = st.selectbox("Saved Full Pipeline", list(MODEL_PATHS.keys()))
    threshold = st.slider("Classification Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    preset_name = st.selectbox("Load Demo Example", list(PRESETS.keys()))

preset = PRESETS[preset_name] or {}

with st.form("loan_application_form"):
    st.subheader("Applicant Profile (Pre-Decision Inputs)")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=int(preset.get("Age", 35)), step=1)
        income = st.number_input(
            "Income (annual)",
            min_value=0.0,
            max_value=50_000_000.0,
            value=float(preset.get("Income", 4_500_000.0)),
            step=50_000.0,
        )
        experience = st.number_input(
            "Work Experience (years)",
            min_value=0,
            max_value=70,
            value=int(preset.get("Experience", 8)),
            step=1,
        )
        curr_job_yrs = st.number_input(
            "Current Job Tenure (years)",
            min_value=0,
            max_value=50,
            value=int(preset.get("CURRENT_JOB_YRS", 4)),
            step=1,
        )
        curr_house_yrs = st.number_input(
            "Current House Tenure (years)",
            min_value=0,
            max_value=50,
            value=int(preset.get("CURRENT_HOUSE_YRS", 12)),
            step=1,
        )

    with col2:
        marital_status = st.selectbox(
            "Marital Status",
            MARRIED_OPTIONS,
            index=MARRIED_OPTIONS.index(preset.get("Married/Single", "single")),
        )
        house_ownership = st.selectbox(
            "House Ownership",
            HOUSE_OPTIONS,
            index=HOUSE_OPTIONS.index(preset.get("House_Ownership", "rented")),
        )
        car_ownership = st.selectbox(
            "Car Ownership",
            CAR_OPTIONS,
            index=CAR_OPTIONS.index(preset.get("Car_Ownership", "no")),
        )
        profession = st.text_input("Profession", value=str(preset.get("Profession", "Engineer"))).strip()
        city = st.text_input("City", value=str(preset.get("CITY", "Mumbai"))).strip()
        state = st.text_input("State", value=str(preset.get("STATE", "Maharashtra"))).strip()

    submitted = st.form_submit_button("Predict Default Risk", type="primary")

if submitted:
    validation_errors = validate_inputs(age, income, experience, curr_job_yrs, curr_house_yrs)
    if not profession or not city or not state:
        validation_errors.append("Profession, City, and State must be non-empty text values.")

    if validation_errors:
        st.error("Please fix the following input issues before scoring:")
        for err in validation_errors:
            st.write(f"- {err}")
        st.stop()

    raw_df = pd.DataFrame([{
        "Income": income,
        "Age": age,
        "Experience": experience,
        "Married/Single": marital_status,
        "House_Ownership": house_ownership,
        "Car_Ownership": car_ownership,
        "CURRENT_JOB_YRS": curr_job_yrs,
        "CURRENT_HOUSE_YRS": curr_house_yrs,
        "Profession": profession,
        "CITY": city,
        "STATE": state,
    }])

    engineered_df = add_engineered_features(raw_df)

    try:
        pipeline = load_pipeline(str(MODEL_PATHS[selected_model_label]))
        prob_default = float(pipeline.predict_proba(engineered_df)[0, 1])
        pred_flag = int(prob_default >= threshold)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info("Verify that the serialized pipeline file exists and its scikit-learn/pandas versions match training.")
        st.stop()

    tier_label, tier_note = risk_tier(prob_default, threshold)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated Default Probability", f"{prob_default:.2%}")
    m2.metric("Risk Category", tier_label)
    m3.metric("Binary Flag (@ threshold)", f"{pred_flag} ({'Flagged' if pred_flag else 'Not Flagged'})")

    st.write(tier_note)

    with st.expander("Inspect Engineered Features Sent to Pipeline"):
        st.dataframe(
            engineered_df[["job_tenure_share", "income_per_exp_year"]].round(4),
            use_container_width=True,
        )

    st.warning(
        "Prototype limitations: Missing bureau history/debt ratios, historical/synthetic data traits, "
        "and proxy-bias risks (Age, marital status, housing, profession, location) require human oversight."
    )