"""Stroke Risk Prediction – GENML801 Group 7 (single-file Streamlit app)."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "group7_best_model_and_scaler.joblib"

# Values taken from the training data / notebook (Step 3)
BMI_MIN, BMI_MAX = 10.3, 37.3   # IQR caps used in the notebook (Step 3.12)

_package = None


def load_package():
    global _package
    if _package is None:
        _package = joblib.load(MODEL_PATH)
    return _package


def build_row(age, hypertension, heart_disease, avg_glucose_level, bmi, gender,
              ever_married, work_type, residence_type, smoking_status):
    """Turn raw inputs into the one-hot encoded row the model was trained on."""
    bmi = min(max(float(bmi), BMI_MIN), BMI_MAX)  # same capping as training
    row = {
        "age": float(age),
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "avg_glucose_level": float(avg_glucose_level),
        "bmi": bmi,
        "gender_Male": int(gender == "Male"),
        "ever_married_Yes": int(ever_married == "Yes"),
        "work_type_Never_worked": int(work_type == "Never_worked"),
        "work_type_Private": int(work_type == "Private"),
        "work_type_Self-employed": int(work_type == "Self-employed"),
        "work_type_children": int(work_type == "children"),
        "Residence_type_Urban": int(residence_type == "Urban"),
        "smoking_status_formerly smoked": int(smoking_status == "formerly smoked"),
        "smoking_status_never smoked": int(smoking_status == "never smoked"),
        "smoking_status_smokes": int(smoking_status == "smokes"),
    }
    pkg = load_package()
    return pd.DataFrame([row])[pkg["columns"]]


def predict(**inputs):
    pkg = load_package()
    X = build_row(**inputs)
    Xs = pkg["scaler"].transform(X)
    proba = float(pkg["model"].predict_proba(Xs)[0][1])
    label = int(pkg["model"].predict(Xs)[0])
    return label, proba


st.set_page_config(page_title="Stroke Risk Prediction", page_icon="🧠", layout="centered")
st.title("🧠 Stroke Risk Prediction")
st.caption("GENML801 Group 7 – Random Forest model trained on the Kaggle Stroke Prediction dataset")

with st.form("patient_form"):
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age (years)", 0.0, 120.0, 50.0, step=1.0)
        hypertension = st.selectbox("Hypertension", ["No", "Yes"])
        heart_disease = st.selectbox("Heart disease", ["No", "Yes"])
        ever_married = st.selectbox("Ever married", ["No", "Yes"])
    with c2:
        work_type = st.selectbox("Work type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        residence_type = st.selectbox("Residence type", ["Urban", "Rural"])
        glucose = st.number_input("Average glucose level (mg/dL)", 40.0, 400.0, 100.0, step=1.0)
        bmi = st.number_input("BMI", 10.0, 70.0, 27.0, step=0.1)
        smoking = st.selectbox("Smoking status", ["never smoked", "formerly smoked", "smokes", "Unknown"])
    submitted = st.form_submit_button("Predict")

if submitted:
    label, proba = predict(
        age=age, hypertension=hypertension == "Yes", heart_disease=heart_disease == "Yes",
        avg_glucose_level=glucose, bmi=bmi, gender=gender, ever_married=ever_married,
        work_type=work_type, residence_type=residence_type, smoking_status=smoking,
    )
    st.subheader("Result")
    if label == 1:
        st.error(f"⚠️ High stroke risk flagged (model score: {proba:.0%})")
    else:
        st.success(f"✅ Low stroke risk (model score: {proba:.0%})")
    st.progress(min(max(proba, 0.0), 1.0))
    st.caption(
        "This is a classroom machine-learning demo, not a medical diagnosis. "
        "it can make mistakes."
    )
