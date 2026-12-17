"""واجهة Streamlit بسيطة: تدخل بيانات عميل وتطلع احتمالية إنه يلغي الاشتراك.

التشغيل من جذر المشروع:
    streamlit run app/streamlit_app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Customer Churn Prediction")
st.caption("Telco churn classifier - Scikit-learn pipeline. Built as an ML portfolio project.")

model = load_model()

with st.form("customer"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
    with col2:
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0, step=0.5)
        total = st.number_input("Total charges", 0.0, 10000.0, 800.0, step=10.0)

    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": 1 if senior == "Yes" else 0,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple,
                "InternetService": internet,
                "OnlineSecurity": security,
                "OnlineBackup": backup,
                "DeviceProtection": protection,
                "TechSupport": support,
                "StreamingTV": tv,
                "StreamingMovies": movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
            }
        ]
    )
    proba = float(model.predict_proba(row)[0, 1])
    st.metric("Churn probability", f"{proba:.1%}")
    if proba >= 0.5:
        st.error("High risk: this customer is likely to churn.")
    elif proba >= 0.3:
        st.warning("Medium risk: worth a retention offer.")
    else:
        st.success("Low risk.")
    st.caption("The model is a training artefact, not a production decision system.")
