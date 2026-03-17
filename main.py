import streamlit as st
import numpy as np
import joblib

# ---------- Page Config ----------
st.set_page_config(page_title="Loan Approval System", layout="wide")

# ---------- Load Model ----------
model = joblib.load("loan_model.pkl")

# ---------- Header ----------
st.markdown("""
    <h1 style='text-align: center;'>Loan Approval Prediction</h1>
    <p style='text-align: center; color: grey;'>
    Predict loan approval based on applicant details using Machine Learning
    </p>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------- Sidebar ----------
st.sidebar.title("About")
st.sidebar.info("""
This ML app predicts whether a loan will be approved or rejected.

Model: Random Forest  
Features: Income, Credit History, Loan Amount, etc.
""")

# ---------- Layout ----------
left, right = st.columns([2, 1])

# ================= LEFT PANEL =================
with left:
    st.subheader("Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_emp = st.selectbox("Self Employed", ["Yes", "No"])
        dependents = st.selectbox("Dependents", [0, 1, 2, 3])

    with col2:
        property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])
        income = st.number_input("Applicant Income", min_value=0)
        co_income = st.number_input("Coapplicant Income", min_value=0)
        loan_amount = st.number_input("Loan Amount", min_value=0)
        loan_term = st.number_input("Loan Term", min_value=0)
        credit = st.selectbox("Credit History", [1, 0])

    predict_btn = st.button("Predict")

# ================= RIGHT PANEL =================
with right:
    st.subheader("Prediction Result")

    if predict_btn:

        # ---------- Feature Engineering ----------
        total_income = income + co_income

        gender_male = 1 if gender == "Male" else 0
        married_yes = 1 if married == "Yes" else 0
        edu_not_grad = 1 if education == "Not Graduate" else 0
        self_emp_yes = 1 if self_emp == "Yes" else 0

        prop_semiurban = 1 if property_area == "Semiurban" else 0
        prop_urban = 1 if property_area == "Urban" else 0

        # ---------- Final Input (IMPORTANT ORDER) ----------
        data = np.array([[dependents,
                          loan_amount,
                          loan_term,
                          credit,
                          total_income,
                          gender_male,
                          married_yes,
                          edu_not_grad,
                          self_emp_yes,
                          prop_semiurban,
                          prop_urban]])

        # ---------- Prediction ----------
        prediction = model.predict(data)[0]
        prob = model.predict_proba(data)[0][1]

        # ---------- UI Result ----------
        if prediction == 1:
            st.markdown(f"""
            <div style="padding:15px; border-radius:10px; background-color:#0f5132; color:white;">
                <h4>Loan Approved</h4>
                <p>Confidence: {prob*100:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="padding:15px; border-radius:10px; background-color:#842029; color:white;">
                <h4>Loan Rejected</h4>
            </div>
            """, unsafe_allow_html=True)

        st.progress(prob)

    else:
        st.info("Enter details and click Predict")