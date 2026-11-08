# Insurance Claims Fraud Risk Engine - Streamlit Application
# Author: Omosaiye Nehemiah
# Write your Streamlit application code below:
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title='Insurance Frauds Risk Engine', page_icon='🛡️', layout='wide')

@st.cache_resource()
def load_bundle():
    if os.path.exists('insurance_pipeline.joblib'):
        actual_path = 'insurance_pipeline.joblib'
    elif os.path.exists('insurance-fraud-detection/insurance_pipeline.joblib'):
        actual_path = 'insurance-fraud-detection/insurance_pipeline.joblib'
    else:
        print('FILE NOT FOUND!')

    return joblib.load(actual_path)

bundle = load_bundle()

pipeline = bundle['pipeline']
default_threshold = bundle['threshold']
feature_names = bundle['feature_names']

st.title('🛡️Fraud risk Engine')
st.markdown('Sub-millisecond claim risk evaluation powered by Scikit-Learn Pipeline & XGBoost')

#Set Sidebar
st.sidebar.title('Policyholder & Agent Inputs')

age = st.sidebar.slider('Policyholder Age', min_value=18, max_value=90, step=1, value=45)
gender = st.sidebar.selectbox("Gender", options=['Male', 'Female'])
bmi = st.sidebar.number_input('BMI', min_value=18, max_value=100, value=45, step=1)
smoker = st.sidebar.selectbox('Smoker', options=['No', 'Yes', 'Unknown'])
region = st.sidebar.selectbox('Region', options=['North', 'West', 'East', 'South'])
income_brackets = st.sidebar.selectbox('Income Bracket', options=['Medium', 'Low', 'High', 'Very High'])
agency_type = st.sidebar.selectbox('Agency Type', options=['Corporate', 'Exclusive', 'Independent'])
years_experience = st.sidebar.number_input('Years of Experience')
total_claims = st.sidebar.number_input("Total Prior Claims", min_value=1, max_value=20, value=2, step=1)
total_claim_amount = st.sidebar.number_input("Total Claim Amount ($)", min_value=0.0, max_value=100000.0, value=12000.0, step=500.0)
avg_claim_amount = st.sidebar.number_input("Average Claim Amount ($)", min_value=0.0, max_value=50000.0, value=4000.0, step=250.0)
emergency_count = st.sidebar.number_input("Emergency Count", min_value=0, max_value=10, value=0, step=1)
max_hospitalization = st.sidebar.number_input("Max Hospitalization Days", min_value=0, max_value=60, value=2, step=1)
claim_type_variety = st.sidebar.number_input("Claim Type Variety", min_value=1, max_value=10, value=1, step=1)
avg_region_claims = st.sidebar.number_input("Avg Region Claims", min_value=0.0, max_value=20.0, value=3.2, step=0.1)

input_df = pd.DataFrame([{
    'age': age,
    'gender': gender,
    'bmi': float(bmi),
    'smoker': smoker,
    'region': region,
    'income_bracket': income_brackets,
    'agency_type': agency_type,
    'years_experience': float(years_experience),
    'total_claims': float(total_claims),
    'total_claim_amount': float(total_claim_amount),
    'avg_claim_amount': float(avg_claim_amount),
    'emergency_count': float(emergency_count),
    'max_hospitalization': float(max_hospitalization),
    'claim_type_variety': float(claim_type_variety),
    'avg_region_claims': float(avg_region_claims)
}])

prob = pipeline.predict_proba(input_df)[0, 1]

st.subheader("📊Real-Time Claim Risk Scorecard")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(label="Fraud Risk Probability", value=f"{prob * 100:.2f}")

with col2:
    if prob >= default_threshold:
        st.error("🚨FLAGGED FOR INVESTIGATION")
    else:
        st.success("✅APPROVED AUTOMATICALLY")

with col3:
    st.metric(label='Calibrated Operating Cutoff', value=f"{default_threshold * 100:.0f}%")


operating_threshold = st.sidebar.slider('Operating Risk Cutoff', min_value=0.10, max_value=0.90, value=float(default_threshold), step=0.05)
with st.expander("🔍 Inspect Processed Input Payload"):
    st.dataframe(input_df)