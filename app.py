import streamlit as st
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "churn_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

st.title("📊 Telecom Customer Churn Prediction")

state = st.number_input("State (encoded number)", 0, 50)
account_length = st.number_input("Account Length", 0, 300)
area_code = st.number_input("Area Code", 400, 500)
intl_plan = st.selectbox("International Plan", [0,1])
voice_mail = st.selectbox("Voice Mail Plan", [0,1])
vmail_msgs = st.number_input("Number of Voicemail Messages", 0, 50)

day_minutes = st.number_input("Total Day Minutes", 0.0, 400.0)
day_calls = st.number_input("Total Day Calls", 0, 200)
day_charge = st.number_input("Total Day Charge", 0.0, 100.0)

eve_minutes = st.number_input("Total Evening Minutes", 0.0, 400.0)
eve_calls = st.number_input("Total Evening Calls", 0, 200)
eve_charge = st.number_input("Total Evening Charge", 0.0, 100.0)

night_minutes = st.number_input("Total Night Minutes", 0.0, 400.0)
night_calls = st.number_input("Total Night Calls", 0, 200)
night_charge = st.number_input("Total Night Charge", 0.0, 100.0)

intl_minutes = st.number_input("Total Intl Minutes", 0.0, 50.0)
intl_calls = st.number_input("Total Intl Calls", 0, 20)
intl_charge = st.number_input("Total Intl Charge", 0.0, 20.0)

cust_service_calls = st.number_input("Customer Service Calls", 0, 10)

if st.button("Predict Churn"):
    data = np.array([[state, account_length, area_code, intl_plan, voice_mail,
                      vmail_msgs, day_minutes, day_calls, day_charge,
                      eve_minutes, eve_calls, eve_charge,
                      night_minutes, night_calls, night_charge,
                      intl_minutes, intl_calls, intl_charge,
                      cust_service_calls]])

    data = scaler.transform(data)
    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("⚠ Customer is likely to churn")
    else:
        st.success("✅ Customer will NOT churn")
