import streamlit as st
import joblib
import pandas as pd

st.title('Heart Disease Risk Predictor')

@st.cache_resource
def load_model():
    return joblib.load('../models/final_model.pkl')

model = load_model()

st.header('Enter patient data')
cols = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
inputs = {}
for c in cols:
    inputs[c] = st.text_input(c, value='0')

if st.button('Predict'):
    df = pd.DataFrame([inputs]).astype(float)
    pred_proba = model.predict_proba(df)[:,1]
    st.write(f'Predicted risk (probability of heart disease): {pred_proba[0]:.3f}')
