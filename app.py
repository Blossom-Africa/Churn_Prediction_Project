import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.predict import load_model, predict_single, predict_batch
from src.config import MODEL_PATH

st.set_page_config(page_title='Telco Churn Predictor', layout='wide')
st.title('Telco Customer Churn Predictor')
st.markdown('Predict whether a customer will churn based on their account and service information.')

# Load model
@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        st.error('Model not found. Run `python src/train.py` first.')
        st.stop()
    return load_model()

model = get_model()

tab1, tab2 = st.tabs(['Single Prediction', 'Batch Prediction'])

# ── SINGLE PREDICTION ──────────────────────────────────────────────────────
with tab1:
    st.header('Predict for a Single Customer')

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure          = st.number_input('Tenure (months)', 0, 72, 12)
        monthly_charges = st.number_input('Monthly Charges ($)', 0.0, 120.0, 50.0)
        total_charges   = st.number_input('Total Charges ($)', 0.0, 9000.0, 600.0)
        senior_citizen  = st.selectbox('Senior Citizen', [0, 1])
        gender          = st.selectbox('Gender', ['Male', 'Female'])

    with col2:
        partner         = st.selectbox('Partner', ['Yes', 'No'])
        dependents      = st.selectbox('Dependents', ['Yes', 'No'])
        phone_service   = st.selectbox('Phone Service', ['Yes', 'No'])
        multiple_lines  = st.selectbox('Multiple Lines', ['Yes', 'No', 'No phone service'])
        internet_service = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])

    with col3:
        contract           = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
        payment_method     = st.selectbox('Payment Method', [
            'Electronic check', 'Mailed check',
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ])
        paperless_billing  = st.selectbox('Paperless Billing', ['Yes', 'No'])
        online_security    = st.selectbox('Online Security', ['Yes', 'No', 'No internet service'])
        tech_support       = st.selectbox('Tech Support', ['Yes', 'No', 'No internet service'])

    if st.button('Predict Churn', type='primary'):
        input_data = {
            'tenure': tenure, 'MonthlyCharges': monthly_charges,
            'TotalCharges': str(total_charges), 'SeniorCitizen': senior_citizen,
            'gender': gender, 'Partner': partner, 'Dependents': dependents,
            'PhoneService': phone_service, 'MultipleLines': multiple_lines,
            'InternetService': internet_service, 'Contract': contract,
            'PaymentMethod': payment_method, 'PaperlessBilling': paperless_billing,
            'OnlineSecurity': online_security, 'TechSupport': tech_support,
            'OnlineBackup': 'No', 'DeviceProtection': 'No',
            'StreamingTV': 'No', 'StreamingMovies': 'No'
        }
        result = predict_single(model, input_data)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric('Prediction', result['label'])
        c2.metric('Churn Probability', f"{result['probability']:.1%}")

        if result['prediction'] == 1:
            st.error('This customer is at risk of churning.')
        else:
            st.success('This customer is likely to stay.')

# ── BATCH PREDICTION ───────────────────────────────────────────────────────
with tab2:
    st.header('Batch Prediction from CSV')
    st.write('Upload a CSV with customer data. Columns must match the training dataset.')

    uploaded = st.file_uploader('Upload CSV', type=['csv'])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.subheader('Data Preview')
        st.dataframe(df.head())
        st.write(f'Shape: {df.shape}')

        if st.button('Run Predictions', type='primary'):
            with st.spinner('Running predictions...'):
                results = predict_batch(model, df)

            st.subheader('Results')
            st.dataframe(results[['Label', 'Churn_Probability']].head(20))

            # Summary metrics
            st.subheader('Summary')
            c1, c2, c3 = st.columns(3)
            c1.metric('Total Customers', len(results))
            c2.metric('Predicted Churners', int(results['Prediction'].sum()))
            c3.metric('Churn Rate', f"{results['Prediction'].mean():.1%}")

            # Charts
            st.subheader('Charts')
            col1, col2 = st.columns(2)

            with col1:
                fig, ax = plt.subplots(figsize=(5, 4))
                results['Label'].value_counts().plot(
                    kind='bar', ax=ax,
                    color=['steelblue', 'tomato'], edgecolor='black'
                )
                ax.set_title('Prediction Distribution')
                ax.set_xlabel('')
                ax.set_ylabel('Count')
                ax.tick_params(axis='x', rotation=0)
                st.pyplot(fig)
                plt.close()

            with col2:
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.hist(results['Churn_Probability'], bins=30,
                        color='steelblue', edgecolor='black', linewidth=0.5)
                ax.set_title('Churn Probability Distribution')
                ax.set_xlabel('Probability')
                ax.set_ylabel('Count')
                st.pyplot(fig)
                plt.close()

            

            # Download
            csv = results.to_csv(index=False)
            st.download_button('Download Predictions CSV', csv,
                               'predictions.csv', 'text/csv')
