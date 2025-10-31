# app.py
import streamlit as st, pandas as pd, joblib, json
from pathlib import Path

st.set_page_config(page_title='Financial Inclusion Predictor', page_icon='💳')
st.title('💳 Financial Inclusion in Africa — Bank Account Predictor')

ART = Path('artifacts')
model = joblib.load(ART/'model.joblib')
schema = json.loads((ART/'feature_schema.json').read_text())

with st.form('fi_form'):
    row = {}
    for col in schema['order']:
        if col in schema['categorical']:
            opts = schema['categorical'][col]
            row[col] = st.selectbox(col, opts, index=0) if opts else st.text_input(col, '')
        else:
            row[col] = st.number_input(col, value=0.0)
    ok = st.form_submit_button('Predict')

if ok:
    X = pd.DataFrame([row])
    proba = model.predict_proba(X)[:,1][0]
    pred = int(model.predict(X)[0])
    st.subheader('Result')
    st.metric('Prediction', 'Has/Will Have Bank Account' if pred==1 else 'No Bank Account')
    st.metric('Estimated probability', f'{proba:.2%}')
