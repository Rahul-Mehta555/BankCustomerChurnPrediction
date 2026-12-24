import sys
import streamlit as st

st.write("Python Version:", sys.version)

import importlib.util

st.write(
    "TensorFlow Available:",
    importlib.util.find_spec("tensorflow") is not None
)

import tensorflow as tf

from pathlib import Path
import pickle

import pandas as pd
import streamlit as st
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "churn_model.keras"
PREPROCESSING_PATH = BASE_DIR / "artifacts" / "churn_preprocessing.pkl"


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_preprocessing():
    with PREPROCESSING_PATH.open("rb") as file:
        return pickle.load(file)


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon=":bank:",
    layout="wide",
)

st.title("Customer Churn Prediction")
st.write(
    "Enter customer details to estimate the probability that the customer "
    "will leave the bank."
)

preprocessing = load_preprocessing()
scaler = preprocessing["scaler"]
feature_columns = preprocessing["feature_columns"]
model = load_model()

with st.sidebar:
    st.header("Customer Details")

    credit_score = st.number_input(
        "Credit score",
        min_value=300,
        max_value=850,
        value=650,
        step=1,
    )
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40,
        step=1,
    )
    tenure = st.slider("Tenure (years)", 0, 10, 3)
    balance = st.number_input(
        "Account balance",
        min_value=0.0,
        max_value=10_000_000.0,
        value=60000.0,
        step=1000.0,
        format="%.2f",
    )
    num_products = st.slider("Number of products", 1, 4, 1)
    has_credit_card = st.selectbox("Has credit card?", ["Yes", "No"])
    is_active_member = st.selectbox("Is active member?", ["Yes", "No"])
    estimated_salary = st.number_input(
        "Estimated salary",
        min_value=0.0,
        max_value=10_000_000.0,
        value=50000.0,
        step=1000.0,
        format="%.2f",
    )
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    threshold = st.slider("Prediction threshold", 0.05, 0.95, 0.50, 0.01)

    predict = st.button("Predict Churn", type="primary", use_container_width=True)

input_data = pd.DataFrame(
    [
        {
            "CreditScore": credit_score,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": 1 if has_credit_card == "Yes" else 0,
            "IsActiveMember": 1 if is_active_member == "Yes" else 0,
            "EstimatedSalary": estimated_salary,
            "Geography": geography,
            "Gender": gender,
        }
    ]
)

encoded = pd.get_dummies(
    input_data,
    columns=["Geography", "Gender"],
    drop_first=True,
    dtype=int,
)
encoded = encoded.reindex(columns=feature_columns, fill_value=0)
scaled = scaler.transform(encoded)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Customer Profile")
    st.dataframe(
        input_data.drop(columns=["Geography", "Gender"]).T.rename(
            columns={0: "Value"}
        ),
        use_container_width=True,
    )
    st.write(f"**Geography:** {geography}")
    st.write(f"**Gender:** {gender}")

with col2:
    st.subheader("Prediction")
    if predict:
        probability = float(model.predict(scaled, verbose=0)[0][0])
        predicted_class = int(probability >= threshold)

        if predicted_class == 1:
            st.error("Likely to churn")
        else:
            st.success("Likely to stay")

        st.metric("Churn probability", f"{probability:.2%}")
        st.progress(probability)
        st.caption(
            f"Prediction uses a probability threshold of {threshold:.2f}."
        )
    else:
        st.info("Select customer details, then click **Predict Churn**.")
