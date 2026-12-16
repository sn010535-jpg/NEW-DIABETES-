
import streamlit as st
import pandas as pd
from knn_weather import load_model, predict_weather

st.set_page_config(
    page_title="KNN Diabetes Prediction",
    page_icon="🩺"
)

st.title("KNN Diabetes Prediction App")
st.write("Machine Learning Prediction using KNN Algorithm")

@st.cache_resource
def get_model():
    return load_model()

bundle = get_model()

st.success("KNN Model Loaded Successfully!")

st.subheader("Enter Patient Information")

values = {}

for feature in bundle["features"]:
    values[feature] = st.number_input(
        feature,
        value=0.0
    )

if st.button("Predict Diabetes"):

    input_data = pd.DataFrame([values])

    prediction = predict_weather(input_data, bundle)

    if prediction[0] == 1:
        st.error("Prediction: Diabetes Detected")
    else:
        st.success("Prediction: No Diabetes Detected")

st.caption("Educational machine learning project. Not a medical diagnosis.")
