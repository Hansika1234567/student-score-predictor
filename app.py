import streamlit as st
import pandas as pd
import joblib

st.title("Student Score Predictor")

st.write("Predict your final exam grade using Machine Learning!")
st.header("Enter Student Details")

G1 = st.number_input(
    "First Period Grade (G1)",
    min_value=0,
    max_value=20,
    value=10
)

G2 = st.number_input(
    "Second Period Grade (G2)",
    min_value=0,
    max_value=20,
    value=10
)
model = joblib.load("student_model.pkl")

model_columns = joblib.load("model_columns.pkl")
if st.button("Predict Final Grade"):

    input_data = pd.DataFrame(
        [[G1, G2]],
        columns=model_columns
    )

    prediction = model.predict(input_data)

    st.success(f"Predicted Final Grade: {prediction[0]:.2f}")
    prediction = model.predict(input_data)