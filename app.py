import streamlit as st
import numpy as np
import joblib

# ==============================
# Load Trained Model
# ==============================
model = joblib.load("iris_random_forest_model.pkl")

# ==============================
# Streamlit Page Config
# ==============================
st.set_page_config(page_title="Iris Flower Prediction", layout="centered")

st.title("🌸 Iris Flower Species Prediction")
st.write("Enter flower measurements to predict the Iris species")

# ==============================
# User Input
# ==============================
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1)
sepal_width  = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width  = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)

# ==============================
# Prediction Button
# ==============================
if st.button("Predict Species"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]

    species_map = {
        0: "Iris Setosa",
        1: "Iris Versicolor",
        2: "Iris Virginica"
    }

    st.success(f"🌼 Predicted Species: **{species_map[prediction]}**")
