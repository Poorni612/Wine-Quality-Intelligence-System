
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Wine Quality Intelligence",
    layout="wide"
)

st.title("Wine Quality Intelligence System")

df = pd.read_csv("cleaned_dataset.csv")

reg_model = joblib.load("best_model.joblib")
class_model = joblib.load("best_classifier.joblib")

st.subheader("Dataset Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Wine Records", len(df))
c2.metric("Average Quality", round(df["quality"].mean(), 2))
c3.metric("Average Alcohol", round(df["alcohol"].mean(), 2))

st.subheader("Quality Distribution")
st.bar_chart(df["quality"].value_counts().sort_index())

st.subheader("Chemical Measurements")
st.dataframe(df.describe(), width="stretch")

st.subheader("Predict Wine Quality")

features = [col for col in df.columns if col != "quality"]

inputs = {}

for col in features:
    inputs[col] = st.number_input(
        col,
        value=float(df[col].median())
    )

if st.button("Predict Quality"):
    input_df = pd.DataFrame([inputs])

    reg_prediction = reg_model.predict(input_df)[0]
    class_prediction = class_model.predict(input_df)[0]

    st.metric("Predicted Quality", round(float(reg_prediction), 2))

    st.write(
        "Higher-quality category:",
        "Yes" if class_prediction == 1 else "No"
    )
