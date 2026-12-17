import pandas as pd
import streamlit as st

from predictor import FEATURES, available_models, load_predictor, predict

MODEL_DIR = "Models"

st.set_page_config(page_title="Card Fraud Detection", layout="wide")
st.title("Card Fraud Detection")


@st.cache_resource
def get_predictor(name):
    return load_predictor(name, MODEL_DIR)


models = available_models(MODEL_DIR)
if not models:
    st.error("No trained model found. Run: python scripts/train.py --data <csv>")
    st.stop()

model_name = st.selectbox("Select a model:", models)
uploaded_file = st.file_uploader(f"Upload a CSV file with the columns {', '.join(FEATURES)}", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("### Preview of the uploaded data:", data.head())
    if st.button("Predict"):
        try:
            result = predict(data, get_predictor(model_name))
        except ValueError as error:
            st.error(str(error))
        else:
            st.write(f"### {int(result['prediction'].sum())} suspicious transactions out of {len(result)}")
            st.dataframe(result)
