import streamlit as st
import pandas as pd

st.title("CSV Upload Diagnostic")

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    st.success("File uploaded successfully!")

    try:
        df = pd.read_csv(uploaded_file)

        st.write("Shape:", df.shape)
        st.write("Columns:", list(df.columns))
        st.dataframe(df.head())

    except Exception as e:
        st.error(f"CSV reading error: {e}")