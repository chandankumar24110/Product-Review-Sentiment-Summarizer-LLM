import streamlit as st
import pandas as pd
import os
from openai import OpenAI
from transformers import pipeline

st.set_page_config(page_title="Review Sentiment & Summary", layout="wide")
st.title("Product Review Sentiment Analyzer & Summarizer")

@st.cache_data
def load_data():
    return pd.read_csv('product_reviews_small.csv')

df = load_data()
st.write("Sample reviews:")
st.dataframe(df.head(10))

# Sentiment classification using transformers pipeline (small model)
if st.button("Classify Sentiment (Local)"):
    classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    df['sentiment'] = df['review_text'].apply(lambda x: classifier(x)[0]['label'])
    st.dataframe(df.head(20))

# Summarize using OpenAI
if st.button("Summarize Reviews (GPT)"):
    openai_key = os.getenv('OPENAI_API_KEY')
    if not openai_key:
        st.error("Set OPENAI_API_KEY in environment to run GPT summarization.")
    else:
        client = OpenAI(api_key=openai_key)
        text = "\n".join(df['review_text'].astype(str).tolist()[:100])
        prompt = f"""You are a product analyst. Summarize the key themes, top positives, top negatives, and suggested actions from these reviews:\n{text}"""
        res = client.responses.create(model="gpt-4o-mini", input=prompt)
        st.subheader("GPT Summary")
        st.write(res.output_text)
