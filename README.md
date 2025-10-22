# Product Review Sentiment Analyzer & Summarizer

Author: Chandan Kumar |

## Overview
This project combines local sentiment classification (Hugging Face) with OpenAI GPT summarization to produce actionable insights from product reviews.

## Files
- `Reviews_Sentiment_Summarizer.ipynb` - Notebook with examples
- `app_review_sentiment.py` - Streamlit demo app
- `product_reviews_small.csv` - Sample reviews dataset

## Requirements
```
pip install transformers torch openai streamlit pandas
```

## Run Demo
1. Set environment variable `OPENAI_API_KEY`
2. Run: `streamlit run app_review_sentiment.py`

## Notes
- Summarization uses OpenAI GPT. Classification uses a Hugging Face model locally.
- Watch costs for GPT API usage.
