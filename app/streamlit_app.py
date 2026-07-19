import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_reviews.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.pkl"
TFIDF_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"
TEXT_COLUMNS = [
    "review",
    "clean_review",
    "text",
    "content",
    "tweet_text",
    "tweet",
    "full_text",
    "body",
    "caption",
]
SENTIMENT_LABELS = {
    "0": "negative",
    "1": "positive",
    "neg": "negative",
    "negative": "negative",
    "pos": "positive",
    "positive": "positive",
}


def find_text_column(dataframe):
    return next((column for column in TEXT_COLUMNS if column in dataframe.columns), None)


def normalize_sentiment_labels(series):
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    return normalized.map(SENTIMENT_LABELS)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="IMDB Sentiment Analysis Dashboard",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# Load Data and Model
# -----------------------------
@st.cache_data
def load_sample_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
    return model, tfidf


uploaded_file = st.sidebar.file_uploader(
    "Upload Review or Tweet CSV",
    type=["csv"],
    help="Supports review, text, content, tweet_text, tweet, full_text, body, or caption.",
)

if uploaded_file is None:
    df = load_sample_data()
    text_column = "review"
else:
    df = pd.read_csv(uploaded_file)
    text_column = find_text_column(df)

    if text_column is None:
        st.error(
            "CSV needs review, text, content, tweet_text, tweet, full_text, body, "
            "or caption."
        )
        st.stop()

    df[text_column] = df[text_column].fillna("").astype(str).str.strip()
    empty_rows = int((df[text_column] == "").sum())
    df = df[df[text_column] != ""].copy()

    if df.empty:
        st.error("CSV has no non-empty text rows to analyze.")
        st.stop()

    if empty_rows:
        st.sidebar.warning(f"Skipped {empty_rows} empty text rows.")

    if "sentiment" not in df.columns:
        model_preview, tfidf_preview = load_model()
        df["sentiment"] = model_preview.predict(tfidf_preview.transform(df[text_column]))
    else:
        normalized_sentiment = normalize_sentiment_labels(df["sentiment"])
        invalid_rows = int(normalized_sentiment.isna().sum())
        if invalid_rows:
            st.error(
                f"CSV has {invalid_rows} unsupported sentiment labels. "
                "Use positive, negative, pos, neg, 1, or 0."
            )
            st.stop()
        df["sentiment"] = normalized_sentiment

model, tfidf = load_model()

# -----------------------------
# Title Section
# -----------------------------
st.markdown("""
<h1 style='text-align: center;'>🎬 Social Media Sentiment Analysis Dashboard</h1>
<h4 style='text-align: center;'>IMDB Movie Reviews Sentiment Analysis using ML + NLP + Streamlit</h4>
<hr>
""", unsafe_allow_html=True)

# -----------------------------
# KPI Cards
# -----------------------------
positive_count = (df["sentiment"] == "positive").sum()
negative_count = (df["sentiment"] == "negative").sum()
total_reviews = len(df)
positive_percent = round((positive_count / total_reviews) * 100, 2) if total_reviews else 0

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Reviews", f"{total_reviews:,}")

with col2:
    st.metric("Positive Reviews", f"{positive_count:,}")

with col3:
    st.metric("Negative Reviews", f"{negative_count:,}")

with col4:
    st.metric("Positive %", f"{positive_percent}%")

st.divider()

# -----------------------------
# Main Layout (No Long Scrolling)
# -----------------------------
left_col, right_col = st.columns([1.2, 1])

# -----------------------------
# LEFT SIDE
# -----------------------------
with left_col:
    st.subheader("📊 Sentiment Distribution")

    sentiment_count = df["sentiment"].value_counts().reset_index()
    sentiment_count.columns = ["Sentiment", "Count"]

    pie_chart = px.pie(
        sentiment_count,
        names="Sentiment",
        values="Count",
        hole=0.45,
        title="Positive vs Negative Reviews"
    )

    st.plotly_chart(pie_chart, use_container_width=True)

    st.subheader("📄 Dataset Preview")
    st.dataframe(
        df[[text_column, "sentiment"]].head(8),
        use_container_width=True,
        height=300
    )

# -----------------------------
# RIGHT SIDE
# -----------------------------
with right_col:
    st.subheader("🤖 Live Review Prediction")

    user_input = st.text_area(
        "Enter a movie review:",
        height=180,
        placeholder="Example: This movie was amazing and full of emotions..."
    )

    if st.button("Predict Sentiment", use_container_width=True):
        if user_input.strip() != "":
            review_vector = tfidf.transform([user_input])
            prediction = model.predict(review_vector)[0]

            if prediction == "positive":
                st.success(f"Predicted Sentiment: {prediction.upper()}")
                st.info("Business Insight: Audience likes the movie content and experience.")
            else:
                st.error(f"Predicted Sentiment: {prediction.upper()}")
                st.warning("Business Insight: Negative feedback detected. Improvement required.")
        else:
            st.warning("Please enter a review first.")

    st.subheader("📈 Business Insights")

    if positive_count > negative_count:
        st.success("Overall audience sentiment is strongly positive.")
    else:
        st.error("Audience sentiment shows major negative feedback.")

    bar_chart = px.bar(
        sentiment_count,
        x="Sentiment",
        y="Count",
        title="Review Count by Sentiment"
    )

    st.plotly_chart(bar_chart, use_container_width=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown("""
<hr>
<p style='text-align: center;'>Built using Python, NLP, Scikit-learn, Streamlit and IMDB Dataset</p>
""", unsafe_allow_html=True)
