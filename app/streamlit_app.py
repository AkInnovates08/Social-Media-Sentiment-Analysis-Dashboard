import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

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
def load_data():
    return pd.read_csv("data/processed/cleaned_reviews.csv")

@st.cache_resource
def load_model():
    model = joblib.load("models/sentiment_model.pkl")
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")
    return model, tfidf


df = load_data()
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
positive_percent = round((positive_count / total_reviews) * 100, 2)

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
        df[["review", "sentiment"]].head(8),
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
