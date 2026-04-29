import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_features():
    """
    Create TF-IDF features from cleaned reviews
    """

    df = pd.read_csv("data/processed/cleaned_reviews.csv")

    X = df["clean_review"]
    y = df["sentiment"]

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    X_tfidf = tfidf.fit_transform(X)

    # Save vectorizer
    joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")

    print("TF-IDF Vectorizer saved successfully")
    print("Feature Shape:", X_tfidf.shape)


if __name__ == "__main__":
    create_tfidf_features()