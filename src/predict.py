import joblib


def predict_sentiment(review):
    """
    Predict sentiment for new review
    """

    model = joblib.load("models/sentiment_model.pkl")
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")

    review_vector = tfidf.transform([review])

    prediction = model.predict(review_vector)[0]

    return prediction


if __name__ == "__main__":
    sample_review = input("Enter movie review: ")

    result = predict_sentiment(sample_review)

    print(f"Predicted Sentiment: {result}")