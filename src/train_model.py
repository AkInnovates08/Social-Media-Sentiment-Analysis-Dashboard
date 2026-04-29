import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def train_sentiment_model():
    """
    Train sentiment classification model
    """

    df = pd.read_csv("data/processed/cleaned_reviews.csv")

    X = df["clean_review"]
    y = df["sentiment"]

    # Load vectorizer
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")

    X_tfidf = tfidf.transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf,
        y,
        test_size=0.2,
        random_state=42
    )

    # Logistic Regression
    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump(model, "models/sentiment_model.pkl")
    print("Model saved successfully")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    with open("outputs/accuracy_report.txt", "w") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(classification_report(y_test, y_pred))

    print("Evaluation reports saved")


if __name__ == "__main__":
    train_sentiment_model()