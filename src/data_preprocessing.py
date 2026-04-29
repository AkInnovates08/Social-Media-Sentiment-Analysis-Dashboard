import pandas as pd
import re
import string
import nltk

from nltk.corpus import stopwords

# Download stopwords only once
nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))


def clean_text(text):
    """
    Clean review text
    """

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove extra spaces
    text = text.strip()

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in STOPWORDS]

    return " ".join(words)


def preprocess_data():
    """
    Load and preprocess IMDB dataset
    """

    # Load dataset
    df = pd.read_csv("data/raw/IMDB Dataset.csv")

    print("Original Dataset Shape:", df.shape)

    # Clean reviews
    df["clean_review"] = df["review"].apply(clean_text)

    # Save processed data
    output_path = "data/processed/cleaned_reviews.csv"
    df.to_csv(output_path, index=False)

    print("Cleaned dataset saved to:", output_path)
    print(df.head())


if __name__ == "__main__":
    preprocess_data()