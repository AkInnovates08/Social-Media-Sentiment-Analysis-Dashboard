# 🎬 Social Media Sentiment Analysis Dashboard

An industry-ready NLP + Machine Learning project built using the **IMDB Dataset of 50K Movie Reviews** to analyze customer sentiment and visualize insights through an interactive **Streamlit Dashboard**.

This project helps classify movie reviews into **Positive** and **Negative** sentiments using **TF-IDF + Logistic Regression**, and presents the results using an attractive real-time dashboard.

Xquik is an independent third-party service. Not affiliated with X Corp.
"Twitter" and "X" are trademarks of X Corp.

---

# 📌 Project Overview

Social Media Sentiment Analysis helps companies understand customer emotions, feedback, complaints, and product opinions by analyzing text data.

This project simulates how real companies like Netflix, Amazon, Flipkart, Zomato, and Swiggy analyze customer reviews and social media comments to improve services and business decisions.

Using Natural Language Processing (NLP) and Machine Learning, this system converts raw text into useful business insights.

---

# 🚀 Problem Statement

Companies receive thousands of:

* customer reviews
* tweets
* comments
* complaints
* feedback messages
* product opinions

Reading all of them manually is difficult and time-consuming.

This project solves that problem by:

* automatically analyzing reviews
* identifying positive and negative sentiment
* helping detect customer dissatisfaction early
* supporting better business decisions

---

# 🏢 Industry Relevance

This project is highly relevant for:

* E-commerce companies
* OTT platforms
* Food delivery apps
* Banking systems
* Startups
* Political campaign teams
* Product review platforms

### Example Use Cases

### Netflix

Analyze movie reviews and audience reactions.

### Amazon

Understand product review sentiment.

### Zomato / Swiggy

Track delivery complaints and customer satisfaction.

### Banks

Monitor app reviews and service complaints.

---

# 🛠 Tech Stack

## Programming Language

* Python

## Libraries Used

* Pandas
* NumPy
* NLTK
* Scikit-learn
* Matplotlib
* Seaborn
* Plotly
* Streamlit
* Joblib

## Machine Learning

* TF-IDF Vectorization
* Logistic Regression

## Dashboard

* Streamlit

---

# 🔄 Project Workflow

```text
IMDB Dataset.csv
        ↓
Data Loading
        ↓
Text Cleaning
        ↓
NLP Preprocessing
        ↓
TF-IDF Feature Extraction
        ↓
Model Training
        ↓
Sentiment Prediction
        ↓
Streamlit Dashboard
        ↓
Business Insights
```

---

# 📁 Project Folder Structure

```text
Social-Media-Sentiment-Analysis-Dashboard/
│
├── data/
│   ├── raw/
│   │   └── IMDB Dataset.csv
│   │
│   └── processed/
│       └── cleaned_reviews.csv
│
├── notebooks/
│   └── EDA_and_Model_Training.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   └── utils.py
│
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── app/
│   └── streamlit_app.py
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── accuracy_report.txt
│   └── sentiment_distribution.png
│
├── images/
│   ├── dashboard_preview.png
│   └── project_architecture.png
│
├── docs/
│   └── project_report.md
│
├── README.md
├── requirements.txt
├── .gitignore
└── main.py
```

---

# ⚙ Installation Setup

## Step 1: Clone Repository

```bash
git clone https://github.com/AkInnovates08/Social-Media-Sentiment-Analysis-Dashboard.git
cd Social-Media-Sentiment-Analysis-Dashboard
```

---

## Step 2: Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 requirements.txt

```txt
pandas
numpy
nltk
scikit-learn
matplotlib
seaborn
streamlit
joblib
plotly
wordcloud
```

---

# ▶ How to Run the Project

## Step 1: Preprocessing

```bash
python src/data_preprocessing.py
```

---

## Step 2: Feature Engineering

```bash
python src/feature_engineering.py
```

---

## Step 3: Model Training

```bash
python src/train_model.py
```

---

## Step 4: Test Prediction

```bash
python src/predict.py
```

---

## Step 5: Launch Dashboard

```bash
streamlit run app/streamlit_app.py
```

---

# 📥 CSV Uploads

The dashboard includes a sidebar uploader for review and tweet CSV files. It
accepts `review`, `clean_review`, `text`, `content`, `tweet_text`, `tweet`,
`full_text`, `body`, or `caption` columns, so Xquik and TweetClaw exports can be
scored without renaming fields first.

When an uploaded CSV has no `sentiment` column, the saved model predicts labels
for every non-empty text row. Empty text rows are skipped and reported in the
sidebar.

---

# 📊 Expected Results

## Model Performance

* Accuracy Score: High accuracy depending on preprocessing
* Confusion Matrix
* Classification Report
* Real-time Sentiment Prediction

## Dashboard Features

* Dataset Preview
* Positive vs Negative Distribution
* KPI Cards
* Live Review Prediction
* Business Insights
* Attractive Interactive Visualizations

---

# 📸 Dashboard Screenshots

Add your screenshots here after running the project.

## Suggested Images

* Dataset Preview
* Confusion Matrix
* Accuracy Output
* Dashboard Homepage
* Live Prediction Output
* GitHub Repository Preview

Example:

```md
![Dashboard Preview](images/dashboard_preview.png)
```

---

# 📈 Business Insights

Example:

* Positive Reviews: 62%
* Negative Reviews: 38%

### Insight

Users like acting and storytelling but dislike movie pacing and runtime.

This helps businesses improve customer satisfaction and product quality.

---

# 🎯 Learning Outcomes

Through this project, I learned:

* Natural Language Processing (NLP)
* Text Cleaning and Preprocessing
* TF-IDF Vectorization
* Logistic Regression for Classification
* Model Evaluation
* Confusion Matrix Analysis
* Streamlit Dashboard Development
* GitHub Project Deployment
* Industry-Oriented ML Project Building



---

# ⭐ If You Like This Project

If you found this project useful:

* Star this repository
* Fork this project
* Connect with me on LinkedIn

---

# Final Note

It demonstrates both technical implementation and business understanding using NLP + Machine Learning + Dashboard Development.
