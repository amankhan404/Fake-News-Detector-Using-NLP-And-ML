"""
train_model.py — Run this once with the real ISOT dataset to train & save the model.

Dataset: ISOT Fake News Dataset
Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
Place Fake.csv and True.csv in the data/ folder.

Usage:
    python train_model.py
"""

import os
import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
FAKE_CSV = "data/Fake.csv"
TRUE_CSV = "data/True.csv"
MODEL_OUT = "model/fake_news_model.pkl"
SAMPLE_SIZE = 10000  # rows per class (set None for full dataset)

# ─────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\(reuters\)|\(ap\)|\(afp\)", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─────────────────────────────────────────────
# Load ISOT dataset
# ─────────────────────────────────────────────
def load_data():
    print("Loading dataset...")
    fake_df = pd.read_csv(FAKE_CSV)
    true_df = pd.read_csv(TRUE_CSV)

    fake_df["label"] = "FAKE"
    true_df["label"] = "REAL"

    # Combine title + text for richer features
    fake_df["content"] = fake_df["title"].fillna("") + " " + fake_df["text"].fillna("")
    true_df["content"] = true_df["title"].fillna("") + " " + true_df["text"].fillna("")

    if SAMPLE_SIZE:
        fake_df = fake_df.sample(n=min(SAMPLE_SIZE, len(fake_df)), random_state=42)
        true_df = true_df.sample(n=min(SAMPLE_SIZE, len(true_df)), random_state=42)

    df = pd.concat([fake_df[["content", "label"]], true_df[["content", "label"]]])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Total samples: {len(df)} | Fake: {(df.label=='FAKE').sum()} | Real: {(df.label=='REAL').sum()}")
    return df

# ─────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────
def train(df):
    print("Cleaning text...")
    df["clean"] = df["content"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    print("Training model (TF-IDF + Passive Aggressive Classifier)...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            min_df=2
        )),
        ("clf", PassiveAggressiveClassifier(
            max_iter=1000,
            C=0.5,
            random_state=42
        ))
    ])
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f} ({acc*100:.2f}%)\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return pipeline, acc

# ─────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────
def save_model(pipeline):
    os.makedirs("model", exist_ok=True)
    joblib.dump(pipeline, MODEL_OUT)
    print(f"\nModel saved to {MODEL_OUT}")

# ─────────────────────────────────────────────
# Entry
# ─────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists(FAKE_CSV) or not os.path.exists(TRUE_CSV):
        print("ERROR: Dataset files not found.")
        print("Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        print("Place Fake.csv and True.csv in the data/ folder.")
    else:
        df = load_data()
        pipeline, acc = train(df)
        save_model(pipeline)
        print("\nDone! Run the app with: streamlit run app.py")
