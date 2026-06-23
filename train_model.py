"""
train_model.py
---------------
Trains the sentiment classifier on data/Amazon_Reviews.csv and saves
everything the Streamlit app needs to make instant predictions.

What it does:
  1. Loads the Amazon reviews CSV
  2. Derives a Positive / Neutral / Negative label from the star rating
     (the dataset has no sentiment column, only "Rated X out of 5 stars")
       1-2 stars -> Negative
       3 stars   -> Neutral
       4-5 stars -> Positive
  3. Cleans + tokenizes + removes stopwords + lemmatizes each review
     (preprocessing.py, NLTK-based)
  4. Vectorizes the cleaned text with TF-IDF
  5. Trains a Logistic Regression classifier
  6. Evaluates on a held-out test set: accuracy, precision, recall,
     F1-score (per class + macro average) and a confusion matrix image
  7. Saves model.pkl, vectorizer.pkl, metrics.json, and
     confusion_matrix.png so app.py can load them without retraining

Run this once before starting the Streamlit app:
    python train_model.py
"""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from preprocessing import preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Amazon_Reviews.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

LABELS = ["Negative", "Neutral", "Positive"]


def rating_to_label(rating_text) -> str:
    """Convert 'Rated 1 out of 5 stars' -> 'Negative' / 'Neutral' / 'Positive'."""
    if pd.isna(rating_text):
        return None
    digits = "".join(ch for ch in str(rating_text) if ch.isdigit())
    if not digits:
        return None
    stars = int(digits[0])  # first digit is the star count (1-5)
    if stars <= 2:
        return "Negative"
    if stars == 3:
        return "Neutral"
    return "Positive"


def load_dataset() -> pd.DataFrame:
    print("[1/6] Loading dataset...")
    # The raw export has some malformed rows (stray newlines inside
    # unescaped fields), so use the more tolerant python engine.
    df = pd.read_csv(DATA_PATH, engine="python", on_bad_lines="skip")

    df["label"] = df["Rating"].apply(rating_to_label)
    df = df.dropna(subset=["Review Text", "label"]).reset_index(drop=True)
    df = df[df["Review Text"].astype(str).str.strip().str.len() > 0]

    print(f"      {len(df)} labeled reviews")
    print("      Label distribution:")
    for label, count in df["label"].value_counts().items():
        print(f"        {label}: {count}")
    return df


def plot_confusion_matrix(cm, labels, out_path):
    fig, ax = plt.subplots(figsize=(5, 4.4), dpi=150)
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12, fontweight="bold",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[6/6] Saved confusion matrix -> {out_path}")


def main():
    df = load_dataset()

    print("[2/6] Preprocessing text with NLTK "
          "(tokenize -> remove stopwords -> lemmatize)...")
    df["clean_text"] = df["Review Text"].apply(preprocess)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"],
    )

    print("[3/6] Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=3)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("[4/6] Training Logistic Regression classifier...")
    # class_weight="balanced" matters here: this dataset is dominated by
    # 1-star and 5-star reviews, so Neutral (3-star) is a minority class.
    model = LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0)
    model.fit(X_train_vec, y_train)

    print("[5/6] Evaluating on held-out test set...")
    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred)
    class_order = list(model.classes_)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=class_order, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    print(f"      Accuracy:        {accuracy:.4f}")
    print(f"      Macro Precision: {macro_p:.4f}")
    print(f"      Macro Recall:    {macro_r:.4f}")
    print(f"      Macro F1-score:  {macro_f1:.4f}")
    print()
    print("      Per-class report:")
    for i, cls in enumerate(class_order):
        print(f"        {cls:<9} precision={precision[i]:.3f}  "
              f"recall={recall[i]:.3f}  f1={f1[i]:.3f}  support={int(support[i])}")

    plot_confusion_matrix(cm, LABELS, os.path.join(MODEL_DIR, "confusion_matrix.png"))

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": {
            cls: {
                "precision": round(float(precision[i]), 3),
                "recall": round(float(recall[i]), 3),
                "f1": round(float(f1[i]), 3),
                "support": int(support[i]),
            }
            for i, cls in enumerate(class_order)
        },
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))

    print()
    print(f"Saved model       -> {os.path.join(MODEL_DIR, 'model.pkl')}")
    print(f"Saved vectorizer  -> {os.path.join(MODEL_DIR, 'vectorizer.pkl')}")
    print(f"Saved metrics     -> {os.path.join(MODEL_DIR, 'metrics.json')}")
    print()
    print("Training complete. Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
