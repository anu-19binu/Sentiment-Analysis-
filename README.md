# Sentiment Analysis for User Feedback

Classifies any pasted text — product review, comment, or support ticket —
as **Positive**, **Neutral**, or **Negative**, trained on the uploaded
Amazon Reviews dataset.

## How it works

| Stage | Approach |
|---|---|
| **Dataset** | `data/Amazon_Reviews.csv` — 21k+ Amazon reviews. The file has no sentiment column, so the label is derived from the `Rating` field ("Rated 1 out of 5 stars" → 1–2★ = Negative, 3★ = Neutral, 4–5★ = Positive). |
| **Preprocessing** | NLTK: lowercase + strip URLs/HTML → tokenize → remove stopwords → lemmatize (`preprocessing.py`) |
| **Features** | TF-IDF, unigrams + bigrams, top 8,000 terms |
| **Model** | Logistic Regression (`class_weight="balanced"` to handle the rating imbalance) |
| **Evaluation** | Accuracy, precision, recall, F1-score (per class + macro avg), confusion matrix image |
| **UI** | Streamlit — paste text, click **Analyze sentiment**, get an instant color-coded result with a confidence breakdown |

## Folder structure

```
sentiment-streamlit-app/
├── data/
│   └── Amazon_Reviews.csv     # the dataset
├── model/                     # created after training (model, vectorizer, metrics)
├── preprocessing.py           # shared NLTK text-cleaning pipeline
├── train_model.py             # trains + evaluates the model, saves artifacts
├── app.py                     # Streamlit UI
├── requirements.txt
└── README.md
```

## Setup (VS Code / terminal)

1. **Open this folder in VS Code** and open a terminal (``Terminal > New Terminal``).

2. **(Recommended) create a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model** (only needs to be done once — or again if you swap in a new dataset):
   ```bash
   python train_model.py
   ```
   This downloads the small NLTK corpora it needs automatically on first
   run, then prints accuracy/precision/recall/F1 to the terminal and
   saves `model/model.pkl`, `model/vectorizer.pkl`, `model/metrics.json`,
   and `model/confusion_matrix.png`.

5. **Launch the web app:**
   ```bash
   streamlit run app.py
   ```
   This opens `http://localhost:8501` in your browser automatically.

## Using the app

- Paste any text into the box (or click one of the example buttons) and
  click **Analyze sentiment**.
- You'll get the predicted label, a confidence percentage, and a
  breakdown chart across all three classes.
- The sidebar shows the model's overall accuracy/precision/recall/F1
  and the confusion matrix from evaluation.

## Notes on the data

The dataset is heavily skewed toward 1-star and 5-star reviews (typical
of review platforms), so the Neutral (3-star) class has far fewer
examples. The confusion matrix in the sidebar will show this is where
the model is weakest — that's a real, useful observation for your
write-up, not an error. If you want better Neutral performance, the
easiest fixes are: collect more 3-star examples, or try the BERT/
distilBERT "advanced approach" mentioned in the project brief.
