"""
app.py
------
Streamlit UI for the Sentiment Analysis tool.

Run with:
    streamlit run app.py

Paste any text (a review, comment, or support ticket) and get an
instant Positive / Neutral / Negative prediction with a confidence
breakdown, using the model trained by train_model.py.
"""

import json
import os

import joblib
import pandas as pd
import streamlit as st

from preprocessing import preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")

LABEL_COLORS = {
    "Positive": "#1a7f37",
    "Neutral": "#6e6e6e",
    "Negative": "#c0392b",
}
LABEL_BG = {
    "Positive": "#e6f4ea",
    "Neutral": "#eeeeee",
    "Negative": "#fbe9e7",
}
LABEL_EMOJI = {
    "Positive": "🟢",
    "Neutral": "⚪",
    "Negative": "🔴",
}

st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
)


# ---------------------------------------------------------------
# Load trained artifacts (cached so it only loads once per session)
# ---------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metrics = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
    return model, vectorizer, metrics


model, vectorizer, metrics = load_artifacts()

if model is None:
    st.error(
        "No trained model found. Please run **`python train_model.py`** "
        "in this folder first, then restart the app."
    )
    st.stop()


def predict(text: str):
    cleaned = preprocess(text)
    vec = vectorizer.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    confidence = {cls: float(probs[i]) for i, cls in enumerate(classes)}
    sentiment = max(confidence, key=confidence.get)
    return sentiment, confidence


# ---------------------------------------------------------------
# Sidebar — model performance
# ---------------------------------------------------------------
with st.sidebar:
    st.header("📊 Model Performance")
    if metrics:
        st.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
        col1, col2 = st.columns(2)
        col1.metric("Macro Precision", f"{metrics['macro_precision']*100:.1f}%")
        col2.metric("Macro Recall", f"{metrics['macro_recall']*100:.1f}%")
        st.metric("Macro F1-score", f"{metrics['macro_f1']*100:.1f}%")

        st.caption(
            f"Trained on {metrics['dataset_size']:,} reviews "
            f"({metrics['train_size']:,} train / {metrics['test_size']:,} test)"
        )

        with st.expander("Per-class breakdown"):
            rows = []
            for cls, vals in metrics["per_class"].items():
                rows.append({
                    "Class": cls,
                    "Precision": vals["precision"],
                    "Recall": vals["recall"],
                    "F1": vals["f1"],
                    "Support": vals["support"],
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        if os.path.exists(CONFUSION_MATRIX_PATH):
            st.image(CONFUSION_MATRIX_PATH, caption="Confusion Matrix (test set)")
    else:
        st.info("Run train_model.py to generate performance metrics.")


# ---------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------
st.title("💬 Sentiment Analysis for User Feedback")
st.write(
    "Paste any piece of text — a product review, comment, or support "
    "ticket — and get an instant **Positive / Neutral / Negative** "
    "prediction, trained on real Amazon customer reviews."
)

example_texts = {
    "Positive example": "Fast shipping and the product works perfectly. Very happy with this purchase!",
    "Neutral example": "The product is okay, does what it says, nothing special either way.",
    "Negative example": "Terrible experience, the item arrived broken and customer support never replied.",
}

cols = st.columns(len(example_texts))
for col, (label, example) in zip(cols, example_texts.items()):
    if col.button(label, use_container_width=True):
        st.session_state["text_input"] = example

text = st.text_area(
    "Your text",
    key="text_input",
    height=150,
    placeholder="Paste a review or comment here...",
)

predict_clicked = st.button("Analyze sentiment", type="primary", use_container_width=True)

if predict_clicked:
    if not text or not text.strip():
        st.warning("Please enter some text first.")
    else:
        sentiment, confidence = predict(text)
        color = LABEL_COLORS[sentiment]
        bg = LABEL_BG[sentiment]
        emoji = LABEL_EMOJI[sentiment]

        st.markdown(
            f"""
            <div style="background-color:{bg}; border-left: 6px solid {color};
                        border-radius: 8px; padding: 16px 20px; margin-top: 18px;">
                <span style="font-size: 22px; font-weight: 700; color:{color};">
                    {emoji} {sentiment}
                </span>
                <span style="color:#555; margin-left: 10px;">
                    ({confidence[sentiment]*100:.1f}% confidence)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.subheader("Confidence breakdown")
        conf_df = pd.DataFrame({
            "Sentiment": list(confidence.keys()),
            "Confidence": [v * 100 for v in confidence.values()],
        }).sort_values("Confidence", ascending=False)

        st.bar_chart(
            conf_df.set_index("Sentiment"),
            color=color,
            use_container_width=True,
        )

        for label in ["Positive", "Neutral", "Negative"]:
            pct = confidence.get(label, 0) * 100
            st.write(f"{LABEL_EMOJI[label]} **{label}**: {pct:.1f}%")
            st.progress(min(int(pct), 100))

st.divider()
st.caption(
    "Model: TF-IDF + Logistic Regression · Preprocessing: NLTK "
    "(tokenization, stopword removal, lemmatization) · "
    "Trained on the uploaded Amazon Reviews dataset."
)
