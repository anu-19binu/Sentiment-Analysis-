"""
preprocessing.py
-----------------
Shared text-cleaning pipeline used by both train_model.py and app.py,
so the exact same preprocessing is applied at training time and at
prediction time.

Steps (as required by the project spec):
  1. Lowercase + strip URLs / HTML tags / punctuation
  2. Tokenize (NLTK word_tokenize)
  3. Remove stopwords (NLTK stopwords corpus)
  4. Lemmatize (NLTK WordNetLemmatizer)
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------
# Download required NLTK corpora (only happens once; cached locally
# after the first run in ~/nltk_data)
# ---------------------------------------------------------------
_REQUIRED_NLTK_DATA = ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]

for resource in _REQUIRED_NLTK_DATA:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        # If one resource name changes between NLTK versions, the others
        # still get a chance to download; failures surface naturally
        # later if something is truly missing.
        pass

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """Lowercase and strip URLs, HTML tags, and non-alphabetic characters."""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> remove stopwords -> lemmatize.

    Returns a single space-joined string ready for TF-IDF vectorization.
    """
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)
