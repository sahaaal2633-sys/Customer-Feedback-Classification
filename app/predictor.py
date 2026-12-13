import re
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "final_feedback_model.joblib"
VECTORIZER_PATH = BASE_DIR / "models" / "final_tfidf_vectorizer.joblib"
THRESHOLDS_PATH = BASE_DIR / "models" / "final_thresholds.joblib"
CONFIG_PATH = BASE_DIR / "models" / "model_config.joblib"


@lru_cache(maxsize=1)
def load_model_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    thresholds = np.asarray(joblib.load(THRESHOLDS_PATH))
    config = joblib.load(CONFIG_PATH)
    return model, vectorizer, thresholds, config


def preprocess_text(text):
    """Must stay identical to the preprocessing used in notebook 04."""

    # Phone keyboards type curly apostrophes
    text = str(text).replace("\u2019", "'").replace("\u2018", "'")

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\S+@\S+", "", text)

    # Contractions with apostrophes
    contractions = {
        "don't": "do not", "doesn't": "does not", "didn't": "did not",
        "can't": "cannot", "couldn't": "could not", "won't": "will not",
        "wouldn't": "would not", "shouldn't": "should not",
        "isn't": "is not", "aren't": "are not", "wasn't": "was not",
        "weren't": "were not", "haven't": "have not",
        "hasn't": "has not", "hadn't": "had not"
    }
    for word, replacement in contractions.items():
        text = re.sub(r"\b" + re.escape(word) + r"\b", replacement, text)

    # Contractions without apostrophes (the dataset was written this way)
    informal_words = {
        "dont": "do not", "doesnt": "does not", "didnt": "did not",
        "cant": "cannot", "wont": "will not", "couldnt": "could not",
        "wouldnt": "would not", "shouldnt": "should not",
        "isnt": "is not", "wasnt": "was not", "arent": "are not",
        "werent": "were not", "havent": "have not",
        "hasnt": "has not", "hadnt": "had not"
    }
    for word, replacement in informal_words.items():
        text = re.sub(r"\b" + word + r"\b", replacement, text)

    # The training data has no apostrophes ("its", "apps", "im")
    text = text.replace("'", "")

    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def predict_review(review_text):

    if not isinstance(review_text, str) or not review_text.strip():
        raise ValueError("Please enter a customer review.")

    model, vectorizer, thresholds, config = load_model_artifacts()

    cleaned_text = preprocess_text(review_text)

    if not cleaned_text:
        raise ValueError("The review does not contain usable text.")

    text_vector = vectorizer.transform([cleaned_text])

    # No known words means the scores would only reflect the model's intercepts
    if text_vector.nnz == 0:
        raise ValueError(
            "The review has no words the model recognizes. "
            "Please write a fuller review."
        )

    scores = model.decision_function(text_vector)[0]
    labels = config["label_columns"]

    results = pd.DataFrame({
        "Category": labels,
        "Decision Score": scores,
        "Threshold": thresholds,
        "Predicted": scores >= thresholds
    })

    return results