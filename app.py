"""Perfume Notes Prediction - improved multi-label ML application."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=UserWarning)

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "perfumes_cleaned.csv"
TARGETS = {
    "top_notes": "Top notes",
    "heart_notes": "Heart notes",
    "base_notes": "Base notes",
}
FEATURE_COLUMNS = [
    "house", "concentration", "family", "secondary_family",
    "character", "seasons", "times_of_day",
]
MIN_LABEL_FREQUENCY = 5
RANDOM_STATE = 42


def split_labels(value):
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def make_text(row):
    """Build input text without using notes, description, or perfume name."""
    parts = []
    for column in FEATURE_COLUMNS:
        value = row.get(column, "")
        if pd.notna(value) and str(value).strip():
            parts.append(f"{column.replace('_', ' ')} {str(value).strip()}")
    return " ".join(parts)


def make_vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
    )


def build_target_data(df, target):
    valid = df[target].map(len) > 0
    subset = df.loc[valid]
    texts = subset.apply(make_text, axis=1).to_numpy()
    labels = subset[target].to_list()
    return texts, labels


def fit_target_evaluation(texts, labels, target):
    """Train/validation/test split; tune threshold on validation only."""
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=RANDOM_STATE
    )
    x_train, x_valid, y_train_raw, y_valid_raw = train_test_split(
        x_trainval, y_trainval, test_size=0.1875, random_state=RANDOM_STATE
    )

    frequencies = {}
    for row in y_train_raw:
        for label in set(row):
            frequencies[label] = frequencies.get(label, 0) + 1
    classes = sorted(label for label, count in frequencies.items()
                     if count >= MIN_LABEL_FREQUENCY)
    if len(classes) < 2:
        raise ValueError(f"Not enough repeated labels for {TARGETS[target]}.")
    allowed = set(classes)

    encoder = MultiLabelBinarizer(classes=classes)
    y_train = encoder.fit_transform([[x for x in row if x in allowed]
                                     for row in y_train_raw])
    y_valid = encoder.transform([[x for x in row if x in allowed]
                                 for row in y_valid_raw])
    y_test = encoder.transform([[x for x in row if x in allowed]
                                for row in y_test])

    vectorizer = make_vectorizer()
    x_train_vec = vectorizer.fit_transform(x_train)
    x_valid_vec = vectorizer.transform(x_valid)
    x_test_vec = vectorizer.transform(x_test)

    # Chosen by validation comparisons on this dataset; not claimed to be universally best.
    if target == "top_notes":
        estimator = MultinomialNB(alpha=0.05)
        score_kind = "probability_rank"
    elif target == "heart_notes":
        estimator = LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE)
        score_kind = "margin_rank"
    else:
        estimator = MultinomialNB(alpha=0.5)
        score_kind = "probability_rank"

    classifier = OneVsRestClassifier(estimator, n_jobs=-1)
    classifier.fit(x_train_vec, y_train)

    if score_kind == "probability_rank":
        valid_scores = classifier.predict_proba(x_valid_vec)
        test_scores = classifier.predict_proba(x_test_vec)
    else:
        valid_scores = classifier.decision_function(x_valid_vec)
        test_scores = classifier.decision_function(x_test_vec)

    thresholds = np.linspace(0.01, 0.50, 100)
    threshold = max(
        thresholds,
        key=lambda value: f1_score(
            y_valid, valid_scores >= value, average="micro", zero_division=0
        ),
    )
    test_predictions = test_scores >= threshold

    metrics = {
        "micro_f1": float(f1_score(y_test, test_predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, test_predictions, average="macro", zero_division=0)),
        "precision": float(precision_score(y_test, test_predictions, average="micro", zero_division=0)),
        "recall": float(recall_score(y_test, test_predictions, average="micro", zero_division=0)),
        "labels": len(classes),
        "test_rows": len(x_test),
        "threshold": float(threshold),
    }
    return metrics


def fit_final_model(df, target):
    texts, labels = build_target_data(df, target)
    frequencies = {}
    for row in labels:
        for label in set(row):
            frequencies[label] = frequencies.get(label, 0) + 1
    classes = sorted(label for label, count in frequencies.items()
                     if count >= MIN_LABEL_FREQUENCY)
    allowed = set(classes)
    encoder = MultiLabelBinarizer(classes=classes)
    y = encoder.fit_transform([[x for x in row if x in allowed] for row in labels])

    vectorizer = make_vectorizer()
    x_vec = vectorizer.fit_transform(texts)
    if target == "top_notes":
        estimator = MultinomialNB(alpha=0.05)
        score_kind = "probability_rank"
    elif target == "heart_notes":
        estimator = LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE)
        score_kind = "margin_rank"
    else:
        estimator = MultinomialNB(alpha=0.5)
        score_kind = "probability_rank"
    classifier = OneVsRestClassifier(estimator, n_jobs=-1)
    classifier.fit(x_vec, y)
    return vectorizer, classifier, encoder, score_kind


@st.cache_resource(show_spinner="Checking the data and training improved models...")
def prepare_project(file_mtime):
    if not DATA_PATH.exists():
        raise FileNotFoundError("perfumes_cleaned.csv must be beside app.py.")
    df = pd.read_csv(DATA_PATH)
    required = FEATURE_COLUMNS + list(TARGETS.keys())
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Missing dataset columns: " + ", ".join(missing))

    df = df.copy()
    for column in FEATURE_COLUMNS:
        df[column] = df[column].fillna("").astype(str)
    for target in TARGETS:
        df[target] = df[target].apply(split_labels)

    evaluation = {}
    final_models = {}
    for target in TARGETS:
        texts, labels = build_target_data(df, target)
        evaluation[target] = fit_target_evaluation(texts, labels, target)
        final_models[target] = fit_final_model(df, target)
    return df, evaluation, final_models


def ranked_predictions(record, models, limit=5):
    row_text = make_text(pd.Series(record))
    results = {}
    for target, (vectorizer, classifier, encoder, score_kind) in models.items():
        vector = vectorizer.transform([row_text])
        if score_kind == "probability_rank":
            scores = classifier.predict_proba(vector)[0]
        else:
            # Sigmoid is used only to make a readable 0-1 ranking bar; not a calibrated probability.
            scores = expit(classifier.decision_function(vector)[0])
        order = np.argsort(scores)[::-1][:limit]
        results[target] = [(str(encoder.classes_[i]), float(scores[i])) for i in order]
    return results


st.set_page_config(page_title="Perfume Notes Prediction", page_icon="🌸", layout="wide")
st.title("🌸 Perfume Notes Prediction")
st.write(
    "Predict likely top, heart, and base notes from perfume characteristics "
    "using multi-label machine learning."
)
st.caption(
    "Scores are ranking indicators, not guaranteed probabilities or confirmed ingredients. "
    "Performance depends on the coverage and quality of the dataset."
)

try:
    data, evaluation, models = prepare_project(DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"The project could not prepare its models: {exc}")
    st.stop()

with st.sidebar:
    st.header("Dataset overview")
    st.metric("Perfumes in dataset", f"{len(data):,}")
    st.metric("Prediction tasks", "3")
    st.write("Models are trained from the included CSV when the app starts.")
    st.caption("Rare note labels occurring fewer than 5 times in the training data are excluded from that model.")

st.subheader("Enter perfume characteristics")
col1, col2 = st.columns(2)
with col1:
    house = st.text_input("Perfume house / brand", placeholder="e.g. Yves Saint Laurent")
    concentration = st.selectbox(
        "Concentration",
        ["Not specified", "eau-de-parfum", "eau-de-toilette", "parfum", "eau-de-cologne", "extrait", "Other"],
    )
    family = st.text_input("Main family", placeholder="e.g. Floral")
    secondary_family = st.text_input("Secondary family (optional)", placeholder="e.g. Woody")
with col2:
    character = st.text_input("Character", placeholder="e.g. floral; sweet; fresh")
    seasons = st.multiselect("Suitable seasons", ["spring", "summer", "autumn", "winter"])
    times_of_day = st.multiselect("Suitable time", ["day", "evening", "night"])

if st.button("Predict perfume notes", type="primary", use_container_width=True):
    record = {
        "house": house,
        "concentration": "" if concentration == "Not specified" else concentration,
        "family": family,
        "secondary_family": secondary_family,
        "character": "; ".join(part.strip() for part in character.split(";") if part.strip()),
        "seasons": "; ".join(seasons),
        "times_of_day": "; ".join(times_of_day),
    }
    if not any(str(value).strip() for value in record.values()):
        st.warning("Please enter at least one perfume characteristic.")
    else:
        predictions = ranked_predictions(record, models, limit=5)
        st.subheader("Predicted notes")
        result_cols = st.columns(3)
        for col, (target, title) in zip(result_cols, TARGETS.items()):
            with col:
                st.markdown(f"**{title}**")
                for rank, (label, score) in enumerate(predictions[target], start=1):
                    st.write(f"{rank}. {label}")
                    st.progress(min(max(score, 0.0), 1.0))
                    st.caption(f"Ranking score: {score:.3f}")

st.divider()
st.subheader("Model evaluation")
st.write(
    "A 20% test set is kept separate. Model settings and decision thresholds are selected "
    "using a validation subset of the remaining training data."
)
eval_cols = st.columns(3)
for col, (target, title) in zip(eval_cols, TARGETS.items()):
    with col:
        st.markdown(f"**{title}**")
        st.metric("Micro-F1", f"{evaluation[target]['micro_f1']:.3f}")
        st.caption(f"Precision: {evaluation[target]['precision']:.3f} | Recall: {evaluation[target]['recall']:.3f}")
        st.caption(f"Macro-F1: {evaluation[target]['macro_f1']:.3f}")
        st.caption(f"{evaluation[target]['labels']} labels evaluated")

with st.expander("About this project and evaluation"):
    st.markdown(
        """
        **Problem:** predict likely note labels in three separate groups: top, heart, and base.

        **Input features:** perfume house, concentration, fragrance family, secondary family,
        character, seasons, and time of day.

        **Models:** TF-IDF text features with Multinomial Naive Bayes for top and base notes,
        and One-vs-Rest Linear SVM for heart notes. These choices were compared on a validation
        subset of this dataset.

        **Leakage prevention:** existing note columns, combined notes, perfume descriptions,
        perfume names, and URLs are not used as input features.

        **Evaluation:** thresholds are selected on validation data only; final reported scores
        are calculated on a separate held-out test split. Micro-F1, Macro-F1, precision, and
        recall are reported because multi-label prediction is not adequately described by
        ordinary single-label accuracy.

        **Limitations:** the dataset contains 1,479 perfumes and note frequencies are imbalanced.
        Rare labels are excluded from each model when they occur fewer than five times in its
        training data. Higher scores cannot be guaranteed without more representative labeled data.
        """
    )
