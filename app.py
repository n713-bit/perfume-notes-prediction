"""Perfume Notes Prediction - multi-label machine learning application."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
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
    "house",
    "concentration",
    "family",
    "secondary_family",
    "character",
    "seasons",
    "times_of_day",
]

# A label must appear in at least this many different perfumes in the
# training data before the model attempts to learn it.
MIN_LABEL_FREQUENCY = 3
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


def choose_threshold(y_valid, valid_scores, score_kind):
    """Choose one global threshold using validation data only.

    SVM decision scores are margins (not probabilities), so their threshold
    must be searched on the margin scale rather than a probability scale.
    """
    if score_kind == "margin":
        finite_scores = np.asarray(valid_scores, dtype=float).ravel()
        finite_scores = finite_scores[np.isfinite(finite_scores)]
        if finite_scores.size == 0:
            return 0.0

        # Candidate cutoffs cover the actual validation margin range and
        # always include the natural zero-margin SVM decision boundary.
        low = float(np.min(finite_scores))
        high = float(np.max(finite_scores))
        if np.isclose(low, high):
            candidates = np.array([low, 0.0, high])
        else:
            candidates = np.unique(
                np.concatenate(
                    [
                        np.linspace(low, high, 101),
                        np.array([0.0]),
                    ]
                )
            )
    else:
        candidates = np.linspace(0.01, 0.50, 100)

    best_threshold = float(candidates[0])
    best_score = -1.0
    for threshold in candidates:
        predictions = valid_scores >= threshold
        score = f1_score(
            y_valid, predictions, average="micro", zero_division=0
        )
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)

    return best_threshold


def make_estimator(target):
    if target == "top_notes":
        return MultinomialNB(alpha=0.05), "probability"
    if target == "heart_notes":
        # LogisticRegression provides probabilities, making threshold
        # selection consistent with the other two prediction tasks.
        return LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=RANDOM_STATE,
        ), "probability"
    return MultinomialNB(alpha=0.5), "probability"


def fit_target_evaluation(texts, labels, target):
    """Train/validation/test split; tune threshold on validation only."""
    if len(texts) < 12:
        raise ValueError(
            f"Not enough perfumes with {TARGETS[target]} labels for a "
            "reliable train/validation/test split. Add more perfumes."
        )

    x_trainval, x_test, y_trainval, y_test_raw = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )
    x_train, x_valid, y_train_raw, y_valid_raw = train_test_split(
        x_trainval,
        y_trainval,
        test_size=0.1875,
        random_state=RANDOM_STATE,
    )

    frequencies = {}
    for row in y_train_raw:
        for label in set(row):
            frequencies[label] = frequencies.get(label, 0) + 1

    classes = sorted(
        label
        for label, count in frequencies.items()
        if count >= MIN_LABEL_FREQUENCY
    )
    if len(classes) < 2:
        raise ValueError(
            f"Only {len(classes)} note labels meet the minimum frequency "
            f"for {TARGETS[target]}. Add more perfumes with repeated notes."
        )

    allowed = set(classes)
    encoder = MultiLabelBinarizer(classes=classes)
    encoder.fit([[]])

    y_train = encoder.transform(
        [[item for item in row if item in allowed] for row in y_train_raw]
    )
    y_valid = encoder.transform(
        [[item for item in row if item in allowed] for row in y_valid_raw]
    )
    y_test = encoder.transform(
        [[item for item in row if item in allowed] for row in y_test_raw]
    )

    vectorizer = make_vectorizer()
    x_train_vec = vectorizer.fit_transform(x_train)
    x_valid_vec = vectorizer.transform(x_valid)
    x_test_vec = vectorizer.transform(x_test)

    estimator, score_kind = make_estimator(target)
    classifier = OneVsRestClassifier(estimator, n_jobs=-1)
    classifier.fit(x_train_vec, y_train)

    valid_scores = classifier.predict_proba(x_valid_vec)
    test_scores = classifier.predict_proba(x_test_vec)
    threshold = choose_threshold(y_valid, valid_scores, score_kind)
    test_predictions = test_scores >= threshold

    metrics = {
        "micro_f1": float(
            f1_score(y_test, test_predictions, average="micro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_test, test_predictions, average="macro", zero_division=0)
        ),
        "precision": float(
            precision_score(
                y_test, test_predictions, average="micro", zero_division=0
            )
        ),
        "recall": float(
            recall_score(y_test, test_predictions, average="micro", zero_division=0)
        ),
        "labels": len(classes),
        "test_rows": len(x_test),
        "threshold": threshold,
    }
    return metrics


def fit_final_model(df, target):
    texts, labels = build_target_data(df, target)
    frequencies = {}
    for row in labels:
        for label in set(row):
            frequencies[label] = frequencies.get(label, 0) + 1

    classes = sorted(
        label
        for label, count in frequencies.items()
        if count >= MIN_LABEL_FREQUENCY
    )
    if len(classes) < 2:
        raise ValueError(
            f"Not enough repeated labels to train {TARGETS[target]}. "
            "Add more perfumes with repeated notes."
        )

    allowed = set(classes)
    encoder = MultiLabelBinarizer(classes=classes)
    encoder.fit([[]])
    y = encoder.transform(
        [[item for item in row if item in allowed] for row in labels]
    )

    vectorizer = make_vectorizer()
    x_vec = vectorizer.fit_transform(texts)
    estimator, score_kind = make_estimator(target)
    classifier = OneVsRestClassifier(estimator, n_jobs=-1)
    classifier.fit(x_vec, y)
    return vectorizer, classifier, encoder, score_kind


@st.cache_resource(show_spinner="Checking the data and training models...")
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
        scores = classifier.predict_proba(vector)[0]
        order = np.argsort(scores)[::-1][:limit]
        results[target] = [
            (str(encoder.classes_[index]), float(scores[index]))
            for index in order
        ]

    return results


st.set_page_config(
    page_title="Perfume Notes Prediction",
    page_icon="🌸",
    layout="wide",
)
st.title("🌸 Perfume Notes Prediction")
st.write(
    "Predict likely top, heart, and base notes from perfume characteristics "
    "using multi-label machine learning."
)
st.caption(
    "Scores are ranking indicators, not guaranteed probabilities or confirmed "
    "ingredients. Performance depends on dataset size and quality."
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
    st.caption(
        f"Notes appearing in fewer than {MIN_LABEL_FREQUENCY} perfumes "
        "are excluded from the corresponding model."
    )

st.subheader("Enter perfume characteristics")
col1, col2 = st.columns(2)

with col1:
    house = st.text_input(
        "Perfume house / brand",
        placeholder="e.g. Yves Saint Laurent",
    )
    concentration = st.selectbox(
        "Concentration",
        [
            "Not specified",
            "eau-de-parfum",
            "eau-de-toilette",
            "parfum",
            "eau-de-cologne",
            "extrait",
            "Other",
        ],
    )
    family = st.text_input("Main family", placeholder="e.g. Floral")
    secondary_family = st.text_input(
        "Secondary family (optional)",
        placeholder="e.g. Woody",
    )

with col2:
    character = st.text_input(
        "Character",
        placeholder="e.g. floral; sweet; fresh",
    )
    seasons = st.multiselect(
        "Suitable seasons",
        ["spring", "summer", "autumn", "winter"],
    )
    times_of_day = st.multiselect(
        "Suitable time",
        ["day", "evening", "night"],
    )

if st.button("Predict perfume notes", type="primary", use_container_width=True):
    record = {
        "house": house,
        "concentration": (
            "" if concentration == "Not specified" else concentration
        ),
        "family": family,
        "secondary_family": secondary_family,
        "character": "; ".join(
            part.strip() for part in character.split(";") if part.strip()
        ),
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
                for rank, (label, score) in enumerate(
                    predictions[target], start=1
                ):
                    st.write(f"{rank}. {label}")
                    st.progress(min(max(score, 0.0), 1.0))
                    st.caption(f"Ranking score: {score:.3f}")

st.divider()
st.subheader("Model evaluation")
st.write(
    "A 20% test set is kept separate. Model metrics are calculated on that "
    "test set; the validation subset is used to select the prediction threshold."
)

eval_cols = st.columns(3)
for col, (target, title) in zip(eval_cols, TARGETS.items()):
    with col:
        st.markdown(f"**{title}**")
        st.metric("Micro-F1", f"{evaluation[target]['micro_f1']:.3f}")
        st.caption(
            f"Precision: {evaluation[target]['precision']:.3f} | "
            f"Recall: {evaluation[target]['recall']:.3f}"
        )
        st.caption(f"Macro-F1: {evaluation[target]['macro_f1']:.3f}")
        st.caption(
            f"{evaluation[target]['labels']} labels evaluated "
            f"on {evaluation[target]['test_rows']} test perfumes"
        )

with st.expander("About this project and evaluation"):
    st.markdown(
        f"""
        **Problem:** predict likely note labels in three separate groups:
        top, heart, and base.

        **Input features:** perfume house, concentration, fragrance family,
        secondary family, character, seasons, and time of day.

        **Models:** TF-IDF text features with One-vs-Rest classifiers.
        Multinomial Naive Bayes is used for top and base notes, while
        Logistic Regression is used for heart notes.

        **Leakage prevention:** existing note columns, combined notes,
        perfume descriptions, perfume names, and URLs are not used as input
        features.

        **Evaluation:** thresholds are selected using validation data only.
        Final scores are calculated on a separate held-out test split.
        Micro-F1, Macro-F1, precision, and recall are reported.

        **Current dataset size:** {len(data)} perfumes.

        **Limitations:** a small dataset can produce unstable evaluation
        results. Notes occurring fewer than {MIN_LABEL_FREQUENCY} times are
        excluded from the corresponding model. Better performance requires
        more representative, accurately labeled perfume records.
        """
    )
