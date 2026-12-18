import re
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "perfumes_cleaned.csv"
TARGETS = {
    "top_notes": "Top notes",
    "heart_notes": "Heart notes",
    "base_notes": "Base notes",
}
FEATURE_COLUMNS = [
    "house", "concentration", "family", "secondary_family",
    "character", "seasons", "times_of_day"
]

def split_labels(value):
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(";") if x.strip()]

def make_text(row):
    # Intentionally excludes notes and description to avoid target leakage.
    parts = []
    for col in FEATURE_COLUMNS:
        value = row.get(col, "")
        if pd.notna(value) and str(value).strip():
            parts.append(f"{col.replace('_', ' ')} {str(value).strip()}")
    return " ".join(parts)

@st.cache_resource(show_spinner="Training the perfume-note prediction models...")
def train_models(file_mtime):
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "The file perfumes_cleaned.csv is missing. Put it in the same folder as app.py."
        )
    df = pd.read_csv(DATA_PATH)
    required = FEATURE_COLUMNS + list(TARGETS.keys())
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns in the dataset: " + ", ".join(missing))

    df = df.copy()
    for col in FEATURE_COLUMNS:
        df[col] = df[col].fillna("")
    for col in TARGETS:
        df[col] = df[col].apply(split_labels)

    # Keep records with at least one known target note for every prediction task.
    texts = df.apply(make_text, axis=1)
    models, encoders, metrics, class_counts = {}, {}, {}, {}

    for target, display_name in TARGETS.items():
        valid = df[target].map(len) > 0
        X = texts[valid].tolist()
        y_raw = df.loc[valid, target].tolist()

        if len(X) < 20:
            raise ValueError(f"Not enough rows with {display_name} to train a useful model.")

        X_train, X_test, y_train_raw, y_test_raw = train_test_split(
            X, y_raw, test_size=0.20, random_state=42
        )

        # Ignore very rare labels to make the small dataset more robust.
        counts = {}
        for labels in y_train_raw:
            for label in set(labels):
                counts[label] = counts.get(label, 0) + 1
        kept_labels = sorted([label for label, count in counts.items() if count >= 3])
        if len(kept_labels) < 2:
            raise ValueError(f"Not enough repeated labels found for {display_name}.")

        allowed = set(kept_labels)
        y_train = [[x for x in labels if x in allowed] for labels in y_train_raw]
        y_test = [[x for x in labels if x in allowed] for labels in y_test_raw]

        mlb = MultiLabelBinarizer(classes=kept_labels)
        Y_train = mlb.fit_transform(y_train)
        Y_test = mlb.transform(y_test)

        vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2,
            max_features=20000, sublinear_tf=True
        )
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        classifier = OneVsRestClassifier(
            LogisticRegression(max_iter=1200, class_weight="balanced")
        )
        classifier.fit(X_train_vec, Y_train)
        predicted = classifier.predict(X_test_vec)

        models[target] = (vectorizer, classifier)
        encoders[target] = mlb
        metrics[target] = float(f1_score(Y_test, predicted, average="micro", zero_division=0))
        class_counts[target] = len(kept_labels)

    return df, models, encoders, metrics, class_counts

def ranked_predictions(user_record, models, encoders, limit=5):
    row = pd.Series(user_record)
    text = make_text(row)
    output = {}
    for target, (vectorizer, classifier) in models.items():
        vector = vectorizer.transform([text])
        scores = classifier.predict_proba(vector)[0]
        labels = encoders[target].classes_
        order = scores.argsort()[::-1]
        output[target] = [
            (str(labels[i]), float(scores[i]))
            for i in order[:limit]
        ]
    return output

st.set_page_config(page_title="Perfume Notes Predictor", page_icon="🌸", layout="wide")
st.title("🌸 Perfume Notes Prediction")
st.write(
    "A machine-learning project that predicts likely top, heart, and base notes "
    "from perfume characteristics in the supplied dataset."
)
st.caption("The model ranks likely notes; its scores are ranking scores, not guaranteed probabilities.")

try:
    data, models, encoders, metrics, class_counts = train_models(DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not prepare the model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Dataset overview")
    st.metric("Perfumes in dataset", f"{len(data):,}")
    st.metric("Prediction targets", "3")
    st.write("The app trains its models automatically the first time it opens.")

st.subheader("Enter perfume characteristics")
col1, col2 = st.columns(2)
with col1:
    house = st.text_input("Perfume house / brand", placeholder="e.g. Yves Saint Laurent")
    concentration = st.selectbox(
        "Concentration",
        ["Not specified", "eau-de-parfum", "eau-de-toilette", "parfum", "eau-de-cologne", "Other"]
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
        "character": "; ".join(character.split(";")) if character else "",
        "seasons": "; ".join(seasons),
        "times_of_day": "; ".join(times_of_day),
    }
    if not any(str(v).strip() for v in record.values()):
        st.warning("Please enter at least one perfume characteristic.")
    else:
        results = ranked_predictions(record, models, encoders, limit=5)
        st.subheader("Predicted notes")
        cols = st.columns(3)
        for col, (target, title) in zip(cols, TARGETS.items()):
            with col:
                st.markdown(f"**{title}**")
                for rank, (label, score) in enumerate(results[target], start=1):
                    st.write(f"{rank}. {label}")
                    st.progress(min(max(score, 0.0), 1.0))
                    st.caption(f"Model ranking score: {score:.3f}")

st.divider()
st.subheader("Model evaluation")
st.write("Micro-F1 on a held-out test split (20%). These values are dataset-dependent.")
eval_cols = st.columns(3)
for col, (target, title) in zip(eval_cols, TARGETS.items()):
    with col:
        st.metric(title, f"{metrics[target]:.3f}")
        st.caption(f"{class_counts[target]} note labels learned")

with st.expander("About this project"):
    st.markdown(
        """
        **Problem:** predict the likely ingredient-note names grouped into top, heart,
        and base notes.

        **Inputs:** perfume house, concentration, fragrance family, secondary family,
        character, seasons, and time of day.

        **Algorithm:** TF-IDF text representation with One-vs-Rest Logistic Regression
        for multi-label classification.

        **Important:** the dataset contains missing and rare note labels. Rows without
        a known target are excluded from that target's training, and labels appearing
        fewer than three times in its training split are ignored. The description and
        existing notes columns are not used as inputs, preventing direct target leakage.
        """
    )
