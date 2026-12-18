from pathlib import Path
import re
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

# ============================================================
# Perfume Notes Prediction
# ============================================================
APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "perfumes_cleaned.csv"

TARGETS = {
    "top_notes": "Top Notes",
    "heart_notes": "Heart Notes",
    "base_notes": "Base Notes",
}
FEATURES = [
    "house", "concentration", "family", "secondary_family",
    "character", "seasons", "times_of_day",
]
MIN_LABEL_FREQUENCY = 3
RANDOM_STATE = 42
MAX_PREDICTIONS = 5


st.set_page_config(
    page_title="Perfume Notes Prediction",
    page_icon="🌸",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.15rem; font-weight: 750; margin-bottom: .15rem;}
    .subtle {color: #8b8b96; font-size: .95rem;}
    div[data-testid="stMetric"] {
        background: rgba(130, 110, 160, .08);
        border: 1px solid rgba(130, 110, 160, .18);
        padding: 14px; border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def split_labels(value):
    """Split semicolon-separated note/attribute values safely."""
    if pd.isna(value):
        return []
    parts = re.split(r"[;|,\n]+", str(value))
    return list(dict.fromkeys(
        item.strip() for item in parts if item and item.strip()
    ))


def clean_value(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


@st.cache_data
def load_data(path_string, modified_time):
    data = pd.read_csv(path_string, encoding="utf-8-sig")
    data.columns = [str(c).strip().lower() for c in data.columns]

    required = list(TARGETS) + FEATURES
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    for column in FEATURES:
        data[column] = data[column].apply(clean_value)

    for target in TARGETS:
        data[target] = data[target].apply(split_labels)

    data = data.drop_duplicates(subset=["id"], keep="first")
    data = data[
        data[list(TARGETS)].apply(lambda row: any(row[c] for c in TARGETS), axis=1)
    ].reset_index(drop=True)
    return data


def build_text(row):
    fields = []
    for column in FEATURES:
        value = clean_value(row.get(column, ""))
        if value:
            fields.append(f"{column.replace('_', ' ')} {value}")
    return " ".join(fields)


def make_vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        max_features=20000,
        sublinear_tf=True,
    )


def train_one_target(texts, label_rows):
    frequency = Counter(label for row in label_rows for label in set(row))
    classes = sorted(
        label for label, count in frequency.items()
        if count >= MIN_LABEL_FREQUENCY
    )

    if len(classes) < 2:
        return None

    allowed = set(classes)
    filtered_rows = [[label for label in row if label in allowed] for row in label_rows]

    encoder = MultiLabelBinarizer(classes=classes)
    y = encoder.fit_transform(filtered_rows)

    vectorizer = make_vectorizer()
    x = vectorizer.fit_transform(texts)

    classifier = OneVsRestClassifier(
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
        )
    )
    classifier.fit(x, y)

    return {
        "encoder": encoder,
        "vectorizer": vectorizer,
        "classifier": classifier,
        "classes": classes,
    }


@st.cache_resource
def train_all_models(texts_tuple, target_data):
    texts = list(texts_tuple)
    models = {}
    for target in TARGETS:
        models[target] = train_one_target(texts, target_data[target])
    return models


def predict_for_target(model_info, input_text):
    if model_info is None:
        return []

    x = model_info["vectorizer"].transform([input_text])
    probabilities = model_info["classifier"].predict_proba(x)[0]
    ranked = sorted(
        zip(model_info["classes"], probabilities),
        key=lambda pair: pair[1],
        reverse=True,
    )
    # Return the five highest-ranked candidates. Scores are model estimates,
    # not calibrated probabilities of the perfume's true formula.
    return ranked[:MAX_PREDICTIONS]


def evaluate_target(label_rows, target_name):
    """Holdout evaluation; labels are selected using training data only."""
    texts = np.array([build_text(row) for _, row in data.iterrows()])
    usable = np.array([len(row) > 0 for row in label_rows])
    texts = texts[usable]
    rows = [row for row, keep in zip(label_rows, usable) if keep]

    if len(rows) < 20:
        return None

    indices = np.arange(len(rows))
    train_ids, test_ids = train_test_split(
        indices, test_size=0.25, random_state=RANDOM_STATE
    )
    train_rows = [rows[i] for i in train_ids]
    test_rows = [rows[i] for i in test_ids]
    train_texts = texts[train_ids]
    test_texts = texts[test_ids]

    frequency = Counter(label for row in train_rows for label in set(row))
    classes = sorted(
        label for label, count in frequency.items()
        if count >= MIN_LABEL_FREQUENCY
    )
    if len(classes) < 2:
        return None

    allowed = set(classes)
    encoder = MultiLabelBinarizer(classes=classes)
    y_train = encoder.fit_transform(
        [[label for label in row if label in allowed] for row in train_rows]
    )
    y_test = encoder.transform(
        [[label for label in row if label in allowed] for row in test_rows]
    )

    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)

    classifier = OneVsRestClassifier(
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
        )
    )
    classifier.fit(x_train, y_train)
    y_pred = (classifier.predict_proba(x_test) >= 0.30).astype(int)

    return {
        "micro_f1": f1_score(y_test, y_pred, average="micro", zero_division=0),
        "micro_precision": precision_score(
            y_test, y_pred, average="micro", zero_division=0
        ),
        "micro_recall": recall_score(
            y_test, y_pred, average="micro", zero_division=0
        ),
        "test_rows": len(test_rows),
        "evaluated_labels": len(classes),
    }


# ----------------------------- Load data -----------------------------
st.markdown('<div class="main-title">🌸 Perfume Notes Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtle">Machine-learning predictions for the top, heart, and base notes of perfumes.</div>',
    unsafe_allow_html=True,
)

if not DATA_PATH.exists():
    st.error(
        "Dataset file not found. Upload **perfumes_cleaned.csv** "
        "to the same GitHub repository as app.py."
    )
    st.stop()

try:
    data = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

data["feature_text"] = data.apply(build_text, axis=1)

# Train final models using all available records.
models = train_all_models(
    tuple(data["feature_text"].tolist()),
    {target: data[target].tolist() for target in TARGETS},
)

# ----------------------------- Sidebar -----------------------------
st.sidebar.title("🌸 Navigation")
page = st.sidebar.radio(
    "Choose a section",
    ["Predict Notes", "Dataset Analysis", "Model Evaluation", "About"],
)
st.sidebar.divider()
st.sidebar.caption("Project: Perfume Notes Prediction")
st.sidebar.caption(f"Dataset records: {len(data):,}")

# ----------------------------- Predict page -----------------------------
if page == "Predict Notes":
    st.header("Predict perfume notes")
    st.write("Enter the perfume characteristics. The model will rank likely notes.")

    def get_options(column):
        values = sorted({
            value for value in data[column].dropna().astype(str)
            if value.strip()
        })
        return ["Not specified"] + values

    with st.form("perfume_prediction_form"):
        left, right = st.columns(2)
        with left:
            house = st.selectbox("Perfume house / brand", get_options("house"))
            concentration = st.selectbox(
                "Concentration", get_options("concentration")
            )
            family = st.selectbox("Main fragrance family", get_options("family"))
            secondary_family = st.selectbox(
                "Secondary family", get_options("secondary_family")
            )
        with right:
            character = st.text_input(
                "Scent character",
                placeholder="e.g. fresh; woody; sweet",
            )
            seasons = st.multiselect(
                "Suitable seasons",
                ["spring", "summer", "autumn", "winter"],
            )
            times = st.multiselect(
                "Time of day",
                ["day", "evening", "night"],
            )

        submitted = st.form_submit_button(
            "✨ Predict Notes", type="primary", use_container_width=True
        )

    if submitted:
        user_features = {
            "house": "" if house == "Not specified" else house,
            "concentration": "" if concentration == "Not specified" else concentration,
            "family": "" if family == "Not specified" else family,
            "secondary_family": "" if secondary_family == "Not specified" else secondary_family,
            "character": character,
            "seasons": "; ".join(seasons),
            "times_of_day": "; ".join(times),
        }
        input_text = build_text(user_features)

        if not input_text.strip():
            st.warning("Please enter at least one characteristic.")
        else:
            st.subheader("Prediction results")
            columns = st.columns(3)
            for column, target in zip(columns, TARGETS):
                with column:
                    st.markdown(f"### {TARGETS[target]}")
                    results = predict_for_target(models[target], input_text)
                    if not results:
                        st.info("Not enough repeated examples to train this model.")
                    else:
                        for rank, (note, score) in enumerate(results, start=1):
                            st.write(f"**{rank}. {note}**")
                            st.progress(float(np.clip(score, 0, 1)))
                            st.caption(f"Model score: {score:.1%}")

            st.info(
                "These are ranked machine-learning estimates based on the dataset. "
                "They are not a laboratory analysis or a guaranteed list of ingredients."
            )

# ----------------------------- Analysis page -----------------------------
elif page == "Dataset Analysis":
    st.header("Dataset Analysis")
    total = len(data)
    houses = data["house"].nunique()
    families = data["family"].nunique()

    a, b, c = st.columns(3)
    a.metric("Perfume records", f"{total:,}")
    b.metric("Perfume houses", f"{houses:,}")
    c.metric("Fragrance families", f"{families:,}")

    st.subheader("Records by fragrance family")
    family_counts = (
        data["family"].replace("", "Not specified")
        .value_counts().head(12)
    )
    st.bar_chart(family_counts)

    target_choice = st.selectbox(
        "Most frequent notes",
        list(TARGETS),
        format_func=lambda key: TARGETS[key],
    )
    note_counts = Counter(
        note for row in data[target_choice] for note in row
    )
    top_notes = pd.Series(dict(note_counts)).sort_values(ascending=False).head(15)
    if not top_notes.empty:
        st.bar_chart(top_notes)
    else:
        st.info("No note data is available for this group.")

    with st.expander("View dataset sample"):
        visible = data.drop(columns=["feature_text"]).copy()
        for target in TARGETS:
            visible[target] = visible[target].apply(lambda values: "; ".join(values))
        st.dataframe(visible.head(100), use_container_width=True)

# ----------------------------- Evaluation page -----------------------------
elif page == "Model Evaluation":
    st.header("Model Evaluation")
    st.write(
        "A fixed 75/25 holdout split is used. Rare labels that occur fewer "
        "than three times in the training portion are excluded from that target's evaluation."
    )

    if st.button("Run evaluation", type="primary"):
        metric_columns = st.columns(3)
        for column, target in zip(metric_columns, TARGETS):
            with column:
                with st.spinner(f"Evaluating {TARGETS[target]}..."):
                    result = evaluate_target(data[target].tolist(), target)

                st.markdown(f"### {TARGETS[target]}")
                if result is None:
                    st.warning("Not enough data or repeated labels for reliable evaluation.")
                else:
                    st.metric("Micro-F1", f"{result['micro_f1']:.3f}")
                    st.write(f"Precision: {result['micro_precision']:.3f}")
                    st.write(f"Recall: {result['micro_recall']:.3f}")
                    st.caption(
                        f"Test records: {result['test_rows']} | "
                        f"Evaluated labels: {result['evaluated_labels']}"
                    )

    st.caption(
        "A small or imbalanced dataset can produce unstable scores. "
        "Evaluation scores do not guarantee prediction accuracy on every new perfume."
    )

# ----------------------------- About page -----------------------------
else:
    st.header("About the Project")
    st.write(
        """
        **Perfume Notes Prediction** is a machine-learning project that predicts
        likely perfume note groups from descriptive fragrance characteristics.

        **Targets**
        - Top notes: the opening impression of a fragrance.
        - Heart notes: the central character that develops after the opening.
        - Base notes: the deeper notes that remain during the dry-down.

        **Machine-learning workflow**
        1. Load and validate the cleaned CSV dataset.
        2. Convert perfume characteristics into text features.
        3. Transform text into numerical TF-IDF vectors.
        4. Train one One-vs-Rest Logistic Regression model for each note group.
        5. Rank candidate notes and evaluate the models on a holdout set.

        **Limitations:** Predictions reflect patterns in the supplied dataset.
        They should be interpreted as estimates, especially for rare notes or
        perfume houses with few examples.
        """
    )
    st.write("Dataset records:", f"{len(data):,}")
    st.write("Input features:", ", ".join(FEATURES))

st.divider()
st.caption("Perfume Notes Prediction | Python • Streamlit • Scikit-learn")
