from pathlib import Path
import re
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

# ============================================================
# OLFACTIQ | Fragrance Intelligence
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
    page_title="OLFACTIQ | Fragrance Intelligence",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: .04em;
        margin-bottom: .15rem;
    }
    .subtle {
        color: #99999f;
        font-size: .95rem;
        margin-bottom: 1.2rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(160, 135, 90, .08);
        border: 1px solid rgba(160, 135, 90, .20);
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def split_labels(value):
    """Convert a separated notes cell into a clean list."""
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
    data.columns = [str(column).strip().lower() for column in data.columns]

    required = list(TARGETS) + FEATURES
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    for column in FEATURES:
        data[column] = data[column].apply(clean_value)

    for target in TARGETS:
        data[target] = data[target].apply(split_labels)

    if "id" in data.columns:
        data = data.drop_duplicates(subset=["id"], keep="first")

    data = data[
        data[list(TARGETS)].apply(
            lambda row: any(row[column] for column in TARGETS), axis=1
        )
    ].reset_index(drop=True)

    if data.empty:
        raise ValueError("The dataset contains no usable perfume-note records.")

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
    frequency = Counter(
        label for row in label_rows for label in set(row)
    )
    classes = sorted(
        label for label, count in frequency.items()
        if count >= MIN_LABEL_FREQUENCY
    )

    if len(classes) < 2:
        return None

    allowed = set(classes)
    filtered_rows = [
        [label for label in row if label in allowed]
        for row in label_rows
    ]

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
    scores = model_info["classifier"].predict_proba(x)[0]
    ranked = sorted(
        zip(model_info["classes"], scores),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return ranked[:MAX_PREDICTIONS]


def evaluate_target(data, label_rows):
    """Evaluate one target on a held-out test set."""
    usable = [index for index, row in enumerate(label_rows) if row]
    if len(usable) < 20:
        return None

    rows = [label_rows[index] for index in usable]
    texts = [
        build_text(data.iloc[index])
        for index in usable
    ]

    indices = np.arange(len(rows))
    train_ids, test_ids = train_test_split(
        indices, test_size=0.25, random_state=RANDOM_STATE
    )

    train_rows = [rows[index] for index in train_ids]
    test_rows = [rows[index] for index in test_ids]
    train_texts = [texts[index] for index in train_ids]
    test_texts = [texts[index] for index in test_ids]

    frequency = Counter(
        label for row in train_rows for label in set(row)
    )
    classes = sorted(
        label for label, count in frequency.items()
        if count >= MIN_LABEL_FREQUENCY
    )
    if len(classes) < 2:
        return None

    allowed = set(classes)
    encoder = MultiLabelBinarizer(classes=classes)
    y_train = encoder.fit_transform([
        [label for label in row if label in allowed]
        for row in train_rows
    ])
    y_test = encoder.transform([
        [label for label in row if label in allowed]
        for row in test_rows
    ])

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
    predictions = (classifier.predict_proba(x_test) >= 0.30).astype(int)

    return {
        "micro_f1": f1_score(
            y_test, predictions, average="micro", zero_division=0
        ),
        "micro_precision": precision_score(
            y_test, predictions, average="micro", zero_division=0
        ),
        "micro_recall": recall_score(
            y_test, predictions, average="micro", zero_division=0
        ),
        "test_rows": len(test_rows),
        "evaluated_labels": len(classes),
    }


# ============================================================
# Load dataset and train prediction models
# ============================================================
st.markdown(
    '<div class="main-title">OLFACTIQ</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtle">Fragrance Intelligence · '
    'AI-Powered Fragrance Analysis & Prediction</div>',
    unsafe_allow_html=True,
)

if not DATA_PATH.exists():
    st.error(
        "Dataset file not found. Make sure **perfumes_cleaned.csv** "
        "is in the same GitHub repository as app.py."
    )
    st.stop()

try:
    data = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

data["feature_text"] = data.apply(build_text, axis=1)

with st.spinner("Preparing the fragrance prediction models..."):
    models = train_all_models(
        tuple(data["feature_text"].tolist()),
        {target: data[target].tolist() for target in TARGETS},
    )

# ============================================================
# Navigation
# ============================================================
st.sidebar.title("OLFACTIQ")
st.sidebar.caption("Fragrance Intelligence")
page = st.sidebar.radio(
    "Navigation",
    ["Predict Notes", "Dataset Analysis", "Model Evaluation", "About"],
)
st.sidebar.divider()
st.sidebar.caption(f"Dataset records: {len(data):,}")

# ============================================================
# Predict Notes
# ============================================================
if page == "Predict Notes":
    st.header("Fragrance Note Prediction")
    st.write(
        "Enter the perfume characteristics to discover the most likely "
        "top, heart, and base notes."
    )

    def get_options(column):
        values = sorted({
            value for value in data[column].dropna().astype(str)
            if value.strip()
        })
        return ["Not specified"] + values

    with st.form("perfume_prediction_form"):
        left, right = st.columns(2)

        with left:
            house = st.selectbox(
                "Perfume House / Brand", get_options("house")
            )
            concentration = st.selectbox(
                "Concentration", get_options("concentration")
            )
            family = st.selectbox(
                "Main Fragrance Family", get_options("family")
            )
            secondary_family = st.selectbox(
                "Secondary Family", get_options("secondary_family")
            )

        with right:
            character = st.text_input(
                "Scent Character",
                placeholder="e.g. fresh; woody; sweet",
            )
            seasons = st.multiselect(
                "Suitable Seasons",
                ["spring", "summer", "autumn", "winter"],
            )
            times = st.multiselect(
                "Time of Day",
                ["day", "evening", "night"],
            )

        submitted = st.form_submit_button(
            "Predict Fragrance Notes",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        user_features = {
            "house": "" if house == "Not specified" else house,
            "concentration": (
                "" if concentration == "Not specified" else concentration
            ),
            "family": "" if family == "Not specified" else family,
            "secondary_family": (
                "" if secondary_family == "Not specified"
                else secondary_family
            ),
            "character": character,
            "seasons": "; ".join(seasons),
            "times_of_day": "; ".join(times),
        }
        input_text = build_text(user_features)

        if not input_text.strip():
            st.warning("Please enter at least one perfume characteristic.")
        else:
            st.subheader("Prediction Results")
            result_columns = st.columns(3)

            for column, target in zip(result_columns, TARGETS):
                with column:
                    st.markdown(f"### {TARGETS[target]}")
                    results = predict_for_target(models[target], input_text)

                    if not results:
                        st.info(
                            "There are not enough repeated examples "
                            "to train this prediction model."
                        )
                    else:
                        for rank, (note, score) in enumerate(results, start=1):
                            st.write(f"**{rank}. {note}**")
                            st.progress(float(np.clip(score, 0, 1)))
                            st.caption(f"Model score: {score:.1%}")

            st.info(
                "These results are machine-learning estimates based on the "
                "dataset. They are not a laboratory analysis or a guaranteed "
                "list of a perfume's ingredients."
            )

# ============================================================
# Dataset Analysis
# ============================================================
elif page == "Dataset Analysis":
    st.header("Dataset Analysis")

    total = len(data)
    houses = data["house"].nunique()
    families = data["family"].nunique()

    first, second, third = st.columns(3)
    first.metric("Perfume Records", f"{total:,}")
    second.metric("Perfume Houses", f"{houses:,}")
    third.metric("Fragrance Families", f"{families:,}")

    st.subheader("Records by Fragrance Family")
    family_counts = (
        data["family"]
        .replace("", "Not specified")
        .value_counts()
        .head(12)
    )
    st.bar_chart(family_counts)

    target_choice = st.selectbox(
        "Explore the most frequent notes",
        list(TARGETS),
        format_func=lambda key: TARGETS[key],
    )
    note_counts = Counter(
        note for row in data[target_choice] for note in row
    )
    top_notes = (
        pd.Series(dict(note_counts))
        .sort_values(ascending=False)
        .head(15)
    )

    if not top_notes.empty:
        st.subheader(f"Most Frequent {TARGETS[target_choice]}")
        st.bar_chart(top_notes)
    else:
        st.info("No note data is available for this group.")

    with st.expander("View Dataset Sample"):
        visible = data.drop(columns=["feature_text"]).copy()
        for target in TARGETS:
            visible[target] = visible[target].apply(
                lambda values: "; ".join(values)
            )
        st.dataframe(visible.head(100), use_container_width=True)

# ============================================================
# Model Evaluation
# ============================================================
elif page == "Model Evaluation":
    st.header("Model Evaluation")
    st.write(
        "The model is evaluated using a separate test set. Labels that "
        "appear fewer than three times in the training data are excluded "
        "from that target's evaluation."
    )

    if st.button("Run Evaluation", type="primary"):
        metric_columns = st.columns(3)

        for column, target in zip(metric_columns, TARGETS):
            with column:
                with st.spinner(f"Evaluating {TARGETS[target]}..."):
                    result = evaluate_target(data, data[target].tolist())

                st.markdown(f"### {TARGETS[target]}")

                if result is None:
                    st.warning(
                        "There is not enough data or repeated labels "
                        "for a useful evaluation."
                    )
                else:
                    st.metric("Micro-F1", f"{result['micro_f1']:.3f}")
                    st.write(
                        f"Precision: {result['micro_precision']:.3f}"
                    )
                    st.write(f"Recall: {result['micro_recall']:.3f}")
                    st.caption(
                        f"Test records: {result['test_rows']} | "
                        f"Evaluated labels: {result['evaluated_labels']}"
                    )

    st.caption(
        "Scores depend on dataset size and label distribution. "
        "They do not guarantee the accuracy of every new prediction."
    )

# ============================================================
# About
# ============================================================
else:
    st.header("About OLFACTIQ")
    st.write(
        """
        **OLFACTIQ – Fragrance Intelligence** is an artificial intelligence
        project that predicts likely perfume note groups from fragrance
        characteristics.

        **Prediction Groups**
        - **Top Notes:** the first notes noticed after applying a perfume.
        - **Heart Notes:** the central character that develops after the opening.
        - **Base Notes:** the deeper notes that form the lasting impression.

        **Machine-Learning Workflow**
        1. Load and validate the cleaned perfume dataset.
        2. Convert perfume characteristics into text features.
        3. Transform text into numerical TF-IDF vectors.
        4. Train One-vs-Rest Logistic Regression models.
        5. Rank likely notes and evaluate model performance.

        **Limitation:** Predictions are estimates based on patterns in the
        available dataset. They are not guaranteed to match a perfume's
        official formula.
        """
    )
    st.write(f"**Dataset records:** {len(data):,}")
    st.write("**Input features:** " + ", ".join(FEATURES))

st.divider()
st.caption("OLFACTIQ | Fragrance Intelligence · Python · Streamlit · Machine Learning")
