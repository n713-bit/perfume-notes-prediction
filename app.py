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
# OLFACTIQ | Luxury Fragrance Intelligence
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
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Luxury theme -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

    :root {
        --gold: #c5a46d;
        --gold-light: #e4cfaa;
        --ink: #11110f;
        --panel: #1b1a17;
        --muted: #aaa49a;
        --cream: #f2eee6;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 82% 2%, rgba(143, 108, 55, .13), transparent 32%),
            linear-gradient(180deg, #11110f 0%, #151410 100%);
        color: var(--cream);
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(17,17,15,.88); }
    [data-testid="stSidebar"] {
        background: #171612;
        border-right: 1px solid rgba(197,164,109,.18);
    }
    [data-testid="stSidebar"] * { color: #e9e2d6; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }

    h1, h2, h3, .serif {
        font-family: 'Playfair Display', Georgia, serif !important;
        color: #f2eee6;
        letter-spacing: -.02em;
    }
    p, label, [data-testid="stMarkdownContainer"] { color: #ddd6ca; }
    .brand-mark {
        color: var(--gold-light);
        font-family: 'DM Sans', sans-serif;
        font-size: .82rem;
        font-weight: 700;
        letter-spacing: .34em;
        text-transform: uppercase;
    }
    .eyebrow {
        color: var(--gold);
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .25em;
        text-transform: uppercase;
        margin-bottom: .8rem;
    }
    .hero {
        border: 1px solid rgba(197,164,109,.28);
        border-radius: 22px;
        padding: clamp(1.5rem, 4vw, 3.2rem);
        background:
            radial-gradient(circle at 80% 40%, rgba(197,164,109,.15), transparent 30%),
            linear-gradient(120deg, rgba(40,36,28,.98), rgba(22,21,18,.98));
        min-height: 300px;
        margin: .8rem 0 1.8rem 0;
        position: relative;
        overflow: hidden;
    }
    .hero-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: clamp(2.6rem, 6vw, 4.8rem);
        line-height: 1.02;
        color: #f5efe4;
        margin: .35rem 0 1rem 0;
    }
    .hero-title span { color: var(--gold-light); }
    .hero-copy { color: #c4bcae; max-width: 570px; line-height: 1.8; }
    .hero-rule {
        width: 74px; height: 2px; background: var(--gold);
        margin: 1.2rem 0;
    }
    .bottle-stage {
        min-height: 235px;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        background: radial-gradient(ellipse, rgba(197,164,109,.19), transparent 66%);
    }
    .bottle {
        width: 112px; height: 158px; position: relative;
        border: 1px solid rgba(232,207,160,.7);
        border-radius: 15px 15px 22px 22px;
        background: linear-gradient(110deg, rgba(222,190,130,.28), rgba(85,63,34,.65), rgba(225,197,148,.2));
        box-shadow: 0 22px 50px rgba(0,0,0,.45), inset 0 0 22px rgba(255,230,180,.12);
    }
    .bottle:before {
        content: ''; position: absolute; width: 42px; height: 23px;
        left: 34px; top: -24px; border: 1px solid #b99a66;
        border-bottom: 0; background: linear-gradient(90deg,#4c3a20,#b99a66,#4c3a20);
        border-radius: 5px 5px 0 0;
    }
    .bottle:after {
        content: 'O'; position: absolute; left: 0; right: 0; top: 54px;
        text-align: center; color: #e4cfaa; font-family: Georgia,serif;
        font-size: 31px; letter-spacing: .08em;
    }
    .bottle-label {
        position: absolute; left: 12px; right: 12px; bottom: 24px;
        border-top: 1px solid rgba(228,207,170,.5);
    }

    .section-kicker {
        color: var(--gold); font-size: .68rem; font-weight: 700;
        letter-spacing: .22em; text-transform: uppercase;
    }
    .info-card {
        background: linear-gradient(145deg, #211f1a, #191815);
        border: 1px solid rgba(197,164,109,.2);
        border-radius: 16px; padding: 1.15rem 1.25rem;
        min-height: 112px;
    }
    .info-number {
        color: var(--gold-light); font-family: 'Playfair Display', Georgia, serif;
        font-size: 2rem; margin-top: .25rem;
    }
    .info-label { color: #aaa49a; font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; }
    .note-card {
        background: #211f1a; border: 1px solid rgba(197,164,109,.24);
        border-radius: 14px; padding: 1rem; min-height: 120px;
    }
    .note-card h3 { color: var(--gold-light); font-size: 1.15rem; margin: 0 0 .4rem 0; }
    div[data-testid="stForm"] {
        background: #1b1a17; border: 1px solid rgba(197,164,109,.23);
        border-radius: 18px; padding: 1.25rem;
    }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
    textarea {
        background: #26241f !important; border-color: #51483a !important;
        border-radius: 10px !important; color: #f2eee6 !important;
    }
    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(100deg, #c5a46d, #e0c99f) !important;
        color: #17140f !important; border: 0 !important;
        border-radius: 10px !important; font-weight: 700 !important;
        min-height: 2.8rem;
    }
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        border: 1px solid #f0dfbd !important; color: #111 !important;
    }
    div[data-testid="stMetric"] {
        background: #201e19; border: 1px solid rgba(197,164,109,.2);
        padding: 14px; border-radius: 14px;
    }
    div[data-testid="stMetric"] label { color: #aaa49a !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #e4cfaa !important; }
    hr { border-color: rgba(197,164,109,.2) !important; }
    .footer {
        color: #827b70; text-align: center; font-size: .75rem;
        letter-spacing: .08em; padding-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Data helpers -----------------------------
def split_labels(value):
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
        raise ValueError("The dataset contains no usable perfume records.")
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
            max_iter=2000, class_weight="balanced", solver="liblinear"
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
    return {
        target: train_one_target(texts, target_data[target])
        for target in TARGETS
    }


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
    usable = [index for index, row in enumerate(label_rows) if row]
    if len(usable) < 20:
        return None

    rows = [label_rows[index] for index in usable]
    texts = [build_text(data.iloc[index]) for index in usable]
    indices = np.arange(len(rows))
    train_ids, test_ids = train_test_split(
        indices, test_size=0.25, random_state=RANDOM_STATE
    )

    train_rows = [rows[index] for index in train_ids]
    test_rows = [rows[index] for index in test_ids]
    train_texts = [texts[index] for index in train_ids]
    test_texts = [texts[index] for index in test_ids]

    frequency = Counter(label for row in train_rows for label in set(row))
    classes = sorted(
        label for label, count in frequency.items()
        if count >= MIN_LABEL_FREQUENCY
    )
    if len(classes) < 2:
        return None

    allowed = set(classes)
    encoder = MultiLabelBinarizer(classes=classes)
    y_train = encoder.fit_transform([
        [label for label in row if label in allowed] for row in train_rows
    ])
    y_test = encoder.transform([
        [label for label in row if label in allowed] for row in test_rows
    ])

    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    classifier = OneVsRestClassifier(
        LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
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


# ----------------------------- Load app data -----------------------------
st.markdown('<div class="brand-mark">✦ &nbsp; OLFACTIQ</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtle">FRAGRANCE INTELLIGENCE · MACHINE LEARNING</div>',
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
with st.spinner("Preparing the fragrance intelligence models..."):
    models = train_all_models(
        tuple(data["feature_text"].tolist()),
        {target: data[target].tolist() for target in TARGETS},
    )

# ----------------------------- Navigation -----------------------------
st.sidebar.markdown(
    '<div class="brand-mark" style="font-size:1rem">✦ OLFACTIQ</div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("FRAGRANCE INTELLIGENCE")
def go_to_predict():
    # Streamlit runs this callback before rebuilding the page widgets.
    st.session_state["nav_page"] = "Predict Notes"


page = st.sidebar.radio(
    "EXPLORE",
    ["Home", "Predict Notes", "Dataset Insights", "Model Evaluation", "About"],
    key="nav_page",
)
st.sidebar.divider()
st.sidebar.caption(f"{len(data):,} fragrance records")
st.sidebar.caption("AI-powered note discovery")

# ----------------------------- Home -----------------------------
if page == "Home":
    left, right = st.columns([1.45, 1], vertical_alignment="center")
    with left:
        st.markdown(
            """
            <div class="hero">
              <div class="eyebrow">THE ART & SCIENCE OF PERFUME</div>
              <div class="hero-title">Discover the<br><span>Science of Scent.</span></div>
              <div class="hero-rule"></div>
              <div class="hero-copy">
                Explore fragrance families and uncover the notes behind every
                scent with machine-learning-powered predictions.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "EXPLORE FRAGRANCE ANALYSIS  →",
            use_container_width=True,
            on_click=go_to_predict,
        )
    with right:
        st.markdown(
            """
            <div class="bottle-stage">
              <div class="bottle"><div class="bottle-label"></div></div>
            </div>
            <div style="text-align:center;color:#bda477;letter-spacing:.3em;
                        font-size:.65rem;margin-top:-.2rem">
              OLFACTIQ · EST. IN INTELLIGENCE
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-kicker">THE COLLECTION</div>', unsafe_allow_html=True)
    st.subheader("A world of fragrance, understood.")
    a, b, c = st.columns(3)
    for column, number, label in [
        (a, f"{len(data):,}", "PERFUME RECORDS"),
        (b, "03", "PREDICTION GROUPS"),
        (c, "AI", "MACHINE LEARNING"),
    ]:
        with column:
            st.markdown(
                f'<div class="info-card"><div class="info-label">{label}</div>'
                f'<div class="info-number">{number}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    card1, card2, card3 = st.columns(3)
    for column, title, description in [
        (card1, "Discover", "Explore perfume characteristics and fragrance families."),
        (card2, "Predict", "Estimate top, heart, and base notes with machine learning."),
        (card3, "Understand", "Explore dataset patterns and model evaluation results."),
    ]:
        with column:
            st.markdown(
                f'<div class="note-card"><h3>{title}</h3>'
                f'<div style="color:#b8b0a4;font-size:.9rem;line-height:1.6">'
                f'{description}</div></div>',
                unsafe_allow_html=True,
            )

# ----------------------------- Predict -----------------------------
elif page == "Predict Notes":
    st.markdown('<div class="section-kicker">PERSONAL FRAGRANCE EXPLORER</div>', unsafe_allow_html=True)
    st.title("Fragrance Analysis")
    st.write("Enter the available characteristics to discover the most likely fragrance notes.")

    def get_options(column):
        values = sorted({
            value for value in data[column].dropna().astype(str)
            if value.strip()
        })
        return ["Not specified"] + values

    with st.form("perfume_prediction_form"):
        left, right = st.columns(2)
        with left:
            house = st.selectbox("Perfume House / Brand", get_options("house"))
            concentration = st.selectbox("Concentration", get_options("concentration"))
            family = st.selectbox("Main Fragrance Family", get_options("family"))
            secondary_family = st.selectbox("Secondary Family", get_options("secondary_family"))
        with right:
            character = st.text_input(
                "Scent Character", placeholder="e.g. fresh; woody; sweet"
            )
            seasons = st.multiselect(
                "Suitable Seasons", ["spring", "summer", "autumn", "winter"]
            )
            times = st.multiselect(
                "Time of Day", ["day", "evening", "night"]
            )
        submitted = st.form_submit_button(
            "✦  PREDICT FRAGRANCE NOTES", type="primary", use_container_width=True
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
            st.warning("Please enter at least one fragrance characteristic.")
        else:
            st.markdown('<div class="section-kicker">YOUR PREDICTION</div>', unsafe_allow_html=True)
            st.subheader("The fragrance note profile")
            result_columns = st.columns(3)
            for column, target in zip(result_columns, TARGETS):
                with column:
                    st.markdown(
                        f'<div class="note-card"><h3>{TARGETS[target]}</h3></div>',
                        unsafe_allow_html=True,
                    )
                    results = predict_for_target(models[target], input_text)
                    if not results:
                        st.info("Not enough repeated examples to train this model.")
                    else:
                        for rank, (note, score) in enumerate(results, start=1):
                            st.write(f"**{rank}. {note}**")
                            st.progress(float(np.clip(score, 0, 1)))
                            st.caption(f"Model score: {score:.1%}")
            st.info(
                "These results are machine-learning estimates based on the dataset. "
                "They are not a laboratory analysis or a guaranteed list of ingredients."
            )

# ----------------------------- Dataset insights -----------------------------
elif page == "Dataset Insights":
    st.markdown('<div class="section-kicker">INSIDE THE DATA</div>', unsafe_allow_html=True)
    st.title("Dataset Insights")
    first, second, third = st.columns(3)
    first.metric("Perfume Records", f"{len(data):,}")
    second.metric("Perfume Houses", f"{data['house'].nunique():,}")
    third.metric("Fragrance Families", f"{data['family'].nunique():,}")

    st.subheader("Fragrance families")
    family_counts = (
        data["family"].replace("", "Not specified").value_counts().head(12)
    )
    st.bar_chart(family_counts)

    target_choice = st.selectbox(
        "Explore note frequency",
        list(TARGETS),
        format_func=lambda key: TARGETS[key],
    )
    note_counts = Counter(note for row in data[target_choice] for note in row)
    top_notes = pd.Series(dict(note_counts)).sort_values(ascending=False).head(15)
    if not top_notes.empty:
        st.subheader(f"Most frequent {TARGETS[target_choice].lower()}")
        st.bar_chart(top_notes)
    else:
        st.info("No note data is available for this group.")

    with st.expander("Preview dataset records"):
        visible = data.drop(columns=["feature_text"]).copy()
        for target in TARGETS:
            visible[target] = visible[target].apply(lambda values: "; ".join(values))
        st.dataframe(visible.head(100), use_container_width=True)

# ----------------------------- Model evaluation -----------------------------
elif page == "Model Evaluation":
    st.markdown('<div class="section-kicker">MODEL PERFORMANCE</div>', unsafe_allow_html=True)
    st.title("Model Evaluation")
    st.write(
        "Evaluate the prediction models on a held-out test set. "
        "Rare labels with fewer than three training examples are excluded."
    )
    if st.button("RUN MODEL EVALUATION", type="primary"):
        metric_columns = st.columns(3)
        for column, target in zip(metric_columns, TARGETS):
            with column:
                with st.spinner(f"Evaluating {TARGETS[target]}..."):
                    result = evaluate_target(data, data[target].tolist())
                st.markdown(f"### {TARGETS[target]}")
                if result is None:
                    st.warning("Not enough data or repeated labels for evaluation.")
                else:
                    st.metric("Micro-F1", f"{result['micro_f1']:.3f}")
                    st.write(f"Precision: {result['micro_precision']:.3f}")
                    st.write(f"Recall: {result['micro_recall']:.3f}")
                    st.caption(
                        f"Test records: {result['test_rows']} · "
                        f"Evaluated labels: {result['evaluated_labels']}"
                    )
    st.caption(
        "Evaluation scores depend on dataset size and label distribution. "
        "They do not guarantee the accuracy of every new prediction."
    )

# ----------------------------- About -----------------------------
else:
    st.markdown('<div class="section-kicker">THE PROJECT</div>', unsafe_allow_html=True)
    st.title("About OLFACTIQ")
    st.write(
        """
        **OLFACTIQ** is an AI-powered fragrance intelligence project that
        explores perfume characteristics and predicts likely fragrance notes.

        **The three prediction groups**
        - **Top Notes:** the first impression of a fragrance.
        - **Heart Notes:** the central character that develops after the opening.
        - **Base Notes:** the deeper notes that form the lasting impression.

        **How it works**
        1. Load and validate the cleaned perfume dataset.
        2. Convert fragrance characteristics into text features.
        3. Transform text into numerical TF-IDF vectors.
        4. Train One-vs-Rest Logistic Regression models.
        5. Rank likely notes and evaluate model performance.

        **Important:** Predictions are estimates based on patterns in the
        supplied dataset. They are not guaranteed to match a perfume's
        official formula.
        """
    )
    st.write(f"**Dataset records:** {len(data):,}")
    st.write("**Input features:** " + ", ".join(FEATURES))

st.markdown(
    '<div class="footer">OLFACTIQ &nbsp;·&nbsp; FRAGRANCE INTELLIGENCE '
    '&nbsp;·&nbsp; PYTHON / STREAMLIT / MACHINE LEARNING</div>',
    unsafe_allow_html=True,
)
