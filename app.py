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

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "perfumes_cleaned.csv"
TARGETS = {"top_notes":"Top Notes", "heart_notes":"Heart Notes", "base_notes":"Base Notes"}
FEATURES = ["house","concentration","family","secondary_family","character","seasons","times_of_day"]
MIN_LABEL_FREQUENCY = 3
MAX_PREDICTIONS = 5
RANDOM_STATE = 42

st.set_page_config(page_title="Perfume AI", page_icon="✦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
.stApp{background:radial-gradient(circle at 85% 3%,#392d1c55,transparent 30%),#11110f;color:#f4f0e8;font-family:'DM Sans',sans-serif}
[data-testid="stSidebar"]{background:#191713;border-right:1px solid #59482e}
.block-container{max-width:1150px;padding-top:2.2rem}
h1,h2,h3{color:#f4eee3!important}
.brand-kicker{color:#c9a96e;letter-spacing:.22em;text-transform:uppercase;font-size:.72rem;font-weight:700}
.brand-title{font-family:'Playfair Display',serif;font-size:clamp(2.7rem,7vw,4.6rem);line-height:1.08;color:#f4eee3}
.brand-title span{color:#d9bd87}
.hero-copy,.muted{color:#aaa49a;line-height:1.8}
.gold-line{height:1px;background:linear-gradient(90deg,#c9a96e,transparent);margin:1.5rem 0 2rem}
.section-kicker{color:#c9a96e;letter-spacing:.18em;text-transform:uppercase;font-size:.7rem;font-weight:700}
.section-title{font-family:'Playfair Display',serif;font-size:2rem;color:#f4eee3}
.info-card,.note-card{background:linear-gradient(145deg,#29251d,#191815);border:1px solid #69553688;border-radius:15px;padding:1.1rem;margin-bottom:.7rem}
.info-label{color:#aaa49a;font-size:.75rem;text-transform:uppercase;letter-spacing:.08em}
.info-value{font-size:1.8rem;font-weight:700;color:#f4eee3;margin-top:.35rem}
.note-heading{font-family:'Playfair Display',serif;color:#dfc58f;font-size:1.2rem;margin-bottom:.7rem}
.note-item{display:flex;justify-content:space-between;gap:8px;padding:.5rem 0;border-bottom:1px solid #ffffff12}
.note-score{color:#dfc58f}
div[data-testid="stMetric"]{background:#201d18;border:1px solid #69553688;padding:14px;border-radius:13px}
.stButton>button,.stFormSubmitButton>button{background:linear-gradient(110deg,#b89154,#e0c58f)!important;color:#17130d!important;border:0!important;border-radius:9px!important;font-weight:700!important;min-height:2.7rem}
div[data-baseweb="select"]>div,.stTextInput input{background:#24221e!important;border-color:#69553688!important;border-radius:9px!important}
[data-testid="stForm"]{background:#1c1a16;border:1px solid #69553688;border-radius:15px;padding:1rem}
hr{border-color:#69553688!important}
</style>
""", unsafe_allow_html=True)

def split_labels(value):
    if pd.isna(value): return []
    return list(dict.fromkeys(x.strip() for x in re.split(r"[;|,\\n]+",str(value)) if x.strip()))

def clean_value(value):
    return "" if pd.isna(value) else str(value).strip()

@st.cache_data
def load_data(path, modified):
    df=pd.read_csv(path,encoding="utf-8-sig")
    df.columns=[str(c).strip().lower() for c in df.columns]
    missing=[c for c in list(TARGETS)+FEATURES if c not in df.columns]
    if missing: raise ValueError("Missing required columns: "+", ".join(missing))
    for c in FEATURES: df[c]=df[c].apply(clean_value)
    for c in TARGETS: df[c]=df[c].apply(split_labels)
    if "id" in df.columns: df=df.drop_duplicates(subset=["id"],keep="first")
    df=df[df[list(TARGETS)].apply(lambda row:any(row[c] for c in TARGETS),axis=1)].reset_index(drop=True)
    return df

def build_text(row):
    return " ".join(f"{c.replace('_',' ')} {clean_value(row.get(c,''))}" for c in FEATURES if clean_value(row.get(c,'')))

def make_vectorizer():
    return TfidfVectorizer(lowercase=True,strip_accents="unicode",ngram_range=(1,2),min_df=1,max_features=20000,sublinear_tf=True)

def train_one_target(texts, rows):
    counts=Counter(label for row in rows for label in set(row))
    classes=sorted(label for label,count in counts.items() if count>=MIN_LABEL_FREQUENCY)
    if len(classes)<2: return None
    allowed=set(classes)
    encoder=MultiLabelBinarizer(classes=classes)
    y=encoder.fit_transform([[x for x in row if x in allowed] for row in rows])
    vectorizer=make_vectorizer()
    x=vectorizer.fit_transform(texts)
    model=OneVsRestClassifier(LogisticRegression(max_iter=2000,class_weight="balanced",solver="liblinear"))
    model.fit(x,y)
    return {"classes":classes,"encoder":encoder,"vectorizer":vectorizer,"classifier":model}

@st.cache_resource
def train_all_models(texts_tuple,target_data):
    texts=list(texts_tuple)
    return {target:train_one_target(texts,target_data[target]) for target in TARGETS}

def predict(model,text):
    if model is None: return []
    scores=model["classifier"].predict_proba(model["vectorizer"].transform([text]))[0]
    return sorted(zip(model["classes"],scores),key=lambda x:x[1],reverse=True)[:MAX_PREDICTIONS]

def evaluate_target(frame,rows):
    texts=np.array([build_text(row) for _,row in frame.iterrows()])
    keep=np.array([bool(row) for row in rows])
    texts=texts[keep]; rows=[r for r,k in zip(rows,keep) if k]
    if len(rows)<20: return None
    train_i,test_i=train_test_split(np.arange(len(rows)),test_size=.25,random_state=RANDOM_STATE)
    train_rows=[rows[i] for i in train_i]; test_rows=[rows[i] for i in test_i]
    counts=Counter(x for row in train_rows for x in set(row))
    classes=sorted(x for x,n in counts.items() if n>=MIN_LABEL_FREQUENCY)
    if len(classes)<2: return None
    allowed=set(classes); enc=MultiLabelBinarizer(classes=classes)
    y_train=enc.fit_transform([[x for x in r if x in allowed] for r in train_rows])
    y_test=enc.transform([[x for x in r if x in allowed] for r in test_rows])
    vec=make_vectorizer(); x_train=vec.fit_transform(texts[train_i]); x_test=vec.transform(texts[test_i])
    clf=OneVsRestClassifier(LogisticRegression(max_iter=2000,class_weight="balanced",solver="liblinear"))
    clf.fit(x_train,y_train); pred=(clf.predict_proba(x_test)>=.30).astype(int)
    return {"f1":f1_score(y_test,pred,average="micro",zero_division=0),
            "precision":precision_score(y_test,pred,average="micro",zero_division=0),
            "recall":recall_score(y_test,pred,average="micro",zero_division=0),
            "rows":len(test_rows),"labels":len(classes)}

st.markdown('<div class="brand-kicker">FRAGRANCE INTELLIGENCE · MACHINE LEARNING</div><div class="brand-title">Perfume <span>AI</span></div><p class="hero-copy">Discover the notes behind a fragrance. Explore data-driven predictions for top, heart, and base notes, powered by your perfume dataset.</p><div class="gold-line"></div>',unsafe_allow_html=True)

if not DATA_PATH.exists():
    st.error("Dataset file not found. Keep perfumes_cleaned.csv beside app.py in GitHub.")
    st.stop()
try:
    data=load_data(str(DATA_PATH),DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

data["feature_text"]=data.apply(build_text,axis=1)
models=train_all_models(tuple(data["feature_text"].tolist()),{t:data[t].tolist() for t in TARGETS})

with st.sidebar:
    st.markdown("## ✦ PERFUME AI")
    st.caption("FRAGRANCE DISCOVERY PLATFORM")
    st.divider()
    page=st.radio("NAVIGATION",["Home","Predict Notes","Explore Dataset","Model Evaluation","About"])
    st.divider()
    st.caption("PROJECT SNAPSHOT")
    st.metric("Perfume records",f"{len(data):,}")
    st.caption("TF-IDF · One-vs-Rest · Logistic Regression")

if page=="Home":
    st.markdown('<div class="section-kicker">WELCOME</div><div class="section-title">The science of scent.</div><p class="muted">A machine-learning experience for exploring fragrance structures and predicting their aromatic note families.</p>',unsafe_allow_html=True)
    cols=st.columns(3)
    for col,label,value in zip(cols,["Perfume records","Prediction groups","Model approach"],[f"{len(data):,}","03","ML"]):
        col.markdown(f'<div class="info-card"><div class="info-label">{label}</div><div class="info-value">{value}</div></div>',unsafe_allow_html=True)
    st.write("")
    x,y=st.columns(2)
    x.markdown('<div class="info-card"><div class="note-heading">✦ Predict Notes</div><p class="muted">Enter perfume characteristics and receive ranked Top, Heart, and Base note suggestions.</p></div>',unsafe_allow_html=True)
    y.markdown('<div class="info-card"><div class="note-heading">⌁ Explore Dataset</div><p class="muted">Review fragrance families, note frequency, and a sample of the cleaned dataset.</p></div>',unsafe_allow_html=True)
    st.info("Choose a section from the navigation panel to get started.")

elif page=="Predict Notes":
    st.markdown('<div class="section-kicker">PREDICTION STUDIO</div><div class="section-title">Build a fragrance profile</div><p class="muted">Choose the available characteristics. The model will rank the most likely notes for each layer.</p>',unsafe_allow_html=True)
    def options(col):
        vals=sorted({v for v in data[col].dropna().astype(str) if v.strip()})
        return ["Not specified"]+vals
    with st.form("perfume_prediction_form"):
        left,right=st.columns(2)
        with left:
            house=st.selectbox("Perfume house / brand",options("house"))
            concentration=st.selectbox("Concentration",options("concentration"))
            family=st.selectbox("Main fragrance family",options("family"))
            secondary=st.selectbox("Secondary family",options("secondary_family"))
        with right:
            character=st.text_input("Scent character",placeholder="e.g. fresh; woody; sweet")
            seasons=st.multiselect("Suitable seasons",["spring","summer","autumn","winter"])
            times=st.multiselect("Time of day",["day","evening","night"])
        submitted=st.form_submit_button("✦  PREDICT FRAGRANCE NOTES",type="primary",use_container_width=True)
    if submitted:
        record={"house":"" if house=="Not specified" else house,
                "concentration":"" if concentration=="Not specified" else concentration,
                "family":"" if family=="Not specified" else family,
                "secondary_family":"" if secondary=="Not specified" else secondary,
                "character":character,"seasons":"; ".join(seasons),"times_of_day":"; ".join(times)}
        text=build_text(record)
        if not text.strip(): st.warning("Please enter at least one perfume characteristic.")
        else:
            st.markdown("### Your predicted fragrance profile")
            cols=st.columns(3)
            for col,target in zip(cols,TARGETS):
                result=predict(models[target],text)
                with col:
                    if not result: st.warning(f"Not enough repeated examples for {TARGETS[target]}.")
                    else:
                        html=f'<div class="note-card"><div class="note-heading">{TARGETS[target]}</div>'
                        for rank,(note,score) in enumerate(result,1):
                            html+=f'<div class="note-item"><span>{rank}. {note}</span><span class="note-score">{score:.1%}</span></div>'
                        st.markdown(html+"</div>",unsafe_allow_html=True)
            st.caption("Scores are model ranking indicators, not guaranteed probabilities or confirmed ingredients.")

elif page=="Explore Dataset":
    st.markdown('<div class="section-kicker">DATA LABORATORY</div><div class="section-title">Explore the collection</div><p class="muted">A quick overview of the cleaned dataset and the most frequently represented fragrance notes.</p>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    a.metric("Perfume records",f"{len(data):,}")
    b.metric("Perfume houses",f"{data['house'].replace('',np.nan).nunique():,}")
    c.metric("Fragrance families",f"{data['family'].replace('',np.nan).nunique():,}")
    st.markdown("### Records by fragrance family")
    st.bar_chart(data["family"].replace("","Not specified").value_counts().head(12))
    choice=st.selectbox("Choose a note group",list(TARGETS),format_func=lambda k:TARGETS[k])
    counts=Counter(note for row in data[choice] for note in row)
    st.markdown("### Most frequent notes")
    if counts: st.bar_chart(pd.Series(dict(counts)).sort_values(ascending=False).head(15))
    else: st.info("No note data is available for this group.")
    with st.expander("Preview cleaned dataset"):
        view=data.drop(columns=["feature_text"]).copy()
        for target in TARGETS: view[target]=view[target].apply(lambda values:"; ".join(values))
        st.dataframe(view.head(100),use_container_width=True)

elif page=="Model Evaluation":
    st.markdown('<div class="section-kicker">PERFORMANCE REPORT</div><div class="section-title">Evaluate the models</div><p class="muted">Evaluation uses a fixed 75/25 holdout split. Rare labels occurring fewer than three times in training are excluded.</p>',unsafe_allow_html=True)
    if st.button("RUN MODEL EVALUATION",type="primary",use_container_width=True):
        cols=st.columns(3)
        for col,target in zip(cols,TARGETS):
            with col:
                with st.spinner(f"Evaluating {TARGETS[target]}..."): result=evaluate_target(data,data[target].tolist())
                st.markdown(f"### {TARGETS[target]}")
                if result is None: st.warning("Not enough data or repeated labels for reliable evaluation.")
                else:
                    st.metric("Micro-F1",f"{result['f1']:.3f}")
                    st.write(f"Precision: **{result['precision']:.3f}**")
                    st.write(f"Recall: **{result['recall']:.3f}**")
                    st.caption(f"Test records: {result['rows']} · Evaluated labels: {result['labels']}")
    st.caption("A small or imbalanced dataset can produce unstable scores. Scores do not guarantee accuracy on every new perfume.")

else:
    st.markdown('<div class="section-kicker">BEHIND THE PROJECT</div><div class="section-title">About Perfume AI</div>',unsafe_allow_html=True)
    st.write("Perfume AI predicts likely fragrance note groups from perfume characteristics.")
    st.markdown("""**The three prediction layers**
- **Top Notes:** the opening impression of a fragrance.
- **Heart Notes:** the central character that develops after the opening.
- **Base Notes:** the deeper notes that remain during the dry-down.

**Machine-learning workflow**
1. Load and validate the cleaned CSV dataset.
2. Convert perfume characteristics into text features.
3. Transform text into numerical TF-IDF vectors.
4. Train one One-vs-Rest Logistic Regression model for each note group.
5. Rank candidate notes and evaluate the models on a holdout set.""")
    st.write(f"**Dataset records:** {len(data):,}")
    st.write("**Input features:** "+", ".join(FEATURES))
    st.write("**Algorithm:** TF-IDF + One-vs-Rest Logistic Regression")
    st.caption("Predictions reflect patterns in the supplied dataset and are estimates, especially for rare notes.")

st.markdown('<div class="gold-line"></div><p class="muted" style="text-align:center;font-size:.78rem;letter-spacing:.12em">PERFUME AI · PYTHON · STREAMLIT · MACHINE LEARNING</p>',unsafe_allow_html=True)
