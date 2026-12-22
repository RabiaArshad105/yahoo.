"""Streamlit web app: Yahoo! Answers topic classifier."""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

from preprocessing import clean_text   # same cleaning as training

MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="Yahoo! Answers Topic Classifier", page_icon="💬", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "model.joblib")
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    return model, vectorizer, meta


def pretty(label: str) -> str:
    return str(label).replace("_", " ").title()


model, vectorizer, meta = load_artifacts()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("About")
    st.write("Classifies a question or text into the "
             f"**{len(meta['classes'])} topics** it was trained on.")
    st.metric("Model", meta["best_model"])
    st.metric("Test accuracy", f"{meta['test_accuracy']:.2%}")
    st.metric("Test macro F1", f"{meta['test_f1_macro']:.2%}")
    st.caption("Dataset: " + meta["dataset"])
    with st.expander("All topics"):
        for c in meta["classes"]:
            st.write("•", pretty(c))
    if meta.get("sklearn_version") != sklearn.__version__:
        st.warning(f"Model trained with scikit-learn {meta['sklearn_version']}, "
                   f"running {sklearn.__version__}.")

# ---------------- main ----------------
st.title("💬 Yahoo! Answers Topic Classifier")
st.write("Type a question like one you would ask online, "
         "and the model will predict its topic.")

EXAMPLES = ["How can I lower my blood pressure?",
            "Who won the football world cup?",
            "Why is my laptop so slow?",
            "How should I invest my savings?",
            "How do I solve a quadratic equation?"]

if "text" not in st.session_state:
    st.session_state.text = ""

st.caption("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex[:18] + "…", help=ex, width="stretch"):
        st.session_state.text = ex

user_text = st.text_area("Your question", key="text", height=100,
                         placeholder="e.g. How do I improve my sleep?")

if st.button("Predict", type="primary"):
    if not clean_text(user_text):
        st.warning("Please enter some text containing letters.")
    else:
        X = vectorizer.transform([clean_text(user_text)])
        proba = model.predict_proba(X)[0]
        order = proba.argsort()[::-1]
        top_label, top_conf = model.classes_[order[0]], proba[order[0]]

        st.subheader("Predicted topic")
        st.success(f"**{pretty(top_label)}**  —  confidence {top_conf:.1%}")
        if top_conf < 0.40:
            st.info("Low confidence: the message may be outside the topics "
                    "this model was trained on, or too vague.")

        st.subheader("Top 5 probabilities")
        top5 = pd.DataFrame({"Topic": [pretty(model.classes_[i]) for i in order[:5]],
                             "Probability": [float(proba[i]) for i in order[:5]]})
        st.bar_chart(top5, x="Topic", y="Probability", horizontal=True)
        st.dataframe(top5.style.format({"Probability": "{:.2%}"}),
                     hide_index=True, width="stretch")
        with st.expander("What the model actually saw"):
            st.code(clean_text(user_text))
