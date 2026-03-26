import re
from typing import List, Dict, Tuple

import streamlit as st
from transformers import pipeline

MODEL_PATH = "trained_bias_model"

st.set_page_config(
    page_title="Bias Checker AI",
    page_icon="📰",
    layout="centered"
)

def split_into_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

def normalize_prediction(pred: Dict) -> Tuple[str, float]:
    label = str(pred["label"]).lower().strip()
    score = float(pred["score"])

    if "biased" in label and "neutral" not in label:
        return "biased", score
    if "neutral" in label:
        return "neutral", score

    if label.endswith("1"):
        return "biased", score
    return "neutral", score

def analyze_sentences(classifier, sentences: List[str]) -> List[Dict]:
    results = []
    for sentence in sentences:
        if len(sentence) < 8:
            continue

        pred = classifier(sentence, truncation=True, max_length=256)[0]
        label, confidence = normalize_prediction(pred)

        results.append({
            "sentence": sentence,
            "label": label,
            "confidence": confidence
        })
    return results

def summarize_article(results: List[Dict], threshold: float = 0.70) -> Dict:
    flagged = [r for r in results if r["label"] == "biased" and r["confidence"] >= threshold]

    total_sentences = len(results)
    flagged_count = len(flagged)
    ratio = flagged_count / total_sentences if total_sentences else 0.0

    if ratio >= 0.50:
        article_label = "Likely biased"
    elif ratio >= 0.20:
        article_label = "Possibly biased"
    else:
        article_label = "Low bias signal"

    return {
        "article_label": article_label,
        "flagged": flagged,
        "ratio": ratio
    }

@st.cache_resource
def load_classifier():
    return pipeline(
        "text-classification",
        model=MODEL_PATH,
        tokenizer=MODEL_PATH
    )

st.title("Bias Checker AI")
st.write("Paste a paragraph or article text below and click Analyze.")

sample_text = """The administration introduced a new economic policy last week.
Supporters argue that the policy will improve job growth.
However, critics claim the decision is reckless and could harm the economy.
The final impact remains uncertain."""

text = st.text_area(
    "Article Text",
    value=sample_text,
    height=220
)

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter some text first.")
        st.stop()

    with st.spinner("Loading model and analyzing text..."):
        classifier = load_classifier()
        sentences = split_into_sentences(text)
        results = analyze_sentences(classifier, sentences)
        summary = summarize_article(results, threshold=0.70)

    st.subheader("Overall Result")
    st.write(f"**{summary['article_label']}**")
    st.write(f"Flagged sentences: **{len(summary['flagged'])}**")
    st.write(f"Bias ratio: **{summary['ratio']:.2f}**")

    st.subheader("Flagged Sentences")
    if summary["flagged"]:
        for i, r in enumerate(summary["flagged"], start=1):
            st.write(f"**Sentence {i}**")
            st.write(r["sentence"])
            st.write(f"Confidence: {r['confidence']:.2f}")
            st.write("---")
    else:
        st.write("No sentences were flagged as biased.")