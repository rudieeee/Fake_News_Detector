"""Interactive demo:  streamlit run app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from fnd import config as C  # noqa: E402
from fnd.detector import FakeNewsDetector  # noqa: E402

st.set_page_config(page_title="LASE-FND Fake News Detector", page_icon="📰", layout="wide")

FRIENDLY = {
    "title_caps_char_ratio": "Headline capital-letter ratio",
    "body_quote_per100": "Quotations per 100 words",
    "body_avg_sent_len": "Average sentence length",
    "body_attribution_ratio": "Source attribution ('said', 'according to')",
    "title_body_overlap": "Headline-body consistency",
    "title_n_words": "Headline length (words)",
    "body_clickbait_ratio": "Clickbait vocabulary in body",
    "body_caps_word_ratio": "ALL-CAPS words in body",
    "body_first_person_ratio": "First-person pronouns",
    "body_second_person_ratio": "Second-person pronouns ('you')",
    "body_exclaim_per100": "Exclamation marks per 100 words",
    "body_vader_compound": "Body sentiment (VADER)",
    "title_vader_compound": "Headline sentiment (VADER)",
    "body_flesch": "Readability (Flesch)",
    "body_hedge_ratio": "Hedging words ('allegedly', 'reportedly')",
}

EXAMPLES = {
    "— choose an example —": ("", ""),
    "Wire-style report": (
        "Senate panel approves bipartisan infrastructure funding bill",
        "The Senate Environment and Public Works Committee on Wednesday approved a $287 billion bill to fund "
        "highways and bridges, the first step in a broader infrastructure package. The measure passed 20-0, "
        "committee chairman Tom Carper said in a statement. \"This is a strong bipartisan start,\" Carper told "
        "reporters, adding that the full Senate could consider the bill next month. Officials said the funding "
        "would be distributed to states over five years according to existing formulas."),
    "Sensational blog post": (
        "BREAKING: You Won't BELIEVE What This Senator Just Got CAUGHT Doing [VIDEO]",
        "This is absolutely SHOCKING! The mainstream media will never tell you this, but we just found out the "
        "truth. Watch the video below and share it before they delete it!!! Everyone knows these corrupt "
        "politicians lie to you every single day. It's time to wake up, people! The globalists are terrified "
        "that you will find out what's really going on. Share this everywhere!"),
}


@st.cache_resource
def load():
    return FakeNewsDetector.load()


def read_json(name):
    p = C.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


det = load()
st.title("📰 LASE-FND — Leakage-Aware Stylometric Ensemble for Fake News Detection")
st.caption("Trained on the de-duplicated, publisher-signature-free WELFake corpus (62k articles). "
           "Research prototype — a probability, not a verdict on truth.")

tab_pred, tab_res, tab_about = st.tabs(["🔎 Analyse an article", "📊 Experimental results", "ℹ️ About the method"])

with tab_pred:
    ex = st.selectbox("Load an example", list(EXAMPLES))
    t0, b0 = EXAMPLES[ex]
    title = st.text_input("Headline", value=t0)
    body = st.text_area("Article text", value=b0, height=220)
    if st.button("Analyse", type="primary") and (title.strip() or body.strip()):
        r = det.explain(title, body)
        p = r["p_fake"]
        c1, c2 = st.columns([1, 2])
        with c1:
            if p >= 0.5:
                st.error(f"### Likely FAKE\nP(fake) = **{p:.1%}**")
            else:
                st.success(f"### Likely REAL\nP(fake) = **{p:.1%}**")
            st.progress(p)
            if len(body.split()) < 80:
                st.warning("Short input: the model was trained on full articles; confidence is less reliable.")
            st.markdown("**Which view drove the decision** (meta-learner contribution, + = fake)")
            lc = pd.Series(r["learner_contributions"]).rename({
                "lr_word": "Content (word n-grams)", "svm_char": "Headline orthography (char n-grams)",
                "cnb_word": "Content (Naive Bayes)", "hgb_style": "Writing style (32 cues)"})
            st.bar_chart(lc)
        with c2:
            a, b = st.columns(2)
            a.markdown("**Words suggesting FAKE**")
            a.dataframe(pd.DataFrame(r["fake_evidence"], columns=["term", "weight"]), hide_index=True)
            b.markdown("**Words suggesting REAL**")
            b.dataframe(pd.DataFrame(r["real_evidence"], columns=["term", "weight"]), hide_index=True)
            st.markdown("**Style profile vs. typical real / fake articles (training-set medians)**")
            ref = det.style_reference
            rows = [{"cue": FRIENDLY[k], "this article": round(r["style"][k], 3),
                     "typical real": round(ref.loc["real", k], 3), "typical fake": round(ref.loc["fake", k], 3)}
                    for k in FRIENDLY]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab_res:
    for name, cap in [("leakage_study.png", "Leakage & shortcut study"), ("model_comparison.png", "Model comparison"),
                      ("confusion_roc.png", "Confusion matrix & ROC"), ("cross_domain.png", "Cross-domain generalisation"),
                      ("style_importance.png", "Style feature importance"), ("top_terms.png", "Top lexical cues")]:
        f = C.FIGURES / name
        if f.exists():
            st.subheader(cap)
            st.image(str(f))
    for md in ("main_results.md", "cross_validation.md", "cross_domain.md"):
        f = C.RESULTS / md
        if f.exists():
            st.subheader(md.replace(".md", "").replace("_", " ").title())
            st.markdown(f.read_text())

with tab_about:
    readme = (C.ROOT / "docs" / "NOVELTY.md")
    st.markdown(readme.read_text() if readme.exists() else "See README.md")
