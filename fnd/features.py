"""Feature engineering.

Two complementary views of an article:
  1. CONTENT view  - sparse TF-IDF word n-grams (title+body) and char n-grams (title).
  2. STYLE view    - 32 dense, human-interpretable linguistic cues grounded in the
                     deception / news-credibility literature (Horne & Adali 2017;
                     Perez-Rosas et al. 2018; Zhou & Zafarani 2020):
                       * surface / complexity  (lengths, lexical diversity, readability)
                       * sensationalism        (caps, '!', clickbait & superlative lexicons)
                       * affect                (VADER sentiment of headline and body)
                       * journalistic practice (attribution verbs, quotations, numbers, hedges)
                       * pronoun usage         (1st/2nd person = opinionated, conversational)
                       * HEADLINE-BODY CONSISTENCY (novel cue: lexical overlap between the
                         headline and the article; misleading headlines diverge from bodies)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ----------------------------------------------------------------------------- lexicons
CLICKBAIT = {
    "shocking", "shock", "unbelievable", "incredible", "amazing", "breaking", "bombshell", "exposed",
    "destroys", "slams", "epic", "insane", "stunning", "must", "watch", "you", "won't", "believe",
    "secret", "truth", "revealed", "busted", "outrage", "hilarious", "brutal", "wow", "finally",
    "just", "humiliates", "meltdown", "caught", "lies", "liar", "disgusting", "massive", "huge",
    "video", "boom", "exclusive", "urgent", "alert", "viral", "this", "why", "here's",
}
HEDGES = {"allegedly", "reportedly", "apparently", "perhaps", "possibly", "probably", "might", "may",
          "could", "seems", "seem", "suggests", "rumor", "rumored", "claimed", "supposedly"}
ATTRIBUTION = {"said", "says", "told", "according", "stated", "announced", "spokesman", "spokeswoman",
               "spokesperson", "statement", "confirmed", "added", "official", "officials"}
SUPERLATIVES = {"best", "worst", "greatest", "biggest", "most", "least", "ever", "never", "always",
                "totally", "completely", "absolutely", "literally", "extremely", "really", "very"}
FIRST_P = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
SECOND_P = {"you", "your", "yours", "ya"}
SWEAR = {"damn", "hell", "crap", "idiot", "stupid", "moron", "dumb", "pathetic", "shit", "fuck", "ass"}

_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")
_SENT = re.compile(r"[.!?]+(?:\s|$)")
_VOWELS = re.compile(r"[aeiouy]+")

STYLE_FEATURES = [
    # body surface / complexity
    "body_log_chars", "body_log_words", "body_avg_word_len", "body_avg_sent_len", "body_ttr",
    "body_long_word_ratio", "body_flesch", "body_digit_ratio",
    # body sensationalism
    "body_caps_word_ratio", "body_exclaim_per100", "body_question_per100", "body_clickbait_ratio",
    "body_superlative_ratio", "body_swear_ratio",
    # body journalistic practice
    "body_quote_per100", "body_attribution_ratio", "body_hedge_ratio",
    "body_first_person_ratio", "body_second_person_ratio",
    # body affect
    "body_vader_compound", "body_vader_pos", "body_vader_neg",
    # headline
    "title_n_words", "title_caps_word_ratio", "title_caps_char_ratio", "title_exclaim", "title_question",
    "title_has_bracket", "title_clickbait_ratio", "title_vader_compound", "title_has_number",
    # consistency
    "title_body_overlap",
]

_vader = None


def _sia():
    global _vader
    if _vader is None:
        _vader = SentimentIntensityAnalyzer()
    return _vader


def _syllables(word: str) -> int:
    w = word.lower().rstrip("e")
    return max(1, len(_VOWELS.findall(w)))


def _ratio(tokens_lower, lex):
    return sum(t in lex for t in tokens_lower) / max(1, len(tokens_lower))


def style_vector(title: str, text: str) -> list[float]:
    text = text[:20000]                       # cap cost on extremely long articles
    words = _WORD.findall(text)
    lw = [w.lower() for w in words]
    nw = max(1, len(words))
    nsent = max(1, len(_SENT.findall(text)))
    sample = lw[:500]
    syl = sum(_syllables(w) for w in words[:2000]) / max(1, min(nw, 2000))
    flesch = 206.835 - 1.015 * (nw / nsent) - 84.6 * syl

    twords = _WORD.findall(title)
    tlw = [w.lower() for w in twords]
    tn = max(1, len(twords))
    tletters = [c for c in title if c.isalpha()]

    sia = _sia()
    bs = sia.polarity_scores(text[:3000]) if text else {"compound": 0, "pos": 0, "neg": 0}
    ts = sia.polarity_scores(title)["compound"] if title else 0.0

    tset = {w for w in tlw if w not in ENGLISH_STOP_WORDS and len(w) > 2}
    bset = {w for w in lw[:1500] if w not in ENGLISH_STOP_WORDS and len(w) > 2}
    overlap = len(tset & bset) / len(tset) if tset else 0.0

    per100 = 100.0 / nw
    return [
        np.log1p(len(text)), np.log1p(len(words)), float(np.mean([len(w) for w in words])) if words else 0.0,
        nw / nsent, len(set(sample)) / max(1, len(sample)),
        sum(len(w) >= 7 for w in words) / nw, float(np.clip(flesch, -50, 120)),
        sum(c.isdigit() for c in text) / max(1, len(text)),
        sum(w.isupper() and len(w) > 1 for w in words) / nw, text.count("!") * per100,
        text.count("?") * per100, _ratio(lw, CLICKBAIT), _ratio(lw, SUPERLATIVES), _ratio(lw, SWEAR),
        (text.count('"') + text.count("“") + text.count("”")) * per100, _ratio(lw, ATTRIBUTION),
        _ratio(lw, HEDGES), _ratio(lw, FIRST_P), _ratio(lw, SECOND_P),
        bs["compound"], bs["pos"], bs["neg"],
        float(len(twords)), sum(w.isupper() and len(w) > 1 for w in twords) / tn,
        sum(c.isupper() for c in tletters) / max(1, len(tletters)), float(title.count("!")),
        float(title.count("?")), float(bool(re.search(r"[\[\(]", title))), _ratio(tlw, CLICKBAIT), ts,
        float(bool(re.search(r"\d", title))),
        overlap,
    ]


def _chunk(titles, texts):
    return [style_vector(a, b) for a, b in zip(titles, texts)]


def style_matrix(titles, texts, n_jobs: int = -1, chunk: int = 2000) -> pd.DataFrame:
    titles, texts = list(titles), list(texts)
    if len(titles) <= chunk:
        rows = _chunk(titles, texts)
    else:
        parts = Parallel(n_jobs=n_jobs)(
            delayed(_chunk)(titles[i:i + chunk], texts[i:i + chunk]) for i in range(0, len(titles), chunk))
        rows = [r for p in parts for r in p]
    return pd.DataFrame(rows, columns=STYLE_FEATURES)


# ----------------------------------------------------------------------------- builder
class HybridFeatureBuilder(BaseEstimator, TransformerMixin):
    """Builds [word TF-IDF | title char TF-IDF | scaled style] as one sparse matrix and
    remembers the column ranges of each block so that each base learner can use its view."""

    def __init__(self, max_word_features=200_000, max_char_features=50_000, title_only=False):
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.title_only = title_only

    def _content(self, titles, texts):
        if self.title_only:
            return list(titles)
        return [f"{a} {a} {b}" for a, b in zip(titles, texts)]   # headline weighted x2

    def fit(self, titles, texts, style: pd.DataFrame | None = None):
        self.word_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                                     max_features=self.max_word_features, strip_accents="unicode",
                                     lowercase=True, dtype=np.float32)
        self.char_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                     max_features=self.max_char_features, lowercase=False, dtype=np.float32)
        Xw = self.word_.fit_transform(self._content(titles, texts))
        Xc = self.char_.fit_transform(list(titles))
        S = style if style is not None else style_matrix(titles, texts)
        self.scaler_ = StandardScaler().fit(S.values)
        nw, nc, ns = Xw.shape[1], Xc.shape[1], S.shape[1]
        self.blocks_ = {"word": (0, nw), "char": (nw, nw + nc), "style": (nw + nc, nw + nc + ns)}
        return self

    def transform(self, titles, texts, style: pd.DataFrame | None = None):
        Xw = self.word_.transform(self._content(titles, texts))
        Xc = self.char_.transform(list(titles))
        S = style if style is not None else style_matrix(titles, texts)
        Ss = np.clip(self.scaler_.transform(S.values), -6, 6).astype(np.float32)
        return sparse.hstack([Xw, Xc, sparse.csr_matrix(Ss)], format="csr")

    @property
    def feature_names_(self):
        return (list(self.word_.get_feature_names_out()) + ["c:" + c for c in self.char_.get_feature_names_out()]
                + ["style:" + s for s in STYLE_FEATURES])


class BlockSelector(BaseEstimator, TransformerMixin):
    """Selects one or more column blocks of the hybrid matrix (used inside base learners)."""

    def __init__(self, ranges=(), dense=False):
        self.ranges = ranges
        self.dense = dense

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = sparse.csr_matrix(X)
        out = sparse.hstack([X[:, a:b] for a, b in self.ranges], format="csr")
        return out.toarray() if self.dense else out
