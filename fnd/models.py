"""Baselines and the proposed model.

Proposed: LASE-FND (Leakage-Aware Stylometric Ensemble for Fake News Detection)
    Level-0 learners, each specialised on one *view* of the article:
        - LR_word   : Logistic Regression on word 1-2-gram TF-IDF        (content)
        - SVM_char  : Linear SVM on headline char 2-5-gram TF-IDF         (headline orthography)
        - CNB_word  : Complement Naive Bayes on word TF-IDF              (content, generative bias)
        - HGB_style : Histogram Gradient Boosting on 32 style features    (non-linear style)
    Level-1 meta-learner: Logistic Regression over 5-fold out-of-fold scores
    (stacked generalisation, Wolpert 1992), so the meta-learner learns *when to trust which view*.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import SEED
from .features import BlockSelector


def _sel(blocks, *names, dense=False):
    return BlockSelector(ranges=tuple(blocks[n] for n in names), dense=dense)


def baselines(blocks) -> dict:
    """Classic baselines frequently reported in the literature (Ahmed et al. 2017; Khan et al. 2021)."""
    return {
        "MultinomialNB (TF-IDF)": Pipeline([("s", _sel(blocks, "word")), ("m", MultinomialNB(alpha=0.1))]),
        "LogReg (TF-IDF)": Pipeline([("s", _sel(blocks, "word")),
                                     ("m", LogisticRegression(C=10, max_iter=2000, solver="liblinear"))]),
        "LinearSVM (TF-IDF)": Pipeline([("s", _sel(blocks, "word")), ("m", LinearSVC(C=0.5))]),
        "PassiveAggressive (TF-IDF)": Pipeline([("s", _sel(blocks, "word")),
                                                ("m", PassiveAggressiveClassifier(C=0.1, max_iter=50,
                                                                                  random_state=SEED))]),
        "RandomForest (style only)": Pipeline([("s", _sel(blocks, "style", dense=True)),
                                               ("m", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                                            random_state=SEED))]),
        "HGB (style only)": Pipeline([("s", _sel(blocks, "style", dense=True)),
                                      ("m", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                                                                           random_state=SEED))]),
        "LinearSVM (TF-IDF + style, concat)": Pipeline([("s", _sel(blocks, "word", "char", "style")),
                                                        ("m", LinearSVC(C=0.5))]),
    }


def base_learners(blocks, use=("word", "char", "nb", "style")):
    est = []
    if "word" in use:
        est.append(("lr_word", Pipeline([("s", _sel(blocks, "word")),
                                         ("m", LogisticRegression(C=10, max_iter=2000, solver="liblinear"))])))
    if "char" in use:
        est.append(("svm_char", Pipeline([("s", _sel(blocks, "char")), ("m", LinearSVC(C=0.3))])))
    if "nb" in use:
        est.append(("cnb_word", Pipeline([("s", _sel(blocks, "word")), ("m", ComplementNB(alpha=0.3))])))
    if "style" in use:
        est.append(("hgb_style", Pipeline([("s", _sel(blocks, "style", dense=True)),
                                           ("m", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                                                                                random_state=SEED))])))
    return est


def lase_fnd(blocks, use=("word", "char", "nb", "style"), cv=5) -> StackingClassifier:
    return StackingClassifier(estimators=base_learners(blocks, use),
                              final_estimator=LogisticRegression(C=1.0, max_iter=1000),
                              cv=cv, stack_method="auto", n_jobs=1, passthrough=False)


def scores(model, X) -> np.ndarray:
    """Continuous score for the FAKE class (probability when available)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    d = model.decision_function(X)
    return 1 / (1 + np.exp(-d))
