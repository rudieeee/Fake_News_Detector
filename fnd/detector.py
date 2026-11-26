"""End-user inference wrapper with per-prediction explanations."""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data import publisher_regex, strip_body_artifacts, strip_title_artifacts
from .features import STYLE_FEATURES, style_matrix


@dataclass
class FakeNewsDetector:
    builder: object
    model: object
    title_suffixes: set
    style_reference: pd.DataFrame | None = None   # per-class medians, for the app's style profile

    def _prep(self, titles, texts):
        titles = [strip_title_artifacts(t or "", self.title_suffixes) for t in titles]
        prx = publisher_regex(self.title_suffixes)
        texts = [strip_body_artifacts(t or "", prx) for t in texts]
        return titles, texts

    def predict_proba(self, titles, texts) -> np.ndarray:
        titles, texts = self._prep(titles, texts)
        S = style_matrix(titles, texts, n_jobs=1)
        return self.model.predict_proba(self.builder.transform(titles, texts, S))[:, 1]

    def explain(self, title: str, text: str, top_k: int = 12) -> dict:
        (title,), (text,) = self._prep([title], [text])
        S = style_matrix([title], [text], n_jobs=1)
        X = self.builder.transform([title], [text], S)
        p_fake = float(self.model.predict_proba(X)[0, 1])

        # base-learner contributions to the meta-learner
        meta = self.model.final_estimator_
        names = [n for n, _ in self.model.estimators]
        z = self.model.transform(X)[0]
        learner_contrib = dict(zip(names, (meta.coef_[0] * z).round(3).tolist()))

        # token-level evidence from the word-level logistic regression
        lr = dict(self.model.named_estimators_)["lr_word"].named_steps["m"]
        a, b = self.builder.blocks_["word"]
        row = X[:, a:b].tocoo()
        vocab = self.builder.word_.get_feature_names_out()
        contrib = sorted(((vocab[j], float(v * lr.coef_[0][j])) for j, v in zip(row.col, row.data)),
                         key=lambda t: -abs(t[1]))
        fake_terms = [(w, round(c, 3)) for w, c in contrib if c > 0][:top_k]
        real_terms = [(w, round(-c, 3)) for w, c in contrib if c < 0][:top_k]
        return {"p_fake": p_fake, "label": "FAKE" if p_fake >= 0.5 else "REAL",
                "learner_contributions": learner_contrib, "fake_evidence": fake_terms,
                "real_evidence": real_terms, "style": S.iloc[0].to_dict()}

    def save(self, path=C.MODELS / "lase_fnd.joblib"):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=C.MODELS / "lase_fnd.joblib") -> "FakeNewsDetector":
        return joblib.load(path)


def build_detector(builder, model, train_df, train_style, title_suffixes: set) -> FakeNewsDetector:
    ref = train_style.assign(label=train_df.label.values).groupby("label")[STYLE_FEATURES].median()
    ref.index = ref.index.map({C.FAKE: "fake", C.REAL: "real"})
    return FakeNewsDetector(builder, model, set(title_suffixes), ref)
