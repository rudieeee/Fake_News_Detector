"""Step 3 - quantify how much reported accuracy comes from leakage & publisher shortcuts.

Same classifier (word TF-IDF + Logistic Regression) under four protocols:
  A. Naive          : raw WELFake, random split (duplicates + signatures kept)  <- common in literature
  B. De-duplicated  : duplicates removed, signatures kept
  B*. Shortcut probe: model B evaluated on the SAME test articles with signatures stripped
  C. Ours           : duplicates removed + signatures stripped (train and test)
Plus a "signature-only" classifier that never reads the article: only 10 binary regex flags.
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from _common import C, dump_json
from fnd.data import publisher_regex, strip_body_artifacts, strip_title_artifacts
from fnd.evaluation import metrics

SIGNATURES = [r"\(Reuters\)", r"\bReuters\b", r"Featured image", r"Getty Images", r"https?://", r"pic\.twitter",
              r"@\w+", r"21st Century Wire"]
TITLE_SIGS = [r"- The New York Times$", r"- Breitbart$"]


def content(df):
    return (df.title + " " + df.title + " " + df.text).tolist()


def clf():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                                         max_features=200_000, dtype=np.float32),
                         LogisticRegression(C=10, max_iter=2000, solver="liblinear"))


def sig_matrix(df):
    cols = [df.text.str.contains(p, regex=True) for p in SIGNATURES] + \
           [df.title.str.contains(p, regex=True) for p in TITLE_SIGS]
    return np.column_stack(cols).astype(int)


def run(name, tr, te, store, model=None):
    m = model or clf().fit(content(tr), tr.label)
    p = m.predict_proba(content(te))[:, 1]
    store[name] = metrics(te.label.values, (p >= 0.5).astype(int), p)
    print(f"  {name:<58} acc={store[name]['accuracy']:.4f} macroF1={store[name]['macro_f1']:.4f}")
    return m


def main():
    rd = lambda n: pd.read_parquet(C.DATA_PROCESSED / f"{n}.parquet")
    raw_tr, raw_te = rd("raw_train"), rd("raw_test")
    dd_tr, dd_te = rd("dedup_train"), rd("dedup_test")
    cl_tr, cl_te = rd("clean_train"), rd("clean_test")
    suffixes = set(json.loads((C.MODELS / "title_suffixes.json").read_text()))

    out = {}
    norm = lambda s: s.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    overlap = norm(raw_te.text).isin(set(norm(raw_tr.text))).mean()
    out["naive_split_test_items_also_in_train_pct"] = round(float(overlap * 100), 2)
    print(f"  naive split: {overlap*100:.1f}% of test bodies also appear in train")

    res = {}
    run("A. Naive (raw, random split)", raw_tr, raw_te, res)
    mB = run("B. De-duplicated, signatures kept", dd_tr, dd_te, res)
    prx = publisher_regex(suffixes)
    dd_te_strip = dd_te.assign(title=dd_te.title.map(lambda t: strip_title_artifacts(t, suffixes)),
                               text=dd_te.text.map(lambda t: strip_body_artifacts(t, prx)))
    run("B*. Shortcut probe: model B on signature-stripped test", None, dd_te_strip, res, model=mB)
    run("C. Ours: de-duplicated + signatures stripped", cl_tr, cl_te, res)

    tree = DecisionTreeClassifier(max_depth=6, random_state=C.SEED).fit(sig_matrix(dd_tr), dd_tr.label)
    pt = tree.predict_proba(sig_matrix(dd_te))[:, 1]
    res["Signature-only classifier (10 regex flags, no content)"] = metrics(dd_te.label.values,
                                                                           (pt >= .5).astype(int), pt)
    print(f"  {'Signature-only classifier':<58} acc={res['Signature-only classifier (10 regex flags, no content)']['accuracy']:.4f}")
    out["results"] = res

    # out-of-domain consequence: headline models with vs without signatures -> FakeNewsNet
    fnn = rd("fnn_test")
    ood = {}
    for name, tr in (("headline model trained WITH signatures", dd_tr), ("headline model trained on CLEAN data", cl_tr)):
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(C=4, max_iter=2000)).fit(tr.title, tr.label)
        p = m.predict_proba(fnn.title)[:, 1]
        ood[name] = metrics(fnn.label.values, (p >= .5).astype(int), p)
        print(f"  OOD FakeNewsNet | {name:<40} macroF1={ood[name]['macro_f1']:.4f} AUC={ood[name]['roc_auc']:.4f}")
    out["out_of_domain_fakenewsnet"] = ood
    dump_json(out, C.RESULTS / "leakage_study.json")

    t = pd.DataFrame(res).T[["accuracy", "macro_f1", "f1_fake", "roc_auc"]]
    (C.RESULTS / "leakage_study.md").write_text(t.to_markdown(floatfmt=".4f"))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = list(res)
    ax.barh(names[::-1], [res[n]["accuracy"] for n in names[::-1]],
            color=["#27ae60" if n.startswith("C.") else "#c0392b" if "Signature" in n else "#95a5a6"
                   for n in names[::-1]])
    for i, n in enumerate(names[::-1]):
        ax.text(res[n]["accuracy"] + .002, i, f"{res[n]['accuracy']:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("Accuracy")
    ax.set_title("WELFake: accuracy explained by leakage and publisher shortcuts", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "leakage_study.png", dpi=160)


if __name__ == "__main__":
    main()
