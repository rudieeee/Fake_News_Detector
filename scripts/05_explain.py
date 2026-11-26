"""Step 5 - explainability: global term importance, style-feature importance, class profiles."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

from _common import C, dump_json, load_split
from fnd.detector import FakeNewsDetector
from fnd.features import STYLE_FEATURES


def main():
    det = FakeNewsDetector.load()
    te, st_te = load_split("test")
    tr, st_tr = load_split("train")
    est = dict(det.model.named_estimators_)

    # 1. global lexical evidence from the word-level LR
    coef = est["lr_word"].named_steps["m"].coef_[0]
    vocab = det.builder.word_.get_feature_names_out()
    order = np.argsort(coef)
    top_fake = [(vocab[i], round(float(coef[i]), 3)) for i in order[::-1][:25]]
    top_real = [(vocab[i], round(float(coef[i]), 3)) for i in order[:25]]

    fig, ax = plt.subplots(1, 2, figsize=(11, 6))
    for a, items, col, title in ((ax[0], top_fake, "#c0392b", "Terms pushing towards FAKE"),
                                 (ax[1], top_real, "#2471a3", "Terms pushing towards REAL")):
        w, v = zip(*items[:20])
        a.barh(w[::-1], np.abs(v[::-1]), color=col)
        a.set_title(title)
        a.set_xlabel("|LR coefficient|")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "top_terms.png", dpi=160)

    # 2. permutation importance of style features (HGB style learner)
    hgb = est["hgb_style"]
    a, b = det.builder.blocks_["style"]
    Xs = det.builder.scaler_.transform(st_te.values)
    sub = np.random.default_rng(C.SEED).choice(len(te), size=min(4000, len(te)), replace=False)
    pi = permutation_importance(hgb.named_steps["m"], Xs[sub], te.label.values[sub], n_repeats=5,
                                random_state=C.SEED, scoring="roc_auc", n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=STYLE_FEATURES).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 7))
    imp[::-1].plot.barh(ax=ax, color="#8e44ad")
    ax.set_xlabel("Mean drop in ROC-AUC when permuted")
    ax.set_title("Style feature importance (HGB style learner)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "style_importance.png", dpi=160)

    # 3. class profiles of the most important style cues
    top6 = list(imp.index[:6])
    d = st_tr[top6].assign(label=np.where(tr.label == 1, "Fake", "Real"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for f, axx in zip(top6, axes.ravel()):
        lo, hi = d[f].quantile([.01, .99])
        sns.boxplot(data=d[(d[f] >= lo) & (d[f] <= hi)], x="label", y=f, hue="label", ax=axx,
                    palette={"Fake": "#e74c3c", "Real": "#3498db"}, showfliers=False, legend=False)
        axx.set_xlabel("")
    fig.suptitle("Distribution of top style cues by class (train set)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "style_profiles.png", dpi=160)

    stats = st_tr.assign(label=tr.label.values).groupby("label")[STYLE_FEATURES].median().T
    stats.columns = ["real_median", "fake_median"]
    stats["permutation_importance_auc"] = imp.reindex(stats.index).round(4)
    stats.sort_values("permutation_importance_auc", ascending=False).to_csv(C.RESULTS / "style_feature_stats.csv")

    dump_json({"top_fake_terms": top_fake, "top_real_terms": top_real,
               "style_importance": imp.round(4).to_dict(),
               "meta_learner_weights": dict(zip([n for n, _ in det.model.estimators],
                                                det.model.final_estimator_.coef_[0].round(3).tolist()))},
              C.RESULTS / "explanations.json")

    # 4. a worked local explanation
    row = te[te.label == 1].iloc[0]
    ex = det.explain(row.title, row.text)
    ex.pop("style")
    dump_json({"title": row.title, **ex}, C.RESULTS / "example_explanation.json")


if __name__ == "__main__":
    main()
