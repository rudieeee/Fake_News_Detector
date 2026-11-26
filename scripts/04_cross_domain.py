"""Step 4 - cross-domain generalisation: train on WELFake headlines, test on FakeNewsNet headlines.

FakeNewsNet (PolitiFact + GossipCop) comes from different publishers, years and topics
(celebrity gossip vs. US politics), so it measures whether a model learned transferable
cues of fabrication rather than corpus-specific vocabulary. Titles overlapping WELFake were removed.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from _common import C, dump_json, load_split
from fnd.evaluation import metrics, to_table
from fnd.features import HybridFeatureBuilder, style_matrix
from fnd.models import baselines, lase_fnd, scores

POLITICS = (r"\b(?:trump|obama|clinton|hillary|biden|sanders|president|senate|senator|congress|election|vote|voter|"
            r"democrat|republican|gop|white house|governor|campaign|immigra|tax|healthcare|obamacare|"
            r"supreme court|fbi|cia|russia|isis|muslim|refugee|gun|police|government|politic|pence|mccain|"
            r"pelosi|ryan)")


def main():
    tr, _ = load_split("train")
    te, _ = load_split("test")
    fnn = pd.read_parquet(C.DATA_PROCESSED / "fnn_test.parquet")
    pol_mask = fnn.title.str.contains(POLITICS, case=False, regex=True).values
    print(f"  FakeNewsNet rows={len(fnn)}  political-keyword subset={pol_mask.sum()} (fake={fnn.label[pol_mask].mean():.2f})")
    blank = lambda d: [""] * len(d)
    S = {k: style_matrix(d.title, blank(d)) for k, d in (("tr", tr), ("te", te), ("fnn", fnn))}

    fb = HybridFeatureBuilder(title_only=True, max_word_features=100_000).fit(tr.title, blank(tr), S["tr"])
    X = {k: fb.transform(d.title, blank(d), S[k]) for k, d in (("tr", tr), ("te", te), ("fnn", fnn))}

    models = {k: v for k, v in baselines(fb.blocks_).items() if "RandomForest" not in k}
    models["LASE-FND (headline variant)"] = lase_fnd(fb.blocks_)
    in_dom, ood, pol = {}, {}, {}
    for name, m in models.items():
        m.fit(X["tr"], tr.label)
        s = scores(m, X["te"])
        in_dom[name] = metrics(te.label.values, m.predict(X["te"]), s)
        s, p = scores(m, X["fnn"]), m.predict(X["fnn"])
        y = fnn.label.values
        ood[name] = metrics(y, p, s)
        pol[name] = metrics(y[pol_mask], p[pol_mask], s[pol_mask])
        print(f"  {name:<38} in-domain macroF1={in_dom[name]['macro_f1']:.4f} | FNN AUC={ood[name]['roc_auc']:.4f}"
              f" | FNN-politics AUC={pol[name]['roc_auc']:.4f} macroF1={pol[name]['macro_f1']:.4f}")

    cols = ("macro_f1", "balanced_acc", "roc_auc", "pr_auc", "mcc")
    t = pd.concat({"WELFake test (in-domain)": to_table(in_dom, cols),
                   "FakeNewsNet all (out-of-domain)": to_table(ood, cols),
                   "FakeNewsNet politics subset": to_table(pol, cols)}, axis=1)
    t.to_csv(C.RESULTS / "cross_domain.csv")
    (C.RESULTS / "cross_domain.md").write_text(t.to_markdown(floatfmt=".4f"))
    dump_json({"in_domain": in_dom, "out_of_domain": ood, "out_of_domain_politics": pol,
               "politics_subset_rows": int(pol_mask.sum()), "politics_regex": POLITICS, "fnn_rows": len(fnn),
               "fnn_fake_ratio": round(float(fnn.label.mean()), 4)}, C.RESULTS / "cross_domain.json")

    fig, ax = plt.subplots(figsize=(9, 5))
    names = list(models)
    x = range(len(names))
    ax.bar([i - .27 for i in x], [in_dom[n]["roc_auc"] for n in names], .27, label="WELFake test (in-domain)",
           color="#2980b9")
    ax.bar(list(x), [pol[n]["roc_auc"] for n in names], .27, label="FakeNewsNet politics subset", color="#16a085")
    ax.bar([i + .27 for i in x], [ood[n]["roc_auc"] for n in names], .27, label="FakeNewsNet all (mostly celebrity)",
           color="#e67e22")
    ax.set_xticks(list(x), [n.replace(" (", "\n(") for n in names], fontsize=7)
    ax.set_ylim(.4, 1)
    ax.axhline(.5, ls="--", c="grey", lw=.8)
    ax.set_ylabel("ROC-AUC (headline-only models)")
    ax.set_title("Generalisation gap: in-domain vs cross-domain")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "cross_domain.png", dpi=160)


if __name__ == "__main__":
    main()
