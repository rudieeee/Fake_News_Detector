"""Step 6 - robustness: stratified 5-fold cross-validation (train+val pool), mean +/- std.
Feature builder is re-fitted inside every fold, so no fold ever sees held-out vocabulary/statistics.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from _common import C, dump_json, load_split
from fnd.evaluation import metrics
from fnd.features import HybridFeatureBuilder
from fnd.models import baselines, lase_fnd, scores


def main():
    parts = [load_split(n) for n in ("train", "val")]
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    st = pd.concat([p[1] for p in parts], ignore_index=True)
    y = df.label.values
    keep = ["LogReg (TF-IDF)", "PassiveAggressive (TF-IDF)", "HGB (style only)", "LinearSVM (TF-IDF + style, concat)"]
    rows = {k: [] for k in keep + ["LASE-FND"]}
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(df, y)):
        fb = HybridFeatureBuilder().fit(df.title.iloc[a], df.text.iloc[a], st.iloc[a])
        Xa = fb.transform(df.title.iloc[a], df.text.iloc[a], st.iloc[a])
        Xb = fb.transform(df.title.iloc[b], df.text.iloc[b], st.iloc[b])
        models = {k: v for k, v in baselines(fb.blocks_).items() if k in keep}
        models["LASE-FND"] = lase_fnd(fb.blocks_)
        for name, m in models.items():
            m.fit(Xa, y[a])
            rows[name].append(metrics(y[b], m.predict(Xb), scores(m, Xb)))
        print(f"  fold {fold+1}: " + "  ".join(f"{k.split(' ')[0]}={v[-1]['macro_f1']:.4f}" for k, v in rows.items()))
    summary = {}
    for name, ms in rows.items():
        d = pd.DataFrame(ms)
        summary[name] = {c: f"{d[c].mean():.4f} ± {d[c].std():.4f}" for c in ("accuracy", "macro_f1", "roc_auc", "mcc")}
    t = pd.DataFrame(summary).T
    print(t.to_string())
    (C.RESULTS / "cross_validation.md").write_text(t.to_markdown())
    dump_json({"summary": summary, "folds": rows}, C.RESULTS / "cross_validation.json")


if __name__ == "__main__":
    main()
