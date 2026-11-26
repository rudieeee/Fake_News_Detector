"""Step 2 - train baselines + LASE-FND, ablation study, significance tests, save final model.

Protocol: fit on clean_train, use clean_val for model selection reporting, report on clean_test
(held out, never touched during development).
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from _common import C, dump_json, load_split
from fnd.detector import build_detector
from fnd.evaluation import bootstrap_ci, mcnemar, metrics, to_table
from fnd.features import HybridFeatureBuilder
from fnd.models import baselines, lase_fnd, scores


def fit_eval(name, model, Xtr, ytr, Xev, yev, store):
    t = time.time()
    model.fit(Xtr, ytr)
    pred = model.predict(Xev)
    s = scores(model, Xev)
    m = metrics(yev, pred, s)
    m["train_seconds"] = round(time.time() - t, 1)
    store[name] = {"model": model, "pred": pred, "score": s, "metrics": m}
    print(f"  {name:<40} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} AUC={m.get('roc_auc', 0):.4f} "
          f"({m['train_seconds']}s)")
    return model


def main():
    tr, st_tr = load_split("train")
    va, st_va = load_split("val")
    te, st_te = load_split("test")

    print("[features] fitting hybrid feature builder on train ...")
    fb = HybridFeatureBuilder().fit(tr.title, tr.text, st_tr)
    Xtr, Xva, Xte = (fb.transform(d.title, d.text, s) for d, s in ((tr, st_tr), (va, st_va), (te, st_te)))
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values
    print(f"  X shape {Xtr.shape}, blocks {fb.blocks_}")

    results, val_results = {}, {}
    print("[baselines] (test set)")
    for name, model in baselines(fb.blocks_).items():
        fit_eval(name, model, Xtr, ytr, Xte, yte, results)

    print("[ablation] LASE-FND variants (test set)")
    variants = {
        "LASE-FND (full: word+char+NB+style)": ("word", "char", "nb", "style"),
        "  - without style learner": ("word", "char", "nb"),
        "  - without headline-char learner": ("word", "nb", "style"),
        "  - without NB learner": ("word", "char", "style"),
        "  - content only (word LR + style)": ("word", "style"),
    }
    for name, use in variants.items():
        fit_eval(name, lase_fnd(fb.blocks_, use), Xtr, ytr, Xte, yte, results)

    full_name = "LASE-FND (full: word+char+NB+style)"
    full = results[full_name]["model"]
    vm = metrics(yva, full.predict(Xva), scores(full, Xva))
    val_results[full_name] = vm

    # ------------------------------------------------------------------ tables
    table = to_table({k: v["metrics"] for k, v in results.items()})
    table["train_seconds"] = [v["metrics"]["train_seconds"] for v in results.values()]
    table.to_csv(C.RESULTS / "main_results.csv")
    (C.RESULTS / "main_results.md").write_text(table.to_markdown(floatfmt=".4f"))
    print(table.to_string())

    # ------------------------------------------------------------------ significance
    base_names = list(baselines(fb.blocks_).keys())
    best_base = max(base_names, key=lambda n: results[n]["metrics"]["macro_f1"])
    sig = {"best_baseline": best_base, "proposed": full_name,
           "proposed_macro_f1_95ci": bootstrap_ci(yte, results[full_name]["pred"]),
           "baseline_macro_f1_95ci": bootstrap_ci(yte, results[best_base]["pred"]),
           "mcnemar_vs_best_baseline": mcnemar(yte, results[full_name]["pred"], results[best_base]["pred"]),
           "mcnemar_vs_all_baselines": {n: mcnemar(yte, results[full_name]["pred"], results[n]["pred"])
                                        for n in base_names},
           "validation_metrics_proposed": vm,
           "meta_learner_weights": dict(zip([n for n, _ in full.estimators],
                                            full.final_estimator_.coef_[0].round(3).tolist()))}
    dump_json(sig, C.RESULTS / "significance.json")

    # ------------------------------------------------------------------ figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(yte, results[full_name]["pred"], display_labels=["Real", "Fake"],
                                            cmap="Blues", ax=ax[0], values_format="d", colorbar=False)
    ax[0].set_title("LASE-FND confusion matrix (WELFake clean test)")
    for n in [full_name, best_base, "HGB (style only)", "MultinomialNB (TF-IDF)"]:
        RocCurveDisplay.from_predictions(yte, results[n]["score"], name=n.strip(), ax=ax[1])
    ax[1].set_title("ROC curves (test)")
    ax[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "confusion_roc.png", dpi=160)

    fig, ax = plt.subplots(figsize=(8, 5))
    t = table.sort_values("macro_f1")
    ax.barh([i.strip() for i in t.index], t.macro_f1, color=["#c0392b" if "LASE" in i else "#7f8c8d" for i in t.index])
    ax.set_xlim(max(0.0, t.macro_f1.min() - 0.03), 1.0)
    ax.set_xlabel("Macro-F1 on held-out clean test set")
    for i, v in enumerate(t.macro_f1):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "model_comparison.png", dpi=160)

    # ------------------------------------------------------------------ save final model
    suffixes = set(json.loads((C.MODELS / "title_suffixes.json").read_text()))
    det = build_detector(fb, full, tr, st_tr, suffixes)
    det.save()
    print(f"[saved] {C.MODELS / 'lase_fnd.joblib'}")
    pd.DataFrame({"y": yte, "proposed": results[full_name]["pred"], "proposed_score": results[full_name]["score"],
                  "best_baseline": results[best_base]["pred"]}).to_csv(C.RESULTS / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
