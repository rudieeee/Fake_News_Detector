# LASE-FND: Leakage-Aware Stylometric Ensemble for Fake News Detection

A machine-learning fake-news detector built to research-paper standards. It is trained on **WELFake** (72,134 articles, published in
*IEEE Transactions on Computational Social Systems*, an SCIE journal) and tested out-of-domain on **FakeNewsNet** (*Big Data*, SCIE).

| Requirement from the project brief | Where it is covered |
|---|---|
| **SCI-indexed journals** | [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md): 20 SCI/SCIE journal papers, every DOI checked against Crossref |
| **Google Scholar** | the same file: a Google Scholar link for each paper, the search protocol, and a research-gap matrix |
| **Novelty** | [docs/NOVELTY.md](docs/NOVELTY.md): 5 contributions, supporting numbers, honest limitations |
| Full write-up | [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md): paper-style report (abstract → conclusion) |

## Key results (held-out test set, 9,341 articles)

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| Multinomial NB (TF-IDF) | 87.77% | 0.8770 | 0.9469 |
| Logistic Regression (TF-IDF) | 95.06% | 0.9502 | 0.9895 |
| Passive-Aggressive (TF-IDF) | 95.44% | 0.9539 | 0.9911 |
| HistGradientBoosting (32 style features only) | 95.15% | 0.9510 | 0.9900 |
| Linear SVM (TF-IDF + style, concatenated) | 97.55% | 0.9752 | 0.9968 |
| **LASE-FND (proposed)** | **97.60%** | **0.9758** | **0.9972** |

5-fold cross-validation, LASE-FND: **97.80 ± 0.18%** accuracy. McNemar test against every classical baseline: p < 10⁻²⁶.

**What the leakage audit found** ([figure](results/figures/leakage_study.png)):
- The WELFake documentation says `0 = fake, 1 = real`, but the data shows the opposite. Label 1 contains 0.04% Reuters datelines; label 0 contains 60.7%.
- In a naive random split, **17.2% of test articles also appear in the training set**.
- A classifier that **never reads the article**, using only 10 publisher-signature flags, still scores **92.0%**.

## Project structure

```
fnd/                    core package
  config.py             paths, seeds, dataset URLs
  data.py               download, audit, leakage-aware cleaning, splits
  features.py           32 style features + hybrid TF-IDF feature builder
  models.py             baselines + LASE-FND stacking ensemble
  evaluation.py         metrics, McNemar test, bootstrap confidence intervals
  detector.py           inference wrapper with 3-level explanations
scripts/
  01_prepare_data.py    download → audit → clean → split → cache style features
  02_train_evaluate.py  baselines, LASE-FND, ablation, significance, save model
  03_leakage_study.py   how much accuracy is leakage or shortcut
  04_cross_domain.py    WELFake → FakeNewsNet generalisation
  05_explain.py         global explanations and figures
  06_cross_validation.py  5-fold CV
app.py                  Streamlit demo
results/                all metrics (json/csv/md) and figures/
docs/                   literature review, novelty, full report
tests/                  smoke tests
```

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

./run_all.sh                 # downloads data and reproduces every number (~25 min on a laptop CPU)
streamlit run app.py         # interactive demo at http://localhost:8501
python -m pytest -q tests    # smoke tests
```

To use the model from Python:

```python
from fnd.detector import FakeNewsDetector
det = FakeNewsDetector.load()
r = det.explain("BREAKING: You won't BELIEVE what he just did [VIDEO]", "article text ...")
print(r["label"], r["p_fake"], r["fake_evidence"][:5], r["learner_contributions"])
```

## Datasets

| Dataset | Role | Size used | Source |
|---|---|---|---|
| WELFake (Verma et al., 2021) | train / val / test | 62,272 articles after cleaning (from 72,134) | [Zenodo 10.5281/zenodo.4561253](https://doi.org/10.5281/zenodo.4561253) |
| FakeNewsNet (Shu et al., 2020) | out-of-domain test (headlines) | 21,325 headlines; titles overlapping WELFake removed | [HF mirror](https://huggingface.co/datasets/rickstello/FakeNewsNet) |

Raw data is downloaded automatically and is not committed (see `.gitignore`).
