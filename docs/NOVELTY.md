# Novelty of this project: LASE-FND

**LASE-FND = Leakage-Aware Stylometric Ensemble for Fake News Detection**

## One-paragraph novelty statement (for the abstract or viva)

> Most fake-news detectors report 97–99% accuracy on benchmark corpora built by merging a few publishers' articles.
> We show that a large part of that accuracy comes from **who published an article, not what it says**. On WELFake,
> a classifier that never reads the article and sees only 10 publisher-signature flags (Reuters datelines,
> "- The New York Times" suffixes, "Featured image via" credits, URLs) reaches **92.0% accuracy**. In a naive random split,
> **17.2% of test articles also occur in the training set**. We propose a **leakage-aware evaluation protocol** and
> **LASE-FND**, a stacked ensemble in which each base learner specialises on a different *view* of the article: lexical content,
> headline orthography, and 32 theory-grounded *writing-style* cues, including a new headline-body consistency cue. A meta-learner
> learns how much to trust each view. On the cleaned corpus LASE-FND reaches **97.60% accuracy / 0.997 ROC-AUC** (5-fold CV: 97.80 ± 0.18%).
> The standard TF-IDF + Logistic Regression baseline reaches 95.06%, so LASE-FND removes about half of its errors (p < 10⁻²⁶ against every classical baseline, McNemar).
> In cross-domain tests on FakeNewsNet, adding the style view raises ROC-AUC from ~0.51 to ~0.60, and to 0.67 on political headlines.
> Every prediction is explained at three levels: view, word and style profile.

## The five contributions

| # | Contribution | Why it is new | Evidence in this repo |
|---|---|---|---|
| **C1** | **Data audit and leakage-aware protocol for WELFake**: label-inversion check, de-duplication, label-conflict removal, publisher-signature stripping | Prior WELFake/ISOT studies use random splits on raw text. We found (a) the documented label meaning (0 = fake) is the *reverse* of the data, (b) 17.2% train–test overlap, (c) signatures alone give 92% accuracy | `results/data_audit.json`, `results/leakage_study.json`, `figures/leakage_study.png` |
| **C2** | **View-specialised stacking** (content LR, headline char-SVM, Complement NB, style gradient-boosting, combined by an LR meta-learner on out-of-fold scores) | Existing stacking or voting ensembles (Jiang 2021; Kaur 2020; Hakak 2021) give every learner the *same* features. Here diversity comes from different information, not only different algorithms | `fnd/models.py`, ablation in `results/main_results.md` |
| **C3** | **32 interpretable style cues**, including **headline-body consistency** (lexical overlap between the headline and the article) | Grounded in deception and credibility theory (Zhou & Zafarani 2020; Vosoughi 2018); the consistency cue targets misleading headlines | `fnd/features.py`, `figures/style_importance.png` |
| **C4** | **Cross-domain evaluation**: WELFake → FakeNewsNet, with overlapping titles removed | Shows *which view transfers*. Lexical models fall to chance (AUC ≈ 0.51); adding the style view gives the largest out-of-domain gain | `results/cross_domain.md`, `figures/cross_domain.png` |
| **C5** | **Three-level explainability plus statistical rigour**: per-prediction view contributions, token evidence and style profile; McNemar tests, bootstrap CIs, 5-fold CV | Deep detectors (FakeBERT, FNDNet) are black boxes and rarely report significance tests | `fnd/detector.py`, `app.py`, `results/significance.json`, `results/cross_validation.md` |

## Results that support the novelty (all from held-out data)

| Finding | Number |
|---|---|
| Accuracy of a classifier that *never reads the article* (10 signature flags) | **92.0%** |
| Naive random split: test articles also present in train | **17.2%** |
| TF-IDF+LR accuracy, naive protocol vs. our protocol | 97.54% → **95.06%** (the inflation) |
| Signature-trained model when signatures are removed (shortcut probe) | 97.18% → **94.01%** |
| **LASE-FND on the clean test set** | **97.60% acc, 0.9758 macro-F1, 0.9972 AUC** |
| 5-fold cross-validation, LASE-FND | **97.80 ± 0.18%** acc, 0.9975 ± 0.0003 AUC |
| Removing the style learner (ablation) | 97.60% → 96.81% |
| Out-of-domain AUC on FakeNewsNet, TF-IDF LR vs. LASE-FND (headline variant) | 0.517 → **0.596** |

## Honest limitations (say these before the examiner does)

* LASE-FND's improvement over the **strong hybrid baseline we built ourselves** (a linear SVM on the concatenated TF-IDF + style
  features) is small and **not statistically significant**. That baseline already uses our style features (C3), so the main gain comes from
  the *style view*, and stacking adds interpretability (per-view contributions) more than accuracy.
* Cross-domain performance stays modest (AUC ≈ 0.6). FakeNewsNet is mostly celebrity gossip, while WELFake is mostly US politics.
  This is a known open problem, and we report it rather than hide it.
* Signature stripping uses hand-written patterns, so some site boilerplate may remain (e.g. "via" is still a strong fake-news term).
* The labels describe an article's *source* reliability as assigned by the dataset creators, not the truth of each claim.
* The FakeNewsNet "politics subset" is selected with keywords, as an approximation of PolitiFact.

## Possible extensions (future work)

1. Replace the word-content learner with a fine-tuned DistilBERT/RoBERTa learner and keep the style view; test whether stacking still helps.
2. Leave-one-publisher-out evaluation, if publisher metadata can be recovered.
3. Domain-adversarial training to remove topic signal and keep only style signal.
4. Multilingual version (e.g. Hindi fake news) using the language-independent style cues.
