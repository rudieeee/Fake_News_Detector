# LASE-FND: A Leakage-Aware Stylometric Ensemble for Explainable and Generalisable Fake News Detection

*Project report. Machine Learning.*

---

## Abstract

Automatic fake-news detectors routinely report 97–99% accuracy on public benchmarks. We show that on WELFake, a widely used
72k-article corpus, a large part of this accuracy is explained by **data leakage and publisher shortcuts**, not by
understanding the content. In a naive random split, 17.2% of test articles also appear in the training set. A classifier given only ten
publisher-signature flags, and never the article text, reaches 92.0% accuracy. We (i) propose a **leakage-aware protocol**
(label verification, de-duplication, label-conflict removal, publisher-signature stripping) and (ii) introduce **LASE-FND**, a stacked
ensemble whose base learners each specialise on a different *view* of the article: lexical content, headline orthography,
and 32 interpretable writing-style cues grounded in deception theory, including a headline-body consistency cue. A logistic
meta-learner trained on out-of-fold predictions learns how much to trust each view. On the cleaned corpus LASE-FND reaches
**97.60% accuracy, 0.9758 macro-F1 and 0.9972 ROC-AUC** (5-fold CV 97.80 ± 0.18%). The standard TF-IDF + Logistic Regression baseline
reaches 95.06%, so LASE-FND removes about half of its errors (McNemar p < 10⁻³⁵). In a cross-domain test on FakeNewsNet, adding the style view raises
ROC-AUC from 0.517 to 0.596 overall and from 0.616 to 0.667 on political headlines. Every prediction comes with explanations at
three levels: which view decided, which words decided, and how the article's style compares to typical real and fake news.

**Keywords:** fake news detection, stylometry, stacking ensemble, shortcut learning, data leakage, explainable AI, cross-domain generalisation

---

## 1. Introduction

False news spreads farther, faster and more broadly than true news (Vosoughi et al., 2018, *Science*), and manual
fact-checking cannot keep up with it. Machine-learning detectors trained on article text are a practical first filter, and
the literature reports very high accuracies: FakeBERT, FNDNet and stacking/voting ensembles exceed 97–99% on Kaggle-, ISOT- and
WELFake-style corpora (Kaliyar et al., 2020, 2021; Jiang et al., 2021; Verma et al., 2021).

These corpora are built by merging articles from a handful of publishers. All real news in ISOT comes from Reuters, while
fake articles come from a set of flagged websites. A classifier can therefore learn *who published the article*, for example the dateline
"WASHINGTON (Reuters) –", the suffix "– The New York Times" or the footer "Featured image via Getty", instead of learning
what makes news false. Geirhos et al. (2020, *Nature Machine Intelligence*) call this **shortcut learning**. Such models
collapse when deployed on text from other sources.

**Research questions.**
* **RQ1.** How much of the accuracy reported on WELFake comes from duplicates and publisher signatures?
* **RQ2.** Once those shortcuts are removed, does combining a *writing-style view* with the *content view* improve detection, and does a learned
  (stacked) combination beat simple concatenation?
* **RQ3.** Which view transfers to a different dataset (FakeNewsNet)?
* **RQ4.** Can the model explain its predictions in terms a human can check?

**Contributions** (detailed in [NOVELTY.md](NOVELTY.md)): C1, a leakage audit and protocol; C2, view-specialised stacking;
C3, 32 style cues including headline-body consistency; C4, cross-domain evaluation; C5, three-level explainability and
statistical testing.

## 2. Related work

See [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) for the full review (20 SCI/SCIE journal papers and 12 further references, all with DOIs
and Google Scholar links). In brief:

* **Content-based machine learning.** TF-IDF or n-gram features with classical classifiers (Ahmed et al., 2017), combined through voting (Kaur et al., 2020,
  *Soft Computing*), tree ensembles (Hakak et al., 2021, *FGCS*; Ahmad et al., 2020, *Complexity*) or stacking (Jiang et al., 2021,
  *IEEE Access*). Every base learner in these ensembles sees the same representation.
* **Deep models.** CNN (Kaliyar et al., 2020, *Cognitive Systems Research*), BERT+CNN (Kaliyar et al., 2021, *MTAP*) and transformers
  (Raza & Ding, 2022). Highly accurate but opaque, and rarely tested on other datasets.
* **Linguistic and style cues.** Choudhary & Arora (2021, *ESWA*), Verma et al. (2021, *IEEE TCSS*), Reis et al. (2019, *IEEE
  Intelligent Systems*) and Potthast et al. (2018, ACL), grounded in deception theory (Zhou & Zafarani, 2020, *ACM Computing Surveys*).
* **Generalisation and bias.** Pérez-Rosas et al. (2018) and Nasir et al. (2021) observe large cross-dataset drops; surveys
  (Zhou & Zafarani, 2020; Mridha et al., 2021, *IEEE Access*) list generalisation and explainability as open problems.

**Gap.** No prior study audits WELFake for publisher shortcuts, and existing ensembles combine algorithms rather than
complementary *views*. This project addresses both.

## 3. Data

### 3.1 Datasets
| | WELFake (Verma et al., 2021) | FakeNewsNet (Shu et al., 2020) |
|---|---|---|
| Content | title + full text | headlines (PolitiFact + GossipCop) |
| Size | 72,134 raw → **62,272 after cleaning** (27,928 fake / 34,344 real) | 23,196 raw → **21,325** (5,164 fake / 16,161 real) |
| Role | train 70% / val 15% / test 15% (stratified, seed 42) | out-of-domain test only |

### 3.2 Data audit (RQ1), from `results/data_audit.json`
1. **Label inversion.** The documentation says `0 = fake, 1 = real`. However, 60.7% of label-0 articles carry a Reuters dateline, against 0.04% of label-1 articles.
   Label 1 is therefore *fake*, and we remap the labels accordingly.
2. **Duplicates.** 9,415 rows repeat another row's text, and 783 rows have an empty body. In a naive random split, 17.2% of test bodies occur in the training set.
3. **Publisher signatures.** The following markers separate the classes almost perfectly: Reuters datelines (real 60.7% vs fake 0.04%),
   "Featured image" credits (fake 20.0% vs real 0%), Getty credits, URLs and pic.twitter links (fake only), the title suffix "– The New York Times"
   (6,223 real, 0 fake), "– Breitbart" (labelled real), and author-bio footers.

### 3.3 Leakage-aware cleaning (`fnd/data.py`)
1. Drop empty or near-empty bodies (fewer than 20 characters).
2. Strip publisher signatures with regular expressions: datelines, image credits, URLs, Twitter embeds and handles, author bios, "READ MORE" link farms.
3. Detect publisher title suffixes *without using labels* (any trailing "– X" seen at least 5 times). Remove them from titles, and remove publisher
   names from bodies, except ordinary words such as "source" or "report".
4. Remove exact duplicates on a normalised key, then duplicate bodies, and discard texts that appear with both labels.
5. For FakeNewsNet, remove every headline that also appears in WELFake (cross-dataset contamination).

## 4. Method: LASE-FND

### 4.1 Three views of an article
| View | Representation | Size |
|---|---|---|
| Content | word 1–2-gram TF-IDF over (title ×2 + body), sublinear tf, min_df 3 | 200,000 |
| Headline orthography | character 2–5-gram TF-IDF over the title | 50,000 |
| Writing style | 32 dense cues (Table 1), standardised | 32 |

**Table 1. Style cues** (`fnd/features.py`)
| Group | Cues | Theoretical motivation |
|---|---|---|
| Complexity | log length, word length, sentence length, type-token ratio, long-word ratio, Flesch readability, digit ratio | fabricated text is simpler and more repetitive (Horne & Adali, 2017) |
| Sensationalism | ALL-CAPS ratio, ! and ? per 100 words, clickbait, superlative and swear lexicons | attention-seeking style (Potthast et al., 2018) |
| Journalistic practice | quotations per 100 words, attribution verbs ("said", "according to"), hedges | real reporting attributes its sources |
| Pronouns | 1st- and 2nd-person ratios | opinionated, conversational tone |
| Affect | VADER compound, positive and negative for body and headline | false news is more emotional (Vosoughi et al., 2018) |
| Headline | length, caps-character ratio, !, ?, brackets ("[VIDEO]"), numbers, clickbait ratio | clickbait headlines |
| **Consistency (new)** | **headline-body lexical overlap**: share of headline content words that appear in the body | misleading headlines diverge from their articles |

### 4.2 Stacked generalisation (`fnd/models.py`)
Level-0 learners, each restricted to its own view:
* **LR_word**: Logistic Regression (C = 10) on the content view
* **SVM_char**: Linear SVM (C = 0.3) on the headline-orthography view
* **CNB_word**: Complement Naive Bayes on the content view (a generative learner with a different bias)
* **HGB_style**: Histogram Gradient Boosting (400 iterations) on the style view, which captures non-linear interactions between cues

Level-1 learner: Logistic Regression trained on **5-fold out-of-fold** level-0 scores (Wolpert, 1992), so that it never sees
scores computed on data a base learner was trained on. Its weights show how much each view is trusted:
LR_word **+7.40**, HGB_style **+3.84**, SVM_char **+1.89**, CNB_word −2.03. CNB acts as a calibration correction.

### 4.3 Explainability (`fnd/detector.py`)
For each article we report (a) each view's contribution to the meta-decision (meta-weight × base score),
(b) the words with the largest contribution to the content learner (tf-idf × coefficient), and (c) the article's style profile against
the median real and median fake training article. Global explanations use LR coefficients and permutation importance.

## 5. Experimental setup
* Split: stratified 70/15/15 with seed 42. Feature builders are fitted on the training split only; the test split was used only for final reporting.
* Metrics: accuracy, precision, recall and F1 for the fake class, macro-F1, MCC, ROC-AUC and PR-AUC. Macro-F1 and AUC are preferred on the imbalanced FakeNewsNet set.
* Significance: McNemar's test with continuity correction (Dietterich, 1998); 1,000-sample bootstrap 95% CI for macro-F1; 5-fold
  stratified CV with the feature builder re-fitted inside each fold.
* Hardware: laptop CPU. Training LASE-FND takes about 20 s once features are built; the whole pipeline takes about 25 min.

## 6. Results

### 6.1 RQ1: leakage and shortcuts (`results/leakage_study.md`)
| Protocol (same TF-IDF + LR model) | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| A. Naive: raw data, random split | 0.9754 | 0.9754 | 0.9969 |
| B. De-duplicated, signatures kept | 0.9718 | 0.9715 | 0.9965 |
| B\*. Model B tested on the same articles with signatures stripped | **0.9401** | 0.9397 | 0.9870 |
| C. **Ours**: de-duplicated, signatures stripped | 0.9506 | 0.9502 | 0.9895 |
| Signature flags only (never reads the article) | **0.9198** | 0.9198 | 0.9563 |

![leakage](../results/figures/leakage_study.png)

The naive protocol overstates accuracy by about 2.5 points. Most of WELFake's separability (92%) can be obtained from publisher
signatures alone. A model trained with signatures loses 3.2 points when they are removed (B → B\*), which shows it relied on them.
A headline model trained *with* signatures scores a macro-F1 of only 0.344 on FakeNewsNet, against 0.469 when trained on clean data.

### 6.2 RQ2: main comparison and ablation (`results/main_results.md`)
| Model | Acc | Macro-F1 | F1 (fake) | MCC | AUC |
|---|---|---|---|---|---|
| Multinomial NB (TF-IDF) | 0.8777 | 0.8770 | 0.8671 | 0.7548 | 0.9469 |
| Logistic Regression (TF-IDF) | 0.9506 | 0.9502 | 0.9453 | 0.9004 | 0.9895 |
| Linear SVM (TF-IDF) | 0.9517 | 0.9513 | 0.9466 | 0.9026 | 0.9902 |
| Passive-Aggressive (TF-IDF) | 0.9544 | 0.9539 | 0.9493 | 0.9079 | 0.9911 |
| Random Forest (style only) | 0.9480 | 0.9474 | 0.9419 | 0.8948 | 0.9882 |
| HGB (style only) | 0.9515 | 0.9510 | 0.9459 | 0.9020 | 0.9900 |
| Linear SVM (TF-IDF + style, concatenated) | 0.9755 | 0.9752 | 0.9726 | 0.9504 | 0.9968 |
| **LASE-FND** | **0.9760** | **0.9758** | **0.9733** | **0.9516** | **0.9972** |
| ablation: without style learner | 0.9681 | 0.9678 | 0.9645 | 0.9355 | 0.9954 |
| ablation: without headline-char learner | 0.9716 | 0.9714 | 0.9685 | 0.9427 | 0.9960 |
| ablation: without NB learner | 0.9744 | 0.9741 | 0.9715 | 0.9483 | 0.9971 |
| ablation: content + style only | 0.9707 | 0.9704 | 0.9675 | 0.9408 | 0.9960 |

**5-fold cross-validation** (`results/cross_validation.md`): LASE-FND 0.9780 ± 0.0018; concatenated SVM 0.9773 ± 0.0024;
Passive-Aggressive 0.9582 ± 0.0020; LR 0.9536 ± 0.0018; HGB-style 0.9484 ± 0.0022.

**Significance** (`results/significance.json`): LASE-FND beats every classical baseline (McNemar p from 10⁻¹⁶⁴ to 10⁻²⁶). Its
macro-F1 95% CI is [0.9727, 0.9788]. Against the concatenated SVM, which already uses our style features, the difference is **not significant**
(p = 0.77).

![comparison](../results/figures/model_comparison.png)
![confusion](../results/figures/confusion_roc.png)

**Interpretation.** Style alone (95.1%) is as strong as TF-IDF content alone (95.1%), and the two views are complementary: combining them
removes about half the errors. The style view is the most valuable component, since removing it costs 0.8 points, more than any other learner.
Stacking matches the best concatenation and adds per-view interpretability. Its accuracy advantage over the strongest hybrid baseline
is within noise.

### 6.3 RQ3: cross-domain generalisation (`results/cross_domain.md`)
Headline-only models are trained on WELFake and tested on FakeNewsNet (21,325 headlines; politics-keyword subset n = 1,387).

| Model | In-domain AUC | FakeNewsNet AUC | FNN politics AUC | FNN politics macro-F1 |
|---|---|---|---|---|
| Multinomial NB | 0.925 | 0.510 | 0.609 | 0.534 |
| Logistic Regression | 0.938 | 0.517 | 0.616 | 0.582 |
| Passive-Aggressive | 0.922 | 0.519 | 0.623 | 0.595 |
| HGB (style only) | 0.927 | 0.538 | 0.605 | 0.570 |
| SVM (TF-IDF + style) | 0.978 | **0.600** | **0.668** | 0.628 |
| **LASE-FND (headline)** | **0.978** | 0.596 | 0.667 | **0.630** |

![cross](../results/figures/cross_domain.png)

All models lose a lot of accuracy out of domain, because FakeNewsNet is mostly celebrity gossip. Lexical models fall to chance (AUC ≈ 0.51), while
models that include the style and orthography views keep a clear signal (0.60 overall, 0.67 on politics). **Style transfers better than
vocabulary**, which supports the design choice behind RQ2.

### 6.4 RQ4: explanations (`results/explanations.json`, `figures/`)
* **Top real-news terms:** *said, said on, president donald, on thursday/wednesday/friday, mr, ms, percent*. These mark wire-style attribution and dates.
* **Top fake-news terms:** *via, video, breaking, watch, just, this, hillary, below, source*. These mark clickbait and calls to action.
* **Most important style cues** (permutation importance, ΔAUC): headline capital-letter ratio (median 0.25 for fake vs 0.08 for real),
  quotations per 100 words, average sentence length, attribution ratio, **headline-body consistency** (0.64 vs 0.71) and clickbait ratio.

![terms](../results/figures/top_terms.png)
![style](../results/figures/style_importance.png)

## 7. Discussion and limitations
* **Accuracy is not the whole story.** Our "lower" 97.6% on a clean split is more trustworthy than a 99% figure on a leaky split.
* **Stacking versus concatenation.** The gain over a strong concatenation baseline is not significant. The key ingredient is the style view; stacking
  mainly contributes interpretability.
* **Residual artifacts.** Signature removal relies on hand-written patterns. Some artifacts remain: for example, 62% of fake bodies contain no apostrophe at all, against 33% of real ones,
  which suggests that one source corpus stripped punctuation during scraping. The quotation-based cue may therefore partly reflect corpus
  preprocessing rather than writing style. A robustness study that normalises punctuation is listed as future work.
* **Label semantics.** Labels describe source reliability as assigned by the dataset creators, not fact-checked individual claims.
* **Cross-domain.** Out-of-domain AUC of about 0.6 is far from deployable. The FakeNewsNet politics subset is selected by keywords, so it only approximates PolitiFact.

## 8. Conclusion and future work
We showed that the WELFake benchmark is heavily affected by duplicates and publisher shortcuts, proposed a leakage-aware protocol, and
introduced LASE-FND. This view-specialised stacking ensemble reaches 97.6% accuracy on clean data, halves the error of standard
baselines, generalises better across domains thanks to its style view, and explains each prediction. Future work: (1) a transformer content
learner (DistilBERT/RoBERTa) inside the same stacking framework; (2) leave-one-publisher-out evaluation; (3) domain-adversarial
training to remove topic signal; (4) multilingual (e.g. Hindi) style cues.

## References
The full list, with DOIs, Google Scholar links and SCI/SCIE status, is in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md). The references cited in this report are:
Ahmad et al. (2020) *Complexity*; Ahmed et al. (2017) LNCS; Choudhary & Arora (2021) *ESWA*; Dietterich (1998) *Neural Computation*;
Geirhos et al. (2020) *Nature Machine Intelligence*; Hakak et al. (2021) *FGCS*; Horne & Adali (2017) ICWSM workshop; Jiang et al. (2021) *IEEE Access*;
Kaliyar et al. (2020) *Cognitive Systems Research*; Kaliyar et al. (2021) *MTAP*; Kaur et al. (2020) *Soft Computing*; Mridha et al. (2021)
*IEEE Access*; Nasir et al. (2021) *IJIM Data Insights*; Pérez-Rosas et al. (2018) COLING; Potthast et al. (2018) ACL; Raza & Ding (2022) *IJDSA*;
Reis et al. (2019) *IEEE Intelligent Systems*; Shu et al. (2020) *Big Data*; Verma et al. (2021) *IEEE TCSS*; Vosoughi et al. (2018) *Science*;
Wolpert (1992) *Neural Networks*; Zhou & Zafarani (2020) *ACM Computing Surveys*.
