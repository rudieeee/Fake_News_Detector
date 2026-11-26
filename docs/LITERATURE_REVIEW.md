# Literature Review: SCI-Indexed Journals and Google Scholar

> **How this covers the three requirements from the project brief**
> 1. **SCI-indexed journals.** Section A lists 20 papers from Science Citation Index (SCI/SCIE) journals: IEEE Transactions, Elsevier, Springer, ACM, *Science* and *Nature Machine Intelligence*.
> 2. **Google Scholar.** Every paper has a one-click Google Scholar link and a DOI. On Scholar you can read the paper, check its citation count and use **Cite → BibTeX/APA/IEEE**.
> 3. **Novelty.** Section D maps each gap in prior work to how this project fills it. See also [NOVELTY.md](NOVELTY.md).

**How the references were checked.** Every title, author list, journal, volume, page range and DOI was taken from
the Crossref registry (api.crossref.org), not typed from memory. "SCI/SCIE" means the journal is listed in Clarivate
Web of Science's Science Citation Index (Expanded) around the time the paper appeared. Journal listings change every year, so
**confirm each one on the [Clarivate Master Journal List](https://mjl.clarivate.com/home) before submitting.**
\*Check *Multimedia Tools and Applications* in particular, because its Web of Science status has been under review recently.

## Literature search method (paste into the report's methodology)

| Step | Detail |
|---|---|
| Databases | Google Scholar (primary), IEEE Xplore, ScienceDirect, SpringerLink, ACM Digital Library |
| Search strings | `"fake news detection" AND ("machine learning" OR ensemble OR stacking)`; `"fake news" AND ("linguistic features" OR stylometric)`; `"fake news" AND ("cross-domain" OR generalization)`; `WELFake OR ISOT OR FakeNewsNet` |
| Time window | 2017–2024, plus foundational method papers |
| Inclusion | SCI/SCIE journal or top-tier (CORE A/A\*) venue; text-based detection; empirical results on public data |
| Exclusion | non-English; image/video-only; no evaluation; non-indexed or predatory venues |
| Snowballing | backward and forward citation tracking with Google Scholar's "Cited by" |

## A. Papers in SCI / SCIE journals (core references)

| # | Reference | Journal | Index | DOI | Google Scholar |
|---|---|---|---|---|---|
| A1 | Verma, P. K., Agrawal, P., Amorim, I., & Prodan, R. (2021). WELFake: Word embedding over linguistic features for fake news detection. *IEEE Transactions on Computational Social Systems*, 8(4), 881–893. | IEEE Trans. Computational Social Systems | **SCIE** | [10.1109/tcss.2021.3068519](https://doi.org/10.1109/tcss.2021.3068519) | [open](https://scholar.google.com/scholar?q=WELFake%3A+Word+embedding+over+linguistic+features+for+fake+news+detection) |
| A2 | Kaliyar, R. K., Goswami, A., & Narang, P. (2021). FakeBERT: Fake news detection in social media with a BERT-based deep learning approach. *Multimedia Tools and Applications*, 80(8), 11765–11788. | Multimedia Tools and Applications (Springer) | **SCIE\*** | [10.1007/s11042-020-10183-2](https://doi.org/10.1007/s11042-020-10183-2) | [open](https://scholar.google.com/scholar?q=FakeBERT%3A+Fake+news+detection+in+social+media+with+a+BERT-based+deep+learning+approach) |
| A3 | Kaliyar, R. K., Goswami, A., Narang, P., & Sinha, S. (2020). FNDNet – A deep convolutional neural network for fake news detection. *Cognitive Systems Research*, 61, 32–44. | Cognitive Systems Research (Elsevier) | **SCIE** | [10.1016/j.cogsys.2019.12.005](https://doi.org/10.1016/j.cogsys.2019.12.005) | [open](https://scholar.google.com/scholar?q=FNDNet+%E2%80%93+A+deep+convolutional+neural+network+for+fake+news+detection) |
| A4 | Hakak, S., Alazab, M., Khan, S., Gadekallu, T. R., Maddikunta, P. K. R., & Khan, W. Z. (2021). An ensemble machine learning approach through effective feature extraction to classify fake news. *Future Generation Computer Systems*, 117, 47–58. | Future Generation Computer Systems (Elsevier) | **SCIE** | [10.1016/j.future.2020.11.022](https://doi.org/10.1016/j.future.2020.11.022) | [open](https://scholar.google.com/scholar?q=An+ensemble+machine+learning+approach+through+effective+feature+extraction+to+classify+fake+news) |
| A5 | Jiang, T., Li, J. P., Haq, A. U., Saboor, A., & Ali, A. (2021). A novel stacking approach for accurate detection of fake news. *IEEE Access*, 9, 22626–22639. | IEEE Access | **SCIE** | [10.1109/access.2021.3056079](https://doi.org/10.1109/access.2021.3056079) | [open](https://scholar.google.com/scholar?q=A+novel+stacking+approach+for+accurate+detection+of+fake+news) |
| A6 | Choudhary, A., & Arora, A. (2021). Linguistic feature based learning model for fake news detection and classification. *Expert Systems with Applications*, 169, 114171. | Expert Systems with Applications (Elsevier) | **SCIE** | [10.1016/j.eswa.2020.114171](https://doi.org/10.1016/j.eswa.2020.114171) | [open](https://scholar.google.com/scholar?q=Linguistic+feature+based+learning+model+for+fake+news+detection+and+classification) |
| A7 | Kaur, S., Kumar, P., & Kumaraguru, P. (2020). Automating fake news detection system using multi-level voting model. *Soft Computing*, 24(12), 9049–9069. | Soft Computing (Springer) | **SCIE** | [10.1007/s00500-019-04436-y](https://doi.org/10.1007/s00500-019-04436-y) | [open](https://scholar.google.com/scholar?q=Automating+fake+news+detection+system+using+multi-level+voting+model) |
| A8 | Zhou, X., & Zafarani, R. (2020). A survey of fake news: Fundamental theories, detection methods, and opportunities. *ACM Computing Surveys*, 53(5), 1–40. | ACM Computing Surveys | **SCIE** | [10.1145/3395046](https://doi.org/10.1145/3395046) | [open](https://scholar.google.com/scholar?q=A+survey+of+fake+news%3A+Fundamental+theories%2C+detection+methods%2C+and+opportunities) |
| A9 | Mridha, M. F., Keya, A. J., Hamid, M. A., Monowar, M. M., & Rahman, M. S. (2021). A comprehensive review on fake news detection with deep learning. *IEEE Access*, 9, 156151–156170. | IEEE Access | **SCIE** | [10.1109/access.2021.3129329](https://doi.org/10.1109/access.2021.3129329) | [open](https://scholar.google.com/scholar?q=A+comprehensive+review+on+fake+news+detection+with+deep+learning) |
| A10 | Reis, J. C. S., Correia, A., Murai, F., Veloso, A., & Benevenuto, F. (2019). Supervised learning for fake news detection. *IEEE Intelligent Systems*, 34(2), 76–81. | IEEE Intelligent Systems | **SCIE** | [10.1109/mis.2019.2899143](https://doi.org/10.1109/mis.2019.2899143) | [open](https://scholar.google.com/scholar?q=Supervised+learning+for+fake+news+detection) |
| A11 | Kumar, S., Asthana, R., Upadhyay, S., Upreti, N., & Akbar, M. (2020). Fake news detection using deep learning models: A novel approach. *Transactions on Emerging Telecommunications Technologies*, 31(2), e3767. | Trans. Emerging Telecommunications Technologies (Wiley) | **SCIE** | [10.1002/ett.3767](https://doi.org/10.1002/ett.3767) | [open](https://scholar.google.com/scholar?q=Fake+news+detection+using+deep+learning+models%3A+A+novel+approach) |
| A12 | Ahmad, I., Yousaf, M., Yousaf, S., & Ahmad, M. O. (2020). Fake news detection using machine learning ensemble methods. *Complexity*, 2020, 8885861. | Complexity (Wiley/Hindawi) | **SCIE** | [10.1155/2020/8885861](https://doi.org/10.1155/2020/8885861) | [open](https://scholar.google.com/scholar?q=Fake+news+detection+using+machine+learning+ensemble+methods) |
| A13 | Sharma, K., Qian, F., Jiang, H., Ruchansky, N., Zhang, M., & Liu, Y. (2019). Combating fake news: A survey on identification and mitigation techniques. *ACM Transactions on Intelligent Systems and Technology*, 10(3), 1–42. | ACM Trans. Intelligent Systems & Technology | **SCIE** | [10.1145/3305260](https://doi.org/10.1145/3305260) | [open](https://scholar.google.com/scholar?q=Combating+fake+news%3A+A+survey+on+identification+and+mitigation+techniques) |
| A14 | Shu, K., Mahudeswaran, D., Wang, S., Lee, D., & Liu, H. (2020). FakeNewsNet: A data repository with news content, social context, and spatiotemporal information for studying fake news on social media. *Big Data*, 8(3), 171–188. | Big Data (Mary Ann Liebert) | **SCIE** | [10.1089/big.2020.0062](https://doi.org/10.1089/big.2020.0062) | [open](https://scholar.google.com/scholar?q=FakeNewsNet%3A+A+data+repository+with+news+content%2C+social+context%2C+and+spatiotemporal+information+for+studying+fake+news+on+social+media) |
| A15 | Vosoughi, S., Roy, D., & Aral, S. (2018). The spread of true and false news online. *Science*, 359(6380), 1146–1151. | Science (AAAS) | **SCI** | [10.1126/science.aap9559](https://doi.org/10.1126/science.aap9559) | [open](https://scholar.google.com/scholar?q=The+spread+of+true+and+false+news+online) |
| A16 | Lazer, D. M. J., Baum, M. A., Benkler, Y., Berinsky, A. J., Greenhill, K. M., Menczer, F., et al. (2018). The science of fake news. *Science*, 359(6380), 1094–1096. | Science (AAAS) | **SCI** | [10.1126/science.aao2998](https://doi.org/10.1126/science.aao2998) | [open](https://scholar.google.com/scholar?q=The+science+of+fake+news) |
| A17 | Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2(11), 665–673. | Nature Machine Intelligence | **SCIE** | [10.1038/s42256-020-00257-z](https://doi.org/10.1038/s42256-020-00257-z) | [open](https://scholar.google.com/scholar?q=Shortcut+learning+in+deep+neural+networks) |
| A18 | Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259. | Neural Networks (Elsevier) | **SCIE** | [10.1016/s0893-6080(05)80023-1](https://doi.org/10.1016/s0893-6080(05)80023-1) | [open](https://scholar.google.com/scholar?q=Stacked+generalization) |
| A19 | Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7), 1895–1923. | Neural Computation (MIT Press) | **SCIE** | [10.1162/089976698300017197](https://doi.org/10.1162/089976698300017197) | [open](https://scholar.google.com/scholar?q=Approximate+statistical+tests+for+comparing+supervised+classification+learning+algorithms) |
| A20 | Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. | Journal of Machine Learning Research | **SCIE** | n/a | [open](https://scholar.google.com/scholar?q=Scikit-learn%3A+Machine+learning+in+Python) |

## B. Other highly cited references (datasets, top conferences, tools)

| # | Reference | Venue type | DOI | Google Scholar |
|---|---|---|---|---|
| B1 | Shu, K., Sliva, A., Wang, S., Tang, J., & Liu, H. (2017). Fake news detection on social media: A data mining perspective. *ACM SIGKDD Explorations Newsletter*, 19(1), 22–36. | Journal newsletter (very highly cited) | [10.1145/3137597.3137600](https://doi.org/10.1145/3137597.3137600) | [open](https://scholar.google.com/scholar?q=Fake+news+detection+on+social+media%3A+A+data+mining+perspective) |
| B2 | Ahmed, H., Traore, I., & Saad, S. (2017). Detection of online fake news using n-gram analysis and machine learning techniques. In *ISDDC 2017, LNCS 10618* (pp. 127–138). Springer. | Conference, Scopus (ISOT dataset paper) | [10.1007/978-3-319-69155-8_9](https://doi.org/10.1007/978-3-319-69155-8_9) | [open](https://scholar.google.com/scholar?q=Detection+of+online+fake+news+using+n-gram+analysis+and+machine+learning+techniques) |
| B3 | Ahmed, H., Traore, I., & Saad, S. (2018). Detecting opinion spams and fake news using text classification. *Security and Privacy*, 1(1), e9. | Journal (Scopus/ESCI) | [10.1002/spy2.9](https://doi.org/10.1002/spy2.9) | [open](https://scholar.google.com/scholar?q=Detecting+opinion+spams+and+fake+news+using+text+classification) |
| B4 | Wang, W. Y. (2017). "Liar, liar pants on fire": A new benchmark dataset for fake news detection. In *Proc. ACL 2017 (Vol. 2)* (pp. 422–426). | Conference (CORE A\*) | [10.18653/v1/p17-2067](https://doi.org/10.18653/v1/p17-2067) | [open](https://scholar.google.com/scholar?q=Liar%2C+liar+pants+on+fire%22%3A+A+new+benchmark+dataset+for+fake+news+detection) |
| B5 | Potthast, M., Kiesel, J., Reinartz, K., Bevendorff, J., & Stein, B. (2018). A stylometric inquiry into hyperpartisan and fake news. In *Proc. ACL 2018 (Vol. 1)* (pp. 231–240). | Conference (CORE A\*) | [10.18653/v1/p18-1022](https://doi.org/10.18653/v1/p18-1022) | [open](https://scholar.google.com/scholar?q=A+stylometric+inquiry+into+hyperpartisan+and+fake+news) |
| B6 | Pérez-Rosas, V., Kleinberg, B., Lefevre, A., & Mihalcea, R. (2018). Automatic detection of fake news. In *Proc. COLING 2018* (pp. 3391–3401). | Conference (CORE A), reports cross-domain drops | n/a | [open](https://scholar.google.com/scholar?q=Automatic+detection+of+fake+news) |
| B7 | Ruchansky, N., Seo, S., & Liu, Y. (2017). CSI: A hybrid deep model for fake news detection. In *Proc. CIKM 2017* (pp. 797–806). | Conference (CORE A) | [10.1145/3132847.3132877](https://doi.org/10.1145/3132847.3132877) | [open](https://scholar.google.com/scholar?q=CSI%3A+A+hybrid+deep+model+for+fake+news+detection) |
| B8 | Shu, K., Cui, L., Wang, S., Lee, D., & Liu, H. (2019). dEFEND: Explainable fake news detection. In *Proc. KDD 2019* (pp. 395–405). | Conference (CORE A\*) | [10.1145/3292500.3330935](https://doi.org/10.1145/3292500.3330935) | [open](https://scholar.google.com/scholar?q=dEFEND%3A+Explainable+fake+news+detection) |
| B9 | Hutto, C., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. In *Proc. ICWSM*, 8(1), 216–225. | Conference (CORE A) | [10.1609/icwsm.v8i1.14550](https://doi.org/10.1609/icwsm.v8i1.14550) | [open](https://scholar.google.com/scholar?q=VADER%3A+A+parsimonious+rule-based+model+for+sentiment+analysis+of+social+media+text) |
| B10 | Khan, J. Y., Khondaker, M. T. I., Afroz, S., Uddin, G., & Iqbal, A. (2021). A benchmark study of machine learning models for online fake news detection. *Machine Learning with Applications*, 4, 100032. | Journal (Scopus/ESCI) | [10.1016/j.mlwa.2021.100032](https://doi.org/10.1016/j.mlwa.2021.100032) | [open](https://scholar.google.com/scholar?q=A+benchmark+study+of+machine+learning+models+for+online+fake+news+detection) |
| B11 | Nasir, J. A., Khan, O. S., & Varlamis, I. (2021). Fake news detection: A hybrid CNN-RNN based deep learning approach. *International Journal of Information Management Data Insights*, 1(1), 100007. | Journal (Scopus), includes cross-dataset test | [10.1016/j.jjimei.2020.100007](https://doi.org/10.1016/j.jjimei.2020.100007) | [open](https://scholar.google.com/scholar?q=Fake+news+detection%3A+A+hybrid+CNN-RNN+based+deep+learning+approach) |
| B12 | Raza, S., & Ding, C. (2022). Fake news detection based on news content and social contexts: A transformer-based approach. *International Journal of Data Science and Analytics*, 13(4), 335–362. | Journal (Scopus/ESCI) | [10.1007/s41060-021-00302-z](https://doi.org/10.1007/s41060-021-00302-z) | [open](https://scholar.google.com/scholar?q=Fake+news+detection+based+on+news+content+and+social+contexts%3A+A+transformer-based+approach) |
| B13 | Horne, B. D., & Adali, S. (2017). This just in: Fake news packs a lot in title, uses simpler, repetitive content in text body, more similar to satire than real news. In *Proc. ICWSM 2017 Workshop on News and Public Opinion*. (arXiv:1703.09398) | Workshop (highly cited), style cues | n/a | [open](https://scholar.google.com/scholar?q=This+just+in%3A+Fake+news+packs+a+lot+in+title) |

## C. Thematic synthesis

**1. Content-based machine-learning detectors.** TF-IDF or n-gram features with classical classifiers are the standard baseline
(Ahmed et al., 2017; Kaur et al., 2020; Khan et al., 2021). Ensembles improve on them through voting (Kaur et al., 2020),
tree ensembles (Hakak et al., 2021; Ahmad et al., 2020) or stacking (Jiang et al., 2021). In all of these, every base learner
reads the **same content representation**. The ensemble therefore varies the *algorithm* but not the *information* each learner sees.

**2. Deep models.** CNNs (Kaliyar et al., 2020), BERT combined with a CNN (Kaliyar et al., 2021), CNN-RNN hybrids (Nasir et al., 2021) and transformers
(Raza & Ding, 2022) report accuracies near 99% on Kaggle- and ISOT-style corpora. They are hard to interpret, and they are rarely
tested on a dataset other than the one they were trained on.

**3. Style and linguistic cues.** Deception theory suggests fake news differs in *how* it is written, not only in *what* it says
(Zhou & Zafarani, 2020; Potthast et al., 2018; Pérez-Rosas et al., 2018). Choudhary & Arora (2021) and Verma et al. (2021) use
linguistic features, and Vosoughi et al. (2018) show that false news is more novel and more emotional. Few studies, however, combine the style view with
content in a *learned* way, or measure *which view transfers* to a new domain.

**4. Dataset bias and shortcut learning.** Geirhos et al. (2020) describe how models exploit spurious cues. Each popular fake-news corpus
is built from a small number of publishers, so wire-service datelines ("WASHINGTON (Reuters) -"), title suffixes ("- The New York Times")
and site boilerplate ("Featured image via …") give away the label. Pérez-Rosas et al. (2018) and Nasir et al. (2021) report
large drops when moving across datasets. We are not aware of a study that systematically audits WELFake for these signatures and removes them.

## D. Research gaps and how this project addresses them

| Gap in the literature | Where it shows up | How LASE-FND addresses it |
|---|---|---|
| **G1.** Accuracy inflated by duplicate articles and publisher signatures | Random splits of merged corpora (WELFake, ISOT studies) | **Leakage-aware protocol**: remove duplicates and label conflicts, strip signatures. The inflation is measured with a signature-only classifier and a shortcut probe |
| **G2.** Ensembles combine algorithms rather than *views* of the article | Jiang 2021; Kaur 2020; Hakak 2021 | **View-specialised stacking**: separate content, headline-spelling and writing-style learners, combined by a meta-learner trained on out-of-fold predictions |
| **G3.** Style features used alone or simply appended | Choudhary 2021; Reis 2019 | 32 cues grounded in deception theory, including a new **headline-body consistency** cue, tested against both alternatives |
| **G4.** Little cross-domain evidence | Zhou & Zafarani 2020; Mridha 2021 | Train on WELFake, test on FakeNewsNet with overlapping titles removed, and show which view transfers |
| **G5.** Black-box predictions | FakeBERT; FNDNet | Explanations at three levels: which learner decided, which words decided, and how the article's style compares to typical real and fake news |
| **G6.** Claims made without statistical tests | most applied papers | McNemar tests, bootstrap 95% confidence intervals, and 5-fold cross-validation (mean ± std) |

## E. Getting BibTeX entries

Open each paper's Google Scholar link above, then click **Cite → BibTeX**. Alternatively, paste a DOI into [doi2bib.org](https://www.doi2bib.org).
