|                                                        |   accuracy |   macro_f1 |   f1_fake |   roc_auc |
|:-------------------------------------------------------|-----------:|-----------:|----------:|----------:|
| A. Naive (raw, random split)                           |     0.9754 |     0.9754 |    0.9761 |    0.9969 |
| B. De-duplicated, signatures kept                      |     0.9718 |     0.9715 |    0.9686 |    0.9965 |
| B*. Shortcut probe: model B on signature-stripped test |     0.9401 |     0.9397 |    0.9347 |    0.9870 |
| C. Ours: de-duplicated + signatures stripped           |     0.9506 |     0.9502 |    0.9453 |    0.9895 |
| Signature-only classifier (10 regex flags, no content) |     0.9198 |     0.9198 |    0.9180 |    0.9563 |