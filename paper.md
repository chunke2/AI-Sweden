# Compact Swedish Grammaticality Scoring with ELECTRA and Multi-Error Supervision

**Author:** Shuchang Hu  
**Task:** AI Sweden Master's Thesis Selection Task — Swedish Grammaticality Scoring  
**Code:** https://github.com/chunke2/AI-Sweden  
**Model / Dataset:** *(Fill in Hugging Face Model ID and Hugging Face Dataset ID after running `publish_hf.py`)*

---

## 1. Approach

We formulate Swedish grammaticality scoring as continuous regression in $[0, 1]$ using a fine-tuned **Swedish ELECTRA-small Discriminator** (`KB/electra-small-swedish-cased-discriminator`, **16.08M parameters**) wrapped in standard Hugging Face `AutoModelForSequenceClassification` (`num_labels=1`). Given an input text $x$, the model outputs a scalar logit $z = f_\theta(x)$ mapped to a grammaticality score $\hat{y} = \sigma(z) \in (0, 1)$.

**Why ELECTRA-small over alternatives?**
1. *Pretraining alignment:* Unlike masked language models (BERT/ModernBERT) or causal decoders, an ELECTRA discriminator is pretrained on **Replaced Token Detection**—explicitly judging whether each token in a Swedish sentence is natural or corrupted. This objective aligns directly with grammatical acceptability detection.
2. *Speed–accuracy trade-off:* Evaluation measures both predictive quality and throughput (samples/min, including model loading). At 16.08M parameters (<1.3% of the 1.3B limit), ELECTRA-small loads rapidly and processes >6,400–21,700 samples/min even on CPU (and scales with `fp16` on GPU), while outperforming frozen-embedding baselines by over +0.11 ROC-AUC on real human Swedish text.
3. *Loss design:* Rather than regressing unbounded logits with MSE (which requires post-hoc clipping that flattens rankings near 0 and 1), we optimize a **soft binary cross-entropy loss plus an in-batch pairwise logistic ranking loss**:
   $$\mathcal{L} = \text{BCEWithLogits}(z, y) + \lambda \cdot \frac{1}{|\mathcal{P}|} \sum_{(i,j) \in \mathcal{P}} \log\!\left(1 + \exp(-(z_i - z_j))\right),$$
   where $\mathcal{P} = \{(i,j) : y_i - y_j \ge 0.10\}$ and $\lambda = 0.25$. Soft BCE calibrates scores smoothly within $(0,1)$, while the pairwise term directly optimizes rank ordering (Spearman correlation).

---

## 2. Data

No single publicly available Swedish corpus provides both authentic human grammatical errors and continuous multi-error severity scores. We therefore construct a reproducible **22,956-example training set** (`build_dataset.py`, `seed=42`) combining three complementary sources:

1. **DaLAJ-GED (`sprakbanken-se/superlim-2`, config `dalaj-ged-superlim`):** Authentic Swedish L2 learner sentences from SweLL gold essays paired with clean reference and COCTAILL lesson texts. After normalizing whitespace, deduplicating, and removing label-conflicting strings, we sample a balanced 16,000-example training subset (8,000 grammatical, 8,000 ungrammatical) and retain the official `dev` split (4,538 cleaned examples) strictly for validation. In DaLAJ-GED (`label=0` correct, `label=1` error), we map clean sentences to `0.95`, minor punctuation-only errors (`P`) to `0.50`, single morphological/syntactic/lexical/orthographic errors (`M/S/L/O`) to `0.40`, and multi-tag errors (e.g., `L, S`) to `0.25`.
2. **Deterministic Graded Synthetic Corruptions (6,000 train / 1,200 val):** Because DaLAJ primarily contains single-error sentences, we generate multi-error training examples by applying 1, 2, or 3 distinct Swedish-specific corruptions to clean DaLAJ sentences: `en/ett` gender swaps, compound splitting (*särskrivning*), reflexive pronoun swaps (`sin/sitt/sina` $\leftrightarrow$ `hans/hennes/deras`), preposition swaps, subordinate-clause adverb placement (*BIFF-regeln* violations), V2 word-order inversions, definite/indefinite suffix drops, auxiliary+verb form errors, and function-word omissions/adjacent swaps. Clean, 1-, 2-, and 3-error texts are labeled `0.95`, `0.40`, `0.22`, and `0.10`, respectively (25% each). Validation synthetic data is generated strictly from DaLAJ `dev` clean sentences.
3. **Starter Training Split:** The 478 examples from `starter_repo/data/train.jsonl` (upsampled $\times 2$ to anchor score calibration). All 120 texts in `starter_repo/data/test.jsonl` are explicitly excluded and programmatically asserted to have zero overlap with any training or validation split.

---

## 3. Experiments

All experiments use fixed random seeds (`seed=42`), dynamic length-sorted batching, AdamW (`lr=1.5e-4`, cosine schedule, 10% warmup), and `max_length=128` during training (`256` at inference). We evaluate every variant on three benchmarks: (i) **Starter Test** (120 held-out examples), (ii) **DaLAJ Val** (4,538 real human sentences), and (iii) **Graded Val** (1,200 synthetic 0–3 error sentences).

**What didn't work / lessons learned:**
- *Starter data alone:* Both a frozen ELECTRA-small + SVR baseline (mirroring the starter pipeline) and fine-tuning on the 478 starter examples severely fail to generalize to real human Swedish (DaLAJ Val ROC-AUC drops to 0.780–0.783, Spearman 0.479–0.485).
- *Synthetic data alone:* Fine-tuning solely on the 6,000 synthetic examples achieves high Spearman on Graded Val (0.787) and Starter Test (0.945 AUC), but collapses on DaLAJ Val (0.767 AUC, 0.465 Spearman) because rule-based corruptions miss authentic learner errors (orthography, idiomatic lexical choice, subtle morphology).
- *DaLAJ alone:* Fine-tuning solely on DaLAJ (16,000 examples) maximizes DaLAJ Val (0.909 AUC), but underperforms on Starter Test (0.886 AUC, 0.714 Spearman) and multi-error Graded Val (0.563 Spearman, 0.259 MAE), assigning an average score of 0.477 even to 3-error sentences.
- *Optional word deletion bug:* Our first synthetic generator allowed deleting the subordinator `att`, which occasionally produced grammatical Swedish (e.g., *"Jag trodde [att] jag skulle..."*). Removing `att` from the deletion list improved synthetic label cleanliness.

---

## 4. Results

All timings were measured on an **AMD Ryzen 7 5800H CPU (8 cores / 16 threads, no GPU)** using PyTorch 2.11.0 (CPU).

| Model / Training Data | Starter Test (120) Sp / AUC / MAE | DaLAJ Val (4,538) Sp / AUC / MAE | Graded Val (1,200) Sp / AUC / MAE |
|---|---|---|---|
| Frozen ELECTRA-small + SVR (Starter 478) | 0.812 / 0.965 / — | 0.485 / 0.783 / — | 0.673 / 0.920 / — |
| Fine-tuned ELECTRA-small (Starter-only, 478) | 0.769 / 0.908 / 0.262 | 0.479 / 0.780 / 0.257 | 0.628 / 0.902 / 0.300 |
| Fine-tuned ELECTRA-small (Synthetic-only, 6k) | 0.772 / 0.945 / 0.137 | 0.465 / 0.767 / 0.191 | **0.787 / 0.947 / 0.129** |
| Fine-tuned ELECTRA-small (DaLAJ-only, 16k) | 0.714 / 0.886 / 0.137 | **0.699 / 0.909 / 0.126** | 0.563 / 0.846 / 0.259 |
| **Fine-tuned ELECTRA-small (Combined, 23k — Ours)** | **0.795 / 0.944 / 0.094** | **0.679 / 0.895 / 0.132** | **0.768 / 0.939 / 0.131** |

- **Official `evaluate.py` end-to-end check (Starter Test, 120 rows, CPU):** Spearman **0.795**, ROC-AUC **0.944**, total wall-clock time **14.0s** (**513 samples/min**), of which ~12.8s is one-time Python/PyTorch cold-start and model loading, and only **1.12s** is actual inference (**6,406 samples/min** on Starter Test; **21,716 samples/min** sustained on 4,538 DaLAJ Val sentences).
- **Monotonic severity calibration on Graded Val (mean predicted score):** Clean `0.868` $>$ 1 error `0.491` $>$ 2 errors `0.286` $>$ 3 errors `0.195`. Every grammatically correct sentence in Starter Test scored $\ge 0.881$ (zero false negatives at a 0.5 threshold).

---

## 5. Limitations

Qualitative error analysis on Starter Test reveals five concrete grammatical phenomena where our 16M-parameter model still assigns overly high scores (false positives):

1. **Predicative plural adjective agreement:** *"Fönstren är smutsig."* (true `0.40`, pred `0.958` — missing plural `-a` in *smutsiga*).
2. **Swedish double definiteness:** *"Konstnären arbetade i över tio år med den enorma målning, ..."* (true `0.40`, pred `0.958` — requires *målningen*).
3. **Analytic vs. synthetic comparatives:** *"Fåglarna flyttar söderut när dagarna blir mer korta."* (true `0.40`, pred `0.958` — requires *kortare*).
4. **Missing dummy subject (`det`) in short fragments:** *"Gör ont."* (true `0.35`, pred `0.957` — colloquial ellipsis accepted by the model, whereas formal Swedish requires *Det gör ont.*).
5. **Countable vs. uncountable quantifiers:** *"Företaget planerar att anställa mer utvecklare nästa år."* (true `0.50`, pred `0.953` — requires *fler*).

Additional structural limitations include truncation beyond 256 tokens (long multi-paragraph errors near the end of a document would be unseen), modest model capacity (16M parameters compared to 110M+ base encoders such as `KBLab/electra-base-swedish-cased-discriminator`), and reliance on heuristic synthetic rules that do not cover all subtle pragmatic or stylistic errors.

---

## References

1. Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators.* ICLR 2020.
2. Malmsten, M., Börjeson, L., & Haffenden, C. (2020). *Playing with Words at the National Library of Sweden — Making a Swedish BERT.* arXiv:2007.01658.
3. Volodina, E., Mohammed, Y. A., & Klezl, J. (2021). *DaLAJ — A Dataset for Linguistic Acceptability Judgments for Swedish.* Proceedings of NLP4CALL 2021 (SuperLim 2 / Språkbanken Text).
