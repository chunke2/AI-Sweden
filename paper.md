# Scaling Swedish Grammaticality Scoring with ModernBERT-large and Multi-Source Multi-Error Supervision

**Author:** Shuchang Hu  
**Task:** AI Sweden Master's Thesis Selection Task — Swedish Grammaticality Scoring  
**Code:** https://github.com/chunke2/AI-Sweden  
**Model:** `Chunk1e/swedish-grammaticality-modernbert-large` (https://huggingface.co/Chunk1e/swedish-grammaticality-modernbert-large)  
**Dataset:** `Chunk1e/swedish-grammaticality-scoring` (https://huggingface.co/datasets/Chunk1e/swedish-grammaticality-scoring)

---

## 1. Approach

We formulate Swedish grammaticality scoring as continuous regression in $[0, 1]$ by end-to-end fine-tuning **`AI-Sweden-Models/ModernBERT-large`** (**395.83M parameters**, <31% of the 1.3B limit) wrapped in standard Hugging Face `AutoModelForSequenceClassification` (`num_labels=1`). Given a Swedish text $x$, the model outputs a scalar logit $z = f_\theta(x)$ mapped to a grammaticality score $\hat{y} = \sigma(z) \in (0, 1)$.

**Why fine-tuned ModernBERT-large over alternatives?**
1. *End-to-end adaptation vs. frozen embeddings:* The official starter baseline extracts mean-pooled features from frozen `ModernBERT-large` and fits an SVR on 478 examples (`0.528` Spearman, `0.783` ROC-AUC). End-to-end fine-tuning on 66,492 multi-source examples lifts the exact same backbone to **`0.856` Spearman** and **`0.981` ROC-AUC** on Starter Test while maintaining fast throughput (**816 samples/min** end-to-end incl. cold start; **79,453 samples/min** sustained on GPU).
2. *Capacity scaling & long-context native architecture:* Across identical 66k training data, scaling from `KB/electra-small` (16.08M) to `KBLab/electra-base` (124.69M) to `AI-Sweden-Models/ModernBERT-large` (395.83M) yields consistent gains on every benchmark—especially on blind real human Swedish (`DaLAJ Test` ROC-AUC `0.902` → `0.925` → **`0.942`**, Spearman `0.689` → `0.734` → **`0.767`**). ModernBERT's RoPE + GeGLU architecture natively supports up to 8,192 tokens, eliminating long-document truncation issues.
3. *Loss design (`bce_rank`):* Instead of unbounded MSE regression (whose post-hoc clipping flattens rankings near 0 and 1), we optimize **soft binary cross-entropy plus an in-batch pairwise logistic ranking loss**:
   $$\mathcal{L} = \text{BCEWithLogits}(z, y) + \lambda \cdot \frac{1}{|\mathcal{P}|} \sum_{(i,j) \in \mathcal{P}} \log\!\left(1 + \exp(-(z_i - z_j))\right),$$
   where $\mathcal{P} = \{(i,j) : y_i - y_j \ge 0.10\}$ and $\lambda = 0.25$. Soft BCE calibrates scores accurately within $(0, 1)$, while the pairwise term directly optimizes rank ordering (Spearman correlation).

---

## 2. Data

No single public Swedish corpus provides both authentic human grammatical errors across domains and continuous multi-error severity scores. We construct a deterministic, zero-leakage **66,492-example training set** (`build_dataset.py`, `seed=42`) combining four complementary sources:

1. **Full DaLAJ-GED (`sprakbanken-se/superlim-2`, config `dalaj-ged-superlim`, 33,536 train):** Authentic Swedish L2 learner sentences (SweLL gold essays) paired with clean reference and COCTAILL texts. After removing annotation artifacts (`TA BORT`), normalizing whitespace, deduplicating, and dropping label-conflicting strings, we use the entire balanced training split (`16,768` good, `16,768` poor), retain official `dev` (**4,536** cleaned rows) strictly for model selection, and hold out official `test` (**4,223** cleaned rows) as a completely blind real-human benchmark. Clean sentences are mapped to `0.95`, punctuation-only (`P`) to `0.50`, single-tag errors (`M/S/L/O`) to `0.40`, 2-tag errors to `0.25`, and 3+-tag errors to `0.15`.
2. **Native Swedish Wikipedia Formal Prose (`wikimedia/wikipedia`, `20231101.sv`, streaming):** To complement L2 learner short sentences with formal journalistic/encyclopedic prose and multi-sentence inputs, we deterministically stream clean Swedish Wikipedia sentences (7–42 words) and 2–3 sentence paragraphs (24–95 words), partitioned strictly into disjoint train and validation pools.
3. **Deterministic Graded Synthetic Corruptions (16,000 DaLAJ-based + 16,000 Wikipedia-based train; 2,000 val):** We apply 1–4 distinct Swedish-specific corruptions across **14 linguistic error categories**: `en/ett` gender swaps, compound splitting (*särskrivning*), reflexive pronoun swaps (`sin/sitt/sina` $\leftrightarrow$ `hans/hennes/deras`), preposition swaps, subordinate-clause adverb order (*BIFF-regeln*), V2 inversion violations, definite/indefinite swaps, supine/modal verb-form errors, function-word omission/swap, **predicative adjective agreement** (plural `-a` and neuter `-t`), **double definiteness** (`den/det/de` + adj + definite noun), **analytic vs. synthetic comparatives** (`kortare` → `mer korta`), **countable/uncountable quantifiers** (`fler/mer`, `många/mycket`), and **missing dummy subject `Det`**. Clean, 1-, 2-, 3-, and 4-error texts are labeled `0.95`, `0.42`, `0.24`, `0.12`, and `0.06`, respectively.
4. **Starter Training Anchor:** The 478 examples from `starter_repo/data/train.jsonl` (upsampled $\times 2$). Strict programmatic assertions guarantee zero text overlap between any training split and `starter_repo/data/test.jsonl`, `val_dalaj.jsonl`, `test_dalaj.jsonl`, and `val_graded.jsonl`.

---

## 3. Experiments

All runs use `seed=42`, `max_length=256` during training (`512` at inference), `bce_rank` ($\lambda=0.25$), BF16 mixed precision, cosine LR schedule with 8% warmup, differential classification-head LR ($\times 3$), and checkpoint selection strictly on `0.5 * (DaLAJ Dev AUC + Graded Val Spearman)`—never touching `Starter Test` or `DaLAJ Test`.

**What didn't work / lessons learned:**
- *Single-source training fails to generalize:* Earlier ablations on `electra-small` showed that training only on Starter (478 rows) collapses on DaLAJ Dev (`0.780` AUC), synthetic-only collapses on real learner errors (`0.767` AUC), and DaLAJ-only fails to calibrate multi-error severity (`0.563` Graded Spearman).
- *Data scaling + targeted linguistic rules matter even at fixed capacity:* Expanding from 23k to 66.5k (full DaLAJ + Wikipedia formal prose + 5 new grammar rules) boosted `electra-small` (16M) on Starter Test from `0.795 / 0.944` to `0.826 / 0.969` and eliminated earlier blind spots on analytic comparatives (*mer korta*) and quantifiers (*mer utvecklare*).
- *Optional word deletion & machine-translated prose pitfalls:* Deleting optional Swedish subordinator `att` introduced noisy false negatives and was removed; we also avoided machine-translated NLI corpora (`swenli`) in favor of native Swedish Wikipedia to prevent translationese artifacts in clean references.

---

## 4. Results

GPU experiments ran on an **NVIDIA GeForce RTX 4070 SUPER (12 GB, BF16)** with an **Intel Core i5-13600KF CPU** (PyTorch `2.11.0+cu128`, `transformers==4.57.6`).

| Model / Training Data | Params | Starter Test (120) Sp / AUC / MAE | DaLAJ Dev (4,536) Sp / AUC / MAE | DaLAJ Test (4,223, blind) Sp / AUC / MAE | Graded Val (2,000) Sp / AUC / MAE |
|---|---|---|---|---|---|
| Official Baseline: Frozen ModernBERT-large + SVR (478) | 396M | 0.528 / 0.783 / — | — | — | — |
| Fine-tuned ELECTRA-small (23k v1, CPU) | 16.08M | 0.795 / 0.944 / 0.094 | 0.679 / 0.895 / 0.132 | — | 0.768 / 0.939 / 0.131* |
| Fine-tuned ELECTRA-small (66.5k v2, GPU) | 16.08M | 0.826 / 0.969 / 0.100 | 0.693 / 0.904 / 0.132 | 0.689 / 0.902 / 0.132 | 0.813 / 0.948 / 0.118 |
| Fine-tuned KBLab ELECTRA-base (66.5k v2, GPU) | 124.69M | 0.831 / **0.983** / 0.068 | 0.727 / 0.920 / 0.123 | 0.734 / 0.925 / 0.120 | 0.847 / 0.968 / 0.106 |
| **Fine-tuned ModernBERT-large (66.5k v2 — Ours)** | **395.83M** | **0.856** / 0.981 / **0.063** | **0.758 / 0.938 / 0.104** | **0.767 / 0.942 / 0.100** | **0.896 / 0.976 / 0.083** |

*\*v1 Graded Val had 1,200 DaLAJ-only synthetic rows; v2 Graded Val expands to 2,000 rows (1,200 DaLAJ + 800 held-out Wikipedia prose).*

- **Official `evaluate.py` end-to-end check (Starter Test, 120 rows, RTX 4070 SUPER):** Spearman **0.856**, ROC-AUC **0.981**, total wall-clock time **8.8s** (**816 samples/min**, including Python cold start & model loading; faster than the starter baseline's 10.1s). Sustained GPU inference reaches **79,453 samples/min** on DaLAJ Test (3.19s for 4,223 rows); on CPU alone (i5-13600KF), loading + scoring 120 rows takes **5.65s** (**1,273 samples/min**).
- **Zero false negatives & tight severity calibration:** Every grammatically correct sentence in Starter Test scored $\ge 0.943$. On Graded Val (2,000 rows), mean predicted scores match the target severity scale almost exactly: Clean **`0.882`** $>$ 1 error **`0.442`** $>$ 2 errors **`0.238`** $>$ 3 errors **`0.115`**.

---

## 5. Limitations

Qualitative error analysis on Starter Test reveals five remaining grammatical phenomena where our 396M-parameter model still assigns overly high scores (false positives):

1. **Missing reflexive pronouns with reflexive verbs:** *"Det regnade så mycket att vi bestämde att stanna inne."* (true `0.45`, pred `0.963` — requires *bestämde oss för att*).
2. **Idiomatic temporal prepositions:** *"Vi ses i måndag."* (true `0.45`, pred `0.953` — requires *på måndag*; similarly *"Butiken stänger på sex."* pred `0.654` — requires *klockan sex*).
3. **Long-distance double definiteness:** *"Konstnären arbetade i över tio år med den enorma målning, som i dag hänger i entréhallen på stadens museum."* (true `0.40`, pred `0.948` — requires *målningen*).
4. **Residual predicative plural adjective agreement:** *"Barnen var trött efter utflykten."* (true `0.40`, pred `0.930` — requires *trötta*, although similar cases such as *"Fönstren är smutsig."* are now caught).
5. **Infinitive used in place of imperative:** *"Ringa mig när du är framme."* (true `0.40`, pred `0.890` — requires *Ring mig*).

More broadly, at 396M parameters, `ModernBERT-large` trades some CPU cold-load speed compared to `KBLab/electra-base` (5.65s vs. 0.95s for 120 rows on CPU), though on GPU both process tens of thousands of samples per minute. Incorporating reflexive-verb and infinitive/imperative corruptors or LLM-generated nuanced Swedish error pairs is a natural next step.

---

## References

1. Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., Gallagher, A., Raja, R., Yang, L., Ladhak, F., et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.* arXiv:2412.13663.
2. AI Sweden. (2025). *AI-Sweden-Models/ModernBERT-large.* Hugging Face Hub.
3. Malmsten, M., Börjeson, L., & Haffenden, C. (2020). *Playing with Words at the National Library of Sweden — Making a Swedish BERT.* arXiv:2007.01658.
4. Volodina, E., Mohammed, Y. A., & Klezl, J. (2021). *DaLAJ — A Dataset for Linguistic Acceptability Judgments for Swedish.* Proceedings of NLP4CALL 2021 (SuperLim 2 / Språkbanken Text).
