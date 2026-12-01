"""
Build a reproducible, multi-source Swedish grammaticality scoring dataset.

Sources:
1. DaLAJ (sprakbanken-se/superlim-2, config 'dalaj-ged-superlim'):
   Authentic Swedish L2 learner sentences with human grammatical error annotations
   and clean reference texts (SweLL gold + COCTAILL).
2. Deterministic graded synthetic corruptions:
   Clean Swedish sentences corrupted with 1, 2, or 3 targeted Swedish grammatical
   errors (en/ett gender, compound splitting / särskrivning, V2 word order,
   subordinate-clause negation placement, prepositions, reflexive pronouns,
   definite/indefinite morphology, verb form, function-word omission) and mapped
   to continuous severity scores in [0, 1].
3. Optional starter training split (starter_repo/data/train.jsonl, 478 rows).
   starter_repo/data/test.jsonl is strictly excluded and verified for zero overlap.

Usage:
    python build_dataset.py --seed 42 --output-dir data
"""

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from datasets import load_dataset


# ---------------------------------------------------------------------------
# Targeted Swedish grammatical corruption rules
# ---------------------------------------------------------------------------

GENDER_SWAPS = {
    "en": "ett", "ett": "en",
    "En": "Ett", "Ett": "En",
    "den": "det", "det": "den",
    "Den": "Det", "Det": "Den",
    "min": "mitt", "mitt": "min",
    "din": "ditt", "ditt": "din",
    "sin": "sitt", "sitt": "sin",
    "vår": "vårt", "vårt": "vår",
    "ingen": "inget", "inget": "ingen",
    "någon": "något", "något": "någon",
    "annan": "annat", "annat": "annan",
    "liten": "litet", "litet": "liten",
    "stor": "stort", "stort": "stor",
    "ny": "nytt", "nytt": "ny",
    "gammal": "gammalt", "gammalt": "gammal",
}

REFLEXIVE_SWAPS = {
    "sin": "hans",
    "sitt": "deras",
    "sina": "deras",
    "hans": "sin",
    "hennes": "sin",
    "deras": "sina",
}

PREP_SWAPS = {
    "på": "i", "i": "på",
    "för": "till", "till": "för",
    "av": "från", "från": "av",
    "med": "om", "om": "med",
    "under": "över", "över": "under",
    "efter": "före", "före": "efter",
    "hos": "vid", "vid": "hos",
}

COMPOUND_SUFFIXES = (
    "skola", "skolan", "huset", "hus", "dagen", "dag", "tiden", "tid",
    "boken", "bok", "bilen", "bil", "rummet", "rum", "vägen", "väg",
    "platsen", "plats", "laget", "lag", "gruppen", "grupp", "chefen", "chef",
    "lärare", "läraren", "system", "systemet", "problem", "problemet",
    "arbete", "arbetet", "livet", "liv", "världen", "värld", "politik",
    "politiken", "ekonomi", "kultur", "språk", "språket", "staden", "stad",
    "landet", "land", "maten", "mat", "vatten", "vattnet", "kläder",
    "jacka", "jackan", "borsten", "borste", "medalj", "medaljen",
    "förslag", "avtal", "fråga", "frågan", "miljö", "miljön", "kaffe",
    "bordet", "bord", "rummet", "pengar", "pengarna", "människor",
    "företag", "företaget", "samhälle", "samhället", "medarbetare",
)

DEFINITE_SWAPS = {
    "boken": "bok", "huset": "hus", "skolan": "skola", "landet": "land",
    "året": "år", "dagen": "dag", "barnet": "barn", "staden": "stad",
    "sjön": "sjö", "bilen": "bil", "jobbet": "jobb", "vädret": "väder",
    "fönstret": "fönster", "bordet": "bord", "rummet": "rum", "språket": "språk",
    "samhället": "samhälle", "företaget": "företag", "problemet": "problem",
    "systemet": "system", "arbetet": "arbete", "livet": "liv", "tiden": "tid",
    "människorna": "människor", "barnen": "barn", "kvinnorna": "kvinnor",
    "männen": "män", "böckerna": "böcker", "husen": "hus", "skolorna": "skolor",
}

SUBORDINATORS = {"att", "som", "om", "när", "eftersom", "medan", "innan", "fast"}
SENTENCE_ADVERBS = {"inte", "alltid", "aldrig", "ofta", "redan", "fortfarande", "ibland", "bara"}
PRONOUNS = {"jag", "du", "han", "hon", "vi", "ni", "de", "man", "det"}
FRONTED_ADVERBIALS = {
    "Igår", "Idag", "Imorgon", "Förra", "Efter", "Under", "Sedan",
    "Därför", "Nu", "Här", "Där", "Senare", "Tidigare", "Ofta", "Ibland",
}
MODALS = {"ska", "kan", "måste", "vill", "bör", "skulle", "kunde", "ville"}
DROP_WORDS = {"är", "har", "var", "blev", "i", "på", "en", "ett", "till", "med"}


def _corrupt_gender(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    idxs = [i for i, t in enumerate(tokens) if t in GENDER_SWAPS and i + 1 < len(tokens)]
    if not idxs:
        return None
    i = rng.choice(idxs)
    out = list(tokens)
    out[i] = GENDER_SWAPS[out[i]]
    return out, "gender_swap"


def _corrupt_compound_split(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    candidates = []
    for i, tok in enumerate(tokens):
        clean = tok.strip(".,!?;:\"'()")
        if len(clean) >= 8 and clean.isalpha():
            low = clean.lower()
            for suf in COMPOUND_SUFFIXES:
                if low.endswith(suf) and len(clean) - len(suf) >= 3:
                    prefix = clean[: len(clean) - len(suf)]
                    suffix = clean[len(clean) - len(suf) :]
                    candidates.append((i, clean, f"{prefix} {suffix}"))
                    break
    if not candidates:
        return None
    i, old, new = rng.choice(candidates)
    out = list(tokens)
    out[i] = out[i].replace(old, new, 1)
    return out, "compound_split"


def _corrupt_reflexive(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    idxs = [i for i, t in enumerate(tokens) if t in REFLEXIVE_SWAPS]
    if not idxs:
        return None
    i = rng.choice(idxs)
    out = list(tokens)
    out[i] = REFLEXIVE_SWAPS[out[i]]
    return out, "reflexive_pronoun"


def _corrupt_preposition(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    idxs = [i for i, t in enumerate(tokens) if t in PREP_SWAPS and 0 < i < len(tokens) - 1]
    if not idxs:
        return None
    i = rng.choice(idxs)
    out = list(tokens)
    out[i] = PREP_SWAPS[out[i]]
    return out, "wrong_preposition"


def _corrupt_subordinate_adverb(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    # BIFF rule violation: "att han inte läser" -> "att han läser inte"
    candidates = []
    for i in range(len(tokens) - 3):
        if tokens[i].lower() in SUBORDINATORS:
            for j in range(i + 1, min(i + 4, len(tokens) - 1)):
                if tokens[j].lower() in SENTENCE_ADVERBS and tokens[j + 1].isalpha():
                    candidates.append(j)
                    break
    if not candidates:
        return None
    j = rng.choice(candidates)
    out = list(tokens)
    out[j], out[j + 1] = out[j + 1], out[j]
    return out, "subordinate_adverb_order"


def _corrupt_v2_order(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    # Fronted adverbial + verb + pronoun -> fronted adverbial + pronoun + verb
    if len(tokens) < 4 or tokens[0] not in FRONTED_ADVERBIALS:
        return None
    for i in range(1, min(4, len(tokens) - 1)):
        if tokens[i + 1].lower() in PRONOUNS and tokens[i].isalpha():
            out = list(tokens)
            out[i], out[i + 1] = out[i + 1], out[i]
            return out, "v2_violation"
    return None


def _corrupt_definiteness(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    candidates = []
    for i, tok in enumerate(tokens):
        clean = tok.strip(".,!?;:\"'()")
        if clean in DEFINITE_SWAPS:
            candidates.append((i, clean, DEFINITE_SWAPS[clean]))
    if not candidates:
        return None
    i, old, new = rng.choice(candidates)
    out = list(tokens)
    out[i] = out[i].replace(old, new, 1)
    return out, "definiteness"


def _corrupt_verb_form(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    candidates = []
    for i in range(len(tokens) - 1):
        w = tokens[i].lower()
        nxt = tokens[i + 1]
        clean = nxt.strip(".,!?;:\"'()")
        if w in ("har", "hade") and len(clean) >= 5:
            if clean.endswith("at"):
                candidates.append((i + 1, clean, clean[:-2] + "ade"))
            elif clean.endswith("it"):
                candidates.append((i + 1, clean, clean[:-2] + "er"))
        elif w in MODALS and len(clean) >= 4 and clean.endswith("a") and clean.isalpha():
            candidates.append((i + 1, clean, clean + "r"))
    if not candidates:
        return None
    i, old, new = rng.choice(candidates)
    out = list(tokens)
    out[i] = out[i].replace(old, new, 1)
    return out, "verb_form"


def _corrupt_word_drop_or_swap(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    if len(tokens) < 5:
        return None
    drop_idxs = [i for i in range(1, len(tokens) - 1) if tokens[i].lower() in DROP_WORDS]
    if drop_idxs and rng.random() < 0.65:
        i = rng.choice(drop_idxs)
        out = tokens[:i] + tokens[i + 1 :]
        return out, "missing_word"
    i = rng.randint(1, len(tokens) - 3)
    if tokens[i].isalpha() and tokens[i + 1].isalpha():
        out = list(tokens)
        out[i], out[i + 1] = out[i + 1], out[i]
        return out, "word_swap"
    return None


CORRUPTORS: List[Callable] = [
    _corrupt_gender,
    _corrupt_compound_split,
    _corrupt_reflexive,
    _corrupt_preposition,
    _corrupt_subordinate_adverb,
    _corrupt_v2_order,
    _corrupt_definiteness,
    _corrupt_verb_form,
    _corrupt_word_drop_or_swap,
]


def corrupt_sentence(text: str, n_errors: int, rng: random.Random) -> Optional[Tuple[str, List[str]]]:
    tokens = text.split()
    if len(tokens) < 4:
        return None
    applied = []
    cur = tokens
    order = list(CORRUPTORS)
    rng.shuffle(order)
    for fn in order:
        if len(applied) >= n_errors:
            break
        res = fn(cur, rng)
        if res is not None:
            new_toks, err_name = res
            if new_toks != cur:
                cur = new_toks
                applied.append(err_name)
    if len(applied) < n_errors:
        return None
    new_text = " ".join(cur)
    if new_text == text:
        return None
    return new_text, applied


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def map_dalaj_score(label: int, error_label: str) -> float:
    """Map DaLAJ-GED label + error_label to a continuous grammaticality score in [0, 1].
    Note: In sprakbanken-se/superlim-2 (dalaj-ged-superlim), label=0 means CORRECT
    and label=1 means INCORRECT (has grammatical error).
    """
    if label == 0:
        return 0.95
    el = (error_label or "").strip()
    if el == "P":
        return 0.50  # minor punctuation error
    if "," in el:
        return 0.25  # multiple error categories
    return 0.40  # single grammatical/morphological/syntactic/lexical/orthographic error


def score_for_n_errors(n_errors: int) -> float:
    return {0: 0.95, 1: 0.40, 2: 0.22, 3: 0.10}[n_errors]


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build Swedish grammaticality training and validation datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--starter-dir", type=str, default="starter_repo/data")
    parser.add_argument("--dalaj-train-limit", type=int, default=16000, help="Max balanced DaLAJ train examples")
    parser.add_argument("--synth-train-count", type=int, default=6000, help="Number of graded synthetic train examples")
    parser.add_argument("--synth-val-count", type=int, default=1200, help="Number of graded synthetic val examples")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    starter_dir = Path(args.starter_dir)

    # Load starter test set texts to guarantee zero data leakage
    forbidden_texts = set()
    test_path = starter_dir / "test.jsonl"
    if test_path.exists():
        for line in open(test_path, encoding="utf-8"):
            forbidden_texts.add(normalize_text(json.loads(line)["text"]).lower())
    print(f"Loaded {len(forbidden_texts)} held-out starter test texts for strict exclusion.")

    # Load DaLAJ-GED from SuperLim 2
    print("Loading sprakbanken-se/superlim-2 (dalaj-ged-superlim)...")
    ds = load_dataset("sprakbanken-se/superlim-2", "dalaj-ged-superlim")

    def clean_dalaj_split(split_name: str, exclude_set: set) -> List[dict]:
        seen = {}
        conflicts = set()
        raw_rows = []
        for row in ds[split_name]:
            txt = normalize_text(row["sentence"])
            low = txt.lower()
            if not txt or len(txt.split()) < 3 or low in exclude_set:
                continue
            lbl = int(row["label"])
            if low in seen and seen[low] != lbl:
                conflicts.add(low)
            else:
                seen[low] = lbl
                raw_rows.append((txt, low, lbl, row["meta"].get("error_label", ""), row["meta"].get("data_source", "")))

        deduped = []
        used = set()
        for txt, low, lbl, err_lbl, src in raw_rows:
            if low in conflicts or low in used:
                continue
            used.add(low)
            deduped.append({
                "text": txt,
                "score": map_dalaj_score(lbl, err_lbl),
                "label": "good" if lbl == 0 else "poor",
                "source": f"dalaj:{src}",
                "error_type": err_lbl if lbl == 1 else "none",
            })
        return deduped

    dalaj_val = clean_dalaj_split("dev", forbidden_texts)
    val_texts = {r["text"].lower() for r in dalaj_val}
    dalaj_train_all = clean_dalaj_split("train", forbidden_texts | val_texts)

    # Balance DaLAJ train and cap at dalaj_train_limit
    good_tr = [r for r in dalaj_train_all if r["label"] == "good"]
    poor_tr = [r for r in dalaj_train_all if r["label"] == "poor"]
    rng.shuffle(good_tr)
    rng.shuffle(poor_tr)
    half = min(len(good_tr), len(poor_tr), args.dalaj_train_limit // 2)
    dalaj_train = good_tr[:half] + poor_tr[:half]
    rng.shuffle(dalaj_train)
    print(f"DaLAJ train: {len(dalaj_train)} ({half} good, {half} poor) | DaLAJ val: {len(dalaj_val)}")

    # Generate graded synthetic multi-error data from clean DaLAJ sentences
    def build_graded_synthetic(clean_pool: List[dict], target_count: int, seed_offset: int) -> List[dict]:
        local_rng = random.Random(args.seed + seed_offset)
        pool = [r["text"] for r in clean_pool if len(r["text"].split()) >= 6]
        local_rng.shuffle(pool)
        out = []
        seen_synth = set()
        # Distribute across 0 (clean), 1, 2, 3 errors: 25% each
        per_bucket = target_count // 4
        # 0-error clean examples
        for txt in pool:
            if len(out) >= per_bucket:
                break
            low = txt.lower()
            if low not in seen_synth and low not in forbidden_texts:
                seen_synth.add(low)
                out.append({
                    "text": txt,
                    "score": score_for_n_errors(0),
                    "label": "good",
                    "source": "synthetic_clean",
                    "error_type": "none",
                })
        # 1, 2, 3 error examples
        for n_err in (1, 2, 3):
            added = 0
            local_rng.shuffle(pool)
            for txt in pool:
                if added >= per_bucket:
                    break
                res = corrupt_sentence(txt, n_err, local_rng)
                if res is None:
                    continue
                corrupted, errs = res
                low = corrupted.lower()
                if low in seen_synth or low in forbidden_texts:
                    continue
                seen_synth.add(low)
                out.append({
                    "text": corrupted,
                    "score": score_for_n_errors(n_err),
                    "label": "poor",
                    "source": f"synthetic_{n_err}err",
                    "error_type": ";".join(errs),
                })
                added += 1
        local_rng.shuffle(out)
        return out

    synth_train = build_graded_synthetic(good_tr, args.synth_train_count, seed_offset=100)
    val_good_pool = [r for r in dalaj_val if r["label"] == "good"]
    synth_val = build_graded_synthetic(val_good_pool, args.synth_val_count, seed_offset=200)
    print(f"Graded synthetic train: {len(synth_train)} | Graded synthetic val: {len(synth_val)}")

    # Load starter train.jsonl (478 examples)
    starter_train = []
    starter_train_path = starter_dir / "train.jsonl"
    if starter_train_path.exists():
        for line in open(starter_train_path, encoding="utf-8"):
            r = json.loads(line)
            txt = normalize_text(r["text"])
            if txt.lower() not in forbidden_texts:
                starter_train.append({
                    "text": txt,
                    "score": float(r["score"]),
                    "label": r["label"],
                    "source": "starter_train",
                    "error_type": r.get("error") or "none",
                })
    print(f"Starter train: {len(starter_train)}")

    # Combine & deduplicate training set (keep starter train + synthetic + dalaj)
    # Upsample starter_train x2 so its exact score calibration is well-represented without dominating
    combined_raw = dalaj_train + synth_train + starter_train * 2
    rng.shuffle(combined_raw)

    # Final leak check
    for name, rows in [
        ("train_combined", combined_raw),
        ("train_dalaj_only", dalaj_train),
        ("train_synthetic_only", synth_train),
        ("val_dalaj", dalaj_val),
        ("val_graded", synth_val),
    ]:
        overlap = sum(1 for r in rows if r["text"].lower() in forbidden_texts)
        assert overlap == 0, f"Data leakage detected in {name}: {overlap} rows!"
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        print(f"Wrote {out_dir / f'{name}.jsonl'} ({len(rows)} rows)")

    # Print score summary for train_combined
    scores = [r["score"] for r in combined_raw]
    print(
        f"train_combined summary: n={len(scores)}, "
        f"mean={sum(scores)/len(scores):.3f}, "
        f"good={sum(1 for r in combined_raw if r['label']=='good')}, "
        f"poor={sum(1 for r in combined_raw if r['label']=='poor')}"
    )


if __name__ == "__main__":
    main()
