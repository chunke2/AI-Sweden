"""
Build a reproducible, large-scale, multi-source Swedish grammaticality scoring dataset.

Sources:
1. Full DaLAJ-GED (sprakbanken-se/superlim-2, config 'dalaj-ged-superlim'):
   Authentic Swedish L2 learner sentences with human grammatical error annotations
   and clean reference texts (SweLL gold + COCTAILL). All cleaned training rows
   are used; official 'dev' is kept for validation and official 'test' is kept
   strictly untouched as a blind real-human test benchmark.
2. Native Swedish Wikipedia prose (wikimedia/wikipedia, '20231101.sv', streaming):
   Clean formal Swedish sentences and 2-3 sentence mini-paragraphs, split cleanly
   into disjoint train and validation pools.
3. Deterministic graded synthetic corruptions (14 targeted Swedish grammar rules):
   Applies 1, 2, 3, or 4 distinct Swedish errors (gender, compound splitting /
   särskrivning, reflexives, prepositions, BIFF subordinate-clause adverb order,
   V2 inversion, definiteness, verb form, function-word omission/swap, predicative
   adjective agreement, double definiteness, analytic vs. synthetic comparatives,
   countable/uncountable quantifiers, and missing dummy subject 'det') mapped to
   continuous severity scores in [0, 1].
4. Starter training split (starter_repo/data/train.jsonl, 478 rows, upsampled x2).
   starter_repo/data/test.jsonl, DaLAJ dev, and DaLAJ test are strictly excluded
   and programmatically asserted to have zero overlap with any training split.

Usage:
    python build_dataset.py --seed 42 --output-dir data
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Callable, List, Optional, Set, Tuple

from datasets import load_dataset


# ---------------------------------------------------------------------------
# Targeted Swedish grammatical corruption rules (14 linguistic categories)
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
    "bordet", "bord", "pengar", "pengarna", "människor",
    "företag", "företaget", "samhälle", "samhället", "medarbetare",
    "området", "område", "kommun", "kommunen", "kyrkan", "kyrka",
    "stationen", "station", "skogen", "skog", "gatan", "gata",
    "historia", "historien", "forskning", "utbildning", "regeringen",
    "föreningen", "förbundet", "styrelsen", "centrum", "projektet",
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
    "kommunen": "kommun", "kyrkan": "kyrka", "floden": "flod", "ön": "ö",
    "delen": "del", "platsen": "plats", "världen": "värld", "regionen": "region",
    "gruppen": "grupp", "laget": "lag", "matchen": "match", "filmen": "film",
    "låten": "låt", "serien": "serie", "båten": "båt", "bron": "bro",
    "byggnaden": "byggnad", "målningen": "målning", "utställningen": "utställning",
}

SUBORDINATORS = {"att", "som", "om", "när", "eftersom", "medan", "innan", "fast"}
SENTENCE_ADVERBS = {"inte", "alltid", "aldrig", "ofta", "redan", "fortfarande", "ibland", "bara"}
PRONOUNS = {"jag", "du", "han", "hon", "vi", "ni", "de", "man", "det"}
FRONTED_ADVERBIALS = {
    "Igår", "Idag", "Imorgon", "Förra", "Efter", "Under", "Sedan",
    "Därför", "Nu", "Här", "Där", "Senare", "Tidigare", "Ofta", "Ibland",
    "Samtidigt", "Dessutom", "Numera", "Fortfarande", "Redan",
}
MODALS = {"ska", "kan", "måste", "vill", "bör", "skulle", "kunde", "ville"}
DROP_WORDS = {"är", "har", "var", "blev", "i", "på", "en", "ett", "till", "med"}

# New rule 10: Predicative adjective agreement (plural -a and neuter -t)
COPULAS = {"är", "var", "blev", "blir", "verkar", "känns", "ser"}
PLURAL_ADJ_TO_SG = {
    "stora": "stor", "små": "liten", "nya": "ny", "gamla": "gammal",
    "korta": "kort", "långa": "lång", "höga": "hög", "låga": "låg",
    "smutsiga": "smutsig", "rena": "ren", "trötta": "trött", "glada": "glad",
    "snabba": "snabb", "dyra": "dyr", "billiga": "billig", "viktiga": "viktig",
    "vanliga": "vanlig", "svåra": "svår", "enkla": "enkel", "tunga": "tung",
    "lätta": "lätt", "kalla": "kall", "varma": "varm", "öppna": "öppen",
    "stängda": "stängd", "klara": "klar", "färdiga": "färdig", "olika": "olik",
    "fina": "fin", "fula": "ful", "starka": "stark", "svaga": "svag",
    "rika": "rik", "fattiga": "fattig", "unga": "ung", "friska": "frisk",
    "sjuka": "sjuk", "kända": "känd", "okända": "okänd", "populära": "populär",
    "vanligare": "vanlig", "nöjda": "nöjd", "ledsna": "ledsen", "tysta": "tyst",
    "mörka": "mörk", "ljusa": "ljus", "mjuka": "mjuk", "hårda": "hård",
    "tjocka": "tjock", "tunna": "tunn", "breda": "bred", "smala": "smal",
    "blöta": "blöt", "torra": "torr", "säkra": "säker", "osäkra": "osäker",
    "aktiva": "aktiv", "passiva": "passiv", "tydliga": "tydlig", "dåliga": "dålig",
}
NEUTER_ADJ_TO_COMMON = {
    "stort": "stor", "nytt": "ny", "gammalt": "gammal", "kallt": "kall",
    "varmt": "varm", "svårt": "svår", "enkelt": "enkel", "viktigt": "viktig",
    "vanligt": "vanlig", "roligt": "rolig", "tråkigt": "tråkig", "möjligt": "möjlig",
    "omöjligt": "omöjlig", "tydligt": "tydlig", "dyrt": "dyr", "billigt": "billig",
    "långt": "lång", "högt": "hög", "lågt": "låg", "tungt": "tung",
    "lätt": "lätt", "snabbt": "snabb", "farligt": "farlig", "säkert": "säker",
    "fint": "fin", "dåligt": "dålig", "öppet": "öppen", "stängt": "stängd",
    "rent": "ren", "smutsigt": "smutsig", "mörkt": "mörk", "ljust": "ljus",
}

# New rule 12: Synthetic Swedish comparatives -> ungrammatical analytic "mer <base>"
COMPARATIVE_TO_ANALYTIC = {
    "större": "mer stor", "mindre": "mer liten", "kortare": "mer korta",
    "längre": "mer lång", "bättre": "mer bra", "sämre": "mer dålig",
    "äldre": "mer gammal", "yngre": "mer ung", "snabbare": "mer snabb",
    "dyrare": "mer dyr", "billigare": "mer billig", "viktigare": "mer viktig",
    "svårare": "mer svår", "enklare": "mer enkel", "högre": "mer hög",
    "lägre": "mer låg", "starkare": "mer stark", "svagare": "mer svag",
    "varmare": "mer varm", "kallare": "mer kall", "rikare": "mer rik",
    "tidigare": "mer tidig", "senare": "mer sen", "tydligare": "mer tydlig",
    "närmare": "mer nära", "bredare": "mer bred", "smalare": "mer smal",
    "lättare": "mer lätt", "tyngre": "mer tung", "nyare": "mer ny",
    "vanligare": "mer vanlig", "farligare": "mer farlig", "säkrare": "mer säker",
    "renare": "mer ren", "finare": "mer fin", "djupare": "mer djup",
}

# New rule 13: Countable vs uncountable quantifier confusion
QUANTIFIER_SWAPS = {
    "fler": "mer",
    "Fler": "Mer",
    "flera": "mycket",
    "Flera": "Mycket",
    "många": "mycket",
    "Många": "Mycket",
    "färre": "mindre",
    "Färre": "Mindre",
    "mycket": "många",
    "Mycket": "Många",
}

# New rule 14: Dummy subject 'Det' omission before impersonal/expletive verbs
DUMMY_SUBJECT_VERBS = {
    "är", "var", "finns", "fanns", "blir", "blev", "går", "gick",
    "kommer", "kom", "regnar", "regnade", "snöar", "snöade", "gör", "gjorde",
    "verkar", "verkade", "handlar", "handlade", "gäller", "gällde",
    "tar", "tog", "händer", "hände", "behövs", "krävs", "sägs",
}

# Safe definite noun suffix stripping for double-definiteness corruption
DOUBLE_DEF_EXCLUSIONS = {
    "mellan", "utan", "sedan", "redan", "innan", "genom", "under", "efter",
    "över", "samma", "andra", "första", "sista", "egen", "vatten", "öppen",
    "liten", "morgon", "afton", "sommar", "vinter", "syster", "dotter",
}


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


def _corrupt_predicative_adjective(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    """Violate Swedish predicative adjective agreement:
    - Plural subject + copula + plural adj ('är smutsiga' -> 'är smutsig')
    - Neuter 'det' + copula + neuter adj ('Det är kallt' -> 'Det är kall')
    """
    candidates = []
    for i in range(len(tokens) - 1):
        w = tokens[i].lower()
        if w not in COPULAS:
            continue
        # Look 1 or 2 tokens ahead (allowing an intensifier like 'mycket'/'väldigt'/'ganska')
        for offset in (1, 2):
            j = i + offset
            if j >= len(tokens):
                break
            if offset == 2 and tokens[i + 1].lower() not in {"mycket", "väldigt", "ganska", "ofta", "alltid", "inte", "helt", "för"}:
                continue
            clean = tokens[j].strip(".,!?;:\"'()")
            low = clean.lower()
            if low in PLURAL_ADJ_TO_SG and clean.islower():
                candidates.append((j, clean, PLURAL_ADJ_TO_SG[low]))
            elif i > 0 and tokens[i - 1].lower() == "det" and low in NEUTER_ADJ_TO_COMMON and clean.islower():
                rep = NEUTER_ADJ_TO_COMMON[low]
                if rep != low:
                    candidates.append((j, clean, rep))
    if not candidates:
        return None
    idx, old, new = rng.choice(candidates)
    out = list(tokens)
    out[idx] = out[idx].replace(old, new, 1)
    return out, "predicative_adj_agreement"


def _corrupt_double_definiteness(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    """Violate Swedish double definiteness:
    'den stora staden' -> 'den stora stad', 'det nya huset' -> 'det nya hus',
    'den enorma målningen' -> 'den enorma målning'.
    """
    candidates = []
    for i in range(len(tokens) - 2):
        art = tokens[i].lower()
        if art not in ("den", "det", "de"):
            continue
        adj = tokens[i + 1].strip(".,!?;:\"'()")
        noun_tok = tokens[i + 2]
        noun = noun_tok.strip(".,!?;:\"'()")
        low_noun = noun.lower()
        if not (adj.isalpha() and noun.isalpha() and adj.islower() and noun.islower()):
            continue
        if len(adj) < 3 or len(noun) < 5 or low_noun in DOUBLE_DEF_EXCLUSIONS:
            continue
        # First check exact dictionary
        if low_noun in DEFINITE_SWAPS:
            candidates.append((i + 2, noun, DEFINITE_SWAPS[low_noun]))
            continue
        # Morphological definite endings after 'den/det/de + adj'
        if art == "den" and low_noun.endswith(("ningen", "elsen", "heten", "ionen")):
            candidates.append((i + 2, noun, noun[:-2]))
        elif art == "den" and len(noun) >= 6 and low_noun.endswith("en") and not low_noun.endswith(("sen", "ten", "len", "ren")):
            candidates.append((i + 2, noun, noun[:-2]))
        elif art == "det" and len(noun) >= 6 and low_noun.endswith("et") and not low_noun.endswith("het"):
            candidates.append((i + 2, noun, noun[:-2]))
        elif art == "de" and len(noun) >= 7 and low_noun.endswith(("arna", "erna", "orna")):
            candidates.append((i + 2, noun, noun[:-2]))
    if not candidates:
        return None
    idx, old, new = rng.choice(candidates)
    out = list(tokens)
    out[idx] = out[idx].replace(old, new, 1)
    return out, "double_definiteness"


def _corrupt_comparative(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    """Replace synthetic Swedish comparative with ungrammatical analytic 'mer <adj>'."""
    candidates = []
    for i, tok in enumerate(tokens):
        clean = tok.strip(".,!?;:\"'()")
        low = clean.lower()
        if low in COMPARATIVE_TO_ANALYTIC and clean.islower():
            candidates.append((i, clean, COMPARATIVE_TO_ANALYTIC[low]))
    if not candidates:
        return None
    idx, old, new = rng.choice(candidates)
    out = list(tokens)
    out[idx] = out[idx].replace(old, new, 1)
    return out, "analytic_comparative"


def _corrupt_quantifier(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    """Swap countable vs uncountable Swedish quantifiers ('fler' -> 'mer', 'många' -> 'mycket')."""
    candidates = []
    for i, tok in enumerate(tokens):
        if tok in QUANTIFIER_SWAPS and i + 1 < len(tokens):
            nxt = tokens[i + 1].strip(".,!?;:\"'()")
            # Avoid replacing 'mycket' before adjectives/adverbs when it acts as intensifier ('mycket bra')
            if tok.lower() == "mycket" and (nxt.lower() in PLURAL_ADJ_TO_SG or nxt.lower() in NEUTER_ADJ_TO_COMMON or nxt.lower() in {"bra", "stor", "liten", "god", "väl", "mer", "mindre", "ofta", "snabbt", "långt", "högt"}):
                continue
            candidates.append(i)
    if not candidates:
        return None
    i = rng.choice(candidates)
    out = list(tokens)
    out[i] = QUANTIFIER_SWAPS[out[i]]
    return out, "quantifier_confusion"


def _corrupt_dummy_subject(tokens: List[str], rng: random.Random) -> Optional[Tuple[List[str], str]]:
    """Omit mandatory sentence-initial expletive/dummy subject 'Det' ('Det gör ont.' -> 'Gör ont.')."""
    if len(tokens) < 3 or tokens[0] != "Det":
        return None
    verb = tokens[1].lower()
    if verb not in DUMMY_SUBJECT_VERBS:
        return None
    out = [tokens[1].capitalize()] + tokens[2:]
    return out, "missing_dummy_subject"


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
    _corrupt_predicative_adjective,
    _corrupt_double_definiteness,
    _corrupt_comparative,
    _corrupt_quantifier,
    _corrupt_dummy_subject,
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
    n_tags = el.count(",") + 1 if el else 1
    if n_tags >= 3:
        return 0.15  # 3+ error categories
    if n_tags == 2:
        return 0.25  # 2 error categories
    return 0.40  # single grammatical/morphological/syntactic/lexical/orthographic error


def score_for_n_errors(n_errors: int) -> float:
    return {0: 0.95, 1: 0.42, 2: 0.24, 3: 0.12, 4: 0.06}[n_errors]


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Clean Swedish Wikipedia prose extraction (streaming, deterministic)
# ---------------------------------------------------------------------------

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")
BAD_WIKI_RE = re.compile(r"[|{}\[\]=<>*/\\]|http|www\.|ISBN|\(\s*\)|^\d")


def is_clean_swedish_sentence(s: str) -> bool:
    words = s.split()
    if not (7 <= len(words) <= 42):
        return False
    if not s[0].isupper() or s[-1] not in ".!?":
        return False
    if BAD_WIKI_RE.search(s):
        return False
    # Require predominantly alphabetic characters (avoid number/table heavy lines)
    alpha = sum(c.isalpha() for c in s)
    digits = sum(c.isdigit() for c in s)
    if alpha < len(s) * 0.72 or digits > 8:
        return False
    # Require common Swedish function words to guarantee authentic Swedish prose
    low_words = {w.strip(".,!?;:\"'()").lower() for w in words}
    if not (low_words & {"och", "är", "var", "det", "som", "att", "för", "med", "av", "på", "den", "ett", "har", "till"}):
        return False
    return True


def collect_wiki_swedish_texts(
    target_sentences: int,
    target_paragraphs: int,
    forbidden: Set[str],
) -> Tuple[List[str], List[str]]:
    """Deterministically stream clean Swedish Wikipedia sentences and 2-3 sentence paragraphs."""
    print(f"Streaming wikimedia/wikipedia (20231101.sv) for {target_sentences} sentences + {target_paragraphs} paragraphs...")
    stream = load_dataset("wikimedia/wikipedia", "20231101.sv", split="train", streaming=True)
    sentences: List[str] = []
    paragraphs: List[str] = []
    seen: Set[str] = set()

    for article in stream:
        if len(sentences) >= target_sentences and len(paragraphs) >= target_paragraphs:
            break
        raw_text = article.get("text") or ""
        for para in raw_text.split("\n"):
            para = normalize_text(para)
            if len(para) < 60 or BAD_WIKI_RE.search(para):
                continue
            sents = [normalize_text(x) for x in SENT_SPLIT_RE.split(para)]
            clean_sents = [x for x in sents if is_clean_swedish_sentence(x)]
            if not clean_sents:
                continue

            # Collect individual clean sentences (cap 2 per paragraph for topic diversity)
            if len(sentences) < target_sentences:
                for s in clean_sents[:2]:
                    low = s.lower()
                    if low not in seen and low not in forbidden:
                        seen.add(low)
                        sentences.append(s)
                        if len(sentences) >= target_sentences:
                            break

            # Collect clean 2-3 sentence mini-paragraphs (25-95 words)
            if len(paragraphs) < target_paragraphs and len(clean_sents) >= 2:
                chunk = " ".join(clean_sents[: min(3, len(clean_sents))])
                w_len = len(chunk.split())
                low = chunk.lower()
                if 24 <= w_len <= 95 and low not in seen and low not in forbidden:
                    seen.add(low)
                    paragraphs.append(chunk)

    print(f"Collected {len(sentences)} Wiki sentences and {len(paragraphs)} Wiki paragraphs.")
    return sentences, paragraphs


def main():
    parser = argparse.ArgumentParser(description="Build large-scale Swedish grammaticality datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--starter-dir", type=str, default="starter_repo/data")
    parser.add_argument("--dalaj-train-limit", type=int, default=0, help="0 = use all balanced DaLAJ train examples")
    parser.add_argument("--dalaj-synth-train", type=int, default=16000, help="Graded synthetic examples from DaLAJ clean")
    parser.add_argument("--wiki-synth-train", type=int, default=16000, help="Graded synthetic examples from Wikipedia Swedish")
    parser.add_argument("--val-graded-dalaj", type=int, default=1200, help="Graded val examples from DaLAJ dev clean")
    parser.add_argument("--val-graded-wiki", type=int, default=800, help="Graded val examples from held-out Wiki prose")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    starter_dir = Path(args.starter_dir)

    # 1. Load starter test set texts for strict zero-leakage exclusion
    forbidden_texts: Set[str] = set()
    test_path = starter_dir / "test.jsonl"
    if test_path.exists():
        for line in open(test_path, encoding="utf-8"):
            forbidden_texts.add(normalize_text(json.loads(line)["text"]).lower())
    print(f"Loaded {len(forbidden_texts)} held-out starter test texts for strict exclusion.")

    # 2. Load full DaLAJ-GED from SuperLim 2
    print("Loading sprakbanken-se/superlim-2 (dalaj-ged-superlim)...")
    ds = load_dataset("sprakbanken-se/superlim-2", "dalaj-ged-superlim")

    def clean_dalaj_split(split_name: str, exclude_set: Set[str]) -> List[dict]:
        seen = {}
        conflicts = set()
        raw_rows = []
        for row in ds[split_name]:
            txt = normalize_text(row["sentence"])
            err_lbl = (row["meta"].get("error_label") or "").strip()
            if err_lbl == "TA BORT":
                continue
            low = txt.lower()
            if not txt or len(txt.split()) < 3 or low in exclude_set:
                continue
            lbl = int(row["label"])
            if low in seen and seen[low] != lbl:
                conflicts.add(low)
            else:
                seen[low] = lbl
                raw_rows.append((txt, low, lbl, err_lbl, row["meta"].get("data_source", "")))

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

    dalaj_test = clean_dalaj_split("test", forbidden_texts)
    test_dalaj_texts = {r["text"].lower() for r in dalaj_test}

    dalaj_val = clean_dalaj_split("dev", forbidden_texts | test_dalaj_texts)
    val_dalaj_texts = {r["text"].lower() for r in dalaj_val}

    eval_forbidden = forbidden_texts | test_dalaj_texts | val_dalaj_texts
    dalaj_train_all = clean_dalaj_split("train", eval_forbidden)

    good_tr = [r for r in dalaj_train_all if r["label"] == "good"]
    poor_tr = [r for r in dalaj_train_all if r["label"] == "poor"]
    rng.shuffle(good_tr)
    rng.shuffle(poor_tr)
    half = min(len(good_tr), len(poor_tr))
    if args.dalaj_train_limit > 0:
        half = min(half, args.dalaj_train_limit // 2)
    dalaj_train = good_tr[:half] + poor_tr[:half]
    rng.shuffle(dalaj_train)
    print(
        f"DaLAJ train: {len(dalaj_train)} ({half} good, {half} poor) | "
        f"DaLAJ val(dev): {len(dalaj_val)} | DaLAJ test(blind): {len(dalaj_test)}"
    )

    # 3. Collect clean native Swedish Wikipedia prose (train & disjoint val pools)
    wiki_sents, wiki_paras = collect_wiki_swedish_texts(
        target_sentences=14000,
        target_paragraphs=5500,
        forbidden=eval_forbidden,
    )
    wiki_rng = random.Random(args.seed + 500)
    wiki_rng.shuffle(wiki_sents)
    wiki_rng.shuffle(wiki_paras)

    # Hold out 1,200 Wiki sentences + 400 Wiki paragraphs strictly for validation
    wiki_val_pool = wiki_sents[:1200] + wiki_paras[:400]
    wiki_train_pool = wiki_sents[1200:] + wiki_paras[400:]
    wiki_val_texts = {t.lower() for t in wiki_val_pool}
    all_forbidden_for_train = eval_forbidden | wiki_val_texts

    # 4. Deterministic graded multi-error synthetic generator
    def build_graded_synthetic(
        clean_texts: List[str],
        target_count: int,
        seed_offset: int,
        source_prefix: str,
        error_levels: Tuple[int, ...],
        exclude_set: Set[str],
    ) -> List[dict]:
        local_rng = random.Random(args.seed + seed_offset)
        pool = [t for t in clean_texts if len(t.split()) >= 6]
        local_rng.shuffle(pool)
        out = []
        seen_synth: Set[str] = set()
        per_bucket = target_count // (1 + len(error_levels))

        # Clean (0 errors)
        for txt in pool:
            if len(out) >= per_bucket:
                break
            low = txt.lower()
            if low not in seen_synth and low not in exclude_set:
                seen_synth.add(low)
                out.append({
                    "text": txt,
                    "score": score_for_n_errors(0),
                    "label": "good",
                    "source": f"{source_prefix}_clean",
                    "error_type": "none",
                })

        # Corrupted (1..k errors)
        for n_err in error_levels:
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
                if low in seen_synth or low in exclude_set:
                    continue
                seen_synth.add(low)
                out.append({
                    "text": corrupted,
                    "score": score_for_n_errors(n_err),
                    "label": "poor",
                    "source": f"{source_prefix}_{n_err}err",
                    "error_type": ";".join(errs),
                })
                added += 1

        local_rng.shuffle(out)
        return out

    synth_dalaj_train = build_graded_synthetic(
        [r["text"] for r in good_tr],
        target_count=args.dalaj_synth_train,
        seed_offset=100,
        source_prefix="synthetic_dalaj",
        error_levels=(1, 2, 3),
        exclude_set=all_forbidden_for_train,
    )
    synth_wiki_train = build_graded_synthetic(
        wiki_train_pool,
        target_count=args.wiki_synth_train,
        seed_offset=150,
        source_prefix="synthetic_wiki",
        error_levels=(1, 2, 3, 4),
        exclude_set=all_forbidden_for_train,
    )

    val_good_dalaj = [r["text"] for r in dalaj_val if r["label"] == "good"]
    val_graded_dalaj = build_graded_synthetic(
        val_good_dalaj,
        target_count=args.val_graded_dalaj,
        seed_offset=200,
        source_prefix="synthetic",
        error_levels=(1, 2, 3),
        exclude_set=forbidden_texts | test_dalaj_texts,
    )
    val_graded_wiki = build_graded_synthetic(
        wiki_val_pool,
        target_count=args.val_graded_wiki,
        seed_offset=250,
        source_prefix="synthetic_wiki",
        error_levels=(1, 2, 3),
        exclude_set=forbidden_texts | test_dalaj_texts,
    )
    val_graded = val_graded_dalaj + val_graded_wiki
    rng.shuffle(val_graded)
    val_graded_texts = {r["text"].lower() for r in val_graded}
    print(
        f"Graded synthetic train: DaLAJ={len(synth_dalaj_train)} + Wiki={len(synth_wiki_train)} | "
        f"Graded val: {len(val_graded)} (DaLAJ={len(val_graded_dalaj)}, Wiki={len(val_graded_wiki)})"
    )

    # 5. Load starter train.jsonl (478 examples, upsampled x2 to anchor calibration)
    starter_train = []
    starter_train_path = starter_dir / "train.jsonl"
    if starter_train_path.exists():
        for line in open(starter_train_path, encoding="utf-8"):
            r = json.loads(line)
            txt = normalize_text(r["text"])
            if txt.lower() not in (eval_forbidden | val_graded_texts):
                starter_train.append({
                    "text": txt,
                    "score": float(r["score"]),
                    "label": r["label"],
                    "source": "starter_train",
                    "error_type": r.get("error") or "none",
                })
    print(f"Starter train: {len(starter_train)}")

    # Combine training splits
    synth_all = synth_dalaj_train + synth_wiki_train
    combined_raw = dalaj_train + synth_all + starter_train * 2
    rng.shuffle(combined_raw)

    # Strict leak checks across ALL splits
    strict_eval_union = forbidden_texts | test_dalaj_texts | val_dalaj_texts | val_graded_texts
    for name, rows in [
        ("train_combined", combined_raw),
        ("train_dalaj_only", dalaj_train),
        ("train_synthetic_only", synth_all),
    ]:
        overlap = sum(1 for r in rows if r["text"].lower() in strict_eval_union)
        assert overlap == 0, f"Data leakage detected in {name}: {overlap} rows!"
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        print(f"Wrote {out_dir / f'{name}.jsonl'} ({len(rows)} rows)")

    for name, rows in [
        ("val_dalaj", dalaj_val),
        ("test_dalaj", dalaj_test),
        ("val_graded", val_graded),
    ]:
        overlap = sum(1 for r in rows if r["text"].lower() in forbidden_texts)
        assert overlap == 0, f"Leakage with starter test detected in {name}: {overlap} rows!"
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        print(f"Wrote {out_dir / f'{name}.jsonl'} ({len(rows)} rows)")

    scores = [r["score"] for r in combined_raw]
    print(
        f"train_combined summary: n={len(scores)}, "
        f"mean={sum(scores)/len(scores):.3f}, "
        f"good={sum(1 for r in combined_raw if r['label']=='good')}, "
        f"poor={sum(1 for r in combined_raw if r['label']=='poor')}"
    )


if __name__ == "__main__":
    main()
