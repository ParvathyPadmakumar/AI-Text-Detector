"""POS processing, stable UPOS IDs, and compact POS statistics."""
from __future__ import annotations

import math
import re
from collections import Counter

UPOS = ("PAD", "UNK", "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ",
        "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X")
POS2ID = {tag: i for i, tag in enumerate(UPOS)}
_TAGGER = None
_BIGRAMS = [(a, b) for a in UPOS[2:] for b in UPOS[2:]]
_TRIGRAMS = [(a, b, c) for a in UPOS[2:] for b in UPOS[2:] for c in UPOS[2:]]
FEATURE_NAMES = ([f"uni:{p}" for p in UPOS[2:]] + [f"bi:{a}-{b}" for a, b in _BIGRAMS]
                 + [f"tri:{a}-{b}-{c}" for a, b, c in _TRIGRAMS]
                 + [f"transition:{a}>{b}" for a, b in _BIGRAMS]
                 + ["pos_entropy", "token_count_log", "sentence_count_log"])


def tag_words(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Return UPOS tags and original character spans; use spaCy or a safe fallback."""
    global _TAGGER
    try:
        if _TAGGER is None:
            import spacy
            try:
                _TAGGER = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
            except OSError:
                _TAGGER = False
        if _TAGGER:
            doc = _TAGGER(text)
            return ([t.pos_ if t.pos_ in POS2ID else "UNK" for t in doc if not t.is_space],
                    [(t.idx, t.idx + len(t.text)) for t in doc if not t.is_space])
    except Exception:
        pass
    # The fallback keeps offsets and punctuation, while clearly remaining a shallow heuristic.
    tokens = list(re.finditer(r"\w+(?:['’]\w+)?|[^\w\s]", text, re.UNICODE))
    tags = []
    for token in tokens:
        word = token.group(0)
        if re.fullmatch(r"[^\w\s]", word): tag = "PUNCT"
        elif word.isdigit(): tag = "NUM"
        elif word.lower() in {"a", "an", "the"}: tag = "DET"
        elif word.lower() in {"and", "or", "but"}: tag = "CCONJ"
        elif word.lower() in {"is", "are", "was", "were", "be", "been", "am", "has", "have", "do"}: tag = "AUX"
        elif word.lower().endswith(("ed", "ing")): tag = "VERB"
        elif word[:1].isupper(): tag = "PROPN"
        else: tag = "UNK"
        tags.append(tag)
    return tags, [(m.start(), m.end()) for m in tokens]


def pos_features(tags: list[str], text: str = "") -> list[float]:
    counts = Counter(tag for tag in tags if tag in POS2ID and tag not in {"PAD", "UNK"})
    n = max(sum(counts.values()), 1)
    values = [counts[p] / n for p in UPOS[2:]]
    pairs = list(zip(tags, tags[1:]))
    triples = list(zip(tags, tags[1:], tags[2:]))
    values += [sum(pair == pattern for pair in pairs) / max(len(pairs), 1) for pattern in _BIGRAMS]
    values += [sum(triple == pattern for triple in triples) / max(len(triples), 1) for pattern in _TRIGRAMS]
    outgoing = Counter(a for a, _ in pairs)
    values += [sum(pair == pattern for pair in pairs) / max(outgoing[pattern[0]], 1) for pattern in _BIGRAMS]
    probs = [count / n for count in counts.values()]
    entropy = -sum(p * math.log(p + 1e-12) for p in probs)
    values += [entropy, math.log1p(len(tags)), math.log1p(len(re.findall(r"[.!?]+", text)))]
    return values


def aligned_pos_ids(text: str, offsets: list[tuple[int, int]]) -> list[int]:
    tags, spans = tag_words(text)
    ids = []
    for start, end in offsets:
        if end <= start:
            ids.append(POS2ID["PAD"]); continue
        match = next((tag for tag, (ws, we) in zip(tags, spans) if ws < end and we > start), "UNK")
        ids.append(POS2ID.get(match, POS2ID["UNK"]))
    return ids
