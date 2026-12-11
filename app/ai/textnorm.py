"""Small text helpers shared by the rule engine and the symptom extractor."""
from __future__ import annotations

import re
import unicodedata

# Words that negate a symptom when they appear just before it ("no chest pain", "without fever")
# "don't / doesn't / haven't ..." (with or without the apostrophe) may have two words in between ("don't have any
# fever"), but never across "but / and": "I don't have fever but I have chest pain" keeps the chest pain.
# "can't / cannot" are deliberately NOT negations: "can't breathe" is a symptom, not a denial.
_CONTRACTIONS = r"\b(?:do|does|did|have|has|had|is|are|was|were)n'?t\b"
NEG_BEFORE = re.compile(r"(?:(?:\bno\b|\bnot\b|\bnever\b|\bwithout\b|\bdenies\b|\bdeny\b|\bnone\b|\bnor\b|\bnahi\b"
                        r"|\bnahin\b|\bno longer\b)(?:\s+\w+)?"  # at most one word: "no fever but chest pain" is NOT negated
                        r"|" + _CONTRACTIONS + r"(?:\s+(?!but\b|and\b|aur\b|par\b|lekin\b)\w+){0,2})\s*$")
# Hindi / Punjabi put the negation after the phrase ("सीने में दर्द नहीं है"), but
# "दर्द नहीं रुक रहा" (pain is not stopping) must not count as a negation.
NEG_AFTER = re.compile(r"^\s*(?:है\s*)?(?:नहीं|नही|ਨਹੀਂ|ਨਹੀ|nahi|nahin|nhi)(?!\s*(?:रुक|जा|हो रह|ਰੁਕ|ਜਾ|ruk))")


def normalize(text: str) -> str:
    """Lower-case, NFC-normalise, unify apostrophes and collapse whitespace."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def is_indic(term: str) -> bool:
    return any("ऀ" <= ch <= "੿" for ch in term)


def term_regex(term: str) -> re.Pattern:
    """Word-boundary regex for Latin terms; plain substring for Devanagari/Gurmukhi."""
    term = normalize(term)
    if is_indic(term):
        return re.compile(re.escape(term))
    escaped = re.escape(term).replace(r"\ ", r"\s+")
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])")


def find_unnegated(pattern: re.Pattern, text: str) -> re.Match | None:
    """First match of pattern in text that is not negated."""
    for m in pattern.finditer(text):
        before = text[max(0, m.start() - 30):m.start()]
        after = text[m.end():m.end() + 14]
        if NEG_BEFORE.search(before) or NEG_AFTER.match(after):
            continue
        return m
    return None
