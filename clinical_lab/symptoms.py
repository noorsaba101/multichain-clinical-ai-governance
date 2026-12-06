"""Shared symptom matching for MIMIC triage and live English prompts."""

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
VOCABULARY = ROOT / "config/symptom_vocabulary.json"
TARGET = re.compile(r"\b(?:influenza|flu|pneumonia|bronchitis|bronchiolitis|sinusitis|pharyngitis|tonsillitis)\b|\b(?:upper|lower) respiratory (?:tract )?infection\b", re.I)
BOUNDARY = re.compile(r"[.;!?\n]+|\b(?:but|however|except|although|yet|now|does have|do have|reports?)\b", re.I)
NEGATION = re.compile(r"\b(?:no(?!\s+(?:change|improvement|better|relief)\b)|den(?:y|ies|ied)|without|never had|negative for|(?:do(?:es)? not|don't|doesn't|didn't|did not)\s+(?:have|feel|report)|not (?:having|experiencing))\b", re.I)
AFTER = re.compile(r"^\s+(?:is |are |was |were )?(?:absent|denied|ruled out)\b")
UNCERTAIN = re.compile(r"\b(?:possible|possibly|maybe|might have|could have|concern for|rule out)\b")
OTHER_PERSON = re.compile(r"\b(?:my (?:mother|father|sister|brother|friend|wife|husband|partner|child|son|daughter)|family history of)\b")
SELF = re.compile(r"\b(?:i (?:have|feel|am)|patient (?:has|reports))\b")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("’", "'").casefold()
    return re.sub(r"[^\S\n]+", " ", text)


def source_character_ranges(text, normalized):
    """Map each normalized character to its half-open range in the source text."""
    characters, ranges = [], []
    for start, character in enumerate(text):
        end = start + 1
        for normalized_character in normalize(character):
            if normalized_character == " " and characters and characters[-1] == " ":
                ranges[-1] = (ranges[-1][0], end)
            else:
                characters.append(normalized_character)
                ranges.append((start, end))

    approximate = "".join(characters)
    if approximate == normalized:
        return ranges

    # Unicode normalization can compose adjacent source characters into one character.
    # Align only the changed middle so long matching runs never reach the sequence matcher.
    prefix = 0
    for original, canonical in zip(approximate, normalized):
        if original != canonical:
            break
        prefix += 1
    suffix = 0
    for original, canonical in zip(reversed(approximate[prefix:]), reversed(normalized[prefix:])):
        if original != canonical:
            break
        suffix += 1

    approximate_end, normalized_end = len(approximate) - suffix, len(normalized) - suffix
    aligned = ranges[:prefix]
    middle_ranges = ranges[prefix:approximate_end]
    matcher = SequenceMatcher(None, approximate[prefix:approximate_end], normalized[prefix:normalized_end],
                              autojunk=False)
    for op, left, right, start, end in matcher.get_opcodes():
        if op == "equal":
            aligned.extend(middle_ranges[left:right])
        elif left < right:
            source_range = (middle_ranges[left][0], middle_ranges[right - 1][1])
            aligned.extend([source_range] * (end - start))
        else:
            aligned.extend([None] * (end - start))
    aligned.extend(ranges[approximate_end:])
    return aligned


def mention_status(text, start, end):
    last = max((m.end() for m in BOUNDARY.finditer(text[:start])), default=0)
    scope = text[max(last, start - 90):start]
    if NEGATION.search(scope) or AFTER.match(text[end:]):
        return "negated"
    other = list(OTHER_PERSON.finditer(scope))
    if other and not SELF.search(scope, other[-1].end()):
        return "other_person"
    return "uncertain" if UNCERTAIN.search(scope) else "present"


class SymptomMatcher:
    def __init__(self, vocabulary=VOCABULARY, *, intake_aliases=None):
        self.vocabulary = Path(vocabulary)
        catalog = json.loads(self.vocabulary.read_text(encoding="utf-8"))["concepts"]
        self.ids = [c["id"] for c in catalog]
        self.index = {term: index for index, term in enumerate(self.ids)}
        self.labels = {c["id"]: c.get("label", c["aliases"][0]) for c in catalog}
        self.aliases = {
            normalize(alias): (c["id"],)
            for c in catalog if not TARGET.search(self.labels[c["id"]])
            for alias in c["aliases"] if not TARGET.search(alias)
        }
        shorthand = {"sob": ("SYMP:0019153",), "n/v": ("SYMP:0000458", "vomiting"),
                     "abd pn": ("SYMP:0000457",)}
        self.aliases.update({a: terms for a, terms in shorthand.items() if set(terms) <= self.index.keys()})
        if intake_aliases:
            self.aliases.update({normalize(alias): (term,) for alias, term in intake_aliases.items()
                                 if term in self.index})
        aliases = sorted(self.aliases, key=lambda a: (-len(a), a))
        self.pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, aliases)) + r")(?!\w)")

    def located_matches(self, normalized):
        for match in self.pattern.finditer(normalized):
            yield match.start(), match.end(), self.aliases[match.group()]

    def mentions(self, text):
        normalized = normalize(text)
        return [
            {"feature_id": term, "symptom": self.labels[term], "matched_text": normalized[start:end],
             "status": mention_status(normalized, start, end)}
            for start, end, terms in self.located_matches(normalized) for term in terms
        ]

    def active_indices(self, text):
        return sorted({self.index[m["feature_id"]] for m in self.mentions(text) if m["status"] == "present"})
