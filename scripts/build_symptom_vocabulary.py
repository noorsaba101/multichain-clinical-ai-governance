"""Build the project's symptom vocabulary from a pinned SYMP OBO release."""

import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RELEASE = "2026-07-30"
ONTOLOGY_URL = f"https://raw.githubusercontent.com/DiseaseOntology/SymptomOntology/v{RELEASE}/src/ontology/symp.obo"
ONTOLOGY_SHA256 = "09ac08ff1595e671826c6a4b8a5141f4609bea7f71e8393a1fea997bceabcc2b"
SYMPTOM_ROOT = "SYMP:0000462"
EXACT_SYNONYM = re.compile(r'^"((?:[^"\\]|\\.)*)"\s+EXACT(?:\s|\[)')
TERM_ID = re.compile(r"SYMP:\d{7}")

SEASONAL_IDS = {
    "fever": "SYMP:0000613",
    "cough": "SYMP:0000614",
    "chills": "SYMP:0019174",
    "sore_throat": "SYMP:0000505",
    "runny_nose": "SYMP:0000372",
    "nasal_congestion": "SYMP:0000869",
    "body_aches": "SYMP:0019161",
    "headache": "SYMP:0000504",
    "fatigue": "SYMP:0019177",
    "vomiting": "SYMP:0019145",
    "diarrhea": "SYMP:0000570",
}
# Keep these frequent complaint types and their project aliases in the teaching vocabulary.
INTAKE_ALIASES = {
    "SYMP:0000006": ["back hurts", "sore back"],
    "SYMP:0000040": ["blood in urine"],
    "SYMP:0000064": ["aching joints", "joint aches"],
    "SYMP:0000124": ["seizures"],
    "SYMP:0000177": ["feeling weak", "weak all over"],
    "SYMP:0000309": ["reduced appetite"],
    "SYMP:0000407": ["passed out"],
    "SYMP:0000437": ["ear pain", "ear hurts"],
    "SYMP:0000457": ["abd pain", "stomach pain", "belly pain", "stomach hurts"],
    "SYMP:0000458": ["nauseous", "feeling sick to my stomach"],
    "SYMP:0000485": ["painful urination", "burning when urinating", "burning when I pee"],
    "SYMP:0000487": ["rashes"],
    "SYMP:0000530": ["palpitations", "racing heart"],
    "SYMP:0000576": ["chest hurts", "pain in my chest"],
    "SYMP:0000604": ["wheeze"],
    "SYMP:0000610": ["feeling dizzy"],
    "SYMP:0000834": ["feeling numb"],
    "SYMP:0019153": ["short of breath", "hard to breathe", "trouble breathing"],
    "SYMP:0019180": ["constipated"],
}
# These exact synonyms in the source can carry a different meaning in a short prompt.
EXCLUDED_ALIASES = {"faint", "rubor", "erythema", "arthromyalgia"}


def parse_ontology(raw):
    if hashlib.sha256(raw).hexdigest() != ONTOLOGY_SHA256:
        raise ValueError(f"Ontology SHA256 mismatch. Use the pinned SYMP release {RELEASE}.")
    terms = {}
    for block in re.split(r"^\[Term\]\s*$", raw.decode("utf-8"), flags=re.MULTILINE)[1:]:
        fields = {}
        for line in block.splitlines():
            if line.startswith("["):
                break
            key, sep, value = line.partition(": ")
            if sep:
                fields.setdefault(key, []).append(value)
        term_id = fields.get("id", [""])[0]
        if TERM_ID.fullmatch(term_id) and "true" not in fields.get("is_obsolete", []):
            terms[term_id] = fields
    return terms


def symptom_depths(terms):
    children = {}
    for term_id, fields in terms.items():
        for relation in fields.get("is_a", []):
            parent = relation.split()[0]
            children.setdefault(parent, []).append(term_id)
    depths = {SYMPTOM_ROOT: 0}
    queue = deque([SYMPTOM_ROOT])
    while queue:
        parent = queue.popleft()
        for child in children.get(parent, []):
            if child not in depths:
                depths[child] = depths[parent] + 1
                queue.append(child)
    return depths


def clean_key(value):
    return " ".join(value.casefold().split())


def select_terms(terms, excluded_ids, reserved_names, limit):
    depths = symptom_depths(terms)
    ids = list(INTAKE_ALIASES)
    names = reserved_names | {clean_key(terms[term_id]["name"][0]) for term_id in ids}
    # Prefer shallow terms and then terms with definitions at the same depth.
    # This ordering is independent of the MIMIC cohort.
    candidates = sorted(
        (term_id for term_id in depths if term_id not in excluded_ids | INTAKE_ALIASES.keys()),
        key=lambda term_id: (
            depths[term_id], "def" not in terms[term_id],
            clean_key(terms[term_id]["name"][0]), term_id,
        ),
    )
    for term_id in candidates:
        if len(ids) >= limit:
            break
        term = terms[term_id]
        name = clean_key(term["name"][0])
        if (
            name in names or name == "symptom" or name.endswith(" symptom")
            or any("doid/symp duplicate" in note.casefold() for note in term.get("comment", []))
        ):
            continue
        ids.append(term_id)
        names.add(name)
    if len(ids) != limit:
        raise ValueError(f"Only {len(ids)} distinct ontology terms available for {limit} slots")
    return ids


def build_vocabulary(seed, terms):
    seasonal = []
    for concept in seed["concepts"]:
        term_id = SEASONAL_IDS[concept["id"]]
        label = terms[term_id]["name"][0]
        aliases = list(concept["aliases"])
        if clean_key(label) not in {clean_key(alias) for alias in aliases}:
            aliases.append(label)
        seasonal.append({
            **concept, "label": label, "ontology_id": term_id,
            "aliases": aliases, "sources": [*concept["sources"], "SYMP"],
        })
    preferred = {clean_key(alias) for c in seasonal for alias in c["aliases"]}
    curated = {clean_key(alias) for aliases in INTAKE_ALIASES.values() for alias in aliases}
    ids = select_terms(
        terms, set(SEASONAL_IDS.values()), preferred | curated, seed["maximum_features"] - len(seasonal)
    )
    preferred.update(clean_key(terms[term_id]["name"][0]) for term_id in ids)
    synonyms = {}
    for term_id in ids:
        exact = {match[1] for line in terms[term_id].get("synonym", [])
                 if (match := EXACT_SYNONYM.match(line)) and "\\" not in match[1]}
        synonyms[term_id] = {clean_key(alias) for alias in exact
                             if clean_key(alias) not in preferred | curated | EXCLUDED_ALIASES
                             and sum(char.isalpha() for char in alias) > 3}
    occurrences = Counter(alias for aliases in synonyms.values() for alias in aliases)
    concepts = list(seasonal)
    for term_id in ids:
        label = terms[term_id]["name"][0]
        aliases = [label, *INTAKE_ALIASES.get(term_id, []),
                   *sorted(alias for alias in synonyms[term_id] if occurrences[alias] == 1)]
        concepts.append({
            "id": term_id, "label": label, "ontology_id": term_id,
            "aliases": list(dict.fromkeys(clean_key(alias) for alias in aliases)),
            "sources": ["SYMP"],
        })
    owners = {}
    for concept in concepts:
        for alias in concept["aliases"]:
            key = clean_key(alias)
            if key in owners and owners[key] != concept["id"]:
                raise ValueError(f"Alias {alias!r} belongs to multiple concepts")
            owners[key] = concept["id"]
    return {
        "version": 1,
        "maximum_features": seed["maximum_features"],
        "sources": {
            **seed["sources"],
            "SYMP": {
                "title": "Symptom Ontology (SYMP)",
                "release": RELEASE,
                "url": ONTOLOGY_URL,
                "sha256": ONTOLOGY_SHA256,
                "license": "CC0-1.0",
            },
        },
        "concepts": concepts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obo", type=Path, required=True, help="Pinned SYMP release file")
    parser.add_argument("--output", type=Path, default=ROOT / "config" / "symptom_vocabulary.json")
    args = parser.parse_args()
    try:
        seed = json.loads((ROOT / "config" / "symptom_seed.json").read_text(encoding="utf-8"))
        result = build_vocabulary(seed, parse_ontology(args.obo.read_bytes()))
        with args.output.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Vocabulary build failed: {exc}\n")
    print(f"Wrote {len(result['concepts'])} concepts to {args.output}")


if __name__ == "__main__":
    main()
