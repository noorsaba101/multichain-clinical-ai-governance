"""Report aggregate cohort and vocabulary coverage for MIMIC-IV-ED."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_VOCABULARY = REPO_ROOT / "config" / "symptom_seed.json"
ICD10_CHAPTERS = {
    "I": "circulatory",
    "J": "respiratory",
    "K": "digestive",
    "N": "genitourinary",
    "R": "symptoms_signs_and_abnormal_findings",
}
INFLUENZA_PREFIXES = {"9": {"487", "488"}, "10": {"J09", "J10", "J11"}}


def read_table(ed_dir, filename, fields):
    with gzip.open(ed_dir / filename, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(fields).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{filename} missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def stay_key(row):
    return row["subject_id"], row["stay_id"]


def unique_stays(rows, filename):
    indexed = {}
    stay_ids = set()
    for row in rows:
        key = stay_key(row)
        if not all(key) or key[1] in stay_ids:
            raise ValueError(f"{filename} contains a missing or duplicate stay identity")
        stay_ids.add(key[1])
        indexed[key] = row
    return indexed


def support(keys):
    return {"visits": len(keys), "patients": len({patient for patient, _ in keys})}


def coverage(complaints, concepts):
    concept_counts = {}
    matched_stays = set()
    for concept in concepts:
        aliases = [re.escape(alias) for alias in concept["aliases"]]
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(aliases) + r")(?!\w)", re.IGNORECASE)
        hits = {key for key, complaint in complaints.items() if pattern.search(complaint)}
        concept_counts[concept["id"]] = support(hits)
        matched_stays.update(hits)
    return {
        "method": "literal alias mentions, including possible negated mentions",
        "concepts_configured": len(concept_counts),
        "concepts_observed": sum(bool(count["visits"]) for count in concept_counts.values()),
        "any_mention": support(matched_stays),
        "by_concept": concept_counts,
    }


def audit_ed(ed_dir, vocab, summary_only=False):
    identity_columns = ("subject_id", "stay_id")
    stays = unique_stays(read_table(ed_dir, "edstays.csv.gz", identity_columns), "edstays")
    triage = unique_stays(
        read_table(ed_dir, "triage.csv.gz", (*identity_columns, "chiefcomplaint")), "triage"
    )
    diagnoses = read_table(
        ed_dir, "diagnosis.csv.gz", (*identity_columns, "seq_num", "icd_version", "icd_code")
    )
    if not triage.keys() <= stays.keys() or any(stay_key(row) not in stays for row in diagnoses):
        raise ValueError("Triage or diagnosis contains a stay absent from edstays")
    complaints = {
        key: row["chiefcomplaint"].strip() for key, row in triage.items() if row["chiefcomplaint"].strip()
    }
    first_listed = {}
    influenza_any = set()
    for row in diagnoses:
        version = row["icd_version"]
        code = row["icd_code"].strip().upper().replace(".", "")
        key = stay_key(row)
        if key not in complaints or not code or version not in INFLUENZA_PREFIXES:
            continue
        if code[:3] in INFLUENZA_PREFIXES[version]:
            influenza_any.add(key)
        if row["seq_num"] == "1":
            if key in first_listed:
                raise ValueError("Multiple first-listed diagnoses for one stay")
            first_listed[key] = version, code
    groups = {
        name: support({key for key, (version, code) in first_listed.items()
                       if version == "10" and code.startswith(prefix)})
        for prefix, name in ICD10_CHAPTERS.items()
    }
    code_counts = Counter(first_listed.values())
    max_support = max(code_counts.values(), default=0)
    matched_coverage = coverage({key: complaints[key] for key in first_listed}, vocab["concepts"])
    if summary_only:
        matched_coverage.pop("by_concept")
    coverage_key = "vocabulary_coverage" if "SYMP" in vocab.get("sources", {}) else "starter_vocabulary_coverage"
    return {
        "all_ed_stays": support(stays),
        "stays_with_complaint": support(complaints),
        "diagnosis_rows": len(diagnoses),
        "stays_with_complaint_and_first_listed_code": support(first_listed),
        "first_listed_code_versions": dict(Counter(version for version, _ in first_listed.values())),
        "distinct_first_listed_codes": len(code_counts),
        "max_visits_per_exact_first_listed_code": max_support,
        "first_listed_icd10_chapters": groups,
        "influenza_code_any_position_with_complaint": support(influenza_any),
        "influenza_code_first_position_with_complaint": support({
            key for key, (version, code) in first_listed.items() if code[:3] in INFLUENZA_PREFIXES[version]
        }),
        coverage_key: matched_coverage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ed-root", type=Path, required=True, help="Unpacked demo root or ed folder")
    parser.add_argument("--vocab", type=Path, default=SEED_VOCABULARY)
    parser.add_argument("--summary-only", action="store_true", help="Omit counts for individual concepts")
    args = parser.parse_args()
    ed_dir = args.ed_root / "ed" if (args.ed_root / "ed").is_dir() else args.ed_root
    try:
        with args.vocab.open(encoding="utf-8") as handle:
            vocab = json.load(handle)
        concepts = vocab["concepts"]
        if not 0 < len(concepts) <= vocab["maximum_features"] <= 517:
            raise ValueError("Vocabulary must contain between 1 and 517 concepts")
        if len({concept["id"] for concept in concepts}) != len(concepts):
            raise ValueError("Vocabulary contains duplicate concept IDs")
        if any(not concept["aliases"] or any(not alias.strip() for alias in concept["aliases"])
               for concept in concepts):
            raise ValueError("Every concept needs at least one nonempty alias")
        print(json.dumps(audit_ed(ed_dir, vocab, args.summary_only), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"Cohort audit failed: {exc}\n")


if __name__ == "__main__":
    main()
