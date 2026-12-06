"""Run the four local demo roles using text or a text-based PDF."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import uuid

import joblib
import numpy as np

from . import governance as grc
from .ner import BioBERTSymptomTagger
from .symptoms import ROOT, SymptomMatcher, mention_status, normalize, source_character_ranges
from .train import ABSTAIN, MODEL_DIR, vote


MAX_TEXT = 8000
MAX_PDF_BYTES = 5 * 1024 * 1024
INTAKE_ALIASES = {
    "loose stool": "diarrhea",
    "soreness in throat": "sore_throat",
    "soreness in the throat": "sore_throat",
    "mild fever": "fever",
}
IMPLAUSIBLE_CELSIUS = re.compile(r"\b(?:[6-9]\d|1[01]\d)(?:[.,]\d+)?\s*(?:[°º]\s*)?c(?:elsius)?\b", re.I)

BACK_PAIN = re.compile(
    r"\bpain (?:in|around|across) (?:(?:my|the|his|her|their|your) )?(?:(?:upper|mid|middle|lower) )?back\b"
)


DIAGNOSIS_GROUP_TITLES = {
    "influenza": "Influenza",
    "other_acute_respiratory_infection": "Other acute respiratory infection",
    "other_billed_condition": "Other condition",
}


def case_guidance(prediction):
    label = prediction["ensemble"]
    title = DIAGNOSIS_GROUP_TITLES.get(label, "No diagnosis group selected")
    if label == "influenza":
        explanation = "The model favored the influenza group. The catalog lists examples for clinician review."
    elif label == "other_acute_respiratory_infection":
        explanation = (
            "The model favored a broad respiratory infection group. Training labels in this group include "
            "the common cold, acute bronchitis, and pneumonia. The model predicts the group, so the cause remains uncertain."
        )
    elif label == "other_billed_condition":
        explanation = (
            "This is the catch-all group for emergency visits coded outside influenza and the selected acute respiratory infections. "
            "It includes many different labels, such as digestive conditions, injuries, and symptom-only codes. "
            "The cause remains uncertain."
        )
    else:
        explanation = {
            "fewer_than_two_supported_symptoms": "The input had too few symptoms the models could use.",
            "no_majority": "The models disagreed on the diagnosis group.",
            "no_configured_regional_catalog": "The selected country has no regional catalog configured in this demo.",
            "temperature_units_need_confirmation": (
                "The Celsius reading is implausible for a body temperature. Recheck the thermometer and enter the result with its unit."
            ),
        }.get(prediction["reason"], "The system could not select a diagnosis group.")
    return {
        "title": title,
        "explanation": explanation,
        "next_step": "If these are real symptoms, consult a clinician to assess the cause and discuss treatment.",
    }


def pdf_text(blob):
    if len(blob) > MAX_PDF_BYTES:
        raise ValueError("Use a text PDF smaller than 5 MB.")
    local_runtime = ROOT / "models/pdf_runtime"
    if local_runtime.is_dir() and str(local_runtime) not in sys.path:
        sys.path.insert(0, str(local_runtime))
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        raise ValueError("Install pypdf to enable local PDF intake.") from None
    try:
        document = PdfReader(io.BytesIO(blob))
        if document.is_encrypted or len(document.pages) > 12:
            raise ValueError("Use an unencrypted text PDF of at most 12 pages.")
        pages = [(page.extract_text() or "").replace("\r\n", "\n").strip() for page in document.pages]
        # Soft layout wraps can split a symptom phrase or break a negation scope.
        text = "\n\n".join(re.sub(r"(?<!\n)\n(?!\n)", " ", page) for page in pages).strip()
    except PyPdfError:
        raise ValueError("Could not read the uploaded PDF.") from None
    if not text:
        raise ValueError("No selectable text was found in the PDF. Paste the text or use a text PDF.")
    return text


class SymptomAgent:
    def __init__(self, neural=False):
        self.matcher = SymptomMatcher(intake_aliases=INTAKE_ALIASES)
        self.tagger = BioBERTSymptomTagger()
        self.neural = neural

    @property
    def extractor(self):
        if self.tagger.available:
            return "BioBERT with vocabulary normalization"
        return "Vocabulary fallback. Install the BioBERT tagger to enable neural extraction."

    def extract(self, text, *, include_locations=False):
        normalized = normalize(text)
        candidates = [(start, end, terms, "Vocabulary")
                      for start, end, terms in self.matcher.located_matches(normalized)]
        spans = self.tagger.extract(normalized) if self.tagger.available else []
        back_mentions = list(BACK_PAIN.finditer(normalized))
        for span in spans:
            start, end = span["start"], span["end"]
            span["status"] = mention_status(normalized, start, end)
            if span["label"] != "SYMPTOMS":
                continue
            # A tag such as "pain" can leave the location outside the entity boundary.
            back = next((match for match in back_mentions if start < match.end() and match.start() < end), None)
            if back:
                start, end = back.span()
            alias = "back pain" if back else normalized[start:end]
            terms = self.matcher.aliases.get(alias)
            if terms:
                candidates.append((start, end, terms, "BioBERT"))

        # Keep the most specific span when the vocabulary and the tagger overlap.
        selected = []
        for start, end, terms, source in sorted(candidates, key=lambda row: (row[0] - row[1], row[3])):
            if any(start < other_end and other_start < end for other_start, other_end, _, _ in selected):
                continue
            selected.append((start, end, terms, source))
        ranges = source_character_ranges(text, normalized) if include_locations and selected else []
        matches = []
        for start, end, terms, source in sorted(selected):
            mention = {
                "matched_text": normalized[start:end],
                "status": mention_status(normalized, start, end),
                "source": source,
            }
            if ranges and ranges[start] and ranges[end - 1]:
                source_start, source_end = ranges[start][0], ranges[end - 1][1]
                if normalize(text[source_start:source_end]) == mention["matched_text"]:
                    mention.update(start=source_start, end=source_end)
            matches.extend(
                {"feature_id": term, "symptom": self.matcher.labels[term], **mention}
                for term in terms
            )
        features = sorted({self.matcher.index[m["feature_id"]] for m in matches if m["status"] == "present"})
        return matches, features, spans if self.neural else []


class PredictionAgent:
    def __init__(self, matcher, model_dir=MODEL_DIR):
        # This is the project's own local joblib artifact, never a user upload.
        bundle = joblib.load(model_dir / "classifiers.joblib")
        digest = hashlib.sha256(matcher.vocabulary.read_bytes()).hexdigest()
        if bundle["vocabulary_sha256"] != digest or bundle["feature_ids"] != matcher.ids:
            raise ValueError("The vocabulary differs from the one used to train the model.")
        self.models = bundle["models"]
        self.indices = bundle["active_indices"]

    def predict(self, features, *, case_text=""):
        if IMPLAUSIBLE_CELSIUS.search(case_text):
            return {"model_outputs": {}, "class_scores": {}, "ensemble": ABSTAIN,
                    "reason": "temperature_units_need_confirmation"}
        supported = np.isin(self.indices, features)
        if int(supported.sum()) < 2:
            return {"model_outputs": {}, "class_scores": {}, "ensemble": ABSTAIN,
                    "reason": "fewer_than_two_supported_symptoms"}
        vector = supported.astype(np.uint8).reshape(1, -1)
        predictions = {}
        class_scores = {}
        for name, model in self.models.items():
            predictions[name] = str(model.predict(vector)[0])
            if hasattr(model, "predict_proba"):
                score_type = "probabilities"
                values = model.predict_proba(vector)[0]
            else:
                score_type = "decision_scores"
                values = model.decision_function(vector)[0]
            class_scores[name] = {
                score_type: {str(label): float(value) for label, value in zip(model.classes_, values, strict=True)}
            }
        consensus = vote(predictions.values())
        return {"model_outputs": predictions, "class_scores": class_scores, "ensemble": consensus,
                "reason": "majority_vote" if consensus != ABSTAIN else "no_majority"}


class GovernanceAgent:
    def __init__(self, rpc):
        self.rpc = rpc

    def open_requests(self, country, modes):
        grc.ready_filter(self.rpc)
        txid, bundle = grc.latest_policy(self.rpc)
        grc.snapshot(txid, bundle)
        requests = []
        for mode in modes:
            catalog, decision = grc.route(country, comparison=mode == "comparison")
            run_id = uuid.uuid4().hex
            event = grc.event_record(run_id, country, catalog, txid, decision, initial=True)
            request_tx = grc.publish_event(self.rpc, event)
            requests.append({"mode": mode, "run_id": run_id, "country": country, "catalog": catalog,
                             "decision": decision, "request_txid": request_tx})
        return txid, bundle, requests

    def finish(self, policy_txid, bundle, request, label):
        event = grc.event_record(request["run_id"], request["country"], request["catalog"],
                                 policy_txid, request["decision"])
        reference = grc.catalog_reference(request["catalog"], label, bundle)
        audit_tx = grc.publish_event(self.rpc, event)
        return {**request, **reference, "result_txid": audit_tx}


class Coordinator:
    def __init__(self, rpc=None, neural=False, model_dir=MODEL_DIR):
        self.symptoms = SymptomAgent(neural)
        self.prediction = PredictionAgent(self.symptoms.matcher, model_dir)
        self.governance = GovernanceAgent(rpc if rpc is not None else grc.RPC())

    def run(self, text, country, mode, *, include_locations=False):
        if not text.strip() or len(text) > MAX_TEXT:
            raise ValueError(f"Provide between 1 and {MAX_TEXT} characters.")
        if not re.fullmatch(r"[A-Z]{2}", country):
            raise ValueError("Choose a two-letter country code.")
        if mode not in {"governed", "comparison", "both"}:
            raise ValueError("Choose governed, comparison, or both.")
        modes = ("governed", "comparison") if mode == "both" else (mode,)
        policy_txid, bundle, requests = self.governance.open_requests(country, modes)
        trace = ["coordinator → governance: confirmed policy fetched and request event published"]
        if all(request["decision"] == "DENY" for request in requests):
            matches, features, neural = [], [], []
            extractor = None
            prediction = {"model_outputs": {}, "class_scores": {}, "ensemble": ABSTAIN,
                          "reason": "no_configured_regional_catalog"}
        else:
            matches, features, neural = self.symptoms.extract(text, include_locations=include_locations)
            extractor = self.symptoms.extractor
            trace += ["governance → symptom extraction: demo route approved",
                      "symptom extraction → classifier: present normalized features"]
            prediction = self.prediction.predict(features, case_text=text)
            trace.append("classifier → governance: experimental diagnosis-group output")
        catalogs = [self.governance.finish(policy_txid, bundle, req, prediction["ensemble"]) for req in requests]
        trace.append("governance → coordinator: reference results and audit transaction IDs")
        return {"policy_version": bundle["version"], "policy_txid": policy_txid, "trace": trace,
                "symptom_mentions": matches, "neural_symptom_spans": neural, "symptom_extractor": extractor,
                "present_feature_ids": [self.symptoms.matcher.ids[index] for index in features],
                "predictions": prediction, "guidance": case_guidance(prediction), "catalog_results": catalogs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    intake = parser.add_mutually_exclusive_group(required=True)
    intake.add_argument("--text")
    intake.add_argument("--text-file", type=Path, help="Read a UTF-8 prompt from a local file")
    intake.add_argument("--pdf", type=Path)
    parser.add_argument("--country", default="PK")
    parser.add_argument("--mode", choices=("governed", "comparison", "both"), default="both")
    parser.add_argument("--neural", action="store_true", help="Include raw BioBERT symptom spans in the output")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    try:
        if args.text_file is not None:
            text = args.text_file.read_text(encoding="utf-8-sig")
        elif args.pdf is not None:
            text = pdf_text(args.pdf.read_bytes())
        else:
            text = args.text
        result = Coordinator(neural=args.neural, model_dir=args.model_dir).run(text, args.country.upper(), args.mode)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Demo could not complete: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
