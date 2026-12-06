"""Read-only checks for the two classroom demos."""

import json
from pickle import UnpicklingError

from . import governance as grc
from .demo import PredictionAgent, SymptomAgent
from .ner import BioBERTSymptomTagger


SMOKE_CASE = "I have fever, cough, chills, and muscle aches."
CHECK_ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError)


def check_node(name, connect, active_policy, verify):
    row = {"Node": name, "Status": "Needs attention", "Active policy": None, "Details": ""}
    bundle = None
    try:
        connection = connect()
        _, bundle = active_policy(connection)
        row["Active policy"] = f"v{bundle['version']}"
        row["Details"] = verify(connection, bundle)
        row["Status"] = "Ready"
    except CHECK_ERRORS as exc:
        row["Details"] = str(exc)
    return row, bundle


def verify_clinical(rpc, _bundle):
    grc.ready_filter(rpc)
    return "Connected. The clinical audit filter is active."


def check_referral_node():
    try:
        from .referral import public_identity
        from .referral_chain import CHAIN, MultiChainReferral, read_keys
    except ModuleNotFoundError as exc:
        if exc.name != "cryptography":
            raise
        return {
            "Node": "ReferralGovernance",
            "Status": "Needs setup",
            "Active policy": None,
            "Details": "Install the app requirements in the Python environment running Streamlit.",
        }

    def verify(chain, bundle):
        chain.ready()
        keys = read_keys()
        agents = bundle["agents"]
        if any(public_identity(keys[name]) != agent["key"] for name, agent in agents.items()):
            raise grc.GovernanceError("The local referral keys differ from the registered keys.")
        if not agents["scheduler"]["active"] or agents["scheduler-revoked"]["active"]:
            raise grc.GovernanceError("The regular and revoked Scheduling identities differ from the exam setup.")
        return "Connected. The audit filter and exam Scheduling identities are ready."

    row, _ = check_node(CHAIN, MultiChainReferral, MultiChainReferral.policy, verify)
    return row


def check_biobert():
    tagger = BioBERTSymptomTagger()
    if not tagger.available:
        return "Needs setup", "Run python -m clinical_lab.download_models to install the local tagger."
    try:
        spans = tagger.extract(SMOKE_CASE)
        if not any(span["label"] == "SYMPTOMS" for span in spans):
            return "Needs attention", "The tagger returned no symptom entities for the synthetic check."
    except CHECK_ERRORS as exc:
        return "Needs attention", str(exc)
    return "Ready", "The local tagger extracted symptoms from a synthetic check."


def check_classifiers():
    try:
        matcher = SymptomAgent().matcher
        predictor = PredictionAgent(matcher)
        result = predictor.predict(matcher.active_indices(SMOKE_CASE), case_text=SMOKE_CASE)
        if set(result["class_scores"]) != {"random_forest", "svm", "gradient_boosting"}:
            return "Needs attention", "The synthetic check did not return scores from all three classifiers."
    except (ImportError, EOFError, UnpicklingError, *CHECK_ERRORS) as exc:
        return "Needs attention", str(exc)
    return "Ready", "Random Forest, SVM, and Gradient Boosting returned class scores."


def catalog_counts(label, load_policy):
    row = {"Policy": label, "Products stored": None, "Influenza matches": None, "After policy": None, "Details": ""}
    try:
        counts = grc.catalog_reference("DRAP_PK", "influenza", load_policy())["counts"]
        row.update({"Products stored": counts["stored"], "Influenza matches": counts["indication_matches"],
                    "After policy": counts["after_policy"]})
    except CHECK_ERRORS as exc:
        row["Details"] = str(exc)
    return row


def inspect_demo(master_policy):
    clinical, active = check_node(grc.CHAIN, grc.RPC, grc.latest_policy, verify_clinical)
    referral = check_referral_node()
    models = []
    for component, check in (("BioBERT", check_biobert), ("Classifiers", check_classifiers)):
        status, details = check()
        models.append({"Check": component, "Status": status, "Details": details})

    catalog = [catalog_counts("Master baseline", lambda: json.loads(master_policy.read_text(encoding="utf-8")))]
    if active is not None:
        catalog.append(catalog_counts(f"Active clinical policy v{active['version']}", lambda: active))
    return {"nodes": [clinical, referral], "models": models, "catalog": catalog}
