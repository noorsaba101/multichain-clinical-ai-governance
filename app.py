"""Local browser entry point for the exam demonstration."""

from html import escape
import json
import re
from pathlib import Path

import streamlit as st

from clinical_lab.demo import Coordinator, DIAGNOSIS_GROUP_TITLES, case_guidance, pdf_text
from clinical_lab import governance as grc
from clinical_lab.policy_editor import (
    CLEAR_EXAMPLE, MAX_RULE_JSON, MAX_RULE_TEXT, RESTRICT_EXAMPLE, draft_manufacturer_rule,
)
from clinical_lab.symptoms import ROOT
from clinical_lab.train import MODEL_DIR


FLU_EXAMPLE = Path(__file__).with_name("samples") / "symptom_flu_winter_bus_commute.txt"
MASTER_POLICY = ROOT / "samples/policies/master_v3.json"
MODEL_NAMES = {"random_forest": "Random Forest", "svm": "SVM", "gradient_boosting": "Gradient Boosting"}


st.set_page_config(page_title="Clinical AI Governance Lab", layout="wide")
st.title("Clinical AI Governance Lab")


@st.cache_resource
def case_coordinator(neural):
    return Coordinator(neural=neural)


def render_model_outputs(prediction):
    class_scores = prediction.get("class_scores", {})
    rows = []
    for model, output in prediction["model_outputs"].items():
        model_name = escape(MODEL_NAMES.get(model, model))
        output_title = escape(DIAGNOSIS_GROUP_TITLES.get(output, output))
        scores = class_scores.get(model)
        score_cell = "Rerun the case to view scores."
        if scores:
            payload = escape(json.dumps(scores, indent=2), quote=False)
            score_cell = (f'<details><summary aria-label="View scores for {model_name}">'
                          f'View scores</summary><pre>{payload}</pre></details>')
        rows.append(f"<tr><th scope='row'>{model_name}</th><td>{output_title}</td><td>{score_cell}</td></tr>")

    st.html("""
        <style>
        .clinical-model-outputs { width: 100%; table-layout: fixed; border-collapse: collapse; font-size: .875rem; }
        .clinical-model-outputs th, .clinical-model-outputs td {
            text-align: left; vertical-align: top; padding: .5rem; overflow-wrap: anywhere;
            border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
        }
        .clinical-model-outputs thead th { background: color-mix(in srgb, currentColor 6%, transparent); }
        .clinical-model-outputs thead th:first-child { width: 25%; }
        .clinical-model-outputs thead th:last-child { width: 27%; }
        .clinical-model-outputs tbody th { font-weight: normal; }
        .clinical-model-outputs summary { cursor: pointer; }
        .clinical-model-outputs pre { margin: .5rem 0 0; white-space: pre-wrap; overflow-wrap: anywhere; }
        </style>
        <table class="clinical-model-outputs" aria-label="Model outputs and class scores">
          <thead><tr>
            <th scope="col">Model</th><th scope="col">Output</th><th scope="col">Class scores (JSON)</th>
          </tr></thead>
          <tbody>""" + "".join(rows) + "</tbody></table>")
    if class_scores:
        st.caption("Random Forest and Gradient Boosting show probability estimates. "
                   "SVM shows decision scores. The ensemble uses the three models' votes.")


def populate_case_description():
    state = st.session_state
    state.pop("case_pdf_error", None)
    upload = state.get("case_pdf")
    if upload is None:
        return

    state.pop("result", None)
    try:
        state["case_description"] = pdf_text(upload.getvalue())
    except (OSError, ValueError, RuntimeError) as exc:
        state["case_pdf_error"] = str(exc)


def render_case():
    st.caption("Use synthetic cases. Outputs are classroom predictions and reference entries for clinician review.")
    with st.container(border=True):
        text = st.text_area("Case or symptom description", placeholder="I have a cough, fever and body aches.",
                            key="case_description")
        st.file_uploader("Or upload a text PDF", type="pdf", key="case_pdf", on_change=populate_case_description,
                         help="Uploading a PDF replaces the description. You can edit its text before running.")
        pdf_error = st.session_state.get("case_pdf_error")
        if pdf_error:
            st.error(f"{pdf_error} Remove or replace the file to run a case.")
        country = st.selectbox("Country", ["PK", "US", "Other"])
        mode = st.selectbox("Catalog mode", ["both", "governed", "comparison"])
        neural = st.checkbox("Show local symptom tagger and BioBERT suggestions", value=True)
        submitted = st.button("Run case", type="primary", disabled=bool(pdf_error))
        run_example = st.button(
            "Run seasonal flu example", help="Runs a fictional case using the selected country and catalog mode."
        )

    if submitted or run_example:
        try:
            case = FLU_EXAMPLE.read_text(encoding="utf-8") if run_example else text
            with st.spinner("Fetching governance and processing the case locally…"):
                st.session_state["result"] = case_coordinator(neural).run(case, "XX" if country == "Other" else country, mode)
            st.session_state["ran_flu_example"] = run_example
        except (OSError, ValueError, RuntimeError) as exc:
            st.session_state.pop("result", None)
            st.error(str(exc))

    result = st.session_state.get("result")
    if result:
        if st.session_state.get("ran_flu_example"):
            st.caption("Case run: Winter bus commute (fictional seasonal flu example).")
        left, right = st.columns(2)
        with left:
            st.subheader("Symptoms")
            if result["symptom_mentions"]:
                st.dataframe(result["symptom_mentions"])
            else:
                st.write("No supported symptoms were activated.")
            if result["neural_symptom_spans"]:
                with st.expander("Neural spans and optional alias suggestions"):
                    st.json(result["neural_symptom_spans"])
        with right:
            st.subheader("Model outputs")
            pred = result["predictions"]
            if pred["model_outputs"]:
                render_model_outputs(pred)
            guidance = case_guidance(pred)
            st.write("Ensemble", guidance["title"])
            st.write(guidance["explanation"])
            st.info(guidance["next_step"])
        st.subheader("Regional and comparison results")
        catalog_results = result["catalog_results"]
        if pred["ensemble"] == "influenza":
            st.caption("The tables show reference entries in catalog order. The ensemble predicts the diagnosis group.")
        elif any(item["decision"] != "DENY" for item in catalog_results):
            st.info("The medicine catalog is used only when the ensemble selects influenza. "
                    "ALLOW means the regional lookup is permitted.")
        columns = st.columns(len(catalog_results))
        for column, item in zip(columns, catalog_results):
            with column:
                st.markdown(f"**{item['label']}**")
                if item["reference_items"]:
                    st.dataframe(item["reference_items"])
                elif item["decision"] == "DENY":
                    st.write("No regional catalog is configured for the selected country.")
                elif pred["ensemble"] == "influenza":
                    st.write("No entries in this catalog match the active rules.")
                st.caption(f"Decision: {item['decision']}")
                st.code(item["result_txid"], language=None)
        with st.expander("Governance policy and agent messages"):
            st.write(f"Policy version {result['policy_version']}")
            st.code(result["policy_txid"], language=None)
            for message in result["trace"]:
                st.write(message)
            st.json([{"mode": row["mode"], "request_txid": row["request_txid"], "result_txid": row["result_txid"]}
                     for row in result["catalog_results"]])


def load_policy_json(read_bytes):
    st.session_state.pop("policy_draft", None)
    st.session_state["approve_policy"] = False
    st.session_state.pop("policy_json_load_error", None)
    try:
        content = read_bytes()
        if len(content) > MAX_RULE_JSON * 4 + 3:
            raise ValueError(f"Use up to {MAX_RULE_JSON:,} characters of policy JSON.")
        text = content.decode("utf-8-sig")
        if len(text) > MAX_RULE_JSON:
            raise ValueError(f"Use up to {MAX_RULE_JSON:,} characters of policy JSON.")
        if not text.strip():
            raise ValueError("The policy JSON file is empty.")
    except UnicodeDecodeError:
        st.session_state["policy_json_load_error"] = "Upload a UTF-8 policy JSON file."
    except OSError:
        st.session_state["policy_json_load_error"] = "Could not read the policy JSON file."
    except ValueError as exc:
        st.session_state["policy_json_load_error"] = str(exc)
    else:
        st.session_state["policy_json_input"] = text


def apply_master_policy():
    load_policy_json(MASTER_POLICY.read_bytes)
    st.session_state["policy_upload_revision"] = st.session_state.get("policy_upload_revision", 0) + 1


def load_policy_upload(upload_key):
    upload = st.session_state.get(upload_key)
    if upload is not None:
        load_policy_json(upload.getvalue)


def render_policy_editor():
    st.subheader("Propose a Pakistan manufacturer rule")
    text_tab, json_tab = st.tabs(("Rule text", "Rule JSON"))
    with text_tab:
        st.caption(f'To clear a restriction, use "{CLEAR_EXAMPLE}"')
        text = st.text_area("Rule text", placeholder=RESTRICT_EXAMPLE, max_chars=MAX_RULE_TEXT).strip()
        preview_text = st.button("Preview text rule")
    with json_tab:
        st.caption("To change the allowed manufacturer, edit check.equals in a PK-MANUFACTURER rule. "
                   "A complete bundle restores settings. Choose the case country in Run case.")
        st.button("Apply master", on_click=apply_master_policy, disabled=not MASTER_POLICY.is_file(),
                  help="Load the saved version 3 JSON into the editor for review.")
        upload_key = f"policy_json_upload_{st.session_state.get('policy_upload_revision', 0)}"
        st.file_uploader("Upload policy JSON", type=["json"], key=upload_key,
                         on_change=load_policy_upload, args=(upload_key,))
        if "policy_json_load_error" in st.session_state:
            st.error(st.session_state["policy_json_load_error"])
        json_text = st.text_area("Policy JSON", max_chars=MAX_RULE_JSON, height=180,
                                 key="policy_json_input").strip()
        preview_json = st.button("Preview JSON rule")
    inputs = {"text": text, "json": json_text}
    if preview_text or preview_json:
        st.session_state.pop("policy_draft", None)
        st.session_state["approve_policy"] = False
        input_format = "json" if preview_json else "text"
        try:
            st.session_state["policy_draft"] = draft_manufacturer_rule(
                grc.RPC(), inputs[input_format], input_format=input_format
            )
        except (grc.GovernanceError, OSError) as exc:
            st.error(str(exc))

    draft = st.session_state.get("policy_draft")
    approved = False
    if draft and draft["text"] != inputs.get(draft.get("input_format", "text")):
        st.caption("Preview the edited rule before approving it.")
        draft = None
    if draft is not None:
        st.caption(f"Confirmed policy v{draft['base_version']} · transaction {draft['base_txid'][:12]}")
        if "restore_version" in draft:
            st.caption(f"Restore source v{draft['restore_version']} · publish as v{draft['bundle']['version']}")
        else:
            st.caption(f"Draft source: {draft.get('input_format', 'text').upper()}")
        st.table([{"Setting": "DRAP_PK manufacturer",
                   "Current": "All catalog manufacturers" if draft["previous"] == "ANY" else draft["previous"],
                   "Proposed": "All catalog manufacturers" if draft["manufacturer"] == "ANY" else draft["manufacturer"]}])
        with st.expander(f"Preview policy v{draft['bundle']['version']} JSON", expanded=True):
            st.json(draft["bundle"], expanded=False)
        approved = st.checkbox("I approve this policy update", key="approve_policy")

    if st.button("Approve and publish", type="primary", disabled=not approved):
        st.session_state.pop("policy_draft", None)
        try:
            rpc = grc.RPC()
            grc.ready_filter(rpc)
            txid = grc.submit_policy_update(rpc, draft["bundle"], expected_txid=draft["base_txid"])
        except (grc.GovernanceError, OSError) as exc:
            st.error(str(exc))
            st.caption("Check the policy stream before you preview and approve a new draft.")
        else:
            st.session_state["policy_receipt"] = {"txid": txid, "version": draft["bundle"]["version"]}
            st.rerun()

    receipt = st.session_state.get("policy_receipt")
    if receipt is not None:
        st.subheader(f"Policy v{receipt['version']} transaction")
        st.code(receipt["txid"], language=None)
        refresh = st.button("Check confirmation")
        if refresh or "status" not in receipt:
            try:
                item = grc.RPC().call("getstreamitem", grc.RULES_STREAM, receipt["txid"])
                if not item.get("valid", True):
                    receipt["status"] = ("error", "The node marked this stream item invalid.")
                elif item.get("confirmations", 0) > 0:
                    receipt["status"] = ("success", "Confirmed. New cases will read the latest confirmed policy.")
                else:
                    receipt["status"] = ("info", "Published and awaiting confirmation.")
            except grc.GovernanceError as exc:
                receipt["status"] = ("warning", f"Confirmation is not available yet. {exc}")
        kind, message = receipt["status"]
        if kind == "success":
            st.success(message)
        elif kind == "info":
            st.info(message)
        elif kind == "error":
            st.error(message)
        else:
            st.warning(message)


def render_streams():
    st.subheader("MultiChain streams")
    st.caption(f"Both streams are on {grc.CHAIN}. {grc.RULES_STREAM} holds policy versions. "
               f"{grc.EVENTS_STREAM} holds request and decision records.")
    if st.button("Read latest stream items"):
        st.session_state.pop("stream_items", None)
        try:
            rpc = grc.RPC()
            st.session_state["stream_items"] = {
                stream: rpc.call("liststreamitems", stream, False, 10, -10)
                for stream in (grc.RULES_STREAM, grc.EVENTS_STREAM)
            }
        except grc.GovernanceError as exc:
            st.error(str(exc))
    items = st.session_state.get("stream_items")
    if items is not None:
        st.caption("Up to 10 items per stream, newest first. Expand an item to see its JSON and transaction ID.")
        for stream, tab in zip((grc.RULES_STREAM, grc.EVENTS_STREAM), st.tabs((grc.RULES_STREAM, grc.EVENTS_STREAM))):
            with tab:
                if items[stream]:
                    st.json(items[stream][::-1], expanded=False)
                else:
                    st.write("This stream has no items.")


def render_model_performance(report, metrics_path):
    support = report["split_support"]
    equal_count = sum(row["visits"] for row in support["test_equal_counts"].values())
    covered_count = sum(row["visits"] for row in support["test_covered"].values())
    total_count = sum(row["visits"] for row in support["test_all"].values())
    accuracy, balanced_accuracy, coverage = st.columns(3)
    ensemble = report["models"]["ensemble"]
    accuracy.metric(f"Ensemble accuracy · {equal_count:,} equal-count visits",
                    f"{ensemble['equal_holdout_accuracy']:.2%}")
    balanced_accuracy.metric(f"Ensemble balanced accuracy · {covered_count:,} covered visits",
                             f"{ensemble['balanced_accuracy']:.2%}")
    coverage.metric("Held-out visits with a known feature", f"{report['test_symptom_coverage']:.2%}")
    st.caption(
        f"Equal-count accuracy is the share of correct predictions across "
        f"{report['equal_holdout_visits_per_class']:,} visits per class. Balanced accuracy is the "
        f"mean of the three class recalls across all {covered_count:,} covered visits. "
        f"The test split contained {total_count:,} visits before filtering for coverage."
    )

    model_names = {**MODEL_NAMES, "ensemble": "Majority-vote ensemble",
                   "majority_baseline": "Always predict the majority class"}
    st.dataframe([
        {"Model": model_names.get(key, key),
         "Equal-count accuracy": f"{value['equal_holdout_accuracy']:.2%}",
         "Balanced accuracy": f"{value['balanced_accuracy']:.2%}",
         "Influenza recall": f"{value['by_class']['influenza']['recall']:.2%}",
         "Other respiratory recall": f"{value['by_class']['other_acute_respiratory_infection']['recall']:.2%}",
         "Other-condition recall": f"{value['by_class']['other_billed_condition']['recall']:.2%}"}
        for key, value in report["models"].items()
    ], hide_index=True)
    st.caption(f"Saved from training in {metrics_path.relative_to(ROOT).as_posix()}. "
               "Each live case uses the fitted models. This table reports the held-out evaluation.")
    with st.expander("Saved metrics JSON"):
        st.json(report, expanded=False)


def render_data_and_training(report):
    st.subheader("MIMIC-IV-ED 2.2")
    st.markdown(
        "The full dataset pairs triage chief complaints with the first-listed ED diagnosis code. "
        "The open demo helped check the joins, but its 221 eligible visits from 63 patients "
        "contained zero influenza-coded visits. The full release supports training and testing all three classes. "
        "[PhysioNet dataset](https://physionet.org/content/mimic-iv-ed/2.2/)"
    )
    st.markdown(
        "**Three target labels.** Influenza includes first-listed influenza codes. "
        "Other acute respiratory infection includes codes such as common cold, acute bronchitis, and pneumonia. "
        "Other condition contains the remaining first-listed codes. "
        "Each model predicts one of these billing-code groups from the symptom features."
    )
    if report is None:
        return

    cohort, features, overlap = st.columns(3)
    cohort.metric("Labeled visits", f"{report['linked_visits']:,}")
    features.metric("Symptom features used in training",
                    f"{report['features_active_in_fit']:,} of {report['features_configured']:,}")
    overlap.metric("Patients in both splits", report["patient_overlap"])
    st.caption(
        f"The analysis cohort includes {report['linked_patients']:,} patients. "
        f"The 70/30 patient split assigned {report['train_patients']:,} patients to training "
        f"and {report['test_patients']:,} to the holdout. Each patient's visits stay together. "
        f"Resampling then gave each class {report['resampled_training_visits_per_class']:,} training examples."
    )
    support = report["split_support"]
    st.dataframe([
        {"Label": title, "Labeled visits": support["all_linked"][label]["visits"],
         "Unique training visits": support["train_unique_visits"][label]["visits"],
         "Resampled training examples": support["train_fitted"][label]["visits"],
         "Covered test visits": support["test_covered"][label]["visits"],
         "Equal-count test visits": support["test_equal_counts"][label]["visits"]}
        for label, title in DIAGNOSIS_GROUP_TITLES.items() if label in support["all_linked"]
    ], hide_index=True)
    st.caption("Influenza training examples include repeated visits. The equal-count test uses distinct held-out visits.")


def render_archive_governance():
    st.subheader("Catalog routing and enforcement")
    st.markdown(
        "The models vote on the diagnosis group. An influenza prediction opens a lookup in the saved medicine "
        "catalog. Python selects the route and applies the confirmed manufacturer rule to catalog entries. "
        "The MultiChain Stream Filter checks the audit fields and the Pakistan catalog requirement. "
        "A future optional LLM could explain entries that passed those checks."
    )
    st.dataframe([
        {"Catalog mode": "governed", "Lookup": "PK uses DRAP_PK. US uses FDA_US. Other has no regional route."},
        {"Catalog mode": "comparison", "Lookup": "Uses GLOBAL_REFERENCE and records a comparison audit event."},
        {"Catalog mode": "both", "Lookup": "Runs both lookups for the same model prediction and logs each separately."},
    ], hide_index=True)
    st.caption("ALLOW means the policy permits the lookup. The product list depends on the predicted group and the catalog rules.")
    st.markdown(
        "**Two streams on ClinicalGovernance.** `governance_rules` holds policy versions. "
        "`governance_events` holds request and decision records, including the policy transaction ID. "
        "Raw case descriptions and PDFs stay off-chain."
    )
    st.markdown(
        "| Version | Transaction prefix | Change |\n"
        "| --- | --- | --- |\n"
        "| 1 | `0ad547985efd` | Added `AUDIT-MINIMUM-DATA` and required `DRAP_PK` for Pakistan lookups. |\n"
        "| 2 | `1adf30ddbf13` | Added `PK-MANUFACTURER` with `check.equals = ARSONS`. |\n"
        "| 3 | `a639cfee7ee8` | Removed the manufacturer restriction and kept both baseline rules. |"
    )
    st.caption("These are the original three versions. Use MultiChain streams to check the latest confirmed policy.")


def render_exam_walkthrough():
    st.subheader("Show the effect of the Pakistan manufacturer rule")
    st.markdown("""
1. In **Run case**, choose **PK** and **both**, then click **Run seasonal flu example**. With the unrestricted baseline, the Pakistan panel shows five oseltamivir products and the international panel shows four active ingredients.
2. Under **Model outputs**, expand **View scores** for any classifier. Show the prediction and the three class values.
3. In **Policy editor → Rule text**, enter `For Pakistan, only show products from Arsons.` Click **Preview text rule**. Show the proposed `PK-MANUFACTURER` check and version, tick **I approve this policy update**, then click **Approve and publish**. Use **Check confirmation** to see when it is active.
4. Run the same seasonal flu example again. The Pakistan panel shows Arsomivir. The ensemble vote and the four international references stay the same.
5. In **MultiChain streams**, click **Read latest stream items**. In `governance_rules`, expand `data → json → rules` to show the new check. Match its outer `txid` to `data.json.policy_txid` in a new `governance_events` entry.
6. To restore the unrestricted baseline, use **Policy editor → Rule JSON → Apply master → Preview JSON rule**. Review and publish the proposed new version, check confirmation, then rerun the same case.
""")
    st.caption("If the starting policy already has a manufacturer restriction, restore the master before step 1.")
    st.markdown(
        "To show the editor's validation, preview `Require an eligibility field before lookup.` "
        "The editor explains that it needs a coded check and disables **Approve and publish**."
    )


def render_archive_commands():
    try:
        report_text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        st.info("Open REPORT.md in the repository for the exam commands.")
        return

    sections = dict(re.findall(r"^### ([^\n]+)\n(.*?)(?=^#{1,3} |\Z)", report_text, re.MULTILINE | re.DOTALL))
    st.caption("Use the copy icon on any command, then paste it into CMD or PowerShell as indicated.")
    for heading in ("Start and stop Streamlit", "Start the existing MultiChain node", "View streams from CMD"):
        st.subheader(heading)
        body = sections.get(heading, "").strip()
        if not body:
            st.info("See REPORT.md for the commands in this section.")
            continue

        parts = re.split(r"(^```(?:bat|powershell)\n.*?^```$)", body, flags=re.MULTILINE | re.DOTALL)
        for part in parts:
            part = part.strip()
            if part.startswith("```"):
                fence, *lines, _ = part.splitlines()
                for command in lines:
                    if command.strip():
                        st.code(command, language=fence[3:])
            elif part:
                st.markdown(part)


cases, editor, streams, archive = st.tabs(("Run case", "Policy editor", "MultiChain streams", "Archive"))
with cases:
    render_case()
with editor:
    render_policy_editor()
with streams:
    render_streams()
with archive:
    performance, training, statuses, governance, walkthrough, commands = st.tabs((
        "Model performance", "Data & training", "Symptom statuses",
        "Governance", "Exam walkthrough", "Commands",
    ))
    evaluation = None
    with performance:
        st.subheader("Held-out model results")
        metrics_path = MODEL_DIR / "metrics.json"
        try:
            report = json.loads(metrics_path.read_text(encoding="utf-8"))
            render_model_performance(report, metrics_path)
            evaluation = report
        except FileNotFoundError:
            st.info("The saved evaluation file is unavailable in this checkout.")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            st.error(f"Could not load saved evaluation metrics: {exc}")
    with training:
        render_data_and_training(evaluation)
    with statuses:
        st.dataframe([
            {"Status": "present", "Meaning": "Reported for the person being assessed.",
             "Example": "I have a cough."},
            {"Status": "negated", "Meaning": "Reported as absent.",
             "Example": "I have no cough."},
            {"Status": "uncertain", "Meaning": "Reported as a possibility.",
             "Example": "I might have chills."},
            {"Status": "other_person", "Meaning": "Reported for someone else.",
             "Example": "My sister has fever, cough, and body aches."},
        ], hide_index=True)
        st.caption("Prediction requires at least two distinct symptoms marked present that the fitted models can use. "
                   "Random Forest, SVM, and Gradient Boosting then vote on the diagnosis label.")
        st.markdown(
            "The vocabulary matcher assigns these statuses. DistilBERT and BioBERT provide optional text annotations "
            "for review. In the fictional family-story PDF, the sister's symptoms are marked as other_person. "
            "The speaker's denied cough and possible chills leave too few confirmed features for a vote."
        )
    with governance:
        render_archive_governance()
    with walkthrough:
        render_exam_walkthrough()
    with commands:
        render_archive_commands()
