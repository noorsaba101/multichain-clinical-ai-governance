"""Local browser entry point for the exam demonstration."""

from hashlib import sha256
from html import escape
from inspect import signature
import json
from random import choice
import re

import streamlit as st

from clinical_lab.demo import Coordinator, DIAGNOSIS_GROUP_TITLES, case_guidance, pdf_text
from clinical_lab import governance as grc
from clinical_lab.policy_editor import (
    CLEAR_EXCLUSIONS, DEFAULT_OLLAMA_MODEL, EXCLUSION_EXAMPLES, MAX_RULE_JSON, MAX_RULE_TEXT,
    RESTRICT_EXAMPLE, draft_policy_rule,
)
from clinical_lab.readiness import inspect_demo
from clinical_lab.symptoms import ROOT
from clinical_lab.train import MODEL_DIR


CASES_DIR = ROOT / "samples/cases"
FLU_SAMPLE_TITLES = {
    "symptom_influenza": "Influenza-like symptoms",
    "symptom_flu_bakery_night_shift": "Bakery night shift",
    "symptom_flu_hostel_roommates": "Hostel roommates",
    "symptom_flu_rainy_match_weekend": "Rainy match weekend",
    "symptom_flu_winter_bus_commute": "Winter bus commute",
}
MASTER_POLICY = ROOT / "samples/policies/master_v3.json"
MODEL_NAMES = {"random_forest": "Random Forest", "svm": "SVM", "gradient_boosting": "Gradient Boosting"}
COUNTRY_LABELS = {"PK": "Pakistan", "US": "United States", "XX": "Other country"}
CATALOG_VIEWS = {
    "both": (
        "Both catalogs",
        "Shows the policy-filtered country catalog alongside the international references for the same prediction.",
    ),
    "governed": (
        "Country catalog",
        "Uses the selected country's catalog under the active policy. Pakistan uses DRAP and the United States uses FDA references.",
    ),
    "comparison": (
        "International reference",
        "Shows the same international reference list for any selected country.",
    ),
}


@st.cache_resource
def case_coordinator(show_raw_spans):
    return Coordinator(neural=show_raw_spans)


def render_model_outputs(prediction):
    class_scores = prediction.get("class_scores", {})
    headers = ["<th scope='col'>Diagnosis group</th>"]
    votes = ["<th scope='row'>Model vote</th>"]
    score_columns = []
    for model, vote in prediction["model_outputs"].items():
        name = escape(MODEL_NAMES.get(model, model))
        title = escape(DIAGNOSIS_GROUP_TITLES.get(vote, vote))
        scores = class_scores.get(model, {})
        if "probabilities" in scores:
            score_type, values, value_format = "Probability estimate", scores["probabilities"], ".1%"
        else:
            score_type, values, value_format = "Decision score", scores.get("decision_scores", {}), "+.3f"
        subtitle = f"<span>{score_type}</span>" if values else ""
        headers.append(f"<th scope='col'>{name}{subtitle}</th>")
        votes.append(f"<td>{title}</td>")
        score_columns.append((vote, values, value_format))

    rows = ["<tr class='model-vote'>" + "".join(votes) + "</tr>"]
    if class_scores:
        for group, title in DIAGNOSIS_GROUP_TITLES.items():
            cells = [f"<th scope='row'>{escape(title)}</th>"]
            for vote, values, value_format in score_columns:
                value = values.get(group)
                if value is None:
                    cells.append("<td class='model-score' aria-label='Score unavailable'>&mdash;</td>")
                elif vote == group:
                    cells.append(f"<td class='model-score model-vote-score'><strong>{value:{value_format}}</strong></td>")
                else:
                    cells.append(f"<td class='model-score'>{value:{value_format}}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")

    st.html("""
        <style>
        .clinical-model-outputs { width: 100%; table-layout: fixed; border-collapse: separate;
            border-spacing: 0; font-size: .875rem; }
        .clinical-model-outputs th, .clinical-model-outputs td {
            padding: .5rem .375rem; vertical-align: middle; text-align: center; overflow-wrap: anywhere;
            border-bottom: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        }
        .clinical-model-outputs th:first-child { text-align: left; }
        .clinical-model-outputs thead th { background: color-mix(in srgb, currentColor 7%, transparent); }
        .clinical-model-outputs thead th:first-child { width: 34%; border-radius: .5rem 0 0 0; }
        .clinical-model-outputs thead th:last-child { border-radius: 0 .5rem 0 0; }
        .clinical-model-outputs thead span { display: block; font-size: .75rem; font-weight: normal; }
        .clinical-model-outputs tbody th { font-weight: normal; }
        .clinical-model-outputs .model-vote { background: color-mix(in srgb, currentColor 4%, transparent); }
        .clinical-model-outputs .model-vote th, .clinical-model-outputs .model-vote td { font-weight: 600; }
        .clinical-model-outputs .model-score { font-variant-numeric: tabular-nums; white-space: nowrap; }
        .clinical-model-outputs .model-vote-score { background: color-mix(in srgb, #176B73 16%, transparent); }
        </style>
        <table class="clinical-model-outputs" aria-label="Model votes and class scores">
          <thead><tr>""" + "".join(headers) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    if class_scores:
        st.caption("The ensemble uses model votes. SVM decision scores rank the diagnosis groups within SVM.")
        with st.expander("Raw model scores (JSON)"):
            st.json(class_scores)
    else:
        st.caption("Rerun the case to view class scores.")


def case_sample_files(directory):
    files = {}
    ordered = sorted(directory.glob("*"), key=lambda path: (path.stem.casefold(), path.suffix.casefold() != ".txt"))
    for path in ordered:
        if path.suffix.casefold() in {".txt", ".pdf"} and path.is_file():
            files.setdefault(path.stem.casefold(), path)
    return files


def load_case_sample(path):
    state = st.session_state
    state.pop("case_sample_error", None)
    try:
        if path.suffix.casefold() == ".pdf":
            text = pdf_text(path.read_bytes())
        else:
            text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            raise ValueError("The case description is empty.")
    except (OSError, ValueError, RuntimeError) as exc:
        state["case_sample_error"] = f"Could not load {path.name}. {exc}"
        return False
    state["case_description"] = text
    state.pop("case_pdf_error", None)
    state["case_pdf_revision"] = state.get("case_pdf_revision", 0) + 1
    return True


def prepare_flu_example(samples, flu_examples):
    selected = choice(flu_examples)
    st.session_state["case_sample"] = selected
    if load_case_sample(samples[selected]):
        st.session_state["case_catalog_mode"] = "both"


def populate_sample_description(samples):
    selection = st.session_state.get("case_sample")
    if selection is None:
        st.session_state.pop("case_sample_error", None)
    else:
        load_case_sample(samples[selection])


def populate_case_description(upload_key):
    state = st.session_state
    state.pop("case_pdf_error", None)
    upload = state.get(upload_key)
    if upload is None:
        return

    state["case_sample"] = None
    state.pop("case_sample_error", None)
    try:
        state["case_description"] = pdf_text(upload.getvalue())
    except (OSError, ValueError, RuntimeError) as exc:
        state["case_pdf_error"] = str(exc)


def render_drap_lookup(result):
    snapshot = result["snapshot"]
    counts = result["counts"]
    st.caption(f"Snapshot retrieved {snapshot['retrieved_on']} from {snapshot['pages']} public DRAP index pages. "
               f"[DRAP PharmaPrice Index]({snapshot['source']})")
    stored, matches, allowed = st.columns(3)
    stored.metric("Products stored", f"{counts['stored']:,}")
    matches.metric("Influenza matches", f"{counts['indication_matches']:,}")
    allowed.metric("After policy", f"{counts['after_policy']:,}")
    if result["reference_items"]:
        st.dataframe([
            {"Product": item["product"], "Ingredient": item["drug"], "Registration": item["registration"],
             "Manufacturer": item["manufacturer"], "Product listing": item["source"],
             "Evidence basis": f"{item['evidence_type']} ({item['evidence_authority']})",
             "Evidence": item["evidence_url"]}
            for item in result["reference_items"]
        ], hide_index=True, column_config={
            "Product listing": st.column_config.LinkColumn(display_text="DRAP listing"),
            "Evidence": st.column_config.LinkColumn(display_text="View evidence"),
        })
        st.caption("Ingredient-level references use guidance for the active ingredient. "
                   "Product-indication matches require documentation for that specific registration.")
    elif counts["indication_matches"]:
        st.write("The active policy excluded all influenza matches.")


def render_case_change_notice(notice, settings, last_settings):
    message = "Run again to apply changes."
    same_options = last_settings and all(
        settings[key] == last_settings[key] for key in ("country", "catalog_mode", "show_raw_spans")
    )
    if not same_options or "unsafe_allow_javascript" not in signature(st.html).parameters:
        if settings != last_settings:
            notice.warning(message)
        return

    digest = last_settings["text_digest"].hex()
    edited = str(settings["text_digest"] != last_settings["text_digest"]).lower()
    # Streamlit sends textarea changes on blur. Check focused edits locally against the last run's digest.
    with notice.container():
        with st.container(key="case_text_edit_notice"):
            st.html(f"""
                <style>
                .st-key-case_text_edit_notice:has(#case-text-status[data-edited="false"]) {{
                    display: none;
                }}
                </style>
                <span id="case-text-status" data-digest="{digest}" data-edited="{edited}" hidden></span>
                """ + """
                <script>
                (() => {
                    if (!window.crypto?.subtle) return;
                    const fieldSelector = ".st-key-case_description textarea";
                    const refresh = async (field) => {
                        const status = document.getElementById("case-text-status");
                        if (!field || !status) return;
                        const text = field.value;
                        const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
                        if (!status.isConnected || field.value !== text) return;
                        const hex = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
                        status.dataset.edited = String(hex !== status.dataset.digest);
                    };
                    refresh(document.querySelector(fieldSelector));
                    const root = document.documentElement;
                    if (root.hasAttribute("data-case-edit-listener")) return;
                    root.setAttribute("data-case-edit-listener", "");
                    document.addEventListener("input", ({ target }) => {
                        if (target.matches(fieldSelector)) refresh(target);
                    });
                })();
                </script>
                """, unsafe_allow_javascript=True)
            st.warning(message)


def render_case():
    st.caption("Outputs are classroom predictions and reference entries for clinician review.")
    samples = case_sample_files(CASES_DIR)
    flu_examples = tuple(stem for stem in FLU_SAMPLE_TITLES if stem in samples)
    upload_key = f"case_pdf_{st.session_state.get('case_pdf_revision', 0)}"

    with st.container(border=True):
        text = st.text_area("Case or symptom description", placeholder="I have a cough, fever and body aches.",
                            key="case_description")
        upload_column, sample_column = st.columns(2)
        with upload_column:
            st.file_uploader("Upload a text PDF", type="pdf", key=upload_key, on_change=populate_case_description,
                             args=(upload_key,),
                             help="Uploading a PDF replaces the description. You can edit its text before running.")
        with sample_column:
            selected_sample = st.selectbox(
                "Sample case", tuple(samples), index=None, key="case_sample",
                format_func=lambda stem: samples[stem].name,
                placeholder="Choose a sample case" if samples else "No sample cases found",
                disabled=not samples, on_change=populate_sample_description, args=(samples,),
                help="Select a TXT or PDF from samples/cases to fill the description.",
            )
            st.button("Refresh samples", help="Refresh the list after adding files to samples/cases.")
        pdf_error = st.session_state.get("case_pdf_error")
        sample_error = st.session_state.get("case_sample_error")
        if selected_sample is None:
            st.session_state.pop("case_sample_error", None)
        if pdf_error:
            st.error(f"{pdf_error} Remove or replace the file to run a case.")
        if sample_error:
            st.error(f"{sample_error} Clear the selection or choose another sample.")
        country_column, mode_column = st.columns(2)
        with country_column:
            country = st.selectbox(
                "Country", tuple(COUNTRY_LABELS), format_func=COUNTRY_LABELS.__getitem__,
                help="Country catalogs are available for Pakistan and the United States.",
            )
        with mode_column:
            mode = st.selectbox(
                "Catalogs to show", tuple(CATALOG_VIEWS), format_func=lambda choice: CATALOG_VIEWS[choice][0],
                key="case_catalog_mode",
            )
            st.caption(CATALOG_VIEWS[mode][1])
        neural = st.checkbox("Show raw BioBERT spans", value=True)
        if "horizontal" in signature(st.container).parameters:
            run_action = example_action = st.container(horizontal=True, gap="small")
        else:
            run_action, example_action = st.columns((1, 5))
        with run_action:
            submitted = st.button("Run case", type="primary", disabled=bool(pdf_error or sample_error))
        with example_action:
            run_example = st.button(
                "Run seasonal flu example", disabled=not flu_examples,
                help="Runs a random seasonal flu sample with Both catalogs for the selected country.",
                on_click=prepare_flu_example, args=(samples, flu_examples),
            )

    # Replace the previous warning before starting a potentially slow run.
    change_notice = st.empty()
    settings = {
        "text_digest": sha256(text.encode("utf-8")).digest(),
        "country": country,
        "catalog_mode": mode,
        "show_raw_spans": neural,
    }
    if submitted or (run_example and not sample_error):
        try:
            with st.spinner("Fetching governance and processing the case locally…"):
                result = case_coordinator(neural).run(text, country, mode)
            st.session_state["result"] = {
                **result,
                "run_settings": settings,
                "flu_example_title": FLU_SAMPLE_TITLES.get(selected_sample) if run_example else None,
            }
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))

    result = st.session_state.get("result")
    if result:
        last_settings = result.get("run_settings")
        summary = ["Last run"]
        if last_settings:
            summary.extend((
                COUNTRY_LABELS[last_settings["country"]],
                CATALOG_VIEWS[last_settings["catalog_mode"]][0],
            ))
        summary.append(f"Policy v{result['policy_version']}")
        render_case_change_notice(change_notice, settings, last_settings)
        st.markdown(f"**{' · '.join(summary)}**")
        flu_title = result.get("flu_example_title")
        if "flu_example_title" not in result and result.get("ran_flu_example", st.session_state.get("ran_flu_example", False)):
            flu_title = "Winter bus commute"
        if flu_title:
            st.caption(f"Case run: {flu_title} (fictional seasonal flu example).")
        left, right = st.columns(2)
        with left:
            st.subheader("Symptoms")
            if result.get("symptom_extractor"):
                st.caption(result["symptom_extractor"])
            if result["symptom_mentions"]:
                st.dataframe(result["symptom_mentions"])
            else:
                st.write("No supported symptoms were activated.")
            if result["neural_symptom_spans"]:
                with st.expander("Raw BioBERT spans"):
                    st.json(result["neural_symptom_spans"])
        with right:
            st.subheader("Model outputs")
            pred = result["predictions"]
            guidance = case_guidance(pred)
            st.markdown(f"**Ensemble** · {guidance['title']}")
            if pred["model_outputs"]:
                render_model_outputs(pred)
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
                if item.get("snapshot"):
                    render_drap_lookup(item)
                elif item["reference_items"]:
                    st.dataframe(item["reference_items"])
                elif item["decision"] == "DENY":
                    st.write("No regional catalog is configured for the selected country.")
                elif pred["ensemble"] == "influenza":
                    st.write("No entries in this catalog match the active rules.")
                st.caption(f"Decision: {item['decision']}")
                st.caption("MultiChain decision transaction ID")
                st.code(item["result_txid"], language=None)
        st.caption(
            f"To verify a recent decision, match its transaction ID to the **txid** in "
            f"**MultiChain streams → Read latest stream items → {grc.EVENTS_STREAM}**."
        )
        with st.expander("Governance policy and agent messages"):
            st.write(f"Policy version {result['policy_version']}")
            st.caption(f"MultiChain policy transaction ID in `{grc.RULES_STREAM}`")
            st.code(result["policy_txid"], language=None)
            for message in result["trace"]:
                st.write(message)
            st.caption(f"MultiChain request and decision transaction IDs in `{grc.EVENTS_STREAM}`")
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
    st.subheader("Draft a Pakistan catalog rule")
    text_tab, json_tab = st.tabs(("Rule text", "Rule JSON"))
    with text_tab:
        st.caption("Allow one manufacturer or exclude a manufacturer, ingredient, or registration number.")
        with st.expander("Example commands"):
            for example in (*EXCLUSION_EXAMPLES, CLEAR_EXCLUSIONS):
                st.code(example, language=None)
        text = st.text_area("Rule text", placeholder=RESTRICT_EXAMPLE, max_chars=MAX_RULE_TEXT).strip()
        use_ollama = st.checkbox("Draft with local Ollama", help="Send the rule text to the local model for a JSON draft.")
        ollama_model = st.text_input("Ollama model", value=DEFAULT_OLLAMA_MODEL, max_chars=80).strip() if use_ollama else None
        preview_text = st.button("Preview text rule", disabled=use_ollama and not ollama_model)
    with json_tab:
        st.caption("Paste one supported rule to update it, or a complete bundle to restore a saved policy.")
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
            st.session_state["policy_draft"] = draft_policy_rule(
                grc.RPC(), inputs[input_format], input_format=input_format,
                ollama_model=ollama_model if preview_text else None,
            )
        except (grc.GovernanceError, OSError) as exc:
            st.error(str(exc))

    draft = st.session_state.get("policy_draft")
    approved = False
    if draft and ("changes" not in draft or draft["text"] != inputs.get(draft["input_format"])
                  or (draft["input_format"] == "text" and draft.get("ollama_model") != ollama_model)):
        st.caption("Preview the edited rule before approving it.")
        draft = None
    if draft is not None:
        st.caption(f"Confirmed policy v{draft['base_version']} · transaction {draft['base_txid'][:12]}")
        if "restore_version" in draft:
            st.caption(f"Restore source v{draft['restore_version']} · publish as v{draft['bundle']['version']}")
        else:
            source = draft["ollama_model"] or draft["input_format"].upper()
            st.caption(f"Draft source: {source}")
        st.table(draft["changes"])
        st.caption(f"Pakistan influenza catalog products: {draft['products_before']} → {draft['products_after']}")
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
        f"Raw accuracy is the share of correct predictions on those {covered_count:,} visits using their original class mix. "
        f"The test split contained {total_count:,} visits before filtering for coverage."
    )

    model_names = {**MODEL_NAMES, "ensemble": "Majority-vote ensemble",
                   "majority_baseline": "Always predict the majority class"}
    st.dataframe([
        {"Model": model_names.get(key, key),
         "Equal-count accuracy": f"{value['equal_holdout_accuracy']:.2%}",
         "Balanced accuracy": f"{value['balanced_accuracy']:.2%}",
         "Raw accuracy": f"{value['accuracy']:.2%}",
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
    st.markdown(
        "**Pneumonia within the respiratory group.** In the full MIMIC-IV-ED 2.2 analysis cohort, "
        "**7,486 of 12,582** visits in Other acute respiratory infection had a first-listed pneumonia code "
        "(ICD-9-CM 480–486 or ICD-10-CM J12–J18). The count covers pneumonia broadly. "
        "Community-acquired status requires separate clinical documentation. The current models predict "
        "the broader group, so a pneumonia medicine lookup would need a separately confirmed condition."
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
        {"Catalogs to show": CATALOG_VIEWS["governed"][0],
         "Lookup": "Pakistan uses DRAP_PK. The United States uses FDA_US. For another country, use International reference."},
        {"Catalogs to show": CATALOG_VIEWS["comparison"][0],
         "Lookup": "Uses GLOBAL_REFERENCE and records a comparison audit event."},
        {"Catalogs to show": CATALOG_VIEWS["both"][0],
         "Lookup": "Runs both lookups for the same model prediction and logs each separately."},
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
1. In **Run case**, choose **Pakistan**, then click **Run seasonal flu example** beside **Run case**. It picks a seasonal flu sample at random and selects **Both catalogs**. The Pakistan panel shows the stored-product count, the influenza matches, and the products after policy. The international panel shows four active ingredients.
2. Under **Model outputs**, show the ensemble result, each model vote, and the scores for the three diagnosis groups. Expand **Raw model scores (JSON)** for the unrounded values.
3. In **Smart contract policy → Rule text**, enter `For Pakistan, only show products from Arsons.` Click **Preview text rule**. Show the proposed `PK-MANUFACTURER` check and version, tick **I approve this policy update**, then click **Approve and publish**. Use **Check confirmation** to see when it is active.
4. Click **Run case** to rerun the same description and catalog settings. The Pakistan panel shows Arsomivir. Point out that only the **After policy** count changed. The ensemble vote and the four international references stay the same.
5. In **MultiChain streams**, click **Read latest stream items**. In `governance_rules`, expand `data → json → rules` to show the new check. Match its outer `txid` to `data.json.policy_txid` in a new `governance_events` entry.
6. To restore the unrestricted baseline, use **Smart contract policy → Rule JSON → Apply master → Preview JSON rule**. Review and publish the proposed new version, check confirmation, then click **Run case** again with the same inputs.
""")
    st.caption("If the starting policy has an allow-only rule or any exclusions, restore the master before step 1.")
    st.markdown(
        "To show the editor's validation, preview `Require an eligibility field before lookup.` "
        "The editor explains that it needs a coded check and disables **Approve and publish**."
    )


def render_archive_commands():
    report = ROOT / "CLINICAL_GOVERNANCE_REPORT.md"
    try:
        report_text = report.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        st.info(f"Open {report.name} in the repository for the exam commands.")
        return

    sections = dict(re.findall(r"^### ([^\n]+)\n(.*?)(?=^#{1,3} |\Z)", report_text, re.MULTILINE | re.DOTALL))
    st.caption("Use the copy icon on any command, then paste it into CMD or PowerShell as indicated.")
    for heading in ("Start and stop Streamlit", "Start the existing MultiChain node", "View streams from CMD"):
        st.subheader(heading)
        body = sections.get(heading, "").strip()
        if not body:
            st.info(f"See {report.name} for the commands in this section.")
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


def render_clinical():
    st.caption(
        "Use a synthetic case to see which symptoms the app extracts, how three classifiers vote on a diagnosis group, "
        "and how MultiChain policy filters the influenza catalog references."
    )
    cases, editor, streams, reference = st.tabs((
        "Run case", "Smart contract policy", "MultiChain streams", "Design & reference",
    ))
    with cases:
        render_case()
    with editor:
        render_policy_editor()
    with streams:
        render_streams()
    with reference:
        st.caption(
            "CLINICAL_GOVERNANCE_REPORT.md covers model evaluation, the DRAP catalog, "
            "MultiChain policy, and the exam walkthrough."
        )
        performance, training, symptoms, governance, walkthrough, commands = st.tabs((
            "Model performance", "Data & training", "Symptom extraction & diagnosis labels",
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
        with symptoms:
            st.subheader("How symptoms are found")
            st.markdown(
                "In the Symptoms table, **Source** tells you how the app found each mention in the case text. "
                "The fictional family-story sample shows both sources.\n\n"
                '- **BioBERT** identifies a symptom phrase. The app then maps it to a standard symptom. '
                'For example, BioBERT found "body aches," which the app displays as "muscle pain."\n'
                '- **Vocabulary** matches a phrase directly against the built-in list of symptom names and aliases. '
                'The "chills" row in this sample comes from a vocabulary match.'
            )
            st.subheader("Symptom statuses")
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
                "In the same sample, the sister's symptoms are marked **other_person**. "
                "The speaker's denied cough and possible chills leave too few confirmed symptoms for a vote."
            )

            st.subheader("Diagnosis codes used to assign labels")
            st.markdown(
                "For each visit, we assigned a training label from the first-listed emergency department diagnosis "
                "code. The models use symptom features to predict that label."
            )
            st.table([
                {"Model label": "Influenza", "ICD-9-CM": "487–488", "ICD-10-CM": "J09–J11"},
                {"Model label": "Other acute respiratory infection", "ICD-9-CM": "460–466, 480–486",
                 "ICD-10-CM": "J00–J06, J12–J18, J20–J22"},
                {"Model label": "Other condition", "ICD-9-CM": "All remaining codes",
                 "ICD-10-CM": "All remaining codes"},
            ])
            st.markdown(
                "The second label includes codes for the common cold, acute bronchitis, and pneumonia. "
                "In the full cohort, **7,486 of 12,582** visits in this label had a first-listed code in the "
                "pneumonia ranges (ICD-9-CM 480–486 or ICD-10-CM J12–J18). "
                "These ranges cover pneumonia broadly. Community-acquired status needs separate clinical documentation."
            )
        with governance:
            render_archive_governance()
        with walkthrough:
            render_exam_walkthrough()
        with commands:
            render_archive_commands()


def render_demo_readiness():
    with st.expander("Demo readiness"):
        if st.button("Check readiness"):
            with st.spinner("Checking the nodes, models, and catalog..."):
                st.session_state["demo_readiness"] = inspect_demo(MASTER_POLICY)

        results = st.session_state.get("demo_readiness")
        if results:
            st.markdown("**MultiChain nodes**")
            st.dataframe(results["nodes"], hide_index=True)
            st.markdown("**Clinical models**")
            st.dataframe(results["models"], hide_index=True)
            st.markdown("**DRAP influenza catalog**")
            st.dataframe(results["catalog"], hide_index=True)
            st.caption("The master baseline uses the saved master policy. The live row uses the active clinical policy.")


def main():
    st.set_page_config(page_title="Blockchain Final Practical", layout="wide")
    st.title("Blockchain Final Practical")
    st.caption("Clinical governance and collaborative referral")
    render_demo_readiness()
    clinical, referral = st.tabs(("Clinical governance", "Collaborative referral"))
    with clinical:
        render_clinical()
    with referral:
        try:
            from referral_app import render_referral
        except ModuleNotFoundError as exc:
            if exc.name != "cryptography":
                raise
            st.warning(
                "Collaborative referral needs cryptography. Install the requirements with the same Python "
                "you used to launch Streamlit, then restart the app."
            )
            st.code("python -m pip install -r requirements.txt", language="powershell")
        else:
            render_referral()


if __name__ == "__main__":
    main()
