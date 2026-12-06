"""Local browser entry point for the exam demonstration."""

from hashlib import sha256
from html import escape
from inspect import signature
import json
from random import choice
import re
from time import monotonic

import streamlit as st

from clinical_lab.demo import Coordinator, DIAGNOSIS_GROUP_TITLES, case_guidance, pdf_text
from clinical_lab import governance as grc
from clinical_lab.policy_editor import (
    CLEAR_EXAMPLE, CLEAR_EXCLUSIONS, DEFAULT_OLLAMA_MODEL, EXCLUSION_EXAMPLES, MAX_RULE_JSON, MAX_RULE_TEXT,
    RESTRICT_EXAMPLE, UnchangedPolicy, UnrecognizedRuleText, confirmed_catalog_settings, draft_policy_rule,
    validate_rule_text,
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
SYMPTOM_STATUS_LABELS = {
    "present": "Present",
    "negated": "Negated",
    "uncertain": "Uncertain",
    "other_person": "Other person",
}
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
    st.caption(
        "These counts apply only to the Pakistan DRAP snapshot. For an influenza result, "
        "Before policy counts the matching products and After policy counts those allowed by the active rules."
    )
    stored, matches, allowed = st.columns(3)
    stored.metric("Products stored", f"{counts['stored']:,}")
    matches.metric("Before policy", f"{counts['indication_matches']:,}")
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


def render_case_annotations(text, mentions, extractor):
    st.subheader("Annotated case")
    spans = {}
    for mention in mentions:
        if "start" in mention and "end" in mention:
            spans.setdefault((mention["start"], mention["end"]), []).append(mention)

    narrative, details, selection_styles = [], [], []
    cursor = 0
    for index, ((start, end), matches) in enumerate(sorted(spans.items())):
        if start < cursor:
            continue
        phrase = escape(text[start:end])
        first = matches[0]
        status = SYMPTOM_STATUS_LABELS[first["status"]]
        source = escape(first["source"])
        symptoms = escape(", ".join(match["symptom"] for match in matches))
        input_id = f"case-phrase-{index}"
        detail_id = f"case-match-{index}"
        checked = " checked" if not details else ""
        narrative.append(escape(text[cursor:start]))
        narrative.append(
            f'<label class="case-phrase"><input type="radio" name="case-phrase" id="{input_id}"'
            f' aria-controls="{detail_id}"{checked}><span>{phrase}</span>'
            f'<span class="case-phrase-status">{status}</span></label>'
        )
        details.append(
            f'<dl id="{detail_id}" class="case-match-details">'
            f'<div><dt>Matched text</dt><dd>{phrase}</dd></div>'
            f'<div><dt>Matched symptom</dt><dd>{symptoms}</dd></div>'
            f'<div><dt>Status</dt><dd>{status}</dd></div>'
            f'<div><dt>Source</dt><dd>{source}</dd></div></dl>'
        )
        selection_styles.append(
            f".clinical-annotated-case:has(#{input_id}:checked) #{detail_id} {{ display: grid; }}"
        )
        cursor = end
    narrative.append(escape(text[cursor:]))

    if details:
        st.caption("Select a highlighted phrase to see the symptom it matched and how the app found it.")
    elif extractor:
        st.caption("No symptom phrases were highlighted for this case.")
    else:
        st.caption("Symptom extraction did not run for this case.")

    st.html("""
        <style>
        .clinical-annotated-case { border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
            border-radius: .75rem; padding: 1rem; }
        .clinical-annotated-case .case-text { white-space: pre-wrap; overflow-wrap: anywhere;
            line-height: 2.3; max-height: 22rem; overflow: auto; padding: .125rem; }
        .clinical-annotated-case .case-phrase { display: inline-flex; position: relative;
            align-items: baseline; flex-wrap: wrap; gap: .3rem; max-width: 100%; line-height: 1.4;
            padding: .12rem .35rem; border: 1px solid currentColor; border-radius: .4rem;
            background: color-mix(in srgb, currentColor 8%, transparent); cursor: pointer; }
        .clinical-annotated-case .case-phrase input { position: absolute; opacity: 0; width: 1px; height: 1px; }
        .clinical-annotated-case .case-phrase:has(input:checked) {
            box-shadow: 0 0 0 2px color-mix(in srgb, #176B73 46%, transparent); }
        .clinical-annotated-case .case-phrase:has(input:focus-visible) {
            outline: 2px solid currentColor; outline-offset: 2px; }
        .clinical-annotated-case .case-phrase-status { border-radius: .25rem; padding: 0 .3rem;
            background: color-mix(in srgb, currentColor 12%, transparent);
            font-size: .75rem; font-weight: 600; white-space: nowrap; }
        .clinical-annotated-case .case-match-details { display: none; margin: .75rem 0 0;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 8rem), 1fr)); gap: .75rem 1rem;
            padding: .65rem .85rem; border-left: .2rem solid #176B73; border-radius: .3rem;
            background: color-mix(in srgb, currentColor 5%, transparent); }
        .clinical-annotated-case dt { font-size: .8rem; }
        .clinical-annotated-case dd { margin: 0; font-weight: 600; overflow-wrap: anywhere; }
        """ + "\n".join(selection_styles) + """
        </style>
        <div class="clinical-annotated-case">
          <div class="case-text" role="group" aria-label="Case text and symptom highlights">"""
        + "".join(narrative) + "</div>"
        + '<div aria-label="Selected match" role="region" aria-live="polite">' + "".join(details) + "</div>"
        + "</div>"
    )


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


def render_last_case_notice(notice, settings):
    result = st.session_state.get("result")
    if result is None:
        return

    run_version = result["policy_version"]
    known_version = max(run_version, st.session_state.get("latest_observed_policy_version", run_version))
    confirmed = st.session_state.get("confirmed_catalog_policy")
    if confirmed:
        known_version = max(known_version, confirmed[1]["version"])
    receipt = st.session_state.get("policy_receipt")
    if receipt and receipt.get("status", (None,))[0] == "success":
        known_version = max(known_version, receipt["version"])
    st.session_state["latest_observed_policy_version"] = known_version

    if known_version > run_version:
        notice.warning(f"Last run used policy v{run_version}. Run again to apply v{known_version}.")
    else:
        render_case_change_notice(notice, settings, result.get("run_settings"))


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
            if "horizontal" in signature(st.container).parameters:
                sample_input = sample_refresh = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
            else:
                sample_input, sample_refresh = st.columns((7, 1), vertical_alignment="bottom", gap="small")
            selected_sample = sample_input.selectbox(
                "Sample case", tuple(samples), index=None, key="case_sample",
                format_func=lambda stem: samples[stem].name,
                placeholder="Choose a sample case" if samples else "No sample cases found",
                disabled=not samples, on_change=populate_sample_description, args=(samples,),
                help="Select a TXT or PDF from samples/cases to fill the description.",
            )
            refresh_help = "Refresh samples list from folder"
            if "icon" in signature(st.button).parameters:
                sample_refresh.button("", key="refresh_case_samples", icon=":material/refresh:", help=refresh_help)
            else:
                sample_refresh.button("Refresh samples", key="refresh_case_samples", help=refresh_help)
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
                result = case_coordinator(neural).run(text, country, mode, include_locations=True)
            st.session_state["result"] = {
                **result,
                "case_text": text,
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
        st.markdown(f"**{' · '.join(summary)}**")
        flu_title = result.get("flu_example_title")
        if "flu_example_title" not in result and result.get("ran_flu_example", st.session_state.get("ran_flu_example", False)):
            flu_title = "Winter bus commute"
        if flu_title:
            st.caption(f"Case run: {flu_title} (fictional seasonal flu example).")
        st.html("""
            <style>
            a.clinical-catalog-jump {
                display: inline-flex; align-items: center; gap: .5rem; padding: .45rem .75rem;
                color: inherit; text-decoration: none; font-weight: 600;
                border: 1px solid color-mix(in srgb, currentColor 30%, transparent); border-radius: .5rem;
                background: color-mix(in srgb, #176B73 7%, transparent);
            }
            a.clinical-catalog-jump:hover { background: color-mix(in srgb, #176B73 15%, transparent); }
            a.clinical-catalog-jump:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }
            #catalog-results { scroll-margin-top: 4.5rem; }
            </style>
            <a class="clinical-catalog-jump" href="#catalog-results">
                View medicine references <span aria-hidden="true">&darr;</span>
            </a>
        """)
        mentions = result["symptom_mentions"]
        if "case_text" in result:
            render_case_annotations(result["case_text"], mentions, result.get("symptom_extractor"))
        left, right = st.columns(2)
        with left:
            st.subheader("Symptoms")
            if result.get("symptom_extractor"):
                st.caption(result["symptom_extractor"])
            if mentions:
                st.dataframe([{key: value for key, value in match.items() if key not in {"start", "end"}}
                              for match in mentions])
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
        st.subheader("Medicine references", anchor="catalog-results")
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

    return change_notice, settings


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
    try:
        with st.spinner("Publishing the master policy…"):
            source = MASTER_POLICY.read_text(encoding="utf-8-sig")
            rpc = grc.RPC()
            draft = draft_policy_rule(rpc, source, input_format="json")
            st.session_state["confirmed_catalog_policy"] = (draft["base_txid"], draft["base_policy"])
            txid = grc.submit_policy_update(rpc, draft["bundle"], expected_txid=draft["base_txid"])
    except UnchangedPolicy as exc:
        st.session_state["confirmed_catalog_policy"] = (exc.txid, exc.bundle)
        kind = "info"
        message = f"Confirmed policy v{exc.bundle['version']} already matches the master policy."
    except (grc.GovernanceError, OSError, UnicodeError) as exc:
        kind = "error"
        message = str(exc)
    else:
        version = draft["bundle"]["version"]
        st.session_state.pop("policy_draft", None)
        st.session_state["approve_policy"] = False
        st.session_state["policy_receipt"] = {"txid": txid, "version": version, "master": True}
        st.session_state.pop("master_policy_feedback", None)
        return
    st.session_state["master_policy_feedback"] = (kind, message, monotonic() + 10)


def render_master_policy_feedback():
    feedback = st.session_state.get("master_policy_feedback")
    if feedback is None:
        return
    kind, message, expires_at = feedback
    if monotonic() >= expires_at:
        st.session_state.pop("master_policy_feedback")
        return

    render_timed_policy_notice(kind, message, expires_at)


def render_timed_policy_notice(kind, message, expires_at):
    now = monotonic()
    remaining = expires_at - now
    if remaining <= 0:
        return

    key = f"timed_policy_notice_{int(now * 1_000_000)}"
    st.html(f"""
        <style>
        .st-key-{key} {{
            animation: dismiss-policy-notice 0s {remaining:.3f}s forwards;
        }}
        @keyframes dismiss-policy-notice {{
            to {{ display: none; }}
        }}
        </style>
    """)
    notice = st.container(key=key)
    if kind == "success":
        notice.success(message)
    elif kind == "error":
        notice.error(message)
    else:
        notice.info(message)


def load_policy_upload(upload_key):
    upload = st.session_state.get(upload_key)
    if upload is not None:
        load_policy_json(upload.getvalue)


def render_confirmed_policy():
    with st.expander("Current confirmed policy"):
        if st.button("Read latest confirmed policy", help="Read the active policy from MultiChain."):
            st.session_state.pop("confirmed_catalog_policy", None)
            try:
                with st.spinner("Reading the confirmed MultiChain policy…"):
                    st.session_state["confirmed_catalog_policy"] = grc.latest_policy(grc.RPC())
            except (grc.GovernanceError, OSError) as exc:
                st.error(str(exc))

        confirmed = st.session_state.get("confirmed_catalog_policy")
        if confirmed:
            txid, bundle = confirmed
            st.markdown(f"**Last read from MultiChain · Policy v{bundle['version']}**")
            st.table(confirmed_catalog_settings(bundle))
            st.caption("MultiChain policy transaction ID")
            st.code(txid, language=None)
            st.caption("Confirmed policy JSON")
            st.json(bundle, expanded=False)


streamlit_fragment = getattr(st, "fragment", None) or st.experimental_fragment


def check_policy_confirmation(receipt):
    previous_kind = receipt.get("status", ("info", None))[0]
    if previous_kind in {"success", "error"}:
        return

    try:
        item = grc.RPC().call("getstreamitem", grc.RULES_STREAM, receipt["txid"])
    except (grc.GovernanceError, OSError) as exc:
        kind, message = "warning", f"Confirmation is not available yet. Retrying automatically. {exc}"
    else:
        if not item.get("valid", True):
            kind, message = "error", "The node marked this stream item invalid."
        elif item.get("confirmations", 0) > 0:
            st.session_state.pop("confirmed_catalog_policy", None)
            kind = "success"
            message = (
                f"Master policy v{receipt['version']} confirmed." if receipt.get("master")
                else "Confirmed. New cases will read the latest confirmed policy."
            )
        else:
            kind, message = "info", None

    if kind != previous_kind:
        receipt["status"] = (kind, message)
        st.rerun()


@streamlit_fragment(run_every=2)
def watch_policy_confirmation(receipt):
    check_policy_confirmation(receipt)


@streamlit_fragment
def render_confirmation_refresh(receipt):
    refresh_help = "Check confirmation now"
    if "icon" in signature(st.button).parameters:
        refresh = st.button("", key="refresh_policy_confirmation", icon=":material/refresh:",
                            type="tertiary", help=refresh_help)
    else:
        refresh = st.button("↻", key="refresh_policy_confirmation", help=refresh_help)

    if refresh:
        check_policy_confirmation(receipt)


def render_policy_receipt(receipt):
    st.subheader(f"Policy v{receipt['version']} transaction")
    st.caption("MultiChain policy transaction ID")
    st.code(receipt["txid"], language=None)
    if not receipt.get("master"):
        render_policy_confirmation(receipt)


def render_policy_confirmation(receipt):
    kind, message = receipt.get("status", (None, None))
    if kind == "success":
        expires_at = receipt.setdefault("confirmation_expires_at", monotonic() + 30)
        render_timed_policy_notice(kind, message, expires_at)
    elif kind == "error":
        st.error(message)
    else:
        with st.container(key="policy_confirmation_notice"):
            if kind == "warning":
                st.warning(message)
            else:
                st.info(
                    "Published the master policy and awaiting confirmation." if receipt.get("master")
                    else "Published and awaiting confirmation."
                )
            render_confirmation_refresh(receipt)
        watch_policy_confirmation(receipt)


def render_policy_editor():
    st.html("""
        <style>
        h3#draft-a-pakistan-catalog-rule { padding-top: .25rem; }
        .st-key-policy_confirmation_notice { position: relative; }
        .st-key-policy_confirmation_notice [data-testid="stAlertContainer"] {
            padding-inline-end: 3.25rem;
        }
        .st-key-policy_confirmation_notice > :has(.st-key-refresh_policy_confirmation) {
            position: absolute;
            width: max-content;
            inset-inline-end: .5rem;
            top: 50%;
            transform: translateY(-50%);
        }
        .st-key-policy_confirmation_notice .st-key-refresh_policy_confirmation button {
            min-width: 2.5rem;
        }
        </style>
    """)
    confirmed_panel = st.container()
    if "horizontal" in signature(st.container).parameters:
        master_action = master_details = st.container(horizontal=True, vertical_alignment="center", gap="small")
    else:
        master_action, master_details = st.columns((1, 5))
    publish_master = master_action.button(
        "Apply master policy", disabled=not MASTER_POLICY.is_file(),
        help="Publish the saved baseline as the next policy version.",
    )
    master_details.caption(
        "Keeps the Pakistan DRAP catalog and minimum-data audit rules. "
        "Publishing this baseline clears the manufacturer restriction and all catalog exclusions."
    )
    if publish_master:
        apply_master_policy()
    render_master_policy_feedback()
    receipt = st.session_state.get("policy_receipt")
    if receipt is not None and receipt.get("master"):
        render_policy_confirmation(receipt)

    st.subheader("Draft a Pakistan catalog rule")
    text_tab, json_tab = st.tabs(("Rule text", "Rule JSON"))
    with text_tab:
        st.caption(
            "Include only one manufacturer, or exclude a manufacturer, ingredient, or registration number. "
            "Existing exclusions still apply to include-only rules."
        )
        with st.expander("Example commands"):
            for example in (RESTRICT_EXAMPLE, CLEAR_EXAMPLE, *EXCLUSION_EXAMPLES, CLEAR_EXCLUSIONS):
                st.code(example, language=None)
        text = st.text_area("Rule text", placeholder=RESTRICT_EXAMPLE, max_chars=MAX_RULE_TEXT).strip()
        method_choice, policy_notes = st.columns((3, 2), vertical_alignment="center")
        method_labels = {
            "Built-in parser": "**Built-in parser** handles commands like those in **Example commands**.",
            "Ollama": "Try **Ollama** for a rule in your own words. The editor checks the action and target.",
        }
        method = method_choice.radio("Preview method", tuple(method_labels), format_func=method_labels.__getitem__)
        policy_notes.caption(
            f"Local Ollama model · `{DEFAULT_OLLAMA_MODEL}` runs on the computer hosting this app."
        )
        preview_model = DEFAULT_OLLAMA_MODEL if method == "Ollama" else None
        preview_text = st.button("Preview rule")
        draft_status = st.empty()
    with json_tab:
        st.caption("Paste one supported rule to update it, or a complete bundle to restore a saved policy.")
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
        using_ollama = input_format == "text" and preview_model is not None
        try:
            if input_format == "text":
                validate_rule_text(text)
            if using_ollama:
                draft_status.status(f"Drafting with Ollama ({preview_model})…", state="running")
            draft = draft_policy_rule(
                grc.RPC(), inputs[input_format], input_format=input_format,
                ollama_model=preview_model if using_ollama else None,
            )
            st.session_state["policy_draft"] = draft
            st.session_state["confirmed_catalog_policy"] = (draft["base_txid"], draft["base_policy"])
        except UnchangedPolicy as exc:
            st.session_state["confirmed_catalog_policy"] = (exc.txid, exc.bundle)
            st.info(str(exc))
        except UnrecognizedRuleText as exc:
            st.error(
                f"{exc} Or try **Ollama** under **Preview method** for a supported rule in your own words, "
                "then click **Preview rule** again."
            )
        except (grc.GovernanceError, OSError) as exc:
            st.error(str(exc))
        finally:
            if using_ollama:
                draft_status.empty()

    draft = st.session_state.get("policy_draft")
    draft_outdated = draft is not None and (
        "base_policy" not in draft or draft["text"] != inputs.get(draft["input_format"])
        or (draft["input_format"] == "text" and draft.get("ollama_model") != preview_model)
    )
    if draft_outdated:
        draft = None
    if draft is not None:
        st.caption(f"Confirmed policy v{draft['base_version']} · transaction {draft['base_txid'][:12]}")
        if "restore_version" in draft:
            st.caption(f"Restore source v{draft['restore_version']} · publish as v{draft['bundle']['version']}")
        else:
            source = draft["ollama_model"]
            if not source or draft["draft_note"]:
                source = "Built-in parser" if draft["input_format"] == "text" else "Rule JSON"
            st.caption(f"Draft source · {source}")
        if draft["draft_note"]:
            st.warning(draft["draft_note"])
        if draft["interpretation"]:
            st.markdown(f"**Interpreted rule** · {draft['interpretation']}")
        st.table(draft["changes"])
        st.caption(f"Pakistan influenza catalog products: {draft['products_before']} → {draft['products_after']}")
        with st.expander(f"Preview policy v{draft['bundle']['version']} JSON", expanded=True):
            st.json(draft["bundle"], expanded=False)
    else:
        st.session_state["approve_policy"] = False
    approved = st.checkbox("I approve this policy update", key="approve_policy", disabled=draft is None)

    if not approved:
        if draft_outdated:
            st.caption("Preview again after changing the rule or preview method.")
        elif draft is None:
            st.caption("Preview a valid policy change, then approve it to enable publishing.")
        else:
            st.caption("Select **I approve this policy update** to enable publishing.")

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

    if receipt is not None:
        render_policy_receipt(receipt)
    with confirmed_panel:
        render_confirmed_policy()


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
1. In **Run case**, choose **Pakistan**, then click **Run seasonal flu example** beside **Run case**. It picks a seasonal flu sample at random and selects **Both catalogs**. The Pakistan DRAP panel shows **Products stored**, **Before policy** for influenza matches, and **After policy** for matches allowed by the active rules. The international panel shows four active ingredients.
2. Under **Model outputs**, show the ensemble result, each model vote, and the scores for the three diagnosis groups. Expand **Raw model scores (JSON)** for the unrounded values.
3. In **Smart contract policy → Rule text**, enter `For Pakistan, include only manufacturer Arsons.` Choose **Built-in parser** and click **Preview rule**. Show the proposed `PK-MANUFACTURER` check and version, tick **I approve this policy update**, then click **Approve and publish**. Wait for the transaction status to show **Confirmed**.
4. Click **Run case** to rerun the same description and catalog settings. The Pakistan panel shows Arsomivir. Point out that only the **After policy** count changed. The ensemble vote and the four international references stay the same.
5. In **MultiChain streams**, click **Read latest stream items**. In `governance_rules`, expand `data → json → rules` to show the new check. Match its outer `txid` to `data.json.policy_txid` in a new `governance_events` entry.
6. To restore the unrestricted baseline, click **Apply master policy** below **Current confirmed policy** in **Smart contract policy**. Once the transaction is confirmed, click **Run case** again with the same inputs.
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
        change_notice, settings = render_case()
    with editor:
        render_policy_editor()
    render_last_case_notice(change_notice, settings)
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
