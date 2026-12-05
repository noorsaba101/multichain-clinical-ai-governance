"""Local browser entry point for the exam demonstration."""

import json
from pathlib import Path

import streamlit as st

from clinical_lab.demo import Coordinator, case_guidance, pdf_text
from clinical_lab.governance import CHAIN, EVENTS_STREAM, RULES_STREAM, GovernanceError, RPC
from clinical_lab.train import MODEL_DIR


FLU_EXAMPLE = Path(__file__).with_name("samples") / "symptom_flu_winter_bus_commute.txt"


st.set_page_config(page_title="Clinical AI Governance Lab", layout="wide")
st.title("Clinical AI Governance Lab")
st.caption("Use synthetic cases. Outputs are classroom predictions and reference entries for clinician review.")


@st.cache_resource
def coordinator(neural):
    return Coordinator(neural=neural)


with st.form("case"):
    text = st.text_area("Case or symptom description", placeholder="I have a cough, fever and body aches.")
    upload = st.file_uploader("Or upload a text PDF", type="pdf")
    country = st.selectbox("Country", ["PK", "US", "Other"])
    mode = st.selectbox("Catalog mode", ["both", "governed", "comparison"])
    neural = st.checkbox("Show local symptom tagger and BioBERT suggestions", value=True)
    submitted = st.form_submit_button("Run case", type="primary")
    run_example = st.form_submit_button(
        "Run seasonal flu example", help="Runs a fictional case using the selected country and catalog mode."
    )

if submitted or run_example:
    try:
        if run_example:
            case = FLU_EXAMPLE.read_text(encoding="utf-8")
        else:
            if text.strip() and upload is not None:
                raise ValueError("Use text or a PDF for this case.")
            case = pdf_text(upload.getvalue()) if upload is not None else text
        with st.spinner("Fetching governance and processing the case locally…"):
            st.session_state["result"] = coordinator(neural).run(case, "XX" if country == "Other" else country, mode)
        st.session_state["ran_flu_example"] = run_example
    except (OSError, ValueError, RuntimeError, GovernanceError) as exc:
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
            st.dataframe([{"Model": name, "Output": label} for name, label in pred["model_outputs"].items()])
        guidance = result.get("guidance") or case_guidance(pred)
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

with st.expander("View MultiChain streams"):
    st.caption(f"Both streams are on {CHAIN}. {RULES_STREAM} holds policy versions. "
               f"{EVENTS_STREAM} holds request and decision records.")
    if st.button("Read latest stream items"):
        st.session_state.pop("stream_items", None)
        try:
            rpc = RPC()
            st.session_state["stream_items"] = {
                stream: rpc.call("liststreamitems", stream, False, 10, -10)
                for stream in (RULES_STREAM, EVENTS_STREAM)
            }
        except GovernanceError as exc:
            st.error(str(exc))
    items = st.session_state.get("stream_items")
    if items is not None:
        st.caption("Up to 10 items per stream, newest first. Expand an item to see its JSON and transaction ID.")
        for stream, tab in zip((RULES_STREAM, EVENTS_STREAM), st.tabs((RULES_STREAM, EVENTS_STREAM))):
            with tab:
                if items[stream]:
                    st.json(items[stream][::-1], expanded=False)
                else:
                    st.write("This stream has no items.")


metrics_path = MODEL_DIR / "metrics.json"
if metrics_path.exists():
    with st.expander("Held-out model results"):
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.caption(f"The equal-count test uses {report['equal_holdout_visits_per_class']} unseen visits per class. "
                   "Balanced accuracy averages recall across classes on the full covered holdout.")
        st.dataframe([{"Model": key, "Equal-count test accuracy": f"{value['equal_holdout_accuracy']:.2%}",
                       "Balanced accuracy": f"{value['balanced_accuracy']:.2%}",
                       "Influenza recall": f"{value['by_class']['influenza']['recall']:.2%}"}
                      for key, value in report["models"].items()], hide_index=True)
