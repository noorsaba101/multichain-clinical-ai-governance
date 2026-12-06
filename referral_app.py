"""Streamlit interface for the synthetic cross-provider referral demo."""

import json

import streamlit as st

from clinical_lab.governance import GovernanceError
from clinical_lab.referral import (
    BOOKING_SHIFTS, DAYS_OF_WEEK, ROUTES, PreviewLedger, ReferralRun,
    booking_availability, default_review_payload, generate_keys, new_booking,
)
from clinical_lab.referral_chain import AUDIT_STREAM, MultiChainReferral, read_keys


SCENARIOS = {
    "Booking fields only": (
        "booking",
        "Exam request 1. The Specialist sends only booking details. "
        "Look for ALLOW, three fields delivered, and a booking confirmation.",
    ),
    "Mixed assessment and booking fields": (
        "mixed",
        "Exam request 2. The Specialist includes diagnosis and medication history. "
        "Look for REDACTED, three fields delivered, two removed, and the same standard confirmation.",
    ),
    "Revoked scheduling agent": (
        "revoked",
        "Authorization check. The Scheduling identity is revoked. "
        "Look for DENY, zero fields delivered, and an empty conversation history.",
    ),
}
POLICY_SOURCES = {
    "MultiChain": "Reads the latest confirmed policy from the local MultiChain node. "
                  "Each decision is published with an audit transaction ID.",
    "Local rehearsal": "Runs the same gateway checks with a demo policy and keys held in memory. "
                       "Audit events stay in the current run.",
}
REASONS = {
    "AUTHORIZED_FIELDS": "The recipient was authorized to receive all forwarded fields.",
    "EXTRA_FIELDS_REMOVED": "The gateway removed fields outside the booking allowlist.",
    "AGENT_REVOKED": "The confirmed policy marks a participating identity as revoked.",
    "IDENTITY_REJECTED": "An identity proof did not match the registered public key.",
    "ROUTE_NOT_AUTHORIZED": "The registered roles do not permit this task.",
    "INVALID_FIELDS": "The required booking values did not match the referral.",
    "REPLAY": "This handoff ID was already used in this session.",
}


AGENTS = {
    "triage": "Triage",
    "specialist": "Specialist",
    "scheduler": "Scheduling",
    "scheduler-revoked": "Revoked scheduling agent",
}
TASKS = {"review_referral": "Review referral", "book_follow_up": "Book follow-up"}

def open_referral(mode, booking):
    if mode == "MultiChain":
        ledger = MultiChainReferral()
        ledger.ready()
        keys = read_keys()
    else:
        keys = generate_keys()
        ledger = PreviewLedger(keys)
    return ReferralRun(ledger, keys, booking)


def field_names(fields):
    return ", ".join("referral ID" if field == "referral_id" else field.replace("_", " ") for field in fields)


def handoff_explanation(hop):
    event, details = hop["event"], hop.get("details", {})
    reason = event["reason"]
    if reason == "AGENT_REVOKED" and details.get("revoked_agents"):
        names = ", ".join(AGENTS[name] for name in details["revoked_agents"])
        return f"The policy has revoked the identity for {names}. Choose an active agent."
    if reason == "ROUTE_NOT_AUTHORIZED":
        sender, recipient = AGENTS[event["sender"]], AGENTS[event["recipient"]]
        task = TASKS[event["task"]]
        route = ROUTES[event["task"]]
        return (
            f"{sender} cannot send the {task.lower()} task to {recipient}. "
            f"The policy allows it from {route['sender_role'].capitalize()} to {route['recipient_role'].capitalize()}."
        )
    if reason == "INVALID_FIELDS" and details:
        if details.get("object_required"):
            return "The message must be a JSON object."
        messages = []
        if details["missing_fields"]:
            messages.append(f"Required fields are missing ({field_names(details['missing_fields'])}). Add them and try again.")
        changed = [field for field in details["changed_fields"] if field != "availability"]
        if changed:
            messages.append(f"The {field_names(changed)} changed. Use the values agreed at intake.")
        if "agreed_availability" in details:
            messages.append(
                f"The availability in the message differs from the agreed time ({details['agreed_availability']}). "
                "Use that time or request patient approval for a different day or shift."
            )
        return " ".join(messages)
    return REASONS[reason]


def render_availability_proposal(run):
    proposal = run.availability_proposal
    if proposal is None:
        return
    if run.awaiting_approval:
        st.info(f"The Specialist proposed changing {proposal.agreed} to {proposal.proposed}. Patient approval is pending.")
    elif proposal.status == "approved":
        st.success(f"The patient approved {proposal.proposed}.")
    else:
        st.info(f"The patient declined {proposal.proposed}. The agreed booking time is still {proposal.agreed}.")


def render_result(mode, run, *, custom=False, ended=False):
    result = run.result
    hops = result["hops"]
    last_hop = hops[-1]
    event = last_hop["event"]
    decision = event["decision"]
    summary = f"{decision} · {event['forwarded_fields']} delivered · {event['removed_fields']} removed"
    if len(hops) > 1:
        summary += f" · {result['scheduler_encrypted_history']} retained"
    explanation = handoff_explanation(last_hop)
    if decision == "DENY":
        blocked = "Triage handoff blocked." if len(hops) == 1 else "Booking blocked."
        explanation = f"{blocked} {explanation}"
    show_outcome = {"ALLOW": st.success, "REDACTED": st.warning, "DENY": st.error}[decision]
    show_outcome(f"**{summary}**\n\n{explanation}")

    st.subheader("Handoff decisions")
    st.dataframe([
        {"From": hop["event"]["sender"], "To": hop["event"]["recipient"],
         "Task": hop["event"]["task"], "Decision": hop["event"]["decision"],
         "Fields delivered": hop["event"]["forwarded_fields"], "Fields removed": hop["event"]["removed_fields"]}
        for hop in hops
    ], hide_index=True)

    if custom:
        render_availability_proposal(run)
        triage, specialist = st.columns(2)
        with triage:
            st.subheader("Triage proposal")
            st.json(result["triage_proposed"], expanded=False)
        with specialist:
            st.subheader("Specialist receives")
            if hops[0]["received"] is None:
                st.write("No payload delivered.")
            else:
                st.json(hops[0]["received"], expanded=False)

    if len(hops) > 1 or not custom:
        proposed, received = st.columns(2)
        with proposed:
            st.subheader("Specialist proposal")
            if result["specialist_proposed"] is None:
                st.write("The specialist received no referral to review.")
            else:
                st.json(result["specialist_proposed"])
        with received:
            st.subheader("Scheduling receives")
            if result["scheduler_received"] is None:
                st.write("No payload delivered.")
            else:
                st.json(result["scheduler_received"])
            count = result["scheduler_encrypted_history"]
            with st.expander(f"Conversation history ({count} retained)"):
                for message in run.scheduling_history():
                    st.json(message)
                if count:
                    st.caption("The scheduling agent decrypts this entry for display. It is held in memory for this run.")
                else:
                    st.write("The scheduling agent retained no messages.")

    if result["confirmation"]:
        st.success(result["confirmation"])
    elif ended:
        st.info("Ended after specialist review.")

    with st.expander("Audit events"):
        if mode == "Local rehearsal":
            st.caption("The rehearsal displays ephemeral audit events.")
        for hop in hops:
            if hop["event"]["decision"] == "DENY":
                st.caption(handoff_explanation(hop))
            st.json(hop["event"])
            if hop["audit_txid"]:
                st.caption("MultiChain audit transaction")
                st.code(hop["audit_txid"], language=None)


def handoff_form(key, sender, recipients, tasks, defaults):
    with st.form(key):
        destination, action = st.columns(2)
        with destination:
            recipient = st.selectbox("Recipient", recipients, format_func=AGENTS.__getitem__)
        with action:
            task = st.selectbox("Requested task", tasks, format_func=TASKS.__getitem__)
        text = st.text_area(f"{sender} payload (JSON)", value=json.dumps(defaults, indent=2), height=250, max_chars=16000)
        sent = st.form_submit_button(f"Send from {sender}", type="primary")
    if sent:
        return recipient, task, text
    return None


def parse_payload(text):
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Enter valid JSON. Check line {exc.lineno}, column {exc.colno}.") from exc
    except RecursionError as exc:
        raise ValueError("The JSON payload is nested too deeply.") from exc
    if not isinstance(payload, dict) or len(payload) > 103:
        raise ValueError("Enter a JSON object with at most 103 fields.")
    return payload


def select_availability(agreed="Tuesday"):
    day, _, shift = agreed.partition(", ")
    day_index = DAYS_OF_WEEK.index(day) if day in DAYS_OF_WEEK else 1
    shift_index = BOOKING_SHIFTS.index(shift) if shift in BOOKING_SHIFTS else 0
    day_column, shift_column = st.columns(2)
    with day_column:
        day = st.selectbox("Day of the week", DAYS_OF_WEEK, index=day_index)
    with shift_column:
        shift = st.selectbox("Shift", BOOKING_SHIFTS, index=shift_index)
    return day, shift


def render_change_controls(run):
    if run.awaiting_approval:
        approve_column, decline_column = st.columns(2)
        with approve_column:
            approve = st.button("Approve as patient", type="primary")
        with decline_column:
            decline = st.button("Decline as patient")
        if approve or decline:
            run.decide_availability(approve=approve)
            st.rerun()
        return

    with st.form("custom_reschedule"):
        st.markdown("**Propose a different day or shift**")
        st.caption("The patient reviews the proposed time before the Specialist sends the booking.")
        day, shift = select_availability(run.booking["availability"])
        proposed = st.form_submit_button("Request patient approval")
    if proposed:
        try:
            run.propose_availability(day, shift)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.rerun()


def render_custom(mode):
    st.subheader("Custom referral")
    draft = st.session_state.get("custom_referral")
    if not draft:
        with st.form("custom_referral_booking"):
            st.caption("Choose the agreed booking details for a fictional case. The gateway checks these values on each handoff.")
            specialty = st.selectbox("Specialty", ("Respiratory medicine", "Cardiology", "General medicine"))
            day, shift = select_availability()
            if st.form_submit_button("Create referral", type="primary"):
                availability = booking_availability(day, shift)
                st.session_state["custom_referral"] = {"booking": new_booking(specialty, availability)}
                st.rerun()
        return

    if st.button("Start a new custom referral"):
        st.session_state.pop("custom_referral", None)
        st.rerun()

    booking = draft["booking"]
    run = draft.get("run")
    if run:
        ended = draft.get("ended", False)
        render_result(mode, run, custom=True, ended=ended)
        if not run.awaiting_specialist or ended:
            return
        st.subheader("2. Specialist handoff")
        render_change_controls(run)
        if run.awaiting_approval:
            return
        st.caption(
            f"Agreed time is {run.booking['availability']}. Use the proposal above to request a different time. "
            "You can add synthetic fields such as diagnosis to see what the gateway removes."
        )
        defaults = {**(run.result["specialist_proposed"] or {}), **run.booking}
        sent = handoff_form("custom_specialist", "Specialist", ("scheduler", "scheduler-revoked", "triage"),
                            ("book_follow_up", "review_referral"), defaults)
        if st.button("End after specialist review"):
            draft["ended"] = True
            st.rerun()
    else:
        st.subheader("1. Triage handoff")
        st.caption("Edit the JSON and choose its recipient and task. A successful review opens the Specialist handoff.")
        sent = handoff_form("custom_triage", "Triage", ("specialist", "scheduler", "scheduler-revoked"),
                            ("review_referral", "book_follow_up"), default_review_payload(booking))

    if sent is None:
        return
    recipient, task, text = sent
    try:
        payload = parse_payload(text)
        with st.spinner("Checking the policy and sending the handoff..."):
            if run is None:
                run = open_referral(mode, booking)
                run.send_from_triage(payload, recipient, task)
                draft["run"] = run
            else:
                run.send_from_specialist(payload, recipient, task)
    except (GovernanceError, OSError, ValueError) as exc:
        st.error(str(exc))
    else:
        st.rerun()


def reset_custom_referral():
    st.session_state.pop("custom_referral", None)


def render_scenarios(mode):
    scenario = st.radio("Choose a scenario", tuple(SCENARIOS), captions=[caption for _, caption in SCENARIOS.values()])
    if st.button("Run scenario", type="primary"):
        st.session_state.pop("referral_run", None)
        try:
            with st.spinner("Checking the policy and running the referral..."):
                run = open_referral(mode, new_booking())
                fixture, _ = SCENARIOS[scenario]
                run.run_preset(fixture)
                st.session_state["referral_run"] = (mode, scenario, run)
        except (GovernanceError, OSError, ValueError) as exc:
            st.error(str(exc))
    saved = st.session_state.get("referral_run")
    if saved and saved[:2] == (mode, scenario):
        render_result(mode, saved[2])


def render_workflow():
    mode = st.radio("Policy source", tuple(POLICY_SOURCES), horizontal=True, on_change=reset_custom_referral)
    st.caption(POLICY_SOURCES[mode])

    workflow = st.radio("Referral workflow", ("Scenarios", "Custom scenario"), horizontal=True)
    if workflow == "Scenarios":
        render_scenarios(mode)
    else:
        render_custom(mode)

    if mode == "MultiChain":
        with st.expander("Read the latest referral audit records"):
            if st.button("Read referral audit stream"):
                try:
                    rows = MultiChainReferral().rpc.call("liststreamitems", AUDIT_STREAM, False, 10, -10)
                    st.json([{"txid": row["txid"], "confirmations": row.get("confirmations", 0),
                              "event": row["data"]["json"]} for row in reversed(rows)])
                except GovernanceError as exc:
                    st.error(str(exc))


def render_design():
    st.caption("REFERRAL_REPORT.md contains the labeled architecture, module algorithms, and exam walkthrough.")
    st.subheader("Authorization")
    st.write(
        "The gateway verifies both agents' Ed25519 signatures against their registered public keys. "
        "It reads the current policy and checks that both identities are active and their roles permit the requested task. "
        "In MultiChain mode, the gateway uses the latest confirmed policy."
    )

    st.subheader("Access control")
    st.write(
        "The Specialist can receive symptoms, medical history, medication history, and booking details for review. "
        "Scheduling can receive only the referral ID, specialty, and agreed availability. "
        "The gateway checks the agreed booking values and removes extra fields before delivery."
    )

    st.subheader("Confidentiality")
    st.write(
        "The demo encrypts both handoffs with AES-256-GCM and encrypts the retained history with a separate recipient key. "
        "Clinical values and message contents stay off-chain. MultiChain stores the policy and audit metadata, "
        "and its Stream Filter checks the audit record format."
    )

    st.subheader("Policy modes")
    for mode, description in POLICY_SOURCES.items():
        st.markdown(f"**{mode}**. {description}")


def render_referral():
    st.caption(
        "Follow a synthetic referral from Triage through Specialist to Scheduling. The gateway checks agent "
        "identities and permissions, limits Scheduling to booking details, and records each handoff decision."
    )
    workflow, design = st.tabs(("Run referral", "Design & governance"))
    with workflow:
        render_workflow()
    with design:
        render_design()


if __name__ == "__main__":
    st.set_page_config(page_title="Referral Collaboration", layout="wide")
    st.title("Cross-provider referral")
    render_referral()
