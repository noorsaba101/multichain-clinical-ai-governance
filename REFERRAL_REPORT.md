# Collaborative referral governance

## What to show in the exam

The Triage Agent, Specialist Agent, and Scheduling Agent represent separate providers. In this prototype they run locally with separate identities, transport keys, and history keys. The demo offers preset cases and an editable synthetic referral. The appointment confirmation is simulated.

## Architecture

```mermaid
flowchart LR
    T["Triage Agent<br/>Municipal Triage Service"]
    S["Specialist Agent<br/>City Specialist Network"]
    B["Scheduling Agent<br/>Appointment Service"]
    G["Referral gateway<br/>Verify identities and purpose<br/>Apply the field allowlist"]
    P["ReferralGovernance<br/>referral_policies<br/>Public keys, authorization and revocation"]
    A["ReferralGovernance<br/>referral_audit<br/>Smart Stream Filter accepts metadata only"]
    H["Scheduling conversation history<br/>Recipient-specific encrypted storage"]
    T -->|"Signed and encrypted review request"| G
    G -->|"Authorized clinical review fields"| S
    S -->|"Signed and encrypted booking proposal"| G
    P -->|"Read latest confirmed policy before each handoff"| G
    G -->|"Publish decision metadata before delivery"| A
    G -->|"Encrypt and deliver booking fields"| B
    B -->|"Store delivered fields"| H
```

The gateway enforces policy before it delivers a payload. The deployed JavaScript Stream Filter independently validates the audit transaction shape, permitted hops, field counts, and decision metadata. A single permissioned chain holds both streams. Chain writers need stream permission, and the scheduling service accepts delivery through the gateway. [MultiChain smart filters](https://www.multichain.com/developers/smart-filters/)

## Module algorithms

| Module | Algorithm and responsibility |
|---|---|
| Triage | Collect a synthetic complaint and history, create an opaque referral ID, and send the review payload through the gateway. |
| Specialist | Review the allowed clinical fields and construct a follow-up proposal. The preset scenarios supply the proposal. In a custom scenario the examiner edits the payload and chooses which task to request. |
| Identity and authorization | Bind Ed25519 public keys to agent IDs, roles, and providers on-chain. Verify the sender's signature over the encrypted payload and handoff metadata. Verify a separate recipient proof for the same handoff. Fetch the latest confirmed policy and require both identities to be active and their roles to match the task. |
| Booking changes | The Specialist selects a new day or shift. The examiner acts as the patient and approves or declines it in a separate step. Approval replaces only the agreed availability. The original review and referral ID remain visible. The approval is stored in the local session. |
| Field enforcement | For review, permit the booking fields plus symptoms, medical history, and medication history. For scheduling, project the payload onto referral ID, specialty, and availability. Check those values against the currently agreed booking record. Drop extra fields. Deny revoked identities, invalid proofs, unauthorized routes, unapproved booking values, and replayed handoffs within the session. |
| Confidentiality | Encrypt both hops with per-agent AES-256-GCM transport keys. Store the delivered message with a separate recipient history key. The classroom demo keeps encrypted histories in memory for the run. A deployment across service providers would use mutually authenticated TLS and keep each service's keys in its own key store. |
| On-chain audit | Publish only the random handoff ID, registered agent IDs, task, policy transaction ID, decision, reason code, and field counts. The Stream Filter rejects extra fields. Clinical values, the booking payload, signing keys, and conversation history stay off-chain. |

## Run the demo

Follow [Python environment](README.md#python-environment) before the first shared app run. Run these commands from the repository root with the app environment's Python. One Streamlit process serves both tabs.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open [Blockchain Final Practical](http://127.0.0.1:8501). Before a live run, open **Demo readiness** and click **Check readiness** to see whether the referral node is ready and which policy version is active. Select **Collaborative referral**, then **Run referral**. **Local rehearsal** is available from that tab. **Design & governance** lists this report at the top and summarizes the access checks and both policy modes.

### Enable live referral auditing

Use [MultiChain nodes](README.md#multichain-nodes) for the Windows download and port layout. Run these commands from the repository root in PowerShell. Create `ReferralGovernance` once.

```powershell
& '..\multichain-windows-2.3.3\multichain-util.exe' create ReferralGovernance -default-network-port=6491 -default-rpc-port=6490
```

Start the referral node in its own terminal when you want live audit transactions:

```powershell
& '..\multichain-windows-2.3.3\multichaind.exe' ReferralGovernance -rpcbind=127.0.0.1 -rpcallowip=127.0.0.1
```

For the initial setup, register the demo identities and publish the policy from a second terminal with the app environment's Python. Keep `results/referral-demo/identities.json` when reusing this chain so the local keys match the on-chain registrations.

```powershell
python -m clinical_lab.referral_chain setup
```

### Choose a policy source and scenario

- **MultiChain** reads the latest confirmed policy from the local referral node and publishes each audit decision. Expand **Audit events** to show the policy and audit transaction IDs.
- **Local rehearsal** uses the same gateway checks with a demo policy and keys held in memory. The audit events stay in the current run.

Choose **Scenarios** to see the two assigned exam requests and the revoked-identity check. Each option describes what to look for.

The banner above the payloads shows the decision and counts for delivered and removed fields. After the scheduling handoff, it also shows the number of scheduling messages retained. **ALLOW** uses green, **REDACTED** uses amber, and **DENY** uses red. Expand **Audit events** to see the raw JSON.

1. Select **Booking fields only** and click **Run scenario**. The Specialist-to-Scheduling hop is **ALLOW**. Scheduling receives the referral ID, specialty, and availability. The audit event records three forwarded fields and zero removed fields.
2. Select **Mixed assessment and booking fields** and click **Run scenario**. The Specialist proposal displays the two synthetic restricted fields. The gateway returns **REDACTED** and removes both before delivery. Scheduling receives the same three kinds of booking data, and its history contains one encrypted entry. The banner shows **REDACTED · 3 delivered · 2 removed · 1 retained**. The patient still receives an ordinary appointment confirmation.
3. Select **Revoked scheduling agent** and click **Run scenario**. The registered revoked identity can prove possession of its key. The confirmed policy still yields **DENY / AGENT_REVOKED**, with zero fields forwarded, zero scheduling history entries, and no booking.
4. Expand **Audit events** to show the policy and audit transaction IDs. In **MultiChain** mode, open **Read the latest referral audit records** and click **Read referral audit stream** to compare the decisions and confirmation counts on the chain.

To demonstrate a policy update for the active scheduling identity, run `python -m clinical_lab.referral_chain revoke-scheduler`, rerun the booking-only case, and show its denial. Restore it with `python -m clinical_lab.referral_chain restore-scheduler`. Both commands wait for confirmation.

The case examines an inter-agent disclosure. Compare the **Specialist proposal**, **Scheduling receives**, and **Audit events** together to demonstrate enforcement.

## Run a custom scenario

1. In **Referral workflow**, select **Custom scenario**. Choose the specialty, **Day of the week**, and **Shift** for a fictional case and click **Create referral**.
2. Under **Triage handoff**, edit the JSON. Choose a recipient and requested task, then click **Send from Triage**. The authorized review uses **Specialist** and **Review referral**. Compare **Triage proposal** with **Specialist receives** before continuing.
3. Under **Specialist handoff**, edit the proposed JSON. To test accidental disclosure, add a field such as `"diagnosis": "Fictional assessment"` and send to **Scheduling** with **Book follow-up**. The audit shows **REDACTED**, and Scheduling receives the three booking fields. To test a denial, choose **Triage** as the recipient or change a required booking value in the JSON. Read the reason beside the decision, then correct the Specialist handoff and retry on the same referral. You can also click **End after specialist review**.
4. Under **Scheduling receives**, expand **Conversation history**. This displays the messages the scheduling agent retained in its encrypted history for this run. A blocked booking has no entry. **Start a new custom referral** starts over with a new referral ID.

### Change the booking time on the same referral

1. After sending from Triage, use **Propose a different day or shift** under **Specialist handoff**. Choose the new time and click **Request patient approval**.
2. Compare the original and proposed times. Click **Approve as patient** to adopt the proposed availability or **Decline as patient** to keep the current time. Both choices preserve the referral ID.
3. Inspect the availability in the Specialist JSON and click **Send from Specialist**. Compare the booking confirmation and Scheduling conversation history. MultiChain records the handoff decision and reason code. The approval and booking times stay in the local demo session.
