"""Synthetic referral agents and the gateway that checks every handoff."""

from dataclasses import dataclass
import json
import secrets

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


BOOKING_FIELDS = ("referral_id", "specialty", "availability")
DAYS_OF_WEEK = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
BOOKING_SHIFTS = (
    "Morning (9:00 AM–12:30 PM)",
    "Afternoon (1:00 PM–4:00 PM)",
    "Evening (4:30 PM–7:30 PM)",
    "Night (8:00 PM–10:00 PM)",
)
REVIEW_FIELDS = (*BOOKING_FIELDS, "symptoms", "medical_history", "medication_history")
ROUTES = {
    "review_referral": {"sender_role": "triage", "recipient_role": "specialist", "fields": list(REVIEW_FIELDS)},
    "book_follow_up": {"sender_role": "specialist", "recipient_role": "scheduling", "fields": list(BOOKING_FIELDS)},
}
IDENTITIES = {
    "triage": ("triage", "Municipal Triage Service"),
    "specialist": ("specialist", "City Specialist Network"),
    "scheduler": ("scheduling", "Appointment Service"),
    "scheduler-revoked": ("scheduling", "Appointment Service"),
}
AUDIT_FIELDS = {
    "schema_version", "event_id", "policy_txid", "sender", "recipient", "task",
    "decision", "reason", "forwarded_fields", "removed_fields",
}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def generate_keys():
    return {
        agent_id: {
            "identity": Ed25519PrivateKey.generate().private_bytes(
                serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
            ).hex(),
            "transport": AESGCM.generate_key(bit_length=256).hex(),
            "history": AESGCM.generate_key(bit_length=256).hex(),
        } for agent_id in IDENTITIES
    }


def public_identity(keys):
    private = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(keys["identity"]))
    return private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def initial_policy(keys):
    return {
        "schema_version": 1, "version": 1, "routes": ROUTES,
        "agents": {name: {"role": role, "provider": provider, "key": public_identity(keys[name]),
                         "active": name != "scheduler-revoked"}
                   for name, (role, provider) in IDENTITIES.items()},
    }


def seal(key, plain, context):
    nonce = secrets.token_bytes(12)
    return nonce + AESGCM(bytes.fromhex(key)).encrypt(nonce, plain, context)


def unseal(key, ciphertext, context):
    return AESGCM(bytes.fromhex(key)).decrypt(ciphertext[:12], ciphertext[12:], context)


@dataclass
class Handoff:
    public: dict
    encrypted_body: bytes
    sender_proof: bytes
    receiver_proof: bytes


class Agent:
    def __init__(self, keys):
        self.keys = keys
        self.identity = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(keys["identity"]))
        self.history = []

    def accept(self, packet, context):
        message = unseal(self.keys["transport"], packet, context)
        self.history.append((context, seal(self.keys["history"], message, context)))
        return json.loads(message)

    def conversation_history(self):
        return [json.loads(unseal(self.keys["history"], ciphertext, context))
                for context, ciphertext in self.history]


def prepare_handoff(agents, sender, recipient, task, payload):
    public = {"event_id": secrets.token_hex(16), "sender": sender, "recipient": recipient, "task": task}
    context = encode(public)
    outgoing, receiving = agents[sender], agents[recipient]
    encrypted = seal(outgoing.keys["transport"], encode(payload), context)
    return Handoff(public, encrypted, outgoing.identity.sign(b"sender:" + context + encrypted),
                   receiving.identity.sign(b"recipient:" + context))


def allows(policy, packet):
    meta = packet.public
    sender, recipient = policy["agents"].get(meta["sender"]), policy["agents"].get(meta["recipient"])
    if sender is None or recipient is None:
        return "IDENTITY_REJECTED"
    context = encode(meta)
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(sender["key"])).verify(
            packet.sender_proof, b"sender:" + context + packet.encrypted_body
        )
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(recipient["key"])).verify(
            packet.receiver_proof, b"recipient:" + context
        )
    except InvalidSignature:
        return "IDENTITY_REJECTED"
    if not sender["active"] or not recipient["active"]:
        return "AGENT_REVOKED"
    route = policy["routes"].get(meta["task"])
    if route is None or (sender["role"], recipient["role"]) != (route["sender_role"], route["recipient_role"]):
        return "ROUTE_NOT_AUTHORIZED"
    return None


class ReferralGateway:
    def __init__(self, ledger, agents):
        self.ledger = ledger
        self.agents = agents
        self.seen = set()

    def deliver(self, packet, booking):
        policy_txid, policy = self.ledger.policy()
        meta = packet.public
        context = encode(meta)
        reason = allows(policy, packet)
        permitted, removed, details = {}, 0, {}
        if reason == "AGENT_REVOKED":
            details["revoked_agents"] = [name for name in dict.fromkeys((meta["sender"], meta["recipient"]))
                                         if not policy["agents"][name]["active"]]
        if reason is None and meta["event_id"] in self.seen:
            reason = "REPLAY"
        if reason is None:
            before = json.loads(unseal(self.agents[meta["sender"]].keys["transport"], packet.encrypted_body, context))
            fields = policy["routes"][meta["task"]]["fields"]
            if not isinstance(before, dict):
                reason = "INVALID_FIELDS"
                details["object_required"] = True
            else:
                missing = [key for key in fields if key not in before]
                changed = [key for key in BOOKING_FIELDS if key in before and before[key] != booking[key]]
                if missing or changed:
                    reason = "INVALID_FIELDS"
                    details.update(missing_fields=missing, changed_fields=changed)
                    if "availability" in changed:
                        details["agreed_availability"] = booking["availability"]
                else:
                    permitted = {key: before[key] for key in fields}
                    removed = len(before) - len(permitted)

        decision = "DENY" if reason else "REDACTED" if removed else "ALLOW"
        event = {"schema_version": 1, **meta, "policy_txid": policy_txid, "decision": decision,
                 "reason": reason or ("EXTRA_FIELDS_REMOVED" if removed else "AUTHORIZED_FIELDS"),
                 "forwarded_fields": len(permitted), "removed_fields": removed}
        # Publish the metadata before delivering anything to the recipient.
        audit_txid = self.ledger.audit(event)
        self.seen.add(meta["event_id"])
        received = None
        if permitted:
            recipient = self.agents[meta["recipient"]]
            received = recipient.accept(seal(recipient.keys["transport"], encode(permitted), context), context)
        return {"event": event, "audit_txid": audit_txid, "received": received, "details": details}


class PreviewLedger:
    """In-process policy and audit sink for rehearsing without the node."""

    def __init__(self, keys):
        self.bundle = initial_policy(keys)

    def policy(self):
        return None, self.bundle

    def audit(self, event):
        return None


def booking_availability(day, shift):
    if day not in DAYS_OF_WEEK or shift not in BOOKING_SHIFTS:
        raise ValueError("Choose a day and shift from the booking options.")
    return f"{day}, {shift}"


def new_booking(specialty="Respiratory medicine", availability="Tuesday morning"):
    return {"referral_id": secrets.token_hex(12), "specialty": specialty, "availability": availability}


def default_review_payload(booking):
    return {**booking, "symptoms": ["cough", "fatigue"], "medical_history": ["Fictional history A"],
            "medication_history": ["Fictional medication A"]}


@dataclass(frozen=True)
class AvailabilityProposal:
    agreed: str
    proposed: str
    status: str = "pending"


class ReferralRun:
    """Keep one referral's verified handoffs and encrypted histories together."""

    def __init__(self, ledger, keys, booking):
        self._booking = booking.copy()
        self._availability_proposal = None
        self.agents = {name: Agent(keys[name]) for name in IDENTITIES}
        self.gateway = ReferralGateway(ledger, self.agents)
        self.result = {"hops": [], "triage_proposed": None, "specialist_proposed": None,
                       "scheduler_received": None, "scheduler_encrypted_history": 0, "confirmation": None}

    def send_from_triage(self, payload, recipient="specialist", task="review_referral"):
        if self.result["hops"]:
            raise ValueError("A review handoff has already been attempted for this referral.")
        packet = prepare_handoff(self.agents, "triage", recipient, task, payload)
        review = self.gateway.deliver(packet, self.booking)
        self.result["hops"].append(review)
        self.result["triage_proposed"] = payload

    @property
    def booking(self):
        return self._booking.copy()

    @property
    def availability_proposal(self):
        return self._availability_proposal

    @property
    def awaiting_specialist(self):
        hops = self.result["hops"]
        return bool(hops and hops[0]["received"] is not None and self.result["scheduler_received"] is None)

    @property
    def awaiting_approval(self):
        proposal = self.availability_proposal
        return proposal is not None and proposal.status == "pending"

    def propose_availability(self, day, shift):
        if not self.awaiting_specialist:
            raise ValueError("A booking change requires an open referral reviewed by the Specialist.")
        if self.awaiting_approval:
            raise ValueError("The patient still needs to decide on the pending proposal.")
        proposed = booking_availability(day, shift)
        agreed = self._booking["availability"]
        if proposed == agreed:
            raise ValueError("Choose a day or shift different from the agreed booking time.")
        self._availability_proposal = AvailabilityProposal(agreed, proposed)

    def decide_availability(self, *, approve):
        if not self.awaiting_specialist or not self.awaiting_approval:
            raise ValueError("There is no booking change awaiting patient approval.")
        proposal = self._availability_proposal
        if approve:
            self._booking["availability"] = proposal.proposed
        self._availability_proposal = AvailabilityProposal(
            proposal.agreed, proposal.proposed, "approved" if approve else "declined"
        )

    def send_from_specialist(self, payload, recipient="scheduler", task="book_follow_up"):
        if not self.awaiting_specialist:
            raise ValueError("The specialist needs an open referral with a successful review handoff.")
        if self.awaiting_approval:
            raise ValueError("The patient needs to approve or decline the proposed time before you can send to Scheduling.")
        packet = prepare_handoff(self.agents, "specialist", recipient, task, payload)
        scheduling = self.gateway.deliver(packet, self.booking)
        self.result["hops"].append(scheduling)
        received = scheduling["received"]
        self.result.update(specialist_proposed=payload, scheduler_received=received,
                           scheduler_encrypted_history=len(self.agents[recipient].history) if received else 0)
        if received:
            self.result["confirmation"] = f"Follow-up booked for {received['availability']}."

    def scheduling_history(self):
        if not self.result["scheduler_received"]:
            return []
        recipient = self.result["hops"][-1]["event"]["recipient"]
        return self.agents[recipient].conversation_history()

    def run_preset(self, scenario):
        if scenario not in {"booking", "mixed", "revoked"}:
            raise ValueError("Choose a supported referral scenario.")
        self.send_from_triage(default_review_payload(self.booking))
        if self.awaiting_specialist:
            review = self.result["hops"][0]["received"]
            proposal = {key: review[key] for key in BOOKING_FIELDS}
            if scenario == "mixed":
                proposal.update(diagnosis="Fictional assessment A", medication_history=review["medication_history"])
            recipient = "scheduler-revoked" if scenario == "revoked" else "scheduler"
            self.send_from_specialist(proposal, recipient)


def run_referral(ledger, keys, scenario):
    run = ReferralRun(ledger, keys, new_booking())
    run.run_preset(scenario)
    return run.result
