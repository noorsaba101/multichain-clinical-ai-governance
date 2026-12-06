import importlib.util
import unittest

HAS_CRYPTOGRAPHY = importlib.util.find_spec("cryptography") is not None
if HAS_CRYPTOGRAPHY:
    from clinical_lab.referral import (
        AUDIT_FIELDS, BOOKING_FIELDS, BOOKING_SHIFTS, Agent, PreviewLedger, ReferralGateway, ReferralRun,
        booking_availability, default_review_payload, generate_keys, new_booking, prepare_handoff, run_referral,
    )


@unittest.skipUnless(HAS_CRYPTOGRAPHY, "Install the referral demo requirements")
class ReferralTests(unittest.TestCase):
    def setUp(self):
        self.keys = generate_keys()
        self.ledger = PreviewLedger(self.keys)

    def test_booking_only_and_mixed_both_book_with_the_same_schema(self):
        for scenario, decision, removed in (("booking", "ALLOW", 0), ("mixed", "REDACTED", 2)):
            with self.subTest(scenario=scenario):
                result = run_referral(self.ledger, self.keys, scenario)
                event = result["hops"][-1]["event"]
                self.assertEqual(set(event), AUDIT_FIELDS)
                self.assertEqual((event["decision"], event["forwarded_fields"], event["removed_fields"]),
                                 (decision, 3, removed))
                self.assertEqual(set(result["scheduler_received"]), set(BOOKING_FIELDS))
                self.assertEqual(result["scheduler_encrypted_history"], 1)
                self.assertIsNotNone(result["confirmation"])

    def test_revoked_identity_receives_nothing(self):
        result = run_referral(self.ledger, self.keys, "revoked")
        event = result["hops"][-1]["event"]
        self.assertEqual((event["decision"], event["reason"]), ("DENY", "AGENT_REVOKED"))
        self.assertIsNone(result["scheduler_received"])
        self.assertIsNone(result["confirmation"])
        self.assertEqual(result["scheduler_encrypted_history"], 0)

    def test_custom_handoffs_filter_fields_before_review_and_history(self):
        booking = new_booking("Cardiology", "Friday morning")
        run = ReferralRun(self.ledger, self.keys, booking)
        review = {**default_review_payload(booking), "symptoms": ["Fictional symptom"],
                  "contact_note": "Unapproved review field"}
        run.send_from_triage(review)
        self.assertTrue(run.awaiting_specialist)
        review_hop = run.result["hops"][0]
        self.assertEqual(review_hop["event"]["decision"], "REDACTED")
        self.assertEqual(review_hop["received"]["symptoms"], review["symptoms"])
        self.assertNotIn("contact_note", review_hop["received"])
        self.assertEqual(run.scheduling_history(), [])

        run.send_from_specialist({**booking, "diagnosis": "Fictional assessment",
                                  "medication_history": review["medication_history"]})
        scheduling = run.result["hops"][1]
        self.assertEqual(scheduling["event"]["decision"], "REDACTED")
        self.assertEqual(scheduling["event"]["removed_fields"], 2)
        self.assertEqual(run.scheduling_history(), [booking])
        self.assertEqual(run.result["confirmation"], "Follow-up booked for Friday morning.")
        self.assertFalse(run.awaiting_specialist)

    def test_custom_requested_task_and_recipient_are_checked(self):
        booking = new_booking()
        run = ReferralRun(self.ledger, self.keys, booking)
        run.send_from_triage(default_review_payload(booking))
        run.send_from_specialist(booking, recipient="triage", task="review_referral")
        self.assertEqual(run.result["hops"][1]["event"]["reason"], "ROUTE_NOT_AUTHORIZED")
        self.assertIsNone(run.result["confirmation"])
        self.assertEqual(run.scheduling_history(), [])
        run.send_from_specialist(booking)
        self.assertEqual([hop["event"]["decision"] for hop in run.result["hops"]], ["ALLOW", "DENY", "ALLOW"])
        self.assertEqual(run.scheduling_history(), [booking])
        with self.assertRaisesRegex(ValueError, "open referral"):
            run.send_from_specialist(booking)

    def test_approved_time_preserves_referral_and_changes_scheduling_availability(self):
        booking = new_booking(availability=booking_availability("Tuesday", BOOKING_SHIFTS[0]))
        run = ReferralRun(self.ledger, self.keys, booking)
        run.send_from_triage(default_review_payload(booking))
        run.propose_availability("Tuesday", BOOKING_SHIFTS[1])
        proposed = booking_availability("Tuesday", BOOKING_SHIFTS[1])
        self.assertEqual(run.availability_proposal.proposed, proposed)
        self.assertEqual(run.booking, booking)
        with self.assertRaisesRegex(ValueError, "approve or decline"):
            run.send_from_specialist({**booking, "availability": proposed})
        self.assertEqual(len(run.result["hops"]), 1)
        self.assertEqual(run.scheduling_history(), [])

        run.decide_availability(approve=True)
        run.send_from_specialist(run.booking)
        self.assertEqual(run.result["hops"][0]["received"]["availability"], booking["availability"])
        self.assertEqual(run.scheduling_history(), [{**booking, "availability": proposed}])
        self.assertEqual(set(run.result["hops"][-1]["event"]), AUDIT_FIELDS)

    def test_declined_time_leaves_original_time_and_explains_a_block(self):
        booking = new_booking()
        run = ReferralRun(self.ledger, self.keys, booking)
        run.send_from_triage(default_review_payload(booking))
        run.propose_availability("Thursday", BOOKING_SHIFTS[3])
        proposal = run.availability_proposal
        run.decide_availability(approve=False)
        run.send_from_specialist({"availability": proposal.proposed, "referral_id": booking["referral_id"]})
        blocked = run.result["hops"][-1]
        self.assertEqual(blocked["event"]["reason"], "INVALID_FIELDS")
        self.assertEqual(blocked["details"], {"missing_fields": ["specialty"], "changed_fields": ["availability"],
                                              "agreed_availability": booking["availability"]})
        self.assertEqual(set(blocked["event"]), AUDIT_FIELDS)
        self.assertEqual(run.scheduling_history(), [])
        run.send_from_specialist(run.booking)
        self.assertEqual(run.scheduling_history(), [booking])

    def test_changed_booking_values_and_invalid_recipient_proof_are_rejected(self):
        agents = {name: Agent(secret) for name, secret in self.keys.items()}
        booking = {"referral_id": "example", "specialty": "Respiratory medicine", "availability": "Tuesday morning"}
        gate = ReferralGateway(self.ledger, agents)
        altered = {**booking, "availability": "Fictional medical assessment"}
        packet = prepare_handoff(agents, "specialist", "scheduler", "book_follow_up", altered)
        self.assertEqual(gate.deliver(packet, booking)["event"]["reason"], "INVALID_FIELDS")
        packet = prepare_handoff(agents, "specialist", "scheduler", "book_follow_up", booking)
        packet.receiver_proof = b"0" * 64
        self.assertEqual(gate.deliver(packet, booking)["event"]["reason"], "IDENTITY_REJECTED")
        self.assertEqual(agents["scheduler"].history, [])

    def test_audit_failure_prevents_delivery(self):
        class FailingAudit(PreviewLedger):
            def audit(self, event):
                raise RuntimeError("Audit sink unavailable")

        agents = {name: Agent(secret) for name, secret in self.keys.items()}
        booking = {"referral_id": "example", "specialty": "Respiratory medicine", "availability": "Tuesday morning"}
        gate = ReferralGateway(FailingAudit(self.keys), agents)
        packet = prepare_handoff(agents, "specialist", "scheduler", "book_follow_up", booking)
        with self.assertRaisesRegex(RuntimeError, "Audit sink unavailable"):
            gate.deliver(packet, booking)
        self.assertEqual(agents["scheduler"].history, [])
