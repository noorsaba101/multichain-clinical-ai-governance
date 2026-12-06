from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from clinical_lab import governance as grc
from clinical_lab.policy_editor import (
    CLEAR_EXAMPLE, RESTRICT_EXAMPLE, draft_manufacturer_rule, draft_policy_rule, parse_manufacturer_rule,
)


class PolicyEditorTests(TestCase):
    def setUp(self):
        self.active = {**json.loads(grc.POLICY_FILE.read_text(encoding="utf-8")), "status": "active", "version": 3}
        self.base_txid = "a" * 64
        self.rpc = Mock()
        self.records = [{"txid": self.base_txid, "confirmations": 1, "data": {"json": self.active}}]
        self.rpc.call.side_effect = self.rpc_call
        self.calls = []
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        lock = patch.object(grc, "POLICY_WRITE_LOCK", Path(temporary.name) / "policy.lock")
        lock.start()
        self.addCleanup(lock.stop)

    def rpc_call(self, method, *params):
        self.calls.append((method, params))
        if method == "liststreams":
            return [{"filters": [{"name": grc.FILTER}]}]
        if method == "getfiltercode":
            return grc.FILTER_FILE.read_text(encoding="utf-8")
        if method == "liststreamkeyitems":
            return self.records
        if method == "publish":
            self.records.append({"txid": "b" * 64, "confirmations": 0, "data": params[-1]})
            return "b" * 64
        self.fail(f"Unexpected RPC call {method}")

    def test_parser_accepts_known_manufacturers_and_rejects_new_rules(self):
        self.assertEqual(parse_manufacturer_rule(RESTRICT_EXAMPLE), "ARSONS")
        self.assertEqual(parse_manufacturer_rule(" For Pakistan only show products from High-Q Pharmaceuticals. "), "HIGH_Q")
        self.assertEqual(parse_manufacturer_rule(CLEAR_EXAMPLE), "ANY")
        for text in ("Require an eligibility field before lookup.", "For Pakistan, only show products from Arsons and Hilton.",
                     "For Pakistan, only show products from Unknown Pharma."):
            with self.subTest(text=text), self.assertRaises(grc.GovernanceError):
                parse_manufacturer_rule(text)

    def test_preview_is_read_only_and_published_policy_model_is_retained_until_confirmation(self):
        draft = draft_manufacturer_rule(self.rpc, RESTRICT_EXAMPLE)
        self.assertEqual((draft["base_txid"], draft["base_version"], draft["previous"], draft["manufacturer"]),
                         (self.base_txid, 3, "ANY", "ARSONS"))
        self.assertEqual(draft["bundle"]["version"], 4)
        self.assertNotIn("publish", [method for method, _ in self.calls])
        self.assertEqual(grc.submit_policy_update(self.rpc, draft["bundle"], expected_txid=draft["base_txid"]), "b" * 64)
        self.assertEqual(grc.latest_policy(self.rpc)[0], self.base_txid)
        with self.assertRaisesRegex(grc.GovernanceError, "awaiting confirmation"):
            grc.submit_policy_update(self.rpc, draft["bundle"], expected_txid=self.base_txid)
        self.assertEqual(sum(method == "publish" for method, _ in self.calls), 1)

        self.records[-1]["confirmations"] = 1
        policy = grc.latest_policy(self.rpc)[1]
        self.assertEqual([item["product"] for item in grc.catalog_reference("DRAP_PK", "influenza", policy)["reference_items"]],
                         ["Arsomivir"])
        self.assertEqual(len(grc.catalog_reference("GLOBAL_REFERENCE", "influenza", policy)["reference_items"]), 4)
        clear = draft_manufacturer_rule(self.rpc, CLEAR_EXAMPLE)
        self.assertEqual((clear["previous"], clear["manufacturer"]), ("ARSONS", "ANY"))
        self.assertNotIn("PK-MANUFACTURER", grc.check_policy(clear["bundle"]))

    def test_stale_preview_and_malformed_draft_do_not_publish(self):
        draft = draft_manufacturer_rule(self.rpc, RESTRICT_EXAMPLE)
        advanced = {**self.active, "version": 4}
        self.records.append({"txid": "c" * 64, "confirmations": 1, "data": {"json": advanced}})
        with self.assertRaisesRegex(grc.GovernanceError, "changed after the preview"):
            grc.submit_policy_update(self.rpc, draft["bundle"], expected_txid=self.base_txid)
        with self.assertRaisesRegex(grc.GovernanceError, "Invalid policy bundle"):
            grc.submit_policy_update(self.rpc, {"version": 5}, expected_txid="c" * 64)
        self.assertNotIn("publish", [method for method, _ in self.calls])

    def test_json_add_replace_and_restore_master_as_next_version(self):
        samples = grc.ROOT / "samples/policies"
        master_text = (samples / "master_v3.json").read_text(encoding="utf-8")
        master = json.loads(master_text)
        self.records[0]["data"]["json"] = master
        with self.assertRaisesRegex(grc.GovernanceError, "already matches the proposed settings"):
            draft_manufacturer_rule(self.rpc, master_text, input_format="json")

        add = draft_manufacturer_rule(
            self.rpc, (samples / "add_arsons_manufacturer.json").read_text(encoding="utf-8"), input_format="json"
        )
        self.assertEqual((add["previous"], add["manufacturer"], add["bundle"]["version"]), ("ANY", "ARSONS", 4))
        self.records.append({"txid": "b" * 64, "confirmations": 1, "data": {"json": add["bundle"]}})

        replace = draft_manufacturer_rule(
            self.rpc, (samples / "change_to_hilton_manufacturer.json").read_text(encoding="utf-8"), input_format="json"
        )
        self.assertEqual((replace["previous"], replace["manufacturer"], replace["bundle"]["version"]),
                         ("ARSONS", "HILTON", 5))
        self.records.append({"txid": "c" * 64, "confirmations": 1, "data": {"json": replace["bundle"]}})
        restore = draft_manufacturer_rule(self.rpc, master_text, input_format="json")
        self.assertEqual(restore["restore_version"], 3)
        self.assertEqual(restore["base_txid"], "c" * 64)
        self.assertEqual(restore["bundle"], {**master, "version": 6})
        self.assertNotIn("publish", [method for method, _ in self.calls])

    def test_json_rejects_an_uncoded_rule_and_baseline_changes(self):
        samples = grc.ROOT / "samples/policies"
        unsupported = (samples / "unsupported_require_eligibility.json").read_text(encoding="utf-8")
        with self.assertRaisesRegex(grc.GovernanceError, "needs a coded check"):
            draft_manufacturer_rule(self.rpc, unsupported, input_format="json")
        with self.assertRaisesRegex(grc.GovernanceError, "occurs more than once"):
            draft_manufacturer_rule(self.rpc, '{"rule_id": "PK-MANUFACTURER", "rule_id": "OTHER"}', input_format="json")

        edited = json.loads((samples / "master_v3.json").read_text(encoding="utf-8"))
        self.records[0]["data"]["json"] = json.loads(json.dumps(edited))
        edited["rules"][0]["check"]["allowed_fields"].append("eligibility")
        with self.assertRaisesRegex(grc.GovernanceError, "retain the current baseline"):
            draft_manufacturer_rule(self.rpc, json.dumps(edited), input_format="json")
        self.assertNotIn("publish", [method for method, _ in self.calls])

    def test_json_explains_country_scope_edits_without_publishing(self):
        edited = json.loads((grc.ROOT / "samples/policies/master_v3.json").read_text(encoding="utf-8"))
        pk_rule = next(rule for rule in edited["rules"] if rule["rule_id"] == "PK-MEDICINE-CATALOG")
        pk_rule["applies_to"]["country_code"] = "US"
        with self.assertRaisesRegex(grc.GovernanceError, "choose US in Run case"):
            draft_manufacturer_rule(self.rpc, json.dumps(edited), input_format="json")
        self.assertNotIn("publish", [method for method, _ in self.calls])
        self.assertEqual(grc.route("US", False), ("FDA_US", "ALLOW"))

    def test_local_policy_writer_lock_blocks_a_second_submission(self):
        with grc.policy_write_lock():
            with self.assertRaisesRegex(grc.GovernanceError, "Another local policy update"):
                with grc.policy_write_lock():
                    self.fail("The second writer acquired the lock.")
        with grc.policy_write_lock():
            pass

    def test_exclusions_are_combined_and_can_be_restored(self):
        checks = (
            ("For Pakistan, exclude manufacturer Arsons.", 14),
            ("For Pakistan, exclude registration number 042218.", 13),
            ("For Pakistan, exclude active ingredient oseltamivir.", 0),
        )
        for request, expected in checks:
            with self.subTest(request=request):
                draft = draft_policy_rule(self.rpc, request)
                self.assertEqual(draft["products_after"], expected)
                self.records.append({"txid": str(expected) * 64, "confirmations": 1,
                                     "data": {"json": draft["bundle"]}})
                self.assertEqual(len(grc.catalog_reference("GLOBAL_REFERENCE", "influenza",
                                                           draft["bundle"])["reference_items"]), 4)
        clear = draft_policy_rule(self.rpc, "For Pakistan, clear all exclusions.")
        self.assertEqual((clear["products_before"], clear["products_after"]), (0, 15))
        master = grc.ROOT / "samples/policies/master_v3.json"
        self.records[0]["data"]["json"] = json.loads(master.read_text(encoding="utf-8"))
        restored = draft_policy_rule(self.rpc, master.read_text(encoding="utf-8"), input_format="json")
        self.assertEqual((restored["restore_version"], restored["products_after"]), (3, 15))
        self.assertNotIn("publish", [method for method, _ in self.calls])

    def test_product_exclusion_json_preserves_registration_zeros_and_scope(self):
        document = {
            "rule_id": "PK-EXCLUDE-PRODUCT", "applies_to": {"catalog_id": "DRAP_PK"},
            "check": {"type": "exclude_field_values", "field": "registration", "values": ["089180"]},
        }
        draft = draft_policy_rule(self.rpc, json.dumps(document), input_format="json")
        items = grc.catalog_reference("DRAP_PK", "influenza", draft["bundle"])["reference_items"]
        baseline = grc.catalog_reference("DRAP_PK", "influenza", self.active)["reference_items"]
        self.assertEqual({item["registration"] for item in items},
                         {item["registration"] for item in baseline} - {"089180"})
        for name, value in (("applies_to", {"catalog_id": "FDA_US"}),
                            ("check", {"type": "exclude_field_values", "field": "drug", "values": ["oseltamivir"]})):
            with self.subTest(name=name), self.assertRaises(grc.GovernanceError):
                draft_policy_rule(self.rpc, json.dumps({**document, name: value}), input_format="json")

    def test_include_only_manufacturer_preserves_existing_exclusions(self):
        exclusion = draft_policy_rule(self.rpc, "For Pakistan, exclude manufacturer Arsons.")
        self.records.append({"txid": "c" * 64, "confirmations": 1, "data": {"json": exclusion["bundle"]}})
        draft = draft_policy_rule(self.rpc, "For Pakistan, include only manufacturer Arsons.")
        rules = grc.check_policy(draft["bundle"])
        self.assertEqual(rules[grc.MANUFACTURER_RULE]["check"]["equals"], "ARSONS")
        self.assertEqual(rules["PK-EXCLUDE-MANUFACTURER"]["check"]["values"], ["ARSONS"])
        self.assertEqual((draft["products_before"], draft["products_after"]), (14, 0))
        self.assertNotIn("publish", [method for method, _ in self.calls])

    def test_temporary_rule_text_is_rejected_before_drafting(self):
        requests = (
            "For Pakistan, include only manufacturer Arsons for this case only.",
            "For Pakistan, allow only Arsons for this time.",
            "Temporarily exclude manufacturer Arsons from the Pakistan catalog.",
            "For Pakistan, exclude active ingredient oseltamivir for the next 24 hours.",
            "For Pakistan, exclude registration number 106262 until Friday.",
            "For Pakistan, clear all exclusions just this once.",
        )
        for model in (None, "qwen2.5:3b"):
            for text in requests:
                with self.subTest(model=model, text=text):
                    with patch("clinical_lab.policy_editor._ollama_draft",
                               return_value=("allow_manufacturer", "Arsons")) as ollama:
                        with self.assertRaisesRegex(grc.GovernanceError, "Temporary and case-only rules are unsupported"):
                            draft_policy_rule(self.rpc, text, ollama_model=model)
                        ollama.assert_not_called()
        self.assertEqual(self.calls, [])

    def test_ollama_can_reject_paraphrased_temporary_scope(self):
        response = {"message": {"content": json.dumps({"action": "temporary_scope", "value": ""})}}
        with patch("clinical_lab.policy_editor.urlopen", return_value=StringIO(json.dumps(response))):
            with self.assertRaisesRegex(grc.GovernanceError, "Temporary and case-only rules are unsupported"):
                draft_policy_rule(self.rpc, "Leave Arsons out while I review this visit.", ollama_model="qwen2.5:3b")
        self.assertEqual(self.calls, [])

    def test_standing_rule_can_start_today(self):
        request = "Starting today, leave medicines made by Arsons out of the Pakistan results."
        with patch("clinical_lab.policy_editor._ollama_draft", return_value=("exclude_manufacturer", "Arsons")):
            draft = draft_policy_rule(self.rpc, request, ollama_model="qwen2.5:3b")
        self.assertEqual(draft["interpretation"], "Exclude manufacturer ARSONS")

    def test_ollama_cannot_replace_a_recognized_exclusion_with_a_clear_action(self):
        request = "For Pakistan, exclude manufacturer Arsons."
        with patch("clinical_lab.policy_editor._ollama_draft", return_value=("clear_exclusions", "Pakistan")):
            draft = draft_policy_rule(self.rpc, request, ollama_model="qwen2.5:3b")
        self.assertEqual(draft["interpretation"], "Exclude manufacturer ARSONS")
        self.assertIn("Clear all exclusions", draft["draft_note"])
        self.assertEqual(draft["products_after"], 14)
        self.assertNotIn("publish", [method for method, _ in self.calls])

    def test_unchanged_exclusion_names_the_interpreted_rule_and_confirmed_version(self):
        request = "For Pakistan, exclude manufacturer Arsons."
        initial = draft_policy_rule(self.rpc, request)
        self.records.append({"txid": "c" * 64, "confirmations": 1, "data": {"json": initial["bundle"]}})
        with self.assertRaisesRegex(grc.GovernanceError, "Confirmed policy v4.*Exclude manufacturer ARSONS"):
            draft_policy_rule(self.rpc, request)

    def test_ollama_draft_must_resolve_to_an_existing_catalog_target(self):
        request = "Keep products from the Arsons company out of the Pakistan results."
        with patch("clinical_lab.policy_editor._ollama_draft", return_value=("exclude_manufacturer", "Arsons")):
            draft = draft_policy_rule(self.rpc, request, ollama_model="qwen2.5:3b")
        self.assertEqual(draft["products_after"], 14)
        with patch("clinical_lab.policy_editor._ollama_draft", return_value=("exclude_manufacturer", "Imaginary Pharma")):
            with self.assertRaisesRegex(grc.GovernanceError, "manufacturer name or ID"):
                draft_policy_rule(self.rpc, request, ollama_model="qwen2.5:3b")
        self.assertNotIn("publish", [method for method, _ in self.calls])
