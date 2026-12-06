import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np
import pandas as pd

from clinical_lab import governance as grc
from clinical_lab.demo import PredictionAgent, SymptomAgent, case_guidance
from clinical_lab.symptoms import SymptomMatcher
from clinical_lab.train import CLASSES, compute_labels, equal_class_sample, group_split, scores, vote


class SymptomsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = SymptomMatcher()

    def test_negation_scope_does_not_cancel_next_clause(self):
        hits = self.matcher.mentions("No fever or cough, but I have a headache and stomach pain.")
        self.assertEqual({row["feature_id"]: row["status"] for row in hits}, {
            "fever": "negated", "cough": "negated", "headache": "present", "SYMP:0000457": "present",
        })

    def test_family_and_uncertainty_do_not_activate(self):
        hits = self.matcher.mentions("My brother has a cough. Maybe I have a fever. I feel dizzy.")
        self.assertEqual([row["status"] for row in hits], ["other_person", "uncertain", "present"])
        self.assertEqual(len(self.matcher.active_indices("N/V")), 2)

    def test_explicit_disease_name_is_not_used_as_a_feature(self):
        self.assertEqual(self.matcher.active_indices("I have influenza and mild bronchitis."), [])

    def test_live_intake_aliases_point_to_existing_features(self):
        matches = SymptomAgent().matcher.mentions("Loose stool and mild fever, with no soreness in the throat.")
        self.assertEqual({match["feature_id"]: match["status"] for match in matches}, {
            "diarrhea": "present", "fever": "present", "sore_throat": "negated",
        })

    def test_biobert_pain_span_retains_back_location_and_negation(self):
        agent = SymptomAgent(neural=True)
        backache = "SYMP:0000006"
        with patch.object(type(agent.tagger), "available", new_callable=PropertyMock, return_value=True):
            for text, status in (
                ("I feel pain in my back", "present"),
                ("I have no pain in my back", "negated"),
            ):
                with self.subTest(text=text):
                    start = text.index("pain")
                    raw = [{"phrase": "pain", "start": start, "end": start + 4, "label": "SYMPTOMS"}]
                    with patch.object(agent.tagger, "extract", return_value=raw):
                        matches, features, spans = agent.extract(text)
                    self.assertEqual(matches, [{
                        "feature_id": backache, "symptom": "backache", "matched_text": "pain in my back",
                        "status": status, "source": "BioBERT",
                    }])
                    self.assertEqual(features, [agent.matcher.index[backache]] if status == "present" else [])
                    self.assertEqual(spans[0]["status"], status)

    def test_live_locations_keep_original_text_and_distinct_statuses(self):
        agent = SymptomAgent()
        text = "Cafe\u0301. I have a FEVER and body\t aches. I have no fever. I might have chills. My sister has a cough."
        with patch.object(type(agent.tagger), "available", new_callable=PropertyMock, return_value=False):
            matches, features, _ = agent.extract(text, include_locations=True)
            plain_matches, plain_features, _ = agent.extract(text)
        self.assertEqual([(text[row["start"]:row["end"]], row["status"]) for row in matches], [
            ("FEVER", "present"), ("body\t aches", "present"), ("fever", "negated"),
            ("chills", "uncertain"), ("cough", "other_person"),
        ])
        self.assertEqual(features, plain_features)
        self.assertEqual(
            [{key: value for key, value in row.items() if key not in {"start", "end"}} for row in matches],
            plain_matches,
        )

    def test_general_biobert_pain_span_keeps_more_specific_known_alias(self):
        agent = SymptomAgent()
        raw = [{"phrase": "pain", "start": 13, "end": 17, "label": "SYMPTOMS"}]
        with patch.object(type(agent.tagger), "available", new_callable=PropertyMock, return_value=True):
            with patch.object(agent.tagger, "extract", return_value=raw) as extract:
                matches, features, spans = agent.extract("I have chest pain and a cough.")
        extract.assert_called_once()
        self.assertEqual([row["symptom"] for row in matches], ["chest pain", "cough"])
        self.assertEqual(features, sorted(agent.matcher.index[row["feature_id"]] for row in matches))
        self.assertEqual(spans, [])


class ModelTests(unittest.TestCase):
    def test_implausible_celsius_reading_requires_confirmation_before_voting(self):
        # No fitted model is loaded, so this fails if the prediction path runs.
        agent = PredictionAgent.__new__(PredictionAgent)
        result = agent.predict([], case_text="I measured 99 °C.")
        self.assertEqual(result["ensemble"], "abstain")
        self.assertEqual(result["class_scores"], {})
        self.assertEqual(result["reason"], "temperature_units_need_confirmation")
        self.assertIn("Recheck", case_guidance(result)["explanation"])

    def test_prediction_reports_each_models_own_class_order_and_scores(self):
        flu, respiratory, other = CLASSES
        agent = PredictionAgent.__new__(PredictionAgent)
        agent.indices = np.array([0, 1, 3])
        agent.models = {
            "random_forest": SimpleNamespace(
                classes_=[other, flu, respiratory],
                predict=lambda _: [flu],
                predict_proba=lambda _: [[.1, .7, .2]],
            ),
            "svm": SimpleNamespace(
                classes_=[respiratory, other, flu],
                predict=lambda _: [respiratory],
                decision_function=lambda _: [[1.2, -.8, -.4]],
            ),
            "gradient_boosting": SimpleNamespace(
                classes_=[flu, respiratory, other],
                predict=lambda _: [flu],
                predict_proba=lambda _: [[.9, .08, .02]],
            ),
        }
        result = agent.predict([0, 1])
        self.assertEqual(result["model_outputs"], {
            "random_forest": flu, "svm": respiratory, "gradient_boosting": flu,
        })
        self.assertEqual(result["class_scores"], {
            "random_forest": {"probabilities": {other: .1, flu: .7, respiratory: .2}},
            "svm": {"decision_scores": {respiratory: 1.2, other: -.8, flu: -.4}},
            "gradient_boosting": {"probabilities": {flu: .9, respiratory: .08, other: .02}},
        })
        self.assertEqual(result["ensemble"], flu)
        self.assertEqual(agent.predict([0])["class_scores"], {})

    def test_other_outcomes_and_abstentions_explain_the_next_step(self):
        outcomes = [
            ("other_acute_respiratory_infection", "majority_vote", "respiratory infection group"),
            ("other_billed_condition", "majority_vote", "cause remains uncertain"),
            ("abstain", "no_majority", "models disagreed"),
            ("abstain", "fewer_than_two_supported_symptoms", "too few symptoms"),
        ]
        for label, reason, explanation in outcomes:
            with self.subTest(label=label, reason=reason):
                guidance = case_guidance({"ensemble": label, "reason": reason})
                self.assertIn(explanation, guidance["explanation"])
                self.assertIn("consult a clinician", guidance["next_step"])

    def test_equal_class_sampling_respects_its_partition(self):
        labels = np.repeat(CLASSES, [5, 7, 9])
        train = np.array([0, 1, 5, 6, 7, 8, 12, 13, 14, 15, 16])
        holdout = np.setdiff1d(np.arange(len(labels)), train)
        fit = equal_class_sample(train, labels, 4, 10, oversample=True)
        equal_test = equal_class_sample(holdout, labels, 3, 11)
        self.assertEqual(np.unique(labels[fit], return_counts=True)[1].tolist(), [4, 4, 4])
        self.assertEqual(np.unique(labels[equal_test], return_counts=True)[1].tolist(), [3, 3, 3])
        self.assertTrue({0, 1} <= set(fit))
        self.assertEqual(len(set(equal_test)), len(equal_test))
        self.assertFalse(set(fit) & set(equal_test))

    def test_balanced_accuracy_is_mean_recall_and_abstention_is_a_miss(self):
        y = np.repeat(CLASSES, [2, 3, 5])
        pred = np.array([CLASSES[0], "abstain", *([CLASSES[1]] * 3), *([CLASSES[2]] * 5)])
        metrics = scores(y, pred, np.array([0, 1, 2, 3, 5, 6]))
        self.assertAlmostEqual(metrics["accuracy"], 0.9)
        self.assertAlmostEqual(metrics["balanced_accuracy"], (0.5 + 1.0 + 1.0) / 3)
        self.assertAlmostEqual(metrics["equal_holdout_accuracy"], 5 / 6)

    def test_mixed_icd_versions(self):
        visits = pd.DataFrame({"icd_version": [9, 10, 10, 9, 10],
                               "icd_code": ["4871", "J101", "J189", "4660", "I10"]})
        self.assertEqual(compute_labels(visits).tolist(), [CLASSES[i] for i in [0, 0, 1, 1, 2]])

    def test_group_split_and_vote(self):
        groups = np.repeat(np.arange(30), 3)
        train, test = group_split(np.repeat(CLASSES, 30), groups, 10)
        self.assertFalse(set(groups[train]) & set(groups[test]))
        self.assertEqual(len(set(groups[test])), 9)
        self.assertEqual(vote(CLASSES), "abstain")
        self.assertEqual(vote([CLASSES[0], CLASSES[1], CLASSES[0]]), CLASSES[0])


class GovernanceTests(unittest.TestCase):
    def setUp(self):
        self.bundle = json.loads(grc.POLICY_FILE.read_text(encoding="utf-8"))

    def test_region_and_manufacturer_scope(self):
        self.assertEqual(grc.route("PK", False), ("DRAP_PK", "ALLOW"))
        self.assertEqual(grc.route("PK", True), ("GLOBAL_REFERENCE", "COMPARISON"))
        self.assertEqual(grc.route("ZZ", False), ("NONE", "DENY"))
        changed = grc.manufacturer_policy(self.bundle, "ARSONS")
        self.assertEqual(changed["version"], self.bundle["version"] + 1)
        restricted_result = grc.catalog_reference("DRAP_PK", "influenza", changed)
        self.assertEqual(restricted_result["counts"], {
            "stored": 581, "indication_matches": 15, "after_policy": 1,
        })
        self.assertEqual([entry["registration"] for entry in restricted_result["reference_items"]], ["106262"])
        comparison = grc.catalog_reference("GLOBAL_REFERENCE", "influenza", changed)["reference_items"]
        self.assertEqual([entry["drug"] for entry in comparison],
                         ["oseltamivir", "baloxavir marboxil", "zanamivir", "peramivir"])
        unrestricted = grc.catalog_reference("DRAP_PK", "influenza", self.bundle)
        self.assertEqual(unrestricted["counts"], {"stored": 581, "indication_matches": 15, "after_policy": 15})
        self.assertEqual(unrestricted["snapshot"]["retrieved_on"], "2026-12-05")
        products = unrestricted["reference_items"]
        registrations = {entry["registration"] for entry in products}
        self.assertEqual(len(registrations), 15)
        self.assertTrue({"106262", "042218", "089180", "106021", "107264"} <= registrations)
        self.assertTrue(all(entry["source"] != entry["evidence_url"] for entry in products))
        self.assertEqual({entry["evidence_type"] for entry in products}, {"Ingredient-level reference"})
        self.assertEqual({entry["drug"] for entry in products}, {"oseltamivir"})
        for manufacturer, product in (("TITLIS", "Oselvir"), ("MEDIPAK", "Mediosta")):
            with self.subTest(manufacturer=manufacturer):
                restricted = grc.manufacturer_policy(self.bundle, manufacturer)
                matches = grc.catalog_reference("DRAP_PK", "influenza", restricted)["reference_items"]
                self.assertEqual([entry["product"] for entry in matches], [product])
        for label in ("abstain", "other_acute_respiratory_infection", "other_billed_condition"):
            with self.subTest(label=label):
                lookup = grc.catalog_reference("DRAP_PK", label, changed)
                self.assertEqual(lookup["reference_items"], [])
                self.assertEqual(lookup["counts"], {"stored": 581, "indication_matches": 0, "after_policy": 0})
        self.assertNotIn("PK-MANUFACTURER", grc.check_policy(grc.manufacturer_policy(changed, "ANY")))

    def test_stream_enforced_rule_cannot_be_changed_by_bundle(self):
        changed = copy.deepcopy(self.bundle)
        changed["rules"][1]["check"]["equals"] = "GLOBAL_REFERENCE"
        with self.assertRaises(grc.GovernanceError):
            grc.check_policy(changed)

    def test_invalid_share_fields_stay_out_of_audit_record(self):
        event = grc.event_record("a"*32, "PK", "DRAP_PK", "f"*64, "ALLOW")
        self.assertEqual(set(event), grc.AUDIT_FIELDS)
        self.assertNotIn("symptom", event)


if __name__ == "__main__":
    unittest.main()
