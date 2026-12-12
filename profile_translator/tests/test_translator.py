"""Self-contained tests using constructed examples. No patient records or saved outputs are required."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
import translate as cli
from core import renderer
from core.translator import ProfileTranslator, UnresolvedValueError, load_json

R = load_json(cli.SPEC / "field_routing.json")
D = load_json(cli.SPEC / "clinical_sp_dictionary.json")


def sample(identifier="SYN-0001"):
    return {
        "id": identifier,
        "1_basic_info": {"age": 61, "living_with_family": False, "hypertension": False,
                         "hyperlipidaemia": False, "diabetes": False},
        "2_stroke_severity_course": {"subtype": "ischaemic", "time_since_stroke_months": 4,
                                     "time_since_stroke_years": 0.33, "nihss_score": 3,
                                     "nihss_severity": "mild", "mrs_current": 2},
        "3_cognition": {"moca_total": 21},
        "4_daily_life_func": {"need_assistance_level": "independent"},
        "5_emotion_associated": {},
        "6_communication": {"follow_up": "needs_slower_or_repeated"},
        "7_self_perception": {"rehab_goal": "Use the practice calendar every morning."},
    }


class OfflineTranslation(unittest.TestCase):
    def setUp(self):
        self.raw = sample()
        self.translator = ProfileTranslator(R, D)
        self.translated = self.translator.translate(self.raw)

    def test_routing_and_builtin_vocabulary(self):
        self.assertEqual(len(R["fields"]), 57)
        self.assertEqual(len(D["entries"]), 32)
        self.assertEqual(sum(len(v) for v in D["entries"].values()), 105)
        self.assertEqual(cli.check_dictionary(D, R), [])
        for values in D["entries"].values():
            self.assertTrue(all(set(e) == {"phrase"} for e in values.values()))

    def test_missing_phrase_and_bad_style_detected(self):
        d = copy.deepcopy(D)
        del d["entries"]["2_stroke_severity_course.subtype"]["ischaemic"]
        d["entries"]["2_stroke_severity_course.subtype"]["haemorrhagic"]["phrase"] = "He always forgets."
        self.assertGreaterEqual(len(cli.check_dictionary(d, R)), 2)

    def test_field_types_scales_and_content_preserved(self):
        self.assertEqual(self.raw, sample())
        self.assertIs(type(self.translated["1_basic_info"]["age"]), int)
        self.assertIs(self.translated["1_basic_info"]["living_with_family"], False)
        self.assertIn("blocked", self.translated["2_stroke_severity_course"]["subtype"])
        self.assertIn("21", self.translated["3_cognition"]["moca_total"])
        self.assertIn("3", self.translated["2_stroke_severity_course"]["nihss_score"])
        self.assertIn("2", self.translated["2_stroke_severity_course"]["mrs_current"])
        self.assertEqual(self.translated["7_self_perception"], self.raw["7_self_perception"])

    def test_extra_fields_are_ignored_in_all_outputs(self):
        self.raw["extra_field"] = "ignored text"
        self.raw["1_basic_info"]["extra_field"] = {"extra_field": "ignored text"}
        self.raw["3_cognition"]["domains"] = {"extra_field": "ignored text"}
        out = self.translator.translate(self.raw)
        scenario = load_json(cli.SPEC / "scenarios" / "check_in_general.json")
        for product in (json.dumps(out), json.dumps(renderer.build_section3_json(out, R)),
                        renderer.render_patient(out, scenario, R), renderer.render_therapist(out, scenario, R)):
            self.assertNotIn("ignored text", product)
            self.assertNotIn("extra_field", product)
        self.assertEqual(out, self.translated)

    def test_list_of_objects_is_not_a_clinical_category_list(self):
        self.raw["2_stroke_severity_course"]["residual_physical_signs"] = [{"extra_field": "ignored text"}]
        with self.assertRaises(ValueError):
            self.translator.translate(self.raw)

    def test_strict_unknown_and_literal_fallback(self):
        self.raw["6_communication"]["follow_up"] = "custom_case_value"
        with self.assertRaises(UnresolvedValueError):
            self.translator.translate(self.raw)
        out = ProfileTranslator(R, D, allow_unresolved=True).translate(self.raw)
        self.assertIn("custom case value", out["6_communication"]["follow_up"])

    def test_missing_risk_factors_do_not_imply_absence(self):
        self.raw["1_basic_info"] = {"age": 60}
        out = self.translator.translate(self.raw)
        sections = json.dumps(renderer.build_section3_json(out, R))
        self.assertNotIn("No hypertension, hyperlipidaemia or diabetes recorded", sections)

    def test_both_scenarios_respect_role_visibility(self):
        for name in ("check_in_general", "smart_goal_s5"):
            scenario = load_json(cli.SPEC / "scenarios" / (name + ".json"))
            patient = renderer.render_patient(self.translated, scenario, R)
            therapist = renderer.render_therapist(self.translated, scenario, R)
            goal = self.raw["7_self_perception"]["rehab_goal"]
            self.assertIn(goal, patient)
            self.assertNotIn(goal, therapist)
            self.assertIn("4 months ago", patient)
            self.assertIn("4 months ago", therapist)
            self.assertIn("## 3.7", patient)
            self.assertNotIn("## 3.7", therapist)
            self.assertEqual(therapist.splitlines()[-2], "[Opening utterance]")

    def test_same_score_can_render_different_cases(self):
        other = sample("SYN-0002")
        other["4_daily_life_func"]["need_assistance_level"] = "moderate_assist"
        a = renderer.build_section3_json(self.translated, R)
        b = renderer.build_section3_json(self.translator.translate(other), R)
        self.assertEqual(a["sections"][2]["items"], b["sections"][2]["items"])
        self.assertNotEqual(a["sections"][3]["items"], b["sections"][3]["items"])


class OfflineCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"

    def write(self, name, obj):
        p = self.root / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    def run_cli(self, *args):
        with patch.object(socket.socket, "connect", side_effect=AssertionError("offline operation")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cli.main([str(x) for x in args])

    def test_file_directory_and_batches(self):
        single = self.write("case.json", sample())
        self.assertEqual(cli.collect_profiles([self.root]), [sample()])
        batch = self.write("batch.json", {"profiles": [sample("SYN-0002")]})
        self.assertEqual(len(cli.collect_profiles([single, batch])), 2)
        self.assertEqual(self.run_cli("--input", single, "--output", self.out, "--persona-mode", "draft"), 0)
        self.assertFalse((self.out / "instances").exists())
        self.assertTrue((self.out / "translated_profiles/syn_0001.translated.json").is_file())
        self.assertTrue((self.out / "section3/syn_0001.section3.json").is_file())

    def test_hashes_and_distinct_scenarios(self):
        src = self.write("cases.json", [sample(), sample("SYN-0002")])
        for name in ("check_in_general", "smart_goal_s5"):
            self.assertEqual(self.run_cli("--input", src, "--output", self.out, "--scenario", name,
                                         "--persona-mode", "draft",
                                         "--instance-id-template", "{case}_{scenario}", "--emit-instances"), 0)
        inst = self.out / "instances"
        doc = load_json(inst / "manifest.json")
        self.assertEqual(len(doc["instances"]), 4)
        for e in doc["instances"]:
            for role in ("patient", "therapist"):
                content = (inst / e["id"] / (role + ".txt")).read_bytes()
                self.assertNotIn(b"\r", content)
                self.assertEqual(hashlib.sha256(content).hexdigest(), e[role + "_sha256"])

    def test_duplicate_or_malformed_inputs_do_not_write_a_partial_batch(self):
        for cases in ([sample(), sample()], {"profiles": [{}]}):
            p = self.write("invalid.json", cases)
            self.assertEqual(self.run_cli("--input", p, "--output", self.out), 1)
            self.assertFalse(self.out.exists())

    def test_unsafe_id_is_rejected(self):
        src = self.write("case.json", sample("../bad"))
        self.assertEqual(self.run_cli("--input", src, "--output", self.out), 1)
        self.assertFalse(self.out.exists())

    def test_dictionary_check_is_offline(self):
        self.assertEqual(self.run_cli("--check-coverage"), 0)


if __name__ == "__main__":
    unittest.main()
