"""Offline release checks using synthetic fixtures. No sibling projects or participant files required."""
import copy
import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import render_prompts
import synthetic
from engine.dag_sampler import EvidenceBank, generate
from engine.role_prompts import PromptAssets, check_dictionary, write_role_prompts


def set_path(profile, path, value):
    keys = path.split(".")
    node = profile
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


class RolePromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = generate(EvidenceBank(ROOT / "evidence_bank.yaml"), [("test", {}, 1)], seed=42)[0][0]

    def test_dictionary_coverage_and_every_value_reaches_its_audience(self):
        assets = PromptAssets.load()
        self.assertEqual(check_dictionary(), (32, 106))
        audience = {it["fields"][0]: s["audience"] for s in assets.layout["sections"] for it in s["items"]
                    if it["format"].startswith("dictionary")}
        for path, terms in assets.dictionary["entries"].items():
            for code, entry in terms.items():
                with self.subTest(path=path, code=code):
                    self.assertEqual(set(entry), {"phrase"})
                    marker = f"Unique dictionary phrase for {path} {code}."
                    entry["phrase"] = marker  # In-memory copy. Proves rendering actually uses the dictionary.
                    p = copy.deepcopy(self.profile)
                    set_path(p, path, [code] if path.endswith("residual_physical_signs") else code)
                    texts = assets.render(p)
                    self.assertIn(marker, texts["patient"])
                    self.assertEqual(marker in texts["therapist"], audience[path] == "shared")

    def test_visibility_templates_and_score_context(self):
        p = copy.deepcopy(self.profile)
        p["1_basic_info"]["name"] = "Alex Example"
        p["1_basic_info"]["preferred_name"] = "Alex"
        p["7_self_perception"]["biggest_worry"] = "Private synthetic worry marker."
        p["provenance"] = {"private": "Metadata marker."}
        p["1_basic_info"]["future_unrouted_field"] = "Unrouted field marker."
        p["2_stroke_severity_course"].update(strategic_location="none", time_since_stroke_months=2,
                                             time_since_stroke_years=0.17)
        for scenario in ("check_in_general", "smart_goal_s5"):
            a = PromptAssets.load(scenario)
            texts = a.render(p)
            for role, text in texts.items():
                expected = 7 if role == "patient" else 3
                self.assertEqual(re.findall(r"^## 3\.(\d) ", text, re.M), [str(i) for i in range(1, expected + 1)])
                self.assertNotIn("Metadata marker.", text)
                self.assertNotIn("Unrouted field marker.", text)
                self.assertEqual("Private synthetic worry marker." in text, role == "patient")
                self.assertNotIn("Key lesion site:", text)
                self.assertNotIn("0.17 years", text)
                self.assertIn("2 months ago", text)
                self.assertIn("at acute stroke onset (hospital admission)", text)
                self.assertIn("modified Rankin Scale of current everyday independence", text)
                self.assertIn("from the clinical screening before the programme", text)
                self.assertNotRegex(text, r"\{\w+\}")
            opening = texts["therapist"].rstrip().splitlines()
            self.assertEqual(opening.count("[Opening utterance]"), 1)
            self.assertEqual(opening[-2], "[Opening utterance]")
            self.assertIn("Hello, Alex", opening[-1])
            self.assertNotIn("3.4", texts["therapist"])

    def test_unknown_codes_invalid_ids_and_duplicate_batches_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "prompts"
            bad = copy.deepcopy(self.profile)
            bad["id"] = "SYN-0002"
            bad["2_stroke_severity_course"]["residual_physical_signs"] = ["new_sign"]
            with self.assertRaisesRegex(ValueError, "residual_physical_signs.*new_sign"):
                write_role_prompts(dest, [self.profile, bad])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                write_role_prompts(dest, [self.profile, self.profile])
            with self.assertRaisesRegex(ValueError, "invalid synthetic"):
                write_role_prompts(dest, [dict(self.profile, id="../bad")])
            self.assertFalse(dest.exists())

    def test_saved_single_batch_and_directory_have_identical_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()
            single = inputs / "profile.json"
            single.write_text(json.dumps(dict(self.profile, generation={"seed": 42})), encoding="utf-8")
            batch = inputs / "batches" / "batch.json"
            batch.parent.mkdir()
            batch.write_text(json.dumps({"run": {}, "profiles": [self.profile]}), encoding="utf-8")
            dest = root / "prompts"
            dest.mkdir()
            (dest / "notes.txt").write_bytes(b"keep me")
            for source in (single, batch, inputs):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(render_prompts.main(["--input", str(source), "--out-dir", str(dest)]), 0)
            raw = (dest / "manifest.json").read_bytes()
            manifest = json.loads(raw)
            self.assertEqual(set(manifest), {"version", "instances"})
            entry, = manifest["instances"]
            self.assertEqual(set(entry), {"id", "profile_id", "scenario_id", "category", "mode",
                                          "max_rounds", "patient_sha256", "therapist_sha256"})
            for role in ("patient", "therapist"):
                content = (dest / entry["id"] / (role + ".txt")).read_bytes()
                self.assertNotIn(b"\r", content)
                self.assertEqual(hashlib.sha256(content).hexdigest(), entry[role + "_sha256"])
            # A matching old release can be regenerated in place without rewriting either role text.
            legacy_entry = {**entry, "source_profile_id": entry["profile_id"], "profile_content_sha256": "unused"}
            del legacy_entry["profile_id"]
            (dest / "manifest.json").write_text(json.dumps({
                "version": "synthetic-role-prompts/1.0.0", "instances": [legacy_entry],
                "dictionary_version": "0.1.0", "dictionary_sha256": "unused", "scenario_sha256": "unused",
            }), encoding="utf-8")
            self.assertEqual(write_role_prompts(dest, [self.profile]), manifest)
            self.assertEqual((dest / "manifest.json").read_bytes(), raw)
            with self.assertRaisesRegex(ValueError, "fresh output directory"):
                write_role_prompts(dest, [self.profile], "smart_goal_s5")
            self.assertEqual(raw, (dest / "manifest.json").read_bytes())
            with redirect_stderr(io.StringIO()):
                self.assertEqual(synthetic.main(["--out", str(dest / "manifest.json"), "--role-prompts-dir", str(dest)]), 2)
            self.assertEqual((dest / "notes.txt").read_bytes(), b"keep me")

    def test_overall_level_has_three_levels_and_older_profiles_get_theirs(self):
        assets = PromptAssets.load()
        profile = copy.deepcopy(self.profile)
        for status, moca, level in (("mild_vci", 24, "Mild"), ("mild_vci", 19, "Moderate"), ("major_vci", 14, "Major")):
            profile["3_cognition"].update(overall_vci=status, moca_total=moca)
            profile["3_cognition"].pop("impairment_level", None)
            for text in assets.render(profile).values():
                self.assertIn(f"- Overall level: {level} cognitive impairment (", text)
                self.assertNotIn("vascular cognitive impairment", text)
            self.assertNotIn("impairment_level", profile["3_cognition"])

    def test_published_example_regenerates_from_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "roles"
            with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                rc = synthetic.main(["--mode", "query", "--where", "cognition.overall=mild", "--n", "1",
                                     "--seed", "42", "--with-persona", "--out", "-", "--role-prompts-dir", str(dest)])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(stdout.getvalue())["profiles"][0]["3_cognition"]["overall_vci"], "mild_vci")
            for path in ("manifest.json", "syn_0001/patient.txt", "syn_0001/therapist.txt"):
                self.assertEqual((dest / path).read_bytes(), (ROOT / "examples" / "check_in_general" / path).read_bytes())


if __name__ == "__main__":
    unittest.main()
