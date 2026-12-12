"""Exercise the offline narrative checks on fictional cases in temporary folders."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_translator import sample
import translate as cli
from core.translator import get_path, load_json, put_path


GOAL = "7_self_perception.rehab_goal"
COMPLAINT = "7_self_perception.own_words_main_complaint"
NARRATIVES = {
    "1_basic_info.pre_stroke_work_and_roles": "She used to check orders in a bookshop.",
    "2_stroke_severity_course.residual_physical_problems": "She tires when carrying heavy bags.",
    "4_daily_life_func.mobility_and_social_change": "She now shops closer to home.",
    "4_daily_life_func.who_helps_and_how": "She handles her own errands.",
    "5_emotion_associated.personality_or_behaviour_change": "She still enjoys chatting about books.",
    COMPLAINT: "She sometimes loses her place on a long list.",
    "7_self_perception.biggest_worry": "She worries about missing items at the shops.",
    GOAL: "She would like to buy everything on her list in one trip.",
    "7_self_perception.strategies_in_use": "She ticks off items as she shops.",
}


def complete(identifier="SYN-0001"):
    case = sample(identifier)
    for field, text in NARRATIVES.items():
        put_path(case, field, text)
    return case


class NarrativeChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def translate(self, cases, folder, *, mode="check", patches=None):
        src = self.root / "input.json"
        src.write_text(json.dumps(cases), encoding="utf-8")
        original = src.read_bytes()
        out = self.root / folder
        args = ["--input", str(src), "--output", str(out), "--emit-instances", "--persona-mode", mode]
        if patches is not None:
            args.extend(["--patches", str(patches)])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(args)
        self.assertEqual(src.read_bytes(), original)
        return code, out

    def assert_blocked(self, out):
        for name in ("translated_profiles", "section3", "instances"):
            self.assertFalse(any((out / name).rglob("*.*")))
        self.assertFalse((out / "persona_patches.json").exists())

    def test_one_incomplete_case_blocks_the_whole_batch(self):
        for i, value in enumerate(("", "  ", None, "absent")):
            with self.subTest(value=value):
                second = complete("SYN-0002")
                if value == "absent":
                    del second["7_self_perception"]["rehab_goal"]
                else:
                    put_path(second, GOAL, value)
                code, out = self.translate([complete(), second], f"missing-{i}")
                self.assertEqual(code, 2)
                self.assert_blocked(out)
                report = load_json(out / "completeness_report.json")
                self.assertFalse(report["ready"])
                self.assertEqual(report["missing_after"], 1)
                self.assertEqual(len(report["cases"]), 2)

    def test_draft_keeps_the_preview_and_reports_missing_fields(self):
        code, out = self.translate([sample()], "preview", mode="draft")
        self.assertEqual(code, 0)
        self.assertFalse(load_json(out / "completeness_report.json")["ready"])
        self.assertTrue((out / "instances/syn_0001/patient.txt").is_file())

    def test_bad_complaint_is_rejected(self):
        for i, text in enumerate(("I forget my list.", "She forgets.\nShe asks again.")):
            with self.subTest(text=text):
                case = complete()
                put_path(case, COMPLAINT, text)
                code, out = self.translate([case], f"complaint-{i}")
                self.assertEqual(code, 2)
                self.assert_blocked(out)

    def test_manual_text_and_structured_values_cannot_be_overwritten(self):
        for i, fields in enumerate(({GOAL: "A different goal."}, {"1_basic_info.age": 99})):
            with self.subTest(fields=fields):
                patch = self.root / "manual.json"
                patch.write_text(json.dumps({"profiles": [{"id": "SYN-0001", "patch": fields}]}),
                                 encoding="utf-8")
                code, out = self.translate([complete()], f"conflict-{i}", patches=patch)
                self.assertIn(code, (1, 2))
                self.assert_blocked(out)

    def test_patch_replay_checks_the_case_and_preserves_visibility(self):
        code, out = self.translate([complete()], "first")
        self.assertEqual(code, 0)
        bundle = out / "persona_patches.json"
        saved = load_json(bundle)["profiles"][0]
        self.assertEqual(saved["patch"], NARRATIVES)
        self.assertEqual(saved["id"], "SYN-0001")
        self.assertRegex(saved["basis_sha256"], r"^[0-9a-fA-F]{64}$")
        blank = sample()
        blank["7_self_perception"].clear()
        code, replay = self.translate([blank], "replay", patches=bundle)
        self.assertEqual(code, 0)
        self.assertTrue(load_json(replay / "completeness_report.json")["ready"])
        translated = load_json(replay / "translated_profiles/syn_0001.translated.json")
        pair = replay / "instances/syn_0001"
        patient = (pair / "patient.txt").read_text(encoding="utf-8")
        therapist = (pair / "therapist.txt").read_text(encoding="utf-8")
        for field, text in NARRATIVES.items():
            self.assertEqual(get_path(translated, field), text)
            self.assertIn(text, patient)
            self.assertEqual(text in therapist, field.startswith(("1_", "2_")), field)
        blank["1_basic_info"]["age"] += 1
        code, changed = self.translate([blank], "changed", patches=bundle)
        self.assertIn(code, (1, 2))
        self.assert_blocked(changed)


if __name__ == "__main__":
    unittest.main()
