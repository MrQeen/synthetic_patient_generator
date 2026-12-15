"""Tests for the CLI save location and the ten-case demonstration preset."""
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
import synthetic
from engine.dag_sampler import BLOCKS


def invoke(*args):
    text = io.StringIO()
    with redirect_stdout(text), redirect_stderr(io.StringIO()):
        rc = synthetic.main(list(args))
    return rc, text.getvalue()


class ProfileOutputTests(unittest.TestCase):
    def test_default_location_and_repeated_runs(self):
        self.assertEqual(synthetic.DEFAULT_PROFILE_DIR, MODULE / "output" / "profile")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profile"
            with patch.object(synthetic, "DEFAULT_PROFILE_DIR", root):
                self.assertEqual(invoke("--n", "2", "--seed", "45")[0], 0)
                original = {p: p.read_bytes() for p in root.rglob("*.json")}
                self.assertEqual(len(original), 3)
                self.assertEqual(invoke("--n", "2", "--seed", "45")[0], 0)
            self.assertEqual(len(list(root.glob("*.json"))), 4)
            self.assertEqual(len(list((root / "batches").glob("*.json"))), 2)
            self.assertTrue(all(p.read_bytes() == b for p, b in original.items()))

    def test_explicit_file_and_stdout_override_the_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(synthetic, "DEFAULT_PROFILE_DIR", root / "unused"):
                rc, stdout = invoke("--n", "1", "--seed", "9", "--out", "-")
                self.assertEqual(rc, 0)
                one = json.loads(stdout)["profiles"]
                out = root / "single.json"
                self.assertEqual(invoke("--n", "1", "--seed", "9", "--out", str(out))[0], 0)
                self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["profiles"], one)
                self.assertFalse((root / "unused").exists())

    def test_projection_preserves_clinical_text_and_filters_legacy_annotations(self):
        from engine import exporters
        raw = {"id": "SYN-0001", **{block: {} for block in BLOCKS},
               "provenance": {"trace": "private"}, "generation": {"generator": "private"}}
        raw["3_cognition"] = {"domains": {"memory": "mild", "SOURCE": "private", "expert_review_required": True, "Tier": 2},
                              "future_observation": "My source of support is a friend."}
        clean = exporters.public_profile(raw)
        self.assertEqual(clean["3_cognition"], {"domains": {"memory": "mild"},
                        "future_observation": "My source of support is a friend."})
        self.assertIn("expert_review_required", raw["3_cognition"]["domains"])
        batch = exporters.batch_payload({"mode": "natural", "seed": 5, "generator": "private",
                                        "source_file": "private"}, [raw])
        self.assertEqual(batch, {"run": {"mode": "natural", "seed": 5, "n_profiles": 1}, "profiles": [clean]})

    def test_ten_case_preset_and_standalone_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "samples"
            rc, _ = invoke("--mode", "quota", "--quota-file", str(MODULE / "presets" / "quota_diverse_10.yaml"),
                           "--out-dir", str(root))
            self.assertEqual(rc, 0)
            batches = list((root / "batches").glob("*.json"))
            self.assertEqual(len(batches), 1)
            batch = json.loads(batches[0].read_text(encoding="utf-8"))
            by_id = {p["id"]: p for p in batch["profiles"]}
            self.assertEqual((batch["run"]["n_profiles"], len(by_id), len(list(root.glob("*.json")))), (10, 10, 10))
            self.assertTrue(all(c["target_n"] == c["achieved_n"] == 1 for c in batch["run"]["cells"]))
            cells = set()
            seen = set()
            for file in root.glob("*.json"):
                case = json.loads(file.read_text(encoding="utf-8"))
                self.assertEqual(set(case), {"id", "stratum", *BLOCKS})
                self.assertEqual(case, by_id[case["id"]])
                seen.add(case["id"])
                self.assertTrue(all(k in case for k in BLOCKS))
                s = case["2_stroke_severity_course"]
                cells.add((s["nihss_severity"], case["3_cognition"]["overall_vci"], s["phase"]))
            self.assertEqual(seen, set(by_id))
            self.assertEqual(len(cells), 10)
            self.assertEqual(len({(s, c) for s, c, _ in cells}), 6)
            self.assertEqual(Counter(p for _, _, p in cells), {"subacute": 5, "chronic": 5})
            self.assertEqual(Counter(c for _, c, _ in cells), {"mild_vci": 5, "major_vci": 5})


if __name__ == "__main__":
    unittest.main()
