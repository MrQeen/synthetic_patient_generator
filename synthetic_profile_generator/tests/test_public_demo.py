"""End-to-end checks for a standalone installation of the public demonstration."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


class PublicDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.space = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.space.cleanup)
        cls.work = Path(cls.space.name)
        cls.app = cls.work / "standalone"
        shutil.copytree(Path(__file__).resolve().parents[1], cls.app,
                        ignore=shutil.ignore_patterns("tests", "output", ".git", "__pycache__", "*.pyc"))

    def invoke(self, script, *args):
        command = [sys.executable, "-B", "-E", str(self.app / script), *map(str, args)]
        result = subprocess.run(command, cwd=self.work, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
        return result.stdout.decode("utf-8")

    def read_json(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_seeded_batches_and_role_visibility(self):
        runs = []
        for label in ("one", "two"):
            out = self.work / label
            out.mkdir()
            roles = out / "roles"
            self.invoke("synthetic.py", "--n", 3, "--seed", 17, "--with-persona",
                        "--out", out / "batch.json", "--role-prompts-dir", roles,
                        "--scenario", "check_in_general")
            profiles = self.read_json(out / "batch.json")["profiles"]
            self.assertEqual([p["id"] for p in profiles], ["SYN-0001", "SYN-0002", "SYN-0003"])
            manifest = self.read_json(roles / "manifest.json")
            self.assertEqual([e["profile_id"] for e in manifest["instances"]], [p["id"] for p in profiles])
            for p, instance in zip(profiles, manifest["instances"]):
                self.assertEqual({key[0] for key in p if re.match(r"^[1-7]_", key)}, set("1234567"))
                self.assertEqual(instance["scenario_id"], "check_in_general")
                path = roles / instance["id"]
                patient = (path / "patient.txt").read_text(encoding="utf-8")
                therapist = (path / "therapist.txt").read_text(encoding="utf-8")
                self.assertEqual(re.findall(r"^## 3[.](\d+) ", patient, re.MULTILINE), list("1234567"))
                self.assertEqual(re.findall(r"^## 3[.](\d+) ", therapist, re.MULTILINE), list("123"))
                worry = p["7_self_perception"]["biggest_worry"]
                self.assertTrue(worry)
                self.assertIn(worry, patient)
                self.assertNotIn(worry, therapist)
            files = {f.relative_to(roles): f.read_bytes() for f in roles.rglob("*") if f.is_file()}
            runs.append((profiles, files))
        self.assertEqual(runs[0], runs[1])

    def test_query_modes_and_directory_input(self):
        for choice in ("mild", "major"):
            with self.subTest(choice=choice):
                folder = self.work / choice
                self.invoke("synthetic.py", "--mode", "query", "--where", "cognition.overall=" + choice,
                            "--n", 2, "--seed", 8, "--out-dir", folder)
                cases = sorted(folder.glob("*.json"))
                self.assertEqual([p.name for p in cases], ["syn_0001.json", "syn_0002.json"])
                self.assertTrue(all(self.read_json(f)["3_cognition"]["overall_vci"] == choice + "_vci" for f in cases))
                roles = folder / "rendered"
                self.invoke("render_prompts.py", "--input", folder, "--scenario", "smart_goal_s5", "--out-dir", roles)
                entries = self.read_json(roles / "manifest.json")["instances"]
                self.assertEqual(len(entries), 2)
                self.assertEqual({e["scenario_id"] for e in entries}, {"smart_goal_s5"})

    def test_dictionary_coverage(self):
        entries = self.read_json(self.app / "prompt_assets" / "clinical_sp_dictionary.json")["entries"]
        self.assertEqual(len(entries), 32)
        self.assertEqual(sum(map(len, entries.values())), 105)
        for field, values in entries.items():
            self.assertTrue(values, field)
            for code, entry in values.items():
                self.assertTrue(entry["phrase"].strip(), (field, code))
        message = self.invoke("render_prompts.py", "--check-dictionary")
        self.assertIn("105", message)
        self.assertIn("32", message)


if __name__ == "__main__":
    unittest.main()
