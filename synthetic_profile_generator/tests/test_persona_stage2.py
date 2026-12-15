"""Unit tests for Stage 2 persona & daily-habit instantiation (decoupled from Stage 1)."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import instantiate_persona  # noqa: E402
import synthetic  # noqa: E402
from engine import exporters, persona_instantiator  # noqa: E402
from engine.dag_sampler import EvidenceBank, generate, parse_conditions  # noqa: E402

EV_BANK = EvidenceBank(ROOT / "evidence_bank.yaml")
EX_BANK = persona_instantiator.ExemplarBank(ROOT / "persona_exemplars.yaml")


class TestPersonaStage2(unittest.TestCase):
    def test_exemplar_bank_audits_clean_and_keeps_evidence_bank_v2(self):
        self.assertEqual(EX_BANK.audit(), [])
        self.assertEqual(EX_BANK.meta["stage"], "stage2_persona")
        self.assertEqual(EV_BANK.meta["version"], "2.0.1")
        self.assertGreaterEqual(len(EX_BANK.exemplars), 30)

    def test_determinism_and_no_stage1_mutation(self):
        ps, _ = generate(EV_BANK, [("natural", {}, 5)], seed=42)
        before = json.dumps(ps, sort_keys=True)
        a = persona_instantiator.instantiate_batch(ps, EX_BANK, seed=77)
        b = persona_instantiator.instantiate_batch(ps, EX_BANK, seed=77)
        self.assertEqual(json.dumps(ps, sort_keys=True), before)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        for raw, inst in zip(ps, a):
            self.assertNotIn("provenance", raw)
            self.assertNotIn("provenance", inst)
            self.assertEqual(set(inst["persona_instantiation"]), set(exporters.PERSONA_CONTENT))
            self.assertEqual(persona_instantiator.validate_persona_consistency(inst), [])
        trace = persona_instantiator.instantiate_profile(ps[0], EX_BANK, seed=77, include_audit=True)
        self.assertEqual(trace["persona_instantiation"]["consistency_check"], "pass")
        self.assertTrue(trace["persona_instantiation"]["matched_exemplar_ids"])
        self.assertEqual(exporters.public_profile(trace), a[0])

    def test_zero_violations_across_200_natural_profiles_both_modes(self):
        for mode in ("rehab_eligible", "clinical_spectrum"):
            ps, _ = generate(EV_BANK, [("natural", {}, 100)], seed=20261205, population_mode=mode)
            instantiated = persona_instantiator.instantiate_batch(ps, EX_BANK, seed=20261205)
            self.assertEqual(len(instantiated), 100)
            for p in instantiated:
                self.assertEqual(persona_instantiator.validate_persona_consistency(p), [], (mode, p["id"]))

    def test_targeted_clinical_edge_cases(self):
        edge_queries = [
            (["basic.living_with_family=false", "basic.living_with_helper=false", "basic.caregiver_role=none"], "rehab_eligible"),
            (["emotion.sleep_disturbance=none", "emotion.fatigue=none"], "rehab_eligible"),
            (["daily.rtw_readiness=retired", "self.awareness=underestimates"], "rehab_eligible"),
            (["self.awareness=over_worried"], "rehab_eligible"),
            (["stroke.mrs=5"], "clinical_spectrum"),
            (["communication.aphasia=severe", "stroke.hemisphere=left_hemisphere"], "clinical_spectrum"),
        ]
        for conds, mode in edge_queries:
            ps, _ = generate(EV_BANK, [("q", parse_conditions(conds), 3)], seed=9, population_mode=mode)
            inst = persona_instantiator.instantiate_batch(ps, EX_BANK, seed=9)
            for p in inst:
                self.assertEqual(persona_instantiator.validate_persona_consistency(p), [], (conds, p["id"]))

    def test_validator_catches_all_rule_families(self):
        ps, _ = generate(
            EV_BANK,
            [("q", parse_conditions([
                "daily.rtw_readiness=retired",
                "emotion.sleep_disturbance=none",
                "emotion.fatigue=none",
            ]), 1)],
            seed=12,
        )
        base = persona_instantiator.instantiate_profile(ps[0], EX_BANK, seed=12)
        self.assertEqual(persona_instantiator.validate_persona_consistency(base), [])

        def rules(p):
            return {v.rule for v in persona_instantiator.validate_persona_consistency(p)}

        # P2.1 empty required field
        p = copy.deepcopy(base)
        p["7_self_perception"]["rehab_goal"] = ""
        self.assertIn("P2.1", rules(p))

        # P2.2 Bucket 3 session/acronym leakage
        for bad_phrase in ("In Session 1 she wrote three goals.", "She forgot what SMART stands for.", "The SLEEPS handout stayed in her bag."):
            p = copy.deepcopy(base)
            p["persona_instantiation"]["anchor_episode"] = bad_phrase
            self.assertIn("P2.2", rules(p), bad_phrase)

        # P2.3 Bucket 4 [Today] transient state leakage
        p = copy.deepcopy(base)
        p["persona_instantiation"]["daily_routine_and_habits"][0] = "It is the start of the morning session and he is fresh."
        self.assertIn("P2.3", rules(p))

        # P2.4 Bucket 2 negative untried-strategy enumeration
        p = copy.deepcopy(base)
        p["persona_instantiation"]["habitual_mindset"] = "She has not tried keeping a pad by the phone."
        self.assertIn("P2.4", rules(p))

        # P2.5 jargon in own words + leaked character name / participant ID
        p = copy.deepcopy(base)
        p["7_self_perception"]["own_words_main_complaint"] = "My executive dysfunction and MoCA score worry me."
        self.assertIn("P2.5", rules(p))
        p = copy.deepcopy(base)
        p["persona_instantiation"]["anchor_episode"] = "Mrs Teo forgot the soup while talking to YC017."
        self.assertIn("P2.5", rules(p))

        # P2.6 cross-block coherence checks
        p = copy.deepcopy(base)
        p["persona_instantiation"]["anchor_episode"] = "At work he missed client visits last month."
        self.assertIn("P2.6", rules(p))  # retired

        p = copy.deepcopy(base)
        p["2_stroke_severity_course"]["mrs_current"] = 4
        p["4_daily_life_func"]["mobility_and_social_change"] = "Walks to the coffee shop alone every morning."
        self.assertIn("P2.6", rules(p))

        p = copy.deepcopy(base)
        p["1_basic_info"].update(living_with_family=False, living_with_helper=False, caregiver_role="none")
        p["4_daily_life_func"]["who_helps_and_how"] = "His wife handles all bills and meals."
        self.assertIn("P2.6", rules(p))

        p = copy.deepcopy(base)
        p["persona_instantiation"]["daily_routine_and_habits"][0] = "Lies awake for hours and takes sleeping tablets."
        self.assertIn("P2.6", rules(p))  # sleep_disturbance=none

        p = copy.deepcopy(base)
        p["persona_instantiation"]["daily_routine_and_habits"][0] = "Sleeps until the evening and is exhausted for days."
        self.assertIn("P2.6", rules(p))  # fatigue=none

        # P2.6/P2.7 10-round iteration regressions
        p = copy.deepcopy(base)
        p["2_stroke_severity_course"]["time_since_stroke_months"] = 1
        p["persona_instantiation"]["anchor_episode"] = "Three months ago he took a wrong turning near the block."
        self.assertIn("P2.7", rules(p))

        p = copy.deepcopy(base)
        p["1_basic_info"]["age"] = 38
        p["2_stroke_severity_course"]["time_since_stroke_years"] = 2.0
        p["persona_instantiation"]["habitual_mindset"] = "Has lived by a fixed daily timetable for decades."
        self.assertIn("P2.7", rules(p))

        p = copy.deepcopy(base)
        p["persona_instantiation"]["habitual_mindset"] = "Feels written aids do not fit their image of themselves."
        self.assertIn("P2.7", rules(p))

        p = copy.deepcopy(base)
        p["7_self_perception"]["awareness"] = "underestimates"
        p["7_self_perception"]["biggest_worry"] = "Wonders whether these memory slips mean dementia is setting in."
        self.assertIn("P2.7", rules(p))

        p = copy.deepcopy(base)
        p["7_self_perception"]["biggest_worry"] = "Worries about becoming a financial worry to the domestic helper."
        self.assertIn("P2.7", rules(p))

        p = copy.deepcopy(base)
        p["2_stroke_severity_course"]["mrs_current"] = 4
        p["persona_instantiation"]["anchor_episode"] = "Two weeks ago he ran into a familiar neighbour downstairs."
        self.assertIn("P2.6", rules(p))

        p = copy.deepcopy(base)
        p["2_stroke_severity_course"]["hemisphere_archetype"] = "left_hemisphere"
        p["7_self_perception"]["own_words_main_complaint"] = "I sometimes overlook things on my left side."
        self.assertIn("P2.6", rules(p))

        p = copy.deepcopy(base)
        p["1_basic_info"].update(living_with_family=False, living_with_helper=False, caregiver_role="adult_child")
        p["4_daily_life_func"]["who_helps_and_how"] = "Her adult daughter takes charge of daily tablets."
        self.assertIn("P2.7", rules(p))

    def test_stage2_exporters_and_patient_simulator_build_compatibility(self):
        ps, stats = generate(EV_BANK, [("natural", {}, 2)], seed=5)
        inst = persona_instantiator.instantiate_batch(ps, EX_BANK, seed=5)
        meta = dict(stats, mode="natural", generator_version="2.0.0", generated_at="now")
        md = exporters.render_review_cards(meta, inst)
        self.assertNotIn("stage2_persona", md)
        self.assertIn("### Persona and daily habits", md)

        case = exporters.simulator_case(inst[0], meta, 2026)
        self.assertTrue(len(case["patient_profile"]["known_facts"]) >= 5)
        self.assertTrue(len(case["patient_profile"]["initial_memories"]) >= 3)
        self.assertNotIn("provenance", case["patient_profile"])
        self.assertNotIn("source", case)
        self.assertNotIn("_draft_note", case)
        notes = "\n".join(case["patient_role_notes"])
        self.assertIn("Role-play boundary:", notes)
        self.assertIn("Anchor episode", notes)

        build_py = ROOT.parent / "patient_simulator" / "construct_ins" / "build.py"
        if build_py.exists():
            spec_ = importlib.util.spec_from_file_location("construct_build_s2", build_py)
            mod = importlib.util.module_from_spec(spec_)
            spec_.loader.exec_module(mod)
            info = json.loads(mod.patient_information(case["patient_profile"]))
            self.assertEqual(info["background"]["age"], inst[0]["1_basic_info"]["age"])
            self.assertTrue(info["known_facts"])
            self.assertTrue(info["initial_memories"])
            # Also check render() with a synthetic scenario fixture (read-only)
            scenario = {
                "mode": "new_activity",
                "shared_context": "Practice rehabilitation conversation.",
                "therapist": {
                    "context": "Goal-setting check-in.",
                    "opening_question": "What everyday activity matters most to you right now?",
                },
            }
            templates = {"therapist": "Therapist prompt.", "patient": "Patient prompt."}
            rendered = mod.render(case, scenario, templates)
            self.assertIn(b"[Patient information]", rendered["patient"])
            self.assertIn(b"[Role notes]", rendered["patient"])

    def test_llm_backend_checks_trace_internally_and_returns_only_clinical_content(self):
        profiles, _ = generate(EV_BANK, [("natural", {}, 1)], seed=23)
        raw = profiles[0]
        reference = persona_instantiator.instantiate_profile(raw, EX_BANK, seed=23)
        payload = {key: reference[block][key] for block, fields in exporters.FREE_TEXT.items() for key in fields}
        payload.update(reference["persona_instantiation"])
        # Earlier profile exports may have trace fields nested inside a clinical value.
        # They must stay out of the actual model input as well as the published case.
        raw["3_cognition"]["domains"]["SOURCE"] = "LEGACY_PRIVATE_TRACE_MARKER"
        with patch.object(persona_instantiator, "_call_llm_json", return_value=payload) as call:
            got = persona_instantiator.instantiate_profile(raw, EX_BANK, seed=23, backend="llm")
        self.assertEqual(got, reference)
        packet = call.call_args.args[0]
        self.assertNotIn("LEGACY_PRIVATE_TRACE_MARKER", json.dumps(packet))
        self.assertNotIn("matched_exemplar_ids", packet)
        self.assertNotIn("- [", packet["user"])

    def test_cli_stage2_standalone_and_synthetic_with_persona(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1_batch = root / "s1.json"
            self.assertEqual(synthetic.main(["--mode", "natural", "--n", "3", "--seed", "15", "--out", str(s1_batch)]), 0)

            s2_dir = root / "persona_out"
            s2_md = root / "s2.md"
            s2_sim = root / "sim_drafts"
            s2_prompts = root / "prompts"
            rc = instantiate_persona.main([
                "--in", str(s1_batch),
                "--out-dir", str(s2_dir),
                "--out-md", str(s2_md),
                "--export-simulator-dir", str(s2_sim),
                "--emit-prompts-dir", str(s2_prompts),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(list(s2_dir.glob("*.json"))), 3)
            self.assertEqual(len(list(s2_sim.glob("*.json"))), 3)
            self.assertEqual(len(list(s2_prompts.glob("*.md"))), 3)
            self.assertIn("### Persona and daily habits", s2_md.read_text(encoding="utf-8"))
            for packet in s2_prompts.glob("*.json"):
                data = json.loads(packet.read_text(encoding="utf-8"))
                self.assertEqual(set(data), {"profile_id", "system", "user", "hard_constraints"})
                self.assertNotIn("Matched exemplars", packet.with_suffix(".md").read_text(encoding="utf-8"))
                self.assertNotIn("- [", data["user"])

            # Refusal to write into patient_simulator/
            rc_bad = instantiate_persona.main([
                "--in", str(s1_batch),
                "--export-simulator-dir", str(root / "patient_simulator" / "bad"),
            ])
            self.assertEqual(rc_bad, 2)

            # Combined synthetic.py --with-persona
            combo = root / "combo.json"
            rc_combo = synthetic.main([
                "--mode", "natural", "--n", "2", "--seed", "19",
                "--with-persona", "--out", str(combo),
            ])
            self.assertEqual(rc_combo, 0)
            data = json.loads(combo.read_text(encoding="utf-8"))
            self.assertTrue(data["run"]["with_persona"])
            self.assertNotIn("persona_stage2", data["run"])
            self.assertTrue(all("persona_instantiation" in p for p in data["profiles"]))


if __name__ == "__main__":
    unittest.main()
