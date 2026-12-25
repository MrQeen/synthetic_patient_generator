"""Tests for the synthetic PSCI profile generator (unittest; also runs under pytest).

Run from the module folder:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import random
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from engine import exporters, validators  # noqa: E402
from engine.dag_sampler import (ConditionError, DagSampler, EvidenceBank, generate, get_path,  # noqa: E402
                                locks_from_mapping, parse_conditions)
from engine.distributions import (Categorical, GaussianCopula, LogNormalFromIQR, TruncatedNormal,  # noqa: E402
                                  cholesky, logit_shift, ordinal_from_uniform)
import synthetic  # noqa: E402

BANK = EvidenceBank(ROOT / "evidence_bank.yaml")
QUOTA = ROOT / "presets" / "quota_3x2_backbone.yaml"


def _pearson(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


def _all_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _all_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _all_keys(v)


# ====================================================================== distributions
class TestDistributions(unittest.TestCase):
    def test_truncated_normal_bounds_and_mean(self):
        rng = random.Random(1)
        d = TruncatedNormal(22.8, 2.2, 18, 25)
        xs = [d.sample(rng) for _ in range(40000)]
        self.assertGreaterEqual(min(xs), 18)
        self.assertLessEqual(max(xs), 25)
        self.assertAlmostEqual(statistics.fmean(xs), d.expected_mean(), delta=0.03)
        # not a uniform on [mean - sd, mean + sd]: with wide bounds about 32% fall beyond one SD
        wide = TruncatedNormal(22.8, 2.2, 10, 35)
        ys = [wide.sample(rng) for _ in range(40000)]
        beyond = sum(abs(y - 22.8) > 2.2 for y in ys) / len(ys)
        self.assertAlmostEqual(beyond, 0.3173, delta=0.01)
        self.assertAlmostEqual(statistics.pstdev(ys), 2.2, delta=0.04)

    def test_truncated_normal_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            TruncatedNormal(0, 0, -1, 1)
        with self.assertRaises(ValueError):
            TruncatedNormal(0, 1, 2, 1)

    def test_lognormal_from_iqr_recovers_quartiles(self):
        # log-symmetric report (q1 * q3 = median^2): median and both quartiles are recovered
        d = LogNormalFromIQR(3.0, 1.5, 6.0, 1e-6, 1e6)
        self.assertAlmostEqual(d.mu, math.log(3.0))
        self.assertAlmostEqual(d.sigma, (math.log(6.0) - math.log(1.5)) / (2 * 0.67449))
        rng = random.Random(2)
        xs = sorted(d.sample(rng) for _ in range(40000))
        q1, med, q3 = statistics.quantiles(xs, n=4)
        self.assertAlmostEqual(med, 3.0, delta=0.07)
        self.assertAlmostEqual(q1, 1.5, delta=0.05)
        self.assertAlmostEqual(q3, 6.0, delta=0.2)
        # skewed report: median is kept, quartiles follow exp(mu +/- 0.67449 sigma) as specified
        d2 = LogNormalFromIQR(3.0, 1.8, 6.0, 1e-6, 1e6)
        ys = sorted(d2.sample(rng) for _ in range(40000))
        a, m, b = statistics.quantiles(ys, n=4)
        self.assertAlmostEqual(m, 3.0, delta=0.07)
        self.assertAlmostEqual(a, math.exp(d2.mu - 0.67449 * d2.sigma), delta=0.05)
        self.assertAlmostEqual(b, math.exp(d2.mu + 0.67449 * d2.sigma), delta=0.15)
        self.assertAlmostEqual(b / a, 6.0 / 1.8, delta=0.15)  # IQR ratio preserved

    def test_lognormal_truncation(self):
        rng = random.Random(3)
        d = LogNormalFromIQR(3.0, 1.8, 6.0, 1.0, 25.0)
        xs = [d.sample(rng) for _ in range(5000)]
        self.assertTrue(all(1.0 <= x <= 25.0 for x in xs))

    def test_or_logit_shift_direction_and_value(self):
        self.assertAlmostEqual(logit_shift(0.2, [(2.0, 1)]), 1 / 3, places=10)  # odds 0.25 -> 0.5
        self.assertAlmostEqual(logit_shift(0.3, [(1.0, 1)]), 0.3, places=12)
        self.assertGreater(logit_shift(0.3, [(3.0, 1)]), 0.3)
        self.assertLess(logit_shift(0.3, [(0.5, 1)]), 0.3)
        self.assertGreater(logit_shift(0.3, [(1.5, 2)]), logit_shift(0.3, [(1.5, 1)]))  # per-unit OR
        with self.assertRaises(ValueError):
            logit_shift(0.3, [(0.0, 1)])

    def test_cholesky_reconstructs(self):
        corr = BANK.params["emotion.copula"]["public"]["corr"]
        L = cholesky(corr)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(sum(L[i][k] * L[j][k] for k in range(4)), corr[i][j], places=10)
        with self.assertRaises(ValueError):
            cholesky([[1, 2], [2, 1]])

    def test_copula_positive_and_negative_correlation(self):
        cop = BANK.params["emotion.copula"]["public"]
        c = GaussianCopula(cop["variables"], cop["corr"])
        rng = random.Random(4)
        draws = [c.sample_uniforms(rng) for _ in range(20000)]
        for v in cop["variables"]:
            us = [d[v] for d in draws]
            self.assertAlmostEqual(statistics.fmean(us), 0.5, delta=0.01)  # uniform margins
        r_da = _pearson([d["depression"] for d in draws], [d["anxiety"] for d in draws])
        r_fs = _pearson([d["fatigue"] for d in draws], [d["sleep_disturbance"] for d in draws])
        # Rank correlation of Gaussian-copula uniforms has a known analytic target.
        names=cop['variables']
        for observed,a,b in [(r_da,'depression','anxiety'),(r_fs,'fatigue','sleep_disturbance')]:
            rho=cop['corr'][names.index(a)][names.index(b)]
            self.assertAlmostEqual(observed, 6/math.pi*math.asin(rho/2),delta=.025)
        neg = GaussianCopula(["a", "b"], [[1.0, -0.6], [-0.6, 1.0]])
        dr = [neg.sample_uniforms(rng) for _ in range(10000)]
        self.assertLess(_pearson([d["a"] for d in dr], [d["b"] for d in dr]), -0.4)

    def test_ordinal_mapping_frequencies(self):
        rng = random.Random(5)
        vals = [ordinal_from_uniform(rng.random(), 0.3, 0.33) for _ in range(40000)]
        self.assertAlmostEqual(vals.count("none") / len(vals), 0.7, delta=0.01)
        self.assertAlmostEqual(vals.count("marked") / len(vals), 0.3 * 0.33, delta=0.008)

    def test_categorical_restriction(self):
        c = Categorical({"a": 0.2, "b": 0.3, "c": 0.5})
        self.assertAlmostEqual(c.mass({"a", "c"}), 0.7)
        r = c.restricted({"a", "c"})
        self.assertAlmostEqual(r.probs["a"], 0.2 / 0.7)


# ====================================================================== evidence bank
class TestEvidenceBank(unittest.TestCase):
    def test_audit_passes_and_tier4_flagged(self):
        self.assertEqual(BANK.audit(), [])
        tier4 = [s for _, _, s in BANK.iter_specs() if s["tier"] == 4]
        self.assertTrue(tier4)
        self.assertTrue(all(s.get("expert_review_required") is True for s in tier4))

    def test_audit_catches_unflagged_tier4_and_fake_literature(self):
        raw = copy.deepcopy(BANK.raw)
        raw["parameters"]["stroke.months_subacute"]["prior"].pop("expert_review_required")
        raw["parameters"]["stroke.months_6_to_12"]["prior"]["tier"] = 1  # expert prior claimed as Tier 1
        with tempfile.TemporaryDirectory() as td:
            import yaml
            p = Path(td) / "bank.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                EvidenceBank(p)
        msg = str(cm.exception)
        self.assertIn("expert_review_required", msg)
        self.assertIn("EXPERT_PRIOR must be Tier 4", msg)

    def test_literature_sources_have_identifiers(self):
        for sid, s in BANK.sources.items():
            if sid in ("EXPERT_PRIOR", "TYB_V1_AGG", "TYB_CORPUS_AGG"):
                continue
            self.assertTrue(s.get("doi") or s.get("url") or s.get("pmid"), sid)


# ====================================================================== sampling modes
class TestSamplingModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.natural, cls.natural_stats = generate(BANK, [("natural", {}, 400)], seed=11)

    def test_determinism(self):
        a, _ = generate(BANK, [("natural", {}, 30)], seed=99)
        b, _ = generate(BANK, [("natural", {}, 30)], seed=99)
        c, _ = generate(BANK, [("natural", {}, 30)], seed=100)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertNotEqual(json.dumps(a, sort_keys=True), json.dumps(c, sort_keys=True))

    def test_natural_profiles_pass_gate1_no_acute_no_apathy(self):
        elig = BANK.modes["rehab_eligible"]["eligibility"]
        for p in self.natural:
            self.assertEqual(validators.gate1(p, elig), [])
            if p["2_stroke_severity_course"]["mrs_current"] <= 2:
                self.assertNotIn("done_by_others", p["4_daily_life_func"]["cognitive_iadls"].values())
            self.assertIn(p["2_stroke_severity_course"]["phase"], ("subacute", "chronic"))
            self.assertNotIn("apathy", set(_all_keys(p)))
            for block in exporters.BLOCK_TITLES:
                self.assertIn(block, p)
        self.assertEqual(len(self.natural), 400)

    def test_block_fields_complete(self):
        p = self.natural[0]
        self.assertEqual(set(p["5_emotion_associated"]), {"depression", "anxiety", "fatigue", "sleep_disturbance",
                                                           "personality_or_behaviour_change"})
        self.assertEqual(set(p["6_communication"]), {"aphasia", "word_finding_or_repair", "follow_up",
                                                      "topic_maintenance", "conversational_stamina", "turn_length"})
        self.assertEqual(set(p["4_daily_life_func"]["cognitive_iadls"]), {"money", "medication", "appointments", "shopping"})
        hints = p["7_self_perception"]["salient_bottleneck_hints"]
        self.assertTrue(2 <= len(hints) <= 3)
        for key in ("own_words_main_complaint", "biggest_worry", "rehab_goal", "strategies_in_use"):
            self.assertEqual(p["7_self_perception"][key], "")

    def test_provenance_for_every_sampled_field(self):
        self.assertNotIn("provenance", self.natural[0])
        self.assertNotIn("validation", self.natural[0])
        audited, _ = generate(BANK, [("natural", {}, 1)], seed=11, include_audit=True)
        p = audited[0]
        self.assertEqual(exporters.public_profile(p), self.natural[0])
        prov = p["provenance"]
        for path in ("1_basic_info.age", "2_stroke_severity_course.mrs_current", "3_cognition.overall_vci",
                     "3_cognition.domains.executive", "3_cognition.moca_total", "4_daily_life_func.rtw_readiness",
                     "5_emotion_associated.depression", "6_communication.turn_length", "7_self_perception.awareness"):
            self.assertIn(path, prov)
            self.assertTrue(prov[path]["evidence_ids"])
            self.assertTrue(prov[path]["tiers"])
            self.assertIn("distribution", prov[path])

    def test_quota_exact_counts_and_locks(self):
        spec, plan = synthetic.load_quota(QUOTA)
        profiles, stats = generate(BANK, plan, seed=spec["seed"], population_mode=spec["population_mode"])
        self.assertEqual(len(profiles), sum(n for _, _, n in plan))
        for cell in stats["cells"]:
            self.assertEqual(cell["target_n"], cell["achieved_n"])
        for cell_id, locks, n in plan:
            members = [p for p in profiles if p["stratum"]["cell"] == cell_id]
            self.assertEqual(len(members), n)
            for p in members:
                for path, lock in locks.items():
                    self.assertTrue(lock.match(get_path(p, path)), (cell_id, path))

    def test_query_locks_always_satisfied(self):
        where = ["stroke.phase=chronic", "stroke.severity=moderate", "cognition.overall=major_vci",
                 "cognition.domains.executive=severe"]
        locks = parse_conditions(where)
        profiles, _ = generate(BANK, [("query", locks, 25)], seed=7)
        for p in profiles:
            self.assertEqual(p["2_stroke_severity_course"]["phase"], "chronic")
            self.assertEqual(p["2_stroke_severity_course"]["nihss_severity"], "moderate")
            self.assertEqual(p["3_cognition"]["overall_vci"], "major_vci")
            self.assertEqual(p["3_cognition"]["domains"]["executive"], "severe")

    def test_query_numeric_multi_value_and_downstream_locks(self):
        locks = parse_conditions(["cognition.moca<=20", "stroke.hemisphere=left_hemisphere|right_hemisphere",
                                  "emotion.fatigue=marked", "basic.age>=60"])
        profiles, _ = generate(BANK, [("q", locks, 15)], seed=8)
        for p in profiles:
            self.assertLessEqual(p["3_cognition"]["moca_total"], 20)
            self.assertIn(p["2_stroke_severity_course"]["hemisphere_archetype"], ("left_hemisphere", "right_hemisphere"))
            self.assertEqual(p["5_emotion_associated"]["fatigue"], "marked")
            self.assertGreaterEqual(p["1_basic_info"]["age"], 60)

    def test_locked_backbone_conditions_upstream(self):
        """Locking [3] major VCI must shift unlocked [1]/[2] parents (exact conditioning, not do())."""
        locks = parse_conditions(["cognition.overall=major_vci"])
        # The recurrent share rises by about 0.10 under the lock (mean of 20 seeds x 1,200 draws, the same before and
        # after the 2026-12-18 MoCA sampling change). With 400 draws and a 0.08 margin this check failed for 6 of 20
        # seeds even before that change, so it now uses 1,200 draws and a 0.05 margin.
        major, _ = generate(BANK, [("q", locks, 1200)], seed=12, population_mode="clinical_spectrum")
        nat, _ = generate(BANK, [("n", {}, 1200)], seed=12, population_mode="clinical_spectrum")
        rec = lambda ps: sum(p["2_stroke_severity_course"]["recurrence"] == "recurrent" for p in ps) / len(ps)  # noqa: E731
        self.assertGreater(rec(major), rec(nat) + 0.05)
        self.assertGreater(statistics.fmean(p["1_basic_info"]["age"] for p in major),
                           statistics.fmean(p["1_basic_info"]["age"] for p in nat))

    def test_invalid_conditions(self):
        with self.assertRaises(ConditionError):
            parse_conditions(["stroke.phase=acute"])
        with self.assertRaises(ConditionError):
            parse_conditions(["stroke.colour=blue"])
        with self.assertRaises(ConditionError):
            parse_conditions(["cognition.overall=moderate_vci"])
        with self.assertRaises(ConditionError):
            generate(BANK, [("q", parse_conditions(["cognition.domains.verbal_language=severe"]), 1)], seed=1)
        with self.assertRaises(ConditionError):
            generate(BANK, [("q", parse_conditions(["stroke.mrs=5"]), 1)], seed=1)

    def test_mrs_locks_respect_gate1_before_sampling(self):
        sampler = DagSampler(BANK, "clinical_spectrum")
        for conditions in (["stroke.mrs=0"], ["stroke.mrs<=0"], ["stroke.mrs=0|6"],
                           ["stroke.mrs<=2", "cognition.overall=major"],
                           ["stroke.mrs=1|2", "daily.iadl.shopping=done_by_others"],
                           ["stroke.mrs=5", "cognition.overall=mild"]):
            with self.subTest(conditions=conditions), self.assertRaisesRegex(ConditionError, "G1"):
                sampler._check_lock_eligibility(parse_conditions(conditions))
        valid = parse_conditions(["stroke.mrs=0|2", "cognition.overall=mild|major"])
        profile = sampler.sample(random.Random(7), valid)
        self.assertEqual(profile["2_stroke_severity_course"]["mrs_current"], 2)
        self.assertEqual(profile["3_cognition"]["overall_vci"], "mild_vci")

    def test_conflicting_gate1_locks_fail_before_redraw(self):
        cases = [
            ("G1.12", ["cognition.overall=mild", "daily.iadl.money=done_by_others"]),
            ("G1.12", ["cognition.memory=moderate|severe", "daily.iadl.medication=independent"]),
            ("G1.12", ["cognition.attention=severe", "daily.iadl.appointments=independent"]),
            ("G1.12", ["cognition.visuospatial=severe", "daily.iadl.shopping=independent|needs_reminders"]),
            ("G1.13", ["cognition.verbal_language=moderate", "stroke.hemisphere=right_hemisphere"]),
            ("G1.13", ["cognition.verbal_language=moderate", "comm.aphasia=none"]),
            ("G1.14", ["cognition.attention=severe", "comm.topic_maintenance=stable"]),
            ("G1.15", ["stroke.severity=mild", "stroke.recurrence=first_ever",
                       "daily.need_assistance_level=moderate_assist|dependent_physical"]),
        ]
        sampler = DagSampler(BANK, "clinical_spectrum")
        for rule, conditions in cases:
            with self.subTest(conditions=conditions), self.assertRaisesRegex(ConditionError, rule):
                sampler._check_lock_eligibility(parse_conditions(conditions))
        sampler._check_lock_eligibility(parse_conditions([
            "cognition.verbal_language=moderate", "stroke.hemisphere=left_hemisphere|right_hemisphere",
            "comm.aphasia=none|mild", "cognition.memory=moderate", "daily.iadl.medication=independent|needs_reminders",
            "cognition.visuospatial=severe", "daily.iadl.shopping=independent|done_by_others"]))

    def test_clinical_spectrum_allows_severe_language(self):
        locks = parse_conditions(["cognition.domains.verbal_language=severe", "stroke.hemisphere=left_hemisphere"])
        ps, _ = generate(BANK, [("q", locks, 5)], seed=3, population_mode="clinical_spectrum")
        self.assertTrue(all(p["3_cognition"]["domains"]["verbal_language"] == "severe" for p in ps))

    def test_locks_from_mapping(self):
        locks = locks_from_mapping({"stroke.severity": "mild", "cognition.overall": ["mild_vci", "major_vci"],
                                    "basic.age": ">=50"})
        self.assertEqual(len(locks), 3)
        rng_lock = parse_conditions(["basic.age>=56", "basic.age<=60"])["1_basic_info.age"]
        self.assertTrue(rng_lock.match(58) and not rng_lock.match(61) and not rng_lock.match(55))

    def test_gate1_reject_loop_is_exercised(self):
        self.assertGreater(sum(self.natural_stats["gate1_conflicts_by_rule"].values()), 0)
        self.assertGreater(self.natural_stats["gate1_local_redraws"], 0)


# ====================================================================== Gate 1 counterexamples
class TestGate1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.elig = BANK.modes["rehab_eligible"]["eligibility"]
        ps, _ = generate(BANK, [("base", parse_conditions(
            ["cognition.overall=mild_vci", "stroke.hemisphere=left_hemisphere", "basic.age<=60", "basic.age>=56"]), 1)],
            seed=21)
        cls.base = ps[0]

    def rules(self, p):
        return {v.rule for v in validators.gate1(p, self.elig)}

    def fresh(self):
        return copy.deepcopy(self.base)

    def test_base_passes(self):
        self.assertEqual(self.rules(self.base), set())

    def test_g11_lesion_side(self):
        p = self.fresh()
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["left_hemiparesis"]
        self.assertIn("G1.1", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"]["hemisphere_archetype"] = "right_hemisphere"
        p["3_cognition"]["domains"]["verbal_language"] = "mild"
        p["6_communication"]["aphasia"] = "mild"
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["none_significant"]
        self.assertIn("G1.1", self.rules(p))
        # SYN-0003 regression: left_thalamus strategic infarct cannot have ipsilateral left_hemiparesis
        p = self.fresh()
        p["2_stroke_severity_course"]["hemisphere_archetype"] = "subcortical_svd"
        p["2_stroke_severity_course"]["strategic_location"] = "left_thalamus"
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["left_hemiparesis"]
        self.assertIn("G1.1", self.rules(p))
        # SYN-0010 regression: aphasia severity cannot exceed verbal_language domain severity
        p = self.fresh()
        p["3_cognition"]["domains"]["verbal_language"] = "mild"
        p["6_communication"]["aphasia"] = "moderate"
        self.assertIn("G1.1", self.rules(p))

    def test_case_review_rules_v1_2(self):
        """Small rules from the v1.2 stratum-case review (SYN-0004, SYN-0009, SYN-0011)."""
        # first-ever mild stroke cannot reach mRS 4; a recurrent one can
        p = self.fresh()
        p["2_stroke_severity_course"].update(nihss_severity="mild", nihss_score=3, recurrence="first_ever", mrs_current=4)
        self.assertTrue(any(v.rule == "G1.9" and "first-ever mild" in v.message
                            for v in validators.gate1(p, self.elig)))
        p["2_stroke_severity_course"]["recurrence"] = "recurrent"
        self.assertFalse(any("first-ever mild" in v.message for v in validators.gate1(p, self.elig)))
        # spatial neglect needs visuospatial impairment of moderate or worse
        p = self.fresh()
        p["2_stroke_severity_course"].update(hemisphere_archetype="right_hemisphere",
                                             residual_physical_signs=["left_hemiparesis", "left_spatial_neglect"])
        p["3_cognition"]["domains"]["visuospatial"] = "mild"
        self.assertTrue(any("left_spatial_neglect with only mild" in v.message for v in validators.gate1(p, self.elig)))
        p["3_cognition"]["domains"]["visuospatial"] = "moderate"
        self.assertFalse(any("left_spatial_neglect with only" in v.message for v in validators.gate1(p, self.elig)))
        # severe left-hemisphere stroke needs some language impairment
        p = self.fresh()
        p["2_stroke_severity_course"].update(hemisphere_archetype="left_hemisphere", nihss_severity="severe")
        p["3_cognition"]["domains"]["verbal_language"] = "none"
        p["6_communication"]["aphasia"] = "none"
        self.assertTrue(any("severe left-hemisphere" in v.message for v in validators.gate1(p, self.elig)))
        p["3_cognition"]["domains"]["verbal_language"] = "mild"
        self.assertFalse(any("severe left-hemisphere" in v.message for v in validators.gate1(p, self.elig)))

    def test_g12_vicccs_iadl(self):
        p = self.fresh()
        p["3_cognition"]["overall_vci"] = "mild_vci"
        p["4_daily_life_func"]["cognitive_iadls"] = {"money": "done_by_others", "medication": "done_by_others",
                                                     "appointments": "independent", "shopping": "independent"}
        self.assertIn("G1.2", self.rules(p))
        p["3_cognition"]["overall_vci"] = "major_vci"
        p["3_cognition"]["moca_total"] = 15
        p["4_daily_life_func"]["cognitive_iadls"] = {k: "needs_reminders" for k in ("money", "medication", "appointments", "shopping")}
        self.assertIn("G1.2", self.rules(p))
        # SYN-0004 regression: major VCI cannot have independent money management
        p = self.fresh()
        p["3_cognition"]["overall_vci"] = "major_vci"
        p["3_cognition"]["moca_total"] = 17
        p["4_daily_life_func"]["cognitive_iadls"] = {"money": "independent", "medication": "done_by_others",
                                                     "appointments": "independent", "shopping": "needs_reminders"}
        self.assertIn("G1.2", self.rules(p))

    def test_g13_moca_burden(self):
        p = self.fresh()
        p["3_cognition"]["domains"] = {"executive": "mild", "attention": "none", "memory": "none",
                                       "verbal_language": "none", "visuospatial": "none"}
        p["6_communication"]["aphasia"] = "none"
        p["3_cognition"]["moca_total"] = 20
        self.assertIn("G1.3", self.rules(p))
        p["3_cognition"]["domains"] = {"executive": "moderate", "attention": "moderate", "memory": "none",
                                       "verbal_language": "none", "visuospatial": "none"}
        p["3_cognition"]["moca_total"] = 25
        self.assertIn("G1.3", self.rules(p))
        p["3_cognition"]["moca_total"] = 27  # outside the mild-VCI band
        self.assertIn("G1.3", self.rules(p))

    def test_g14_repair_and_aphasia_attention_bounds(self):
        p = self.fresh()
        p["3_cognition"]["domains"]["verbal_language"] = "none"
        p["6_communication"]["aphasia"] = "none"
        p["6_communication"]["word_finding_or_repair"] = "frequent"
        self.assertIn("G1.4", self.rules(p))
        # SYN-0011 regression: moderate aphasia cannot have rare repair or normal follow-up
        p = self.fresh()
        p["3_cognition"]["domains"]["verbal_language"] = "moderate"
        p["6_communication"]["aphasia"] = "moderate"
        p["6_communication"]["word_finding_or_repair"] = "rare"
        p["6_communication"]["follow_up"] = "needs_slower_or_repeated"
        self.assertIn("G1.4", self.rules(p))
        p["6_communication"]["word_finding_or_repair"] = "occasional"
        p["6_communication"]["follow_up"] = "normal"
        self.assertIn("G1.4", self.rules(p))
        # Moderate/severe attention cannot have normal follow-up
        p = self.fresh()
        p["3_cognition"]["domains"]["attention"] = "moderate"
        p["6_communication"]["follow_up"] = "normal"
        self.assertIn("G1.4", self.rules(p))
        # SYN-0008 regression: right-hemisphere non-aphasic cannot have frequent word-finding repair
        p = self.fresh()
        p["2_stroke_severity_course"]["hemisphere_archetype"] = "right_hemisphere"
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["left_hemiparesis"]
        p["3_cognition"]["domains"]["verbal_language"] = "mild"
        p["6_communication"]["aphasia"] = "none"
        p["6_communication"]["word_finding_or_repair"] = "frequent"
        self.assertIn("G1.4", self.rules(p))

    def test_g111_mild_stroke_major_vci_pathway(self):
        p = self.fresh()
        b1, b2 = p["1_basic_info"], p["2_stroke_severity_course"]
        b1.update(age=60, education_years=12)
        b2.update(nihss_severity="mild", recurrence="first_ever", hemisphere_archetype="left_hemisphere",
                  strategic_location="none", subtype="ischaemic")
        p["3_cognition"]["overall_vci"] = "major_vci"
        self.assertIn("G1.11", self.rules(p))
        q = copy.deepcopy(p)
        q["2_stroke_severity_course"].update(subtype="haemorrhagic", strategic_location="left_thalamus")
        self.assertIn("G1.11", self.rules(q))  # strategic infarct sites apply to ischaemic stroke only
        for change in ({"recurrence": "recurrent"}, {"strategic_location": "left_frontotemporal"},
                       {"hemisphere_archetype": "subcortical_svd"}):
            q = copy.deepcopy(p)
            q["2_stroke_severity_course"].update(change)
            self.assertNotIn("G1.11", self.rules(q), change)
        q = copy.deepcopy(p)
        q["1_basic_info"]["education_years"] = 5
        self.assertNotIn("G1.11", self.rules(q))
        q = copy.deepcopy(p)
        q["2_stroke_severity_course"]["nihss_severity"] = "moderate"
        self.assertNotIn("G1.11", self.rules(q))

    def test_g15_rtw(self):
        p = self.fresh()
        p["1_basic_info"]["age"] = 45
        p["4_daily_life_func"]["rtw_readiness"] = "retired"
        self.assertIn("G1.5", self.rules(p))
        p["1_basic_info"]["age"] = 74
        p["4_daily_life_func"]["rtw_readiness"] = "ready_or_returned"
        self.assertIn("G1.5", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 4
        p["4_daily_life_func"]["rtw_readiness"] = "ready_with_adjustments"
        self.assertIn("G1.5", self.rules(p))
        # SYN-0004 & SYN-0008 regressions: moderate_assist cannot be work-ready; early 1-2m moderate/severe cannot be unadjusted RTW
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 3
        p["4_daily_life_func"]["need_assistance_level"] = "moderate_assist"
        p["4_daily_life_func"]["rtw_readiness"] = "ready_or_returned"
        self.assertIn("G1.5", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"].update(nihss_severity="severe", nihss_score=24, time_since_stroke_months=1, phase="subacute")
        p["4_daily_life_func"]["rtw_readiness"] = "ready_or_returned"
        self.assertIn("G1.5", self.rules(p))

    def test_g16_acute(self):
        p = self.fresh()
        p["2_stroke_severity_course"]["phase"] = "acute"
        self.assertIn("G1.6", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"]["time_since_stroke_months"] = 0
        self.assertIn("G1.6", self.rules(p))

    def test_g17_eligibility(self):
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 5
        self.assertIn("G1.7", self.rules(p))
        p = self.fresh()
        p["3_cognition"]["overall_vci"] = "major_vci"
        p["3_cognition"]["moca_total"] = 10
        self.assertIn("G1.7", self.rules(p))
        p = self.fresh()
        p["1_basic_info"]["language"] = "Tamil"
        self.assertIn("G1.7", self.rules(p))

    def test_g18_lifecycle_caregiver_and_living_alone(self):
        # SYN-0003 regression: onset age < 25 and adult_child caregiver for < 55
        p = self.fresh()
        p["1_basic_info"]["age"] = 40
        p["2_stroke_severity_course"]["time_since_stroke_years"] = 17.1
        self.assertIn("G1.8", self.rules(p))
        p = self.fresh()
        p["1_basic_info"]["age"] = 45
        p["1_basic_info"]["caregiver_role"] = "adult_child"
        self.assertIn("G1.8", self.rules(p))
        p = self.fresh()
        p["1_basic_info"]["age"] = 38
        p["1_basic_info"]["education_years"] = 2
        self.assertIn("G1.8", self.rules(p))
        # Five-round regression: ethnicity vs language coherence in multi-language mode
        p = self.fresh()
        p["1_basic_info"]["ethnicity"] = "chinese"
        p["1_basic_info"]["language"] = "Tamil"
        self.assertIn("G1.8", {v.rule for v in validators.gate1(p, BANK.modes["clinical_spectrum"]["eligibility"])})
        # SYN-0005 regression: living alone with caregiver_role=none cannot have mRS >= 3 or done_by_others
        p = self.fresh()
        p["1_basic_info"]["married"] = False
        p["1_basic_info"]["living_with_family"] = False
        p["1_basic_info"]["living_with_helper"] = False
        p["1_basic_info"]["caregiver_role"] = "none"
        p["4_daily_life_func"]["cognitive_iadls"]["appointments"] = "done_by_others"
        self.assertIn("G1.8", self.rules(p))

    def test_g19_svd_mrs_signs_and_shopping(self):
        # SYN-0010 regression: subcortical_svd cannot have NIHSS > 10
        p = self.fresh()
        p["2_stroke_severity_course"]["hemisphere_archetype"] = "subcortical_svd"
        p["2_stroke_severity_course"]["nihss_severity"] = "severe"
        p["2_stroke_severity_course"]["nihss_score"] = 16
        self.assertIn("G1.9", self.rules(p))
        # SYN-0006 regression: mRS 0 cannot coexist with residual hemiparesis
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 0
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["right_hemiparesis"]
        self.assertIn("G1.9", self.rules(p))
        # SYN-0004 regression: mRS >= 3 / moderate_assist cannot occur with isolated dysarthria only
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 3
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["dysarthria"]
        p["4_daily_life_func"]["need_assistance_level"] = "moderate_assist"
        self.assertIn("G1.9", self.rules(p))
        # SYN-0011 regression: mRS >= 4 cannot have independent or reminder-only shopping
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 4
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["right_hemiparesis"]
        p["4_daily_life_func"]["cognitive_iadls"]["shopping"] = "independent"
        self.assertIn("G1.9", self.rules(p))
        # SYN-0001/0002 regression: first-ever NIHSS 0 cannot leave hemiparesis or mRS >= 2
        p = self.fresh()
        p["2_stroke_severity_course"].update(nihss_score=0, recurrence="first_ever", mrs_current=2,
                                             residual_physical_signs=["right_hemiparesis"])
        self.assertIn("G1.9", self.rules(p))
        # SYN-0007 regression: mRS <= 2 requires independent physical BADLs
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 2
        p["4_daily_life_func"]["need_assistance_level"] = "minimal_assist"
        self.assertIn("G1.9", self.rules(p))
        # Five-round regressions: haemorrhagic SVD/NIHSS 0, mRS 0 with moderate aphasia, mRS 5 IADL dependence
        p = self.fresh()
        p["2_stroke_severity_course"].update(subtype="haemorrhagic", hemisphere_archetype="subcortical_svd")
        self.assertIn("G1.9", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 0
        p["2_stroke_severity_course"]["residual_physical_signs"] = ["none_significant"]
        p["3_cognition"]["domains"]["verbal_language"] = "moderate"
        p["6_communication"]["aphasia"] = "moderate"
        self.assertIn("G1.9", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"].update(nihss_severity="severe", nihss_score=22, mrs_current=5,
                                             residual_physical_signs=["right_hemiparesis"])
        p["4_daily_life_func"]["need_assistance_level"] = "dependent_physical"
        p["4_daily_life_func"]["cognitive_iadls"]["money"] = "needs_reminders"
        self.assertIn("G1.9", {v.rule for v in validators.gate1(p, BANK.modes["clinical_spectrum"]["eligibility"])})

    def test_g19_mrs2_forbids_iadl_done_by_others(self):
        for item in ("money", "medication", "appointments", "shopping"):
            with self.subTest(item=item):
                p = self.fresh()
                p["2_stroke_severity_course"]["mrs_current"] = 2
                p["4_daily_life_func"]["need_assistance_level"] = "independent"
                p["4_daily_life_func"]["cognitive_iadls"] = {
                    "money": "independent", "medication": "independent",
                    "appointments": "independent", "shopping": "independent",
                }
                p["4_daily_life_func"]["cognitive_iadls"][item] = "done_by_others"
                vs = validators.gate1(p, self.elig)
                self.assertTrue(any(v.rule == "G1.9" and "done_by_others" in v.message for v in vs))

    def test_g110_over_worried_requires_mood_distress(self):
        p = self.fresh()
        p["5_emotion_associated"]["depression"] = "none"
        p["5_emotion_associated"]["anxiety"] = "none"
        p["7_self_perception"]["awareness"] = "over_worried"
        self.assertIn("G1.10", self.rules(p))

    # ---- round-10 review rules (2026-12-17)
    def test_g112_domain_severity_vs_iadl(self):
        p = self.fresh()
        p["3_cognition"]["domains"]["memory"] = "severe"
        p["4_daily_life_func"]["cognitive_iadls"]["shopping"] = "independent"
        self.assertIn("G1.12", self.rules(p))
        p = self.fresh()
        p["3_cognition"]["domains"]["memory"] = "moderate"
        p["4_daily_life_func"]["cognitive_iadls"]["appointments"] = "independent"
        self.assertIn("G1.12", self.rules(p))
        p = self.fresh()
        p["3_cognition"]["domains"]["visuospatial"] = "severe"
        p["4_daily_life_func"]["cognitive_iadls"]["shopping"] = "needs_reminders"
        self.assertIn("G1.12", self.rules(p))
        self.assertTrue(validators.domain_iadl_conflicts({"memory": "none"}, {"money": "done_by_others"}, "mild_vci"))

    def test_g113_language_triad(self):
        p = self.fresh()
        p["3_cognition"]["domains"]["verbal_language"] = "moderate"
        p["6_communication"].update(aphasia="none", follow_up="normal", word_finding_or_repair="rare")
        self.assertIn("G1.13", self.rules(p))
        msgs = validators.language_triad_conflicts("right_hemisphere", "moderate",
                                                   {"aphasia": "none", "follow_up": "normal", "word_finding_or_repair": "rare"})
        self.assertEqual(len(msgs), 4)

    def test_g114_g115(self):
        p = self.fresh()
        p["3_cognition"]["domains"]["attention"] = "severe"
        p["6_communication"].update(conversational_stamina="full_session", topic_maintenance="stable")
        self.assertIn("G1.14", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"]["mrs_current"] = 0
        self.assertIn("G1.15", self.rules(p))
        p = self.fresh()
        p["2_stroke_severity_course"].update(nihss_severity="mild", nihss_score=3, recurrence="first_ever")
        p["4_daily_life_func"]["need_assistance_level"] = "moderate_assist"
        self.assertIn("G1.15", self.rules(p))

    def test_quota_batch_has_no_round10_structured_conflicts(self):
        import yaml
        cells = [{"id": f"{s}_{v}_{ph}", "n": 3, "where": {"stroke.severity": s, "cognition.overall": v, "stroke.phase": ph}}
                 for s in ("mild", "moderate", "severe") for v in ("mild_vci", "major_vci") for ph in ("subacute", "chronic")]
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "q.yaml"
            q.write_text(yaml.safe_dump({"population_mode": "rehab_eligible", "seed": 7, "cells": cells}), encoding="utf-8")
            out = Path(td) / "b.json"
            synthetic.main(["--mode", "quota", "--quota-file", str(q), "--population-mode", "rehab_eligible",
                            "--seed", "7", "--out", str(out)])
            doc = json.loads(out.read_text(encoding="utf-8"))
        for prof in doc["profiles"]:
            b2, b3, b4, b6 = (prof[k] for k in ("2_stroke_severity_course", "3_cognition", "4_daily_life_func",
                                                 "6_communication"))
            self.assertNotEqual(b2["mrs_current"], 0)
            self.assertEqual(validators.domain_iadl_conflicts(b3["domains"], b4["cognitive_iadls"], b3["overall_vci"]), [])
            self.assertEqual(validators.language_triad_conflicts(b2["hemisphere_archetype"],
                                                                 b3["domains"]["verbal_language"], b6), [])

    def test_local_redraw_repairs_conflict(self):
        sampler = DagSampler(BANK, "rehab_eligible")
        from engine.dag_sampler import Context
        ctx = Context(rng=random.Random(5), locks={})
        ctx.profile = copy.deepcopy(self.base)
        for field in ("provenance", "validation", "id", "stratum"):
            ctx.profile.pop(field, None)
        ctx.profile["4_daily_life_func"]["cognitive_iadls"] = {k: "done_by_others" for k in
                                                              ("money", "medication", "appointments", "shopping")}
        self.assertIn("G1.2", {v.rule for v in validators.gate1(ctx.profile, self.elig)})
        for _ in range(50):
            sampler._local_redraw(ctx, "4")
            if not validators.gate1(ctx.profile, self.elig):
                break
        self.assertEqual(validators.gate1(ctx.profile, self.elig), [])


# ====================================================================== stroke severity x cognition coupling
class TestSeverityCognitionCoupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clin, _ = generate(BANK, [("natural", {}, 3000)], seed=31, population_mode="clinical_spectrum")
        cls.rule = BANK.params["cognition.major_vci_pathway"]["prior"]

    def _major_rate(self, sev):
        grp = [p for p in self.clin if p["2_stroke_severity_course"]["nihss_severity"] == sev]
        return sum(p["3_cognition"]["overall_vci"] == "major_vci" for p in grp) / len(grp)

    def test_major_vci_rises_with_stroke_severity(self):
        mild, moderate, severe = (self._major_rate(s) for s in ("mild", "moderate", "severe"))
        self.assertLess(mild, moderate)
        self.assertLess(moderate, severe)
        self.assertGreater(severe / mild, 2.0)

    def test_mild_stroke_major_vci_always_has_a_pathway(self):
        n = 0
        for p in self.clin:
            b2, b3 = p["2_stroke_severity_course"], p["3_cognition"]
            if b3["overall_vci"] != "major_vci":
                self.assertEqual(b3["major_vci_pathway"], ["not_applicable"])
                continue
            self.assertTrue(b3["major_vci_pathway"])
            if b2["nihss_severity"] == "mild":
                n += 1
                self.assertTrue(set(b3["major_vci_pathway"]) & {"recurrent_stroke", "small_vessel_disease",
                                                                "strategic_infarct", "low_cognitive_reserve"})
            else:
                self.assertIn("index_stroke_moderate_or_severe", b3["major_vci_pathway"])
        self.assertGreater(n, 0)

    def test_no_pathway_means_zero_probability(self):
        sampler = DagSampler(BANK, "clinical_spectrum")
        from engine.dag_sampler import Context
        ctx = Context(rng=random.Random(1), locks={})
        ctx.profile = {"1_basic_info": {"age": 60, "education_years": 12, "diabetes": False},
                       "2_stroke_severity_course": {"nihss_severity": "mild", "recurrence": "first_ever",
                                                    "hemisphere_archetype": "left_hemisphere",
                                                    "strategic_location": "none"}}
        _, _, allowed, pathways = sampler._major_terms(ctx)
        self.assertFalse(allowed)
        self.assertEqual(pathways, [])
        ctx.profile["2_stroke_severity_course"]["strategic_location"] = "left_thalamus"
        _, _, allowed, pathways = sampler._major_terms(ctx)
        self.assertTrue(allowed)
        self.assertEqual(pathways, ["strategic_infarct"])
        ctx.profile["2_stroke_severity_course"].update(nihss_severity="severe", strategic_location="none")
        _, _, allowed, pathways = sampler._major_terms(ctx)
        self.assertTrue(allowed)
        self.assertEqual(pathways, ["index_stroke_moderate_or_severe"])

    def test_calibration_respects_hard_zero(self):
        from engine.dag_sampler import _shifted, _solve_delta
        rows = [(0.2, [], True), (0.2, [], False)]
        d = _solve_delta(rows)
        self.assertAlmostEqual(_shifted(0.2, [], d) / 2, 0.2, places=3)  # allowed rows carry the whole base rate

    def test_strategic_location_matches_archetype(self):
        allowed = {"left_hemisphere": {"left_frontotemporal", "left_thalamus", "none"},
                   "right_hemisphere": {"right_parietal", "none"},
                   "subcortical_svd": {"left_thalamus", "none"},
                   "posterior_circulation": {"left_thalamus", "none"}}
        for p in self.clin:
            b2 = p["2_stroke_severity_course"]
            self.assertIn(b2["strategic_location"], allowed[b2["hemisphere_archetype"]])
            if b2["subtype"] != "ischaemic":
                self.assertEqual(b2["strategic_location"], "none")

    def test_pathway_lock_and_contradictions(self):
        locks = parse_conditions(["stroke.severity=mild", "cognition.overall=major_vci",
                                  "cognition.pathway=strategic_infarct"])
        ps, _ = generate(BANK, [("q", locks, 3)], seed=4)
        for p in ps:
            self.assertNotEqual(p["2_stroke_severity_course"]["strategic_location"], "none")
            self.assertIn("strategic_infarct", p["3_cognition"]["major_vci_pathway"])
        bad = parse_conditions(["stroke.severity=mild", "cognition.pathway=index_stroke_moderate_or_severe"])
        with self.assertRaises(ConditionError):
            generate(BANK, [("q", bad, 1)], seed=4)
        bad = parse_conditions(["cognition.overall=mild_vci", "cognition.pathway=recurrent_stroke"])
        with self.assertRaises(ConditionError):
            generate(BANK, [("q", bad, 1)], seed=4)


# ====================================================================== Gate 2
class TestGate2(unittest.TestCase):
    def test_too_close_rule(self):
        p = {"1_basic_info": {"sex": "female", "age": 60, "education_years": 12}, "3_cognition": {"moca_total": 22}}
        self.assertTrue(validators.too_close(p, [(61, "female", 12, 30)]))   # age +1, same education
        self.assertTrue(validators.too_close(p, [(59, "female", 5, 22)]))    # age -1, same MoCA
        self.assertFalse(validators.too_close(p, [(62, "female", 12, 22)]))  # age differs by 2
        self.assertFalse(validators.too_close(p, [(60, "male", 12, 22)]))    # other sex
        self.assertFalse(validators.too_close(p, [(60, "female", 13, 23)]))  # neither edu nor MoCA

    def test_generation_redraws_too_close_profiles(self):
        # fabricated reference rows (not participant data) that block a dense region of the space
        fake = [(a, s, e, m) for a in range(30, 86, 2) for s in ("male", "female") for e in (10, 12, 14, 16)
                for m in (22, 25)]
        spec, plan = synthetic.load_quota(QUOTA)
        ps, stats = generate(BANK, plan, seed=3, real_rows=fake, include_audit=True)
        self.assertEqual(stats["gate2"]["kept_profiles_too_close"], 0)
        self.assertGreater(stats["gate2"]["too_close_redraws"], 0)
        self.assertEqual(len(ps), 12)
        self.assertTrue(all(p["validation"]["gate2"] == "pass" for p in ps))
        for cell in stats["cells"]:
            self.assertEqual(cell["target_n"], cell["achieved_n"])

    def test_load_real_rows_filters_visit1_survivors(self):
        try:
            import openpyxl
        except ImportError:  # pragma: no cover
            self.skipTest("openpyxl not installed")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fake.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.append(["pid", "visit", "role", "age_at_v1", "gender", "years_edu", "moca_total"])
            ws.append(["X1", 1, "SS", 60, 0, 12, 22])
            ws.append(["X2", 2, "SS", 60, 0, 12, 22])
            ws.append(["X3", 1, "CG", 55, 1, 10, 28])
            ws.append(["X4", 1, "SS", 70.0, 1.0, 8, None])
            wb.save(path)
            rows = validators.load_real_rows(path, BANK.validation["gate2_columns"], BANK.validation["gate2_sex_coding"])
        self.assertEqual(rows, [(60, "male", 12, 22), (70, "female", 8, None)])


# ====================================================================== exporters and CLI
class TestExportersAndCli(unittest.TestCase):
    def test_review_card_and_simulator_draft(self):
        spec, plan = synthetic.load_quota(QUOTA)
        ps, stats = generate(BANK, plan, seed=1)
        meta = dict(stats, mode="quota", generator_version="test", generated_at="now")
        md = exporters.render_review_cards(meta, ps)
        for title in exporters.BLOCK_TITLES.values():
            self.assertEqual(md.count(f"### {title}"), len(ps))
        self.assertIn("| Field | Value |", md)
        self.assertNotIn("Evidence", md)
        self.assertNotIn("Expert check", md)
        self.assertNotIn("Reviewer initials", md)
        self.assertNotIn("apathy", md.lower())
        case = exporters.simulator_case(ps[0], meta, 2026)
        self.assertRegex(case["id"], r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
        self.assertEqual(case["patient_profile"]["background"]["language"], "English")
        self.assertEqual(case["patient_profile"]["assessments"]["moca"]["total"], ps[0]["3_cognition"]["moca_total"])
        notes_joined = "\n".join(case["patient_role_notes"])
        self.assertIn("Daily-life function:", notes_joined)
        self.assertIn("cognitive IADLs (", notes_joined)
        self.assertIn("return-to-work readiness:", notes_joined)
        self.assertIn("primary caregiver role:", notes_joined)
        build_py = ROOT.parent / "patient_simulator" / "construct_ins" / "build.py"
        if build_py.exists():  # read-only compatibility check against the real builder
            spec_ = importlib.util.spec_from_file_location("construct_build", build_py)
            mod = importlib.util.module_from_spec(spec_)
            spec_.loader.exec_module(mod)
            info = json.loads(mod.patient_information(case["patient_profile"]))
            self.assertEqual(info["background"]["age"], ps[0]["1_basic_info"]["age"])

    def test_ledger_lists_all_sources(self):
        text = exporters.render_ledger(BANK)
        for sid in BANK.sources:
            self.assertIn(sid, text)
        self.assertIn("Tier 4 (expert_prior, expert_review_required: true)", text)

    def test_cli_quota_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            out, md, sim = Path(td) / "q.json", Path(td) / "q.md", Path(td) / "sim"
            rc = synthetic.main(["--mode", "quota", "--quota-file", str(QUOTA), "--out", str(out), "--out-md", str(md),
                                 "--export-simulator-dir", str(sim)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["run"]["n_profiles"], 12)
            self.assertEqual(data["run"]["seed"], 20261205)
            self.assertNotIn("gate1_conflicts_by_rule", data["run"])
            self.assertEqual(len(list(sim.glob("*.json"))), 12)
            rc = synthetic.main(["--mode", "natural", "--n", "1", "--out", str(Path(td) / "n.json"),
                                 "--export-simulator-dir", str(Path(td) / "patient_simulator" / "x")])
            self.assertEqual(rc, 2)

    def test_cli_rejects_acute_query(self):
        self.assertEqual(synthetic.main(["--mode", "query", "--where", "stroke.phase=acute"]), 2)


QUOTA_MOCA_STRATA = ROOT / "presets" / "quota_2x3x2_moca_strata.yaml"
MOCA_STRATA = {"moca22_25": (22, 25, "mild_vci"), "moca18_21": (18, 21, "mild_vci"), "moca12_17": (12, 17, "major_vci")}


class TestMocaStrataQuota(unittest.TestCase):
    def test_moca_population_floor_stays_in_gate1(self):
        from engine.dag_sampler import Context
        sampler = DagSampler(BANK, "rehab_eligible")
        ctx = Context(rng=random.Random(42), locks=parse_conditions(["cognition.overall=major"]))
        ctx.profile = sampler.sample(ctx.rng, ctx.locks)
        # Preserve the full VCI band at proposal time. The eligibility filter rejects a low
        # proposal by redrawing the whole profile, rather than resampling within 12-17.
        self.assertEqual(sampler._moca_terms(ctx)[-2:], (8, 17))
        ctx.profile["3_cognition"]["moca_total"] = 11
        violations = validators.gate1(ctx.profile, sampler.elig, sampler.moca_band)
        self.assertIn(("G1.7", "full"), [(v.rule, v.redraw) for v in violations])
        wider = BANK.modes["clinical_spectrum"]["eligibility"]
        self.assertNotIn("G1.7", [v.rule for v in validators.gate1(ctx.profile, wider, sampler.moca_band)])

    def test_moca_is_truncated_to_the_band_without_edge_heaping(self):
        """Joint redraw of (domain pattern, noise): scores stay in the band and no longer pile up on its edges.

        With a single draw clipped to the band, 17 took about half of the major-VCI band and 25 about half of
        MoCA 22-25."""
        major, _ = generate(BANK, [("major", parse_conditions(["cognition.overall=major_vci"]), 400)], seed=11)
        mild, _ = generate(BANK, [("mild", parse_conditions(["cognition.overall=mild_vci"]), 400)], seed=12)
        floor = BANK.modes["rehab_eligible"]["eligibility"]["moca_floor"]
        major_scores = [p["3_cognition"]["moca_total"] for p in major]
        mild_scores = [p["3_cognition"]["moca_total"] for p in mild]
        self.assertTrue(all(floor <= s <= 17 for s in major_scores))
        self.assertTrue(all(18 <= s <= 25 for s in mild_scores))
        self.assertLess(major_scores.count(17) / len(major_scores), 0.30)
        self.assertLess(mild_scores.count(25) / len(mild_scores), 0.25)
        self.assertLess(mild_scores.count(18) / len(mild_scores), 0.15)
        self.assertEqual(set(major_scores), set(range(floor, 18)))

    def test_quota_2x3x2_moca_strata_preset(self):
        """Stroke group (2) x MoCA stratum (3) x phase (2): 12 cells x 10, each modsev cell 7 moderate + 3 severe."""
        spec, plan = synthetic.load_quota(QUOTA_MOCA_STRATA)
        self.assertEqual(spec["population_mode"], "rehab_eligible")
        profiles, stats = generate(BANK, plan, seed=spec["seed"], population_mode=spec["population_mode"])
        self.assertEqual(len(profiles), 120)
        for cell in stats["cells"]:
            self.assertEqual(cell["target_n"], cell["achieved_n"])
        elig = BANK.modes["rehab_eligible"]["eligibility"]
        by_cell = {}
        for p in profiles:
            self.assertEqual(validators.gate1(p, elig), [])
            by_cell.setdefault(p["stratum"]["cell"], []).append(p)
        self.assertEqual(len(by_cell), 12)
        for cell_id, members in by_cell.items():
            self.assertEqual(len(members), 10, cell_id)
            group, rest = cell_id.split("_stroke_")
            stratum, phase = rest.rsplit("_", 1)
            lo, hi, vci = MOCA_STRATA[stratum]
            severities = [p["2_stroke_severity_course"]["nihss_severity"] for p in members]
            if group == "mild":
                self.assertEqual(set(severities), {"mild"})
            else:
                self.assertEqual(group, "modsev")
                self.assertEqual((severities.count("moderate"), severities.count("severe")), (7, 3), cell_id)
            for p in members:
                score = p["2_stroke_severity_course"]["nihss_score"]
                self.assertTrue(score <= 4 if group == "mild" else score >= 5, cell_id)
                self.assertEqual(p["2_stroke_severity_course"]["phase"], phase)
                self.assertEqual(p["3_cognition"]["overall_vci"], vci)
                self.assertTrue(lo <= p["3_cognition"]["moca_total"] <= hi, (cell_id, p["3_cognition"]["moca_total"]))
                self.assertEqual(p["3_cognition"]["impairment_level"],
                                 {"moca22_25": "mild", "moca18_21": "moderate", "moca12_17": "major"}[stratum])

    def test_impairment_level_cuts_and_locks(self):
        for status, moca, level in (("mild_vci", 25, "mild"), ("mild_vci", 22, "mild"), ("mild_vci", 21, "moderate"),
                                    ("mild_vci", 18, "moderate"), ("major_vci", 17, "major"), ("major_vci", 8, "major")):
            self.assertEqual(validators.impairment_level(status, moca), level)
        self.assertEqual(BANK.params["cognition.impairment_level"]["prior"]["moderate_moca_max"],
                         validators.DEFAULT_MODERATE_MOCA_MAX)
        profiles, _ = generate(BANK, [("moderate", parse_conditions(["cognition.level=moderate"]), 20)], seed=5)
        for p in profiles:
            self.assertEqual(p["3_cognition"]["overall_vci"], "mild_vci")
            self.assertTrue(18 <= p["3_cognition"]["moca_total"] <= 21)
        for where in (["cognition.level=moderate", "cognition.overall=major"], ["cognition.level=mild", "cognition.moca<=21"]):
            with self.assertRaises(ConditionError):
                generate(BANK, [("x", parse_conditions(where), 1)], seed=5)


if __name__ == "__main__":
    unittest.main()
