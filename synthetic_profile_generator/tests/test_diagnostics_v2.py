"""Diagnostic controls use synthetic examples only."""
import pathlib
import random
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from engine import diagnostics as d


class TestDiagnosticsV2(unittest.TestCase):
    def test_mrs_targets_condition_on_psci_and_support(self):
        shares = [4, 3, 2, 1, 0]
        targets = d._mrs_targets(shares, cap=2)
        self.assertEqual(targets[0], 0)
        self.assertAlmostEqual(targets[1], 3 / 5)
        self.assertAlmostEqual(targets[2], 2 / 5)
        self.assertEqual(targets[3:], [0, 0, 0])
        # First-stroke anchor of 0.2 leaves 0.8 for scores 0-4, of which 40% is removed.
        targets = d._mrs_targets(shares, cap=5, p5=0.2)
        self.assertAlmostEqual(targets[5], 0.2 / (1 - 0.8 * 0.4))
        self.assertAlmostEqual(sum(targets), 1)
        self.assertEqual(d._mrs_targets(shares, cap=4, p5=0.2)[5], 0)

    def test_bounded_integer_cdf(self):
        s=dict(dist="truncated_normal",mean=55.5,sd=8)
        self.assertAlmostEqual(d._rounded_cdf(s,55,25.5,85.5),.5)
        self.assertEqual(d._rounded_cdf(s,24,25.5,85.5),0)
        self.assertEqual(d._rounded_cdf(s,85,25.5,85.5),1)
        t=dict(dist="lognormal_iqr",median=40.5,q1=30,q3=55)
        self.assertAlmostEqual(d._rounded_cdf(t,40,0,1e8),.5)

    def test_complete_margins_keep_every_domain_and_count_zero_values(self):
        p={"2_stroke":{"score":0,"signs":["a","b"]}, "3_cognition":{"domains":{"lang":"none"},"text":""},
           "id":"test", "provenance":{"private":False}}
        rows={x["field"]:x for x in d._complete_marginals([p]*100)}
        self.assertEqual(set(rows),{"2_stroke.score","2_stroke.signs","3_cognition.domains.lang"})
        self.assertEqual(rows["2_stroke.score"]["counts"],{"0":100})
        self.assertTrue(all(x["pass"] for x in rows.values()))

    def test_distribution_shift_is_detected(self):
        p=[{"1_basic":{"x":0}}]*2500 + [{"1_basic":{"x":1}}]*2500
        r=d._complete_marginals(p)[0]
        self.assertFalse(r["pass"])
        self.assertEqual(r["max_cdf_difference"],1)

    def test_six_latent_pairs_report_separately_from_observed_indicators(self):
        vs=["depression","anxiety","fatigue","sleep_disturbance"]
        rho=.3
        spec={"variables":vs, "corr":[[1 if i==j else rho for j in range(4)] for i in range(4)]}
        rng=random.Random(943)
        rows=[]
        for _ in range(2500):
            same = rng.random() < .5
            rows.append({k: ("mild" if same else "none") for k in vs})
        pairs=d._copula_checks(spec, rows, len(rows), 109)
        self.assertEqual(len(pairs),6)
        self.assertTrue(all(r["latent_pass"] for r in pairs))
        self.assertTrue(all(r["observed_binary_phi"] == 1 for r in pairs))
        self.assertTrue(all(r["observed_direction_status"]=="same_sign" for r in pairs))
        self.assertTrue(all(r["latent_input"]==rho for r in pairs))

    def test_adverse_sign_exact(self):
        rows=[(True,False),(False,True)]*35
        self.assertLess(d._opposite_sign_p(rows,1),.01/6)
        self.assertGreater(d._opposite_sign_p(rows,-1),.99)


if __name__=="__main__":
    unittest.main()
