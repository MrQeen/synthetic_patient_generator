"""Unit tests of v2 source-specific branches (synthetic fixtures only)."""
import math
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine import __version__
from engine.dag_sampler import Context, DagSampler, EvidenceBank

class SourceSpecificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b=EvidenceBank(ROOT/'evidence_bank.yaml')
        cls.s=DagSampler(cls.b,'clinical_spectrum')

    def upstream(self):
        c=Context(random.Random(2),{})
        self.s._block1(c); self.s._block2(c)
        return c

    def test_version_and_derived_flags(self):
        self.assertEqual(__version__,self.b.meta['version'])
        self.assertEqual(__version__,'2.0.1')
        for _,_,sp in self.b.iter_specs():
            if sp.get('formula'):
                self.assertTrue(sp.get('expert_review_required'))
                self.assertEqual(sp['tier'],2)

    def test_registry_subbands(self):
        p=self.b.params['stroke.nihss_score']
        self.assertEqual(p['prior']['tier'],4)
        for band,group in p['empirical_subbands']['table'].items():
            self.assertAlmostEqual(self.b.params['stroke.nihss_severity']['public']['probs'][band],
                                   sum(group.values())/8532)
        self.assertEqual(p['empirical_subbands']['table']['mild']['0-0'],1124)

    def test_registry_population_and_household_denominators(self):
        params=self.b.params
        for key,p in [('basic.male',.575),('basic.diabetes',.475),('basic.hypertension',.814),('basic.hyperlipidaemia',.858)]:
            self.assertAlmostEqual(params[key]['public']['p'],p,places=3)
        counts=params['basic.living_with_helper']['anchor_cognitively_screened_rehab']['table']
        self.assertEqual(counts,{'at_home_yes':16,'at_home_no':84})
        self.assertNotEqual(params['basic.caregiver_role']['prior'].get('source'),'TAY2016')

    def test_mrs_transport_boundaries(self):
        c=self.upstream()
        c.profile['1_basic_info'].update(living_with_family=True,caregiver_role='spouse')
        s=c.profile['2_stroke_severity_course']
        for month,first,subtype,want in [
            (3,True,'ischaemic',{'WHITELEY2016','HAGBERG2023'}),
            (3,False,'ischaemic',{'WHITELEY2016','EXPERT_PRIOR'}),
            (4,True,'ischaemic',{'WHITELEY2016','EXPERT_PRIOR'}),
            (3,True,'haemorrhagic',{'HAGBERG2023','EXPERT_PRIOR'}),
            (2,True,'haemorrhagic',{'EXPERT_PRIOR'}),
            (14,True,'ischaemic',{'EXPERT_PRIOR'})]:
            s.update(phase='chronic' if month>=6 else 'subacute',time_since_stroke_months=month,
                     nihss_score=8,nihss_severity='moderate',subtype=subtype,
                     recurrence='first_ever' if first else 'recurrent')
            self.s._sample_mrs_and_signs(c)
            self.assertEqual(set(c.prov['2_stroke_severity_course.mrs_current']['sources']),want)

    def test_diabetes_term_reaches_logits(self):
        c=self.upstream()
        c.profile['1_basic_info']['diabetes']=False
        _,a,_,_=self.s._major_terms(c)
        c.profile['1_basic_info']['diabetes']=True
        _,b,_,_=self.s._major_terms(c)
        calc=lambda pairs:sum(x*math.log(odds) for odds,x in pairs)
        wanted=next(e['or'] for e in self.b.params['cognition.major_vci']['effects'] if e['covariate']=='diabetes')
        self.assertAlmostEqual(math.exp(calc(b)-calc(a)),wanted)

    def test_education_slope_age_boundary(self):
        c=self.upstream(); self.s._block3(c)
        for age,expected in ((49,False),(50,True)):
            c.profile['1_basic_info']['age']=age
            self.s._sample_moca(c)
            self.assertEqual('LIEW2025' in c.prov['3_cognition.moca_total']['sources'],expected)

    def test_trajectory_visits(self):
        c=self.upstream()
        for ph,sub,source in [('subacute','not_applicable','OBAID2020'),('chronic','6_to_12m','YOON2017'),('chronic','gt_1y','KUSEC2023')]:
            c.profile['2_stroke_severity_course'].update(phase=ph,chronic_subphase=sub)
            self.s._block3(c)
            self.assertIn(source,c.prov['3_cognition.trajectory']['sources'])

    def test_marked_fatigue_and_mood_have_distinct_sources(self):
        c=self.upstream(); self.s._block3(c)
        for sub,ph,want in [('not_applicable','subacute',True),('6_to_12m','chronic',True),('gt_1y','chronic',False)]:
            c.profile['2_stroke_severity_course'].update(phase=ph,chronic_subphase=sub)
            self.s._block5(c)
            self.assertEqual('KIRCHBERGER2022' in c.prov['5_emotion_associated.fatigue']['sources'],want)
            self.assertIn('SVE2026',c.prov['5_emotion_associated.depression']['sources'])

    def test_young_local_return_to_work_stratum(self):
        c=self.upstream(); self.s._block3(c)
        c.profile['1_basic_info']['age']=49
        c.profile['3_cognition']['overall_vci']='mild_vci'
        c.profile['2_stroke_severity_course'].update(phase='subacute',subtype='ischaemic',time_since_stroke_months=3,mrs_current=2)
        self.s._rtw(c)
        self.assertIn('KWOK2025',c.prov['4_daily_life_func.rtw_readiness']['sources'])
        c.profile['1_basic_info']['age']=51
        self.s._rtw(c)
        self.assertNotIn('KWOK2025',c.prov['4_daily_life_func.rtw_readiness']['sources'])

    def test_v201_nhanes_chronic_duration_and_phase_anxiety(self):
        p_yr = self.b.params['stroke.years_gt_1y']['public']
        self.assertEqual(p_yr['source'], 'NHANES_STROKE_2013_2023')
        self.assertEqual((p_yr['q1'], p_yr['median'], p_yr['q3']), (3.0, 7.0, 15.0))
        c = Context(random.Random(17), {'2_stroke_severity_course.phase': self.s._parse_one('stroke.phase=chronic') if hasattr(self.s, '_parse_one') else None})
        c = Context(random.Random(17), {})
        c.profile['1_basic_info'] = {'age': 72, 'married': True, 'living_with_family': True,
                                     'living_with_helper': False, 'caregiver_role': 'spouse', 'diabetes': False,
                                     'education_years': 10}
        from engine.dag_sampler import parse_conditions
        c.locks = parse_conditions(['stroke.phase=chronic', 'stroke.chronic_subphase=gt_1y'])
        self.s._block2(c)
        self.assertEqual(c.prov['2_stroke_severity_course.time_since_stroke_years']['sources'], ['NHANES_STROKE_2013_2023'])
        self.assertEqual(c.prov['2_stroke_severity_course.recurrence']['sources'], ['TSAO2023'])

        s_rehab = DagSampler(self.b, 'rehab_eligible')
        c2 = Context(random.Random(17), parse_conditions(['stroke.phase=chronic', 'stroke.chronic_subphase=gt_1y']))
        c2.profile['1_basic_info'] = dict(c.profile['1_basic_info'])
        s_rehab._block2(c2)
        self.assertEqual(set(c2.prov['2_stroke_severity_course.time_since_stroke_years']['sources']),
                         {'NHANES_STROKE_2013_2023', 'TYB_V1_AGG'})

        anx_pbp = self.b.params['emotion.anxiety']['public_by_phase']
        self.assertEqual({k: v['p'] for k, v in anx_pbp.items()},
                         {'subacute': 0.236, 'chronic_6_to_12m': 0.215, 'chronic_gt_1y': 0.26})

    def test_source_hash_manifest(self):
        sources = [s for s in self.b.sources.values() if s.get('local_file')]
        self.assertGreaterEqual(len(sources), 65)
        for source in sources:
            self.assertRegex(source['local_sha256'], r'^[0-9a-f]{64}$')

    def test_source_file_hashes_when_archive_is_present(self):
        import hashlib
        repo_root = ROOT.parent
        if not any((repo_root / s['local_file']).parent.is_dir() for s in self.b.sources.values() if s.get('local_file')):
            self.skipTest("Optional source archive is not included with the generator.")
        checked_hashes = 0
        for sid, smeta in self.b.sources.items():
            if smeta.get('local_file'):
                fp = repo_root / smeta['local_file']
                self.assertTrue(fp.exists(), f"{sid}: missing {fp}")
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), smeta['local_sha256'], sid)
                checked_hashes += 1
        self.assertGreaterEqual(checked_hashes, 65)
