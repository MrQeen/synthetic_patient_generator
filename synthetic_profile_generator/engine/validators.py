"""Layer 5 gates (Synthea-inspired multi-tier validation).

Tier A (Evidence & Transition Integrity): enforced in ``EvidenceBank.audit()``.
Tier B (Individual Lifecycle & Clinical State Invariants — Gate 1, rules G1.1-G1.15):
  Each violation names the most upstream module to redraw locally (``REDRAW_ORDER``);
  the sampler redraws that module and everything downstream of it.
Tier C (Population Realism / Clinical Quality Measures): enforced in ``diagnostics.py``.

Definition used by every rule: ``nihss_score`` / ``nihss_severity`` describe the most recent (index) stroke. For a
recurrent profile, ``mrs_current`` is the cumulative disability from all strokes, so a mild index NIHSS with a
higher mRS is allowed only when the stroke is recurrent (see G1.9).

Gate 2, non-identity: optional. Reads the local participants profile workbook read-only (rows with
visit == 1 and role == SS) and flags a synthetic profile as Too Close when a real survivor has the same
sex, an age within 1 year, and the same education years or the same MoCA total. Only aggregate counts are
ever reported; real rows are held in memory as anonymous tuples and never written or printed.
"""
from __future__ import annotations

from dataclasses import dataclass

LEVEL_RANK = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}
DOMAINS = ("executive", "attention", "memory", "verbal_language", "visuospatial")
HIGH_COMPLEXITY_IADLS = ("money", "medication")
MOTOR_OR_ATAXIA_SIGNS = frozenset({"right_hemiparesis", "left_hemiparesis", "ataxia_or_imbalance"})
MOTOR_BALANCE_VISUAL_SIGNS = MOTOR_OR_ATAXIA_SIGNS | {"visual_field_loss", "left_spatial_neglect"}
ANY_FOCAL_SIGNS = MOTOR_BALANCE_VISUAL_SIGNS | {"dysarthria"}
NIHSS_SCORED_SIGNS = frozenset({"right_hemiparesis", "left_hemiparesis", "left_spatial_neglect", "visual_field_loss", "dysarthria"})
ETHNICITY_ALLOWED_LANGUAGES = {
    "chinese": {"English", "Mandarin", "English_and_Mandarin"},
    "malay": {"English", "Malay"},
    "indian": {"English", "Tamil"},
}

DEFAULT_PATHWAY_RULE = {"applies_to_nihss_severity": ["mild"], "low_reserve_age": 75, "low_reserve_education_max": 6}
REDRAW_ORDER = ("full", "2.mrs", "2.residual_signs", "3.moca", "4", "6", "7")
DEFAULT_MOCA_BAND = {"mild_vci": (18, 25), "major_vci": (0, 17)}
DEFAULT_MODERATE_MOCA_MAX = 21


def impairment_level(overall_vci: str, moca: int, moderate_moca_max: int = DEFAULT_MODERATE_MOCA_MAX) -> str:
    """The three-level label shown in the profile. A definition of this study: see cognition.impairment_level in the
    evidence bank. It reads the VCI status and the MoCA total and feeds back into no sampling or Gate 1 rule."""
    if overall_vci == "major_vci":
        return "major"
    return "moderate" if moca <= moderate_moca_max else "mild"


RULES = {
    "G1.1": "lesion side vs hemiparesis side, spatial neglect (needs visuospatial >= moderate) and aphasia; "
            "severe left-hemisphere stroke needs some language impairment",
    "G1.2": "VICCCS: overall VCI vs cognitive IADL independence and money/medication hierarchy",
    "G1.3": "MoCA total vs five-domain burden and VCI band",
    "G1.4": "communication bounds (aphasia/language vs repair & follow-up; attention vs follow-up)",
    "G1.5": "age / retirement / function vs RTW readiness",
    "G1.6": "acute inpatient phase excluded",
    "G1.7": "population-mode eligibility (mRS, aphasia, language, MoCA floor, allowed languages)",
    "G1.8": "lifecycle & social support (stroke onset age >= 25, caregiver age, living alone vs assist)",
    "G1.9": "stroke syndrome, mRS descriptors (first-ever mild stroke: mRS <= 3), mRS <= 2 excludes delegated cognitive IADLs, "
            "physical signs and shopping alignment",
    "G1.10": "awareness over_worried requires affective distress (depression or anxiety)",
    "G1.11": "major VCI after a mild index stroke needs a pathway (recurrence, SVD, strategic infarct, low reserve)",
    "G1.12": "cognitive domain severity vs cognitive IADL independence (memory/executive/attention/visuospatial); "
             "mild VCI never has money or medication done by others",
    "G1.13": "verbal_language moderate+ needs a left-hemisphere lesion with aphasia >= mild, follow_up needs_slower_or_repeated "
             "and word-finding/repair not rare",
    "G1.14": "severe attention deficit vs full_session stamina and stable topic maintenance",
    "G1.15": "no mRS 0 in a PSCI profile; first-ever mild index stroke without moderate/dependent physical assistance",
}


def domain_iadl_conflicts(doms: dict, iadl: dict, overall: str | None = None) -> list:
    """G1.12: return human-readable conflicts between cognitive domain severity and the four cognitive IADLs.

    Shared by the sampler (as a rejection rule) and Gate 1, so both apply exactly the same table:
      memory severe          -> none of the four IADLs independent
      memory moderate        -> appointments and medication not independent
      executive severe       -> none of the four IADLs independent
      attention severe       -> none of the four IADLs independent
      visuospatial severe    -> shopping done_by_others
      mild VCI               -> money and medication never done_by_others
    """
    out = []
    indep = [k for k, v in iadl.items() if v == "independent"]
    for dom in ("memory", "executive", "attention"):
        if doms.get(dom) == "severe" and indep:
            out.append(f"{dom} severe with independent {sorted(indep)}")
    if doms.get("memory") == "moderate":
        bad = [k for k in ("appointments", "medication") if iadl.get(k) == "independent"]
        if bad:
            out.append(f"memory moderate with independent {bad}")
    if doms.get("visuospatial") == "severe" and iadl.get("shopping") != "done_by_others":
        out.append(f"visuospatial severe with shopping {iadl.get('shopping')}")
    if overall == "mild_vci":
        bad = [k for k in HIGH_COMPLEXITY_IADLS if iadl.get(k) == "done_by_others"]
        if bad:
            out.append(f"mild VCI with {bad} done_by_others")
    return out


def language_triad_conflicts(arch: str, verbal: str, comm: dict) -> list:
    """G1.13: verbal_language moderate+ is a comprehension-and-expression deficit; the communication fields must agree."""
    out = []
    if LEVEL_RANK.get(verbal, 0) < 2:
        return out
    if arch != "left_hemisphere":
        out.append(f"verbal_language {verbal} with {arch} lesion (non-left lesions are capped at mild)")
    if comm.get("aphasia") == "none":
        out.append(f"verbal_language {verbal} with aphasia none")
    if comm.get("follow_up") == "normal":
        out.append(f"verbal_language {verbal} with normal follow_up")
    if comm.get("word_finding_or_repair") == "rare":
        out.append(f"verbal_language {verbal} with rare word-finding/repair")
    return out


@dataclass
class Violation:
    rule: str
    message: str
    redraw: str


def gate1(profile: dict, eligibility: dict | None = None, moca_band: dict | None = None,
          pathway_rule: dict | None = None):
    """Return a list of Violation; empty list means the profile passes Gate 1."""
    out = []
    band = moca_band or DEFAULT_MOCA_BAND
    rule = pathway_rule or DEFAULT_PATHWAY_RULE
    b1, b2, b3 = profile["1_basic_info"], profile["2_stroke_severity_course"], profile["3_cognition"]
    b4, b5 = profile["4_daily_life_func"], profile["5_emotion_associated"]
    b6, b7 = profile["6_communication"], profile["7_self_perception"]
    arch = b2["hemisphere_archetype"]
    signs = set(b2.get("residual_physical_signs") or [])
    doms = b3["domains"]

    # G1.1 lesion side, strategic site side, paresis side, neglect, aphasia
    site = b2.get("strategic_location", "none")
    if arch == "left_hemisphere" and ("left_hemiparesis" in signs or "left_spatial_neglect" in signs):
        out.append(Violation("G1.1", "left-hemisphere lesion with ipsilateral left sign", "2.residual_signs"))
    if arch == "right_hemisphere" and "right_hemiparesis" in signs:
        out.append(Violation("G1.1", "right-hemisphere lesion with ipsilateral (right) hemiparesis", "2.residual_signs"))
    if site.startswith("left_") and "left_hemiparesis" in signs:
        out.append(Violation("G1.1", f"{site} strategic infarct with ipsilateral left hemiparesis", "2.residual_signs"))
    if site.startswith("right_") and "right_hemiparesis" in signs:
        out.append(Violation("G1.1", f"{site} strategic infarct with ipsilateral right hemiparesis", "2.residual_signs"))
    if "left_spatial_neglect" in signs and arch != "right_hemisphere":
        out.append(Violation("G1.1", f"left_spatial_neglect with {arch} lesion", "2.residual_signs"))
    if "left_spatial_neglect" in signs and LEVEL_RANK[doms["visuospatial"]] < 2:
        out.append(Violation("G1.1", f"left_spatial_neglect with only {doms['visuospatial']} visuospatial impairment "
                                     "(needs moderate or worse)", "2.residual_signs"))
    if arch == "left_hemisphere" and b2["nihss_severity"] == "severe" and doms["verbal_language"] == "none":
        out.append(Violation("G1.1", "severe left-hemisphere stroke without any verbal_language impairment", "full"))
    if site == "left_frontotemporal" and doms["executive"] == "none" and doms["verbal_language"] == "none":
        out.append(Violation("G1.1", "left_frontotemporal strategic infarct without executive or verbal_language impairment", "full"))
    if site == "right_parietal" and doms["visuospatial"] == "none" and doms["attention"] == "none":
        out.append(Violation("G1.1", "right_parietal strategic infarct without visuospatial or attention impairment", "full"))
    if site == "left_thalamus" and doms["executive"] == "none" and doms["attention"] == "none" and doms["memory"] == "none":
        out.append(Violation("G1.1", "left_thalamus strategic infarct without executive, attention or memory impairment", "full"))
    if {"left_hemiparesis", "right_hemiparesis"} <= signs:
        out.append(Violation("G1.1", "bilateral hemiparesis from a single archetype", "2.residual_signs"))
    if b6["aphasia"] != "none" and arch != "left_hemisphere":
        out.append(Violation("G1.1", f"aphasia with {arch} lesion", "6"))
    if b6["aphasia"] != "none" and doms["verbal_language"] == "none":
        out.append(Violation("G1.1", "aphasia without verbal_language impairment", "6"))
    if LEVEL_RANK[b6["aphasia"]] > LEVEL_RANK[doms["verbal_language"]]:
        out.append(Violation("G1.1", f"aphasia ({b6['aphasia']}) exceeds verbal_language ({doms['verbal_language']})", "6"))

    # G1.2 VICCCS overall vs cognitive IADLs + high-complexity IADL hierarchy (money, medication)
    iadl = b4["cognitive_iadls"]
    n_others = sum(v == "done_by_others" for v in iadl.values())
    if b3["overall_vci"] == "mild_vci" and n_others > 1:
        out.append(Violation("G1.2", f"mild VCI with {n_others} cognitive IADLs done by others", "4"))
    if (b3["overall_vci"] == "mild_vci" and b2["mrs_current"] <= 2
            and not (signs & {"left_spatial_neglect", "visual_field_loss"})
            and all(iadl[k] == "independent" for k in HIGH_COMPLEXITY_IADLS)
            and any(iadl[k] == "done_by_others" for k in ("appointments", "shopping"))):
        out.append(Violation("G1.2", "mild VCI (mRS <= 2, no visual/neglect sign) with done_by_others shopping/appointments despite independent money and medication", "4"))
    if b3["overall_vci"] == "major_vci":
        g12_redraw = "full" if b1["caregiver_role"] == "none" else "4"
        if n_others < 1:
            out.append(Violation("G1.2", "major VCI with no cognitive IADL done by others", g12_redraw))
        if any(iadl[k] == "independent" for k in HIGH_COMPLEXITY_IADLS):
            out.append(Violation("G1.2", "major VCI with independent money or medication management", g12_redraw))
        if not any(iadl[k] == "done_by_others" for k in HIGH_COMPLEXITY_IADLS):
            out.append(Violation("G1.2", "major VCI without money or medication done by others", g12_redraw))

    # G1.3 MoCA vs domain burden
    moca = b3["moca_total"]
    lo, hi = band[b3["overall_vci"]]
    if not lo <= moca <= hi:
        out.append(Violation("G1.3", f"MoCA {moca} outside the {b3['overall_vci']} band [{lo}, {hi}]", "3.moca"))
    impaired = [d for d in DOMAINS if doms[d] != "none"]
    if len(impaired) == 1 and doms[impaired[0]] == "mild" and moca <= 21:
        out.append(Violation("G1.3", f"single mild domain but MoCA {moca} <= 21", "3.moca"))
    if sum(LEVEL_RANK[doms[d]] >= 2 for d in DOMAINS) >= 2 and moca >= 25:
        out.append(Violation("G1.3", f">= 2 moderate/severe domains but MoCA {moca} >= 25", "3.moca"))
    if not impaired:
        out.append(Violation("G1.3", "VCI profile with no impaired domain", "full"))

    # G1.4 communication upper & lower bounds
    aph_rank = LEVEL_RANK[b6["aphasia"]]
    att_rank = LEVEL_RANK[doms["attention"]]
    if doms["verbal_language"] == "none" and b6["aphasia"] == "none" and b6["word_finding_or_repair"] == "frequent":
        out.append(Violation("G1.4", "frequent repair with intact language and no aphasia", "6"))
    if b6["aphasia"] == "none" and LEVEL_RANK[doms["verbal_language"]] <= 1 and b6["word_finding_or_repair"] == "frequent":
        out.append(Violation("G1.4", "frequent word-finding repair without aphasia or moderate+ language impairment", "6"))
    if arch == "right_hemisphere" and b6["aphasia"] == "none" and b6["word_finding_or_repair"] == "frequent":
        out.append(Violation("G1.4", "frequent word-finding repair in non-aphasic right-hemisphere stroke", "6"))
    if aph_rank >= 2 and b6["word_finding_or_repair"] == "rare":
        out.append(Violation("G1.4", f"{b6['aphasia']} aphasia with rare word-finding/repair", "6"))
    if aph_rank >= 2 and b6["follow_up"] != "needs_slower_or_repeated":
        out.append(Violation("G1.4", f"{b6['aphasia']} aphasia with normal conversational follow-up", "6"))
    if aph_rank >= 2 and b6["turn_length"] == "long":
        out.append(Violation("G1.4", f"{b6['aphasia']} aphasia with long conversational turns", "6"))
    if (b3["overall_vci"] == "major_vci" or b6["conversational_stamina"] == "tires_quickly") and b6["turn_length"] == "long":
        out.append(Violation("G1.4", "long conversational turns incompatible with major VCI or tires_quickly stamina", "6"))
    if b3["overall_vci"] == "major_vci" and b5["fatigue"] != "none" and b6["conversational_stamina"] == "full_session":
        out.append(Violation("G1.4", "full_session stamina incompatible with comorbid major VCI and fatigue", "6"))
    if att_rank >= 2 and b6["follow_up"] != "needs_slower_or_repeated":
        out.append(Violation("G1.4", f"{doms['attention']} attention deficit with normal conversational follow-up", "6"))

    # G1.5 age / retirement / RTW
    rtw, age = b4["rtw_readiness"], b1["age"]
    if rtw == "retired" and age < 55:
        out.append(Violation("G1.5", f"retired at age {age} (< 55)", "4"))
    if rtw != "retired" and age >= 69:
        out.append(Violation("G1.5", f"age {age} >= re-employment age 69 but not retired", "4"))
    working = rtw in ("ready_or_returned", "ready_with_adjustments")
    if working and (b3["overall_vci"] == "major_vci" or b2["mrs_current"] >= 4
                    or b4["need_assistance_level"] in ("moderate_assist", "dependent_physical")):
        out.append(Violation("G1.5", "work-ready despite major VCI, mRS >= 4 or moderate/dependent physical BADL", "4"))
    if rtw == "ready_or_returned" and (
        b2["mrs_current"] >= 3
        or b4["need_assistance_level"] != "independent"
        or n_others >= 1
        or moca <= 20
        or aph_rank >= 2
        or b6["conversational_stamina"] == "tires_quickly"
        or "left_spatial_neglect" in signs
        or (b2.get("time_since_stroke_months", 12) <= 2 and b2["nihss_severity"] in ("moderate", "severe"))
    ):
        out.append(Violation("G1.5", "unadjusted ready_or_returned despite mRS 3, BADL/IADL dependence, MoCA <= 20, moderate+ aphasia, spatial neglect or early 1-2m moderate/severe stroke", "4"))

    # G1.6 acute excluded
    if b2["phase"] not in ("subacute", "chronic") or b2.get("time_since_stroke_months", 0) < 1:
        out.append(Violation("G1.6", f"phase {b2['phase']} / {b2.get('time_since_stroke_months')} months is acute", "full"))

    # G1.7 eligibility for the population mode
    if eligibility:
        if b2["mrs_current"] > eligibility["max_mrs"]:
            out.append(Violation("G1.7", f"mRS {b2['mrs_current']} > {eligibility['max_mrs']}", "full"))
        if LEVEL_RANK[b6["aphasia"]] > LEVEL_RANK[eligibility["max_aphasia"]]:
            out.append(Violation("G1.7", f"aphasia {b6['aphasia']} exceeds {eligibility['max_aphasia']}", "6"))
        if LEVEL_RANK[doms["verbal_language"]] > LEVEL_RANK[eligibility["max_verbal_language"]]:
            out.append(Violation("G1.7", "verbal_language exceeds eligibility", "full"))
        if moca < eligibility["moca_floor"]:
            out.append(Violation("G1.7", f"MoCA {moca} < floor {eligibility['moca_floor']}", "full"))
        allowed_langs = eligibility.get("allowed_languages")
        if allowed_langs and b1["language"] not in allowed_langs:
            out.append(Violation("G1.7", f"language {b1['language']} not in allowed {allowed_langs}", "full"))

    # G1.8 lifecycle onset age, caregiver age & living-alone support invariant
    min_onset = (eligibility or {}).get("min_onset_age", 25)
    onset_age = b1["age"] - float(b2["time_since_stroke_years"])
    if onset_age < min_onset - 1e-6:
        out.append(Violation("G1.8", f"stroke onset age {onset_age:.1f} < minimum {min_onset}", "full"))
    if age < 55 and b1["caregiver_role"] == "adult_child":
        out.append(Violation("G1.8", f"adult_child caregiver implausible for patient age {age} (< 55)", "full"))
    if age < 55 and b1["education_years"] < 6:
        out.append(Violation("G1.8", f"education_years {b1['education_years']} (< 6) implausible for patient age {age} (< 55)", "full"))
    eth = b1.get("ethnicity")
    if eth in ETHNICITY_ALLOWED_LANGUAGES and b1["language"] not in ETHNICITY_ALLOWED_LANGUAGES[eth]:
        out.append(Violation("G1.8", f"language {b1['language']} implausible for ethnicity {eth}", "full"))
    lives_alone = (not b1["living_with_family"]) and (not b1["living_with_helper"])
    any_iadl_support = any(v != "independent" for v in iadl.values())
    if b1["caregiver_role"] == "none":
        if b2["mrs_current"] >= 3 or b4["need_assistance_level"] != "independent" or n_others >= 1:
            out.append(Violation("G1.8", "no primary caregiver (caregiver_role=none) despite mRS >= 3, physical assist or done_by_others IADL", "full"))
        elif not lives_alone and any_iadl_support:
            out.append(Violation("G1.8", "co-residing household with caregiver_role=none despite IADL reminder support", "full"))
        elif lives_alone and moca <= 20:
            out.append(Violation("G1.8", f"lives alone with caregiver_role=none despite MoCA {moca} <= 20", "full"))
    if lives_alone and (b2["mrs_current"] >= 4 or b4["need_assistance_level"] in ("moderate_assist", "dependent_physical")):
        out.append(Violation("G1.8", "lives alone despite mRS >= 4 or moderate/dependent physical BADL", "4" if b2["mrs_current"] <= 3 else "full"))
    if lives_alone and b3["overall_vci"] == "major_vci" and (
        b2["mrs_current"] >= 3 or b4["need_assistance_level"] != "independent" or moca <= 15
    ):
        out.append(Violation("G1.8", "lives alone with major VCI despite mRS >= 3, physical BADL assist or MoCA <= 15", "full"))

    # G1.9 stroke syndrome (SVD vs NIHSS/subtype, NIHSS 0 bounds, early severe subacute), mRS descriptors, signs & shopping
    mrs = b2["mrs_current"]
    if arch == "subcortical_svd" and b2["subtype"] != "ischaemic":
        out.append(Violation("G1.9", f"subcortical_svd requires ischaemic stroke subtype (got {b2['subtype']})", "full"))
    if arch == "subcortical_svd" and (b2["nihss_severity"] == "severe" or b2["nihss_score"] > 10):
        out.append(Violation("G1.9", f"subcortical_svd incompatible with index NIHSS {b2['nihss_score']} ({b2['nihss_severity']})", "full"))
    if b2["nihss_score"] == 0:
        if b2["subtype"] == "haemorrhagic":
            out.append(Violation("G1.9", "haemorrhagic stroke incompatible with index NIHSS 0", "full"))
        if site != "none":
            out.append(Violation("G1.9", f"strategic infarct ({site}) incompatible with index NIHSS 0", "full"))
        if mrs >= 2 and not (mrs == 2 and arch == "posterior_circulation" and "ataxia_or_imbalance" in signs):
            out.append(Violation("G1.9", f"index NIHSS 0 incompatible with current mRS {mrs}", "full"))
        if (signs & NIHSS_SCORED_SIGNS) or b6["aphasia"] != "none":
            out.append(Violation("G1.9", "index NIHSS 0 incompatible with NIHSS-scored focal signs or aphasia", "full"))
    if b2["nihss_score"] <= 2 and mrs >= 4:
        out.append(Violation("G1.9", f"index NIHSS {b2['nihss_score']} <= 2 incompatible with current mRS {mrs} >= 4", "2.mrs"))
    elif b2["nihss_severity"] == "mild" and b2["recurrence"] == "first_ever" and mrs >= 4:
        out.append(Violation("G1.9", f"first-ever mild stroke (NIHSS {b2['nihss_score']}) incompatible with current mRS {mrs} >= 4",
                             "2.mrs"))
    if b2["nihss_score"] >= 10 and b2["phase"] == "subacute" and mrs <= 1:
        redraw_sub = "full" if b1["caregiver_role"] == "none" else "2.mrs"
        out.append(Violation("G1.9", f"subacute NIHSS {b2['nihss_score']} >= 10 incompatible with mRS {mrs} <= 1", redraw_sub))
    if (moca <= 11 or sum(LEVEL_RANK[doms[d]] >= 3 for d in DOMAINS) >= 2) and mrs <= 2:
        redraw_dem = "full" if b1["caregiver_role"] == "none" else "2.mrs"
        out.append(Violation("G1.9", f"profound cognitive impairment (MoCA {moca}) incompatible with mRS {mrs} <= 2", redraw_dem))
    if "left_spatial_neglect" in signs and mrs <= 1:
        out.append(Violation("G1.9", f"mRS {mrs} <= 1 incompatible with persistent left_spatial_neglect", "2.mrs"))
    if aph_rank >= 2 and mrs <= 1:
        out.append(Violation("G1.9", f"mRS {mrs} <= 1 incompatible with {b6['aphasia']} aphasia", "full"))
    if b2["nihss_severity"] == "severe" and mrs <= 1:
        redraw_sev = "full" if b1["caregiver_role"] == "none" else "2.mrs"
        out.append(Violation("G1.9", f"severe stroke (NIHSS {b2['nihss_score']}) with PSCI incompatible with mRS {mrs} <= 1", redraw_sev))
    if b2["nihss_severity"] == "severe" and mrs <= 2 and (
        b2.get("time_since_stroke_months", 12) <= 2 or (b2["subtype"] == "haemorrhagic" and b2["phase"] == "subacute")
    ):
        redraw_mrs = "full" if b1["caregiver_role"] == "none" else "2.mrs"
        out.append(Violation("G1.9", f"severe subacute ({b2.get('time_since_stroke_months')}m, {b2['subtype']}) stroke incompatible with mRS {mrs} <= 2", redraw_mrs))
    if mrs == 0:
        if signs & ANY_FOCAL_SIGNS:
            out.append(Violation("G1.9", f"mRS 0 despite residual focal signs {sorted(signs & ANY_FOCAL_SIGNS)}", "2.mrs"))
        if (b3["overall_vci"] != "mild_vci" or any(LEVEL_RANK[doms[d]] >= 2 for d in DOMAINS) or moca < 22
                or b6["aphasia"] != "none" or any_iadl_support
                or rtw in ("not_ready", "ready_with_adjustments")
                or any(b5[k] == "marked" for k in ("depression", "anxiety", "fatigue"))):
            out.append(Violation("G1.9", "mRS 0 (asymptomatic) incompatible with moderate+ cognitive/aphasia/mood burden, IADL support or RTW limitation", "2.mrs"))
    if mrs <= 1 and rtw in ("not_ready", "ready_with_adjustments"):
        out.append(Violation("G1.9", f"mRS {mrs} <= 1 despite RTW limitation ({rtw})", "2.mrs"))
    if mrs <= 2 and n_others >= 1:
        rd_iadl = ("4" if b3["overall_vci"] == "mild_vci"
                   else ("full" if (b1["caregiver_role"] == "none" or b2["nihss_score"] == 0) else "2.mrs"))
        out.append(Violation(
            "G1.9",
            f"mRS {mrs} <= 2 (able to look after own affairs without assistance) incompatible with cognitive IADL done_by_others",
            rd_iadl,
        ))
    if mrs == 1 and (
        moca <= 20
        or sum(LEVEL_RANK[doms[d]] >= 2 for d in DOMAINS) >= 2
        or sum(v != "independent" for v in iadl.values()) >= 2
        or any(b5[k] == "marked" for k in ("depression", "anxiety", "fatigue"))
    ):
        out.append(Violation("G1.9", "mRS 1 (carries out all usual duties) incompatible with MoCA <= 20, >= 2 moderate+ domains, >= 2 IADL reminders or marked mood/fatigue", "2.mrs"))
    if mrs == 5 and any(v != "done_by_others" for v in iadl.values()):
        out.append(Violation("G1.9", "mRS 5 (bedridden/constant nursing care) requires all four cognitive IADLs done_by_others", "4"))
    if mrs <= 2 and b4["need_assistance_level"] != "independent":
        out.append(Violation("G1.9", f"mRS {mrs} <= 2 incompatible with physical BADL {b4['need_assistance_level']}", "4"))
    if (mrs >= 3 or b4["need_assistance_level"] in ("moderate_assist", "dependent_physical")) and not (signs & MOTOR_OR_ATAXIA_SIGNS):
        out.append(Violation("G1.9", f"mRS {mrs} / {b4['need_assistance_level']} without motor or ataxia/balance signs", "2.mrs"))
    if mrs >= 4 and iadl["shopping"] != "done_by_others":
        out.append(Violation("G1.9", f"mRS {mrs} >= 4 requires shopping done_by_others (got {iadl['shopping']})", "4"))
    if b4["need_assistance_level"] in ("moderate_assist", "dependent_physical") and iadl["shopping"] == "independent":
        out.append(Violation("G1.9", f"{b4['need_assistance_level']} physical BADL with independent shopping", "4"))

    if mrs == 0:
        out.append(Violation("G1.15", "mRS 0 (no symptoms at all) impossible in a PSCI profile with recorded cognitive impairment",
                             "2.mrs"))
    if (b2["nihss_severity"] == "mild" and b2["recurrence"] == "first_ever"
            and b4["need_assistance_level"] in ("moderate_assist", "dependent_physical")):
        out.append(Violation("G1.15", f"first-ever mild index stroke (NIHSS {b2['nihss_score']}) with "
                                      f"{b4['need_assistance_level']} physical BADL", "4"))

    # G1.12 domain severity vs cognitive IADLs
    for msg in domain_iadl_conflicts(doms, iadl, b3["overall_vci"]):
        out.append(Violation("G1.12", msg, "4"))

    # G1.13 language triad
    for msg in language_triad_conflicts(arch, doms["verbal_language"], b6):
        out.append(Violation("G1.13", msg, "full" if arch != "left_hemisphere" else "6"))

    # G1.14 severe attention vs stamina / topic maintenance
    if doms["attention"] == "severe" and b6["conversational_stamina"] == "full_session":
        out.append(Violation("G1.14", "severe attention deficit with full_session conversational stamina", "6"))
    if doms["attention"] == "severe" and b6["topic_maintenance"] == "stable":
        out.append(Violation("G1.14", "severe attention deficit with stable topic maintenance", "6"))

    # G1.10 over_worried awareness requires depression or anxiety
    if b7["awareness"] == "over_worried" and b5["depression"] == "none" and b5["anxiety"] == "none":
        out.append(Violation("G1.10", "over_worried awareness without depression or anxiety", "7"))

    # G1.11 mild index stroke with major VCI needs a pathway (Pendlebury 2019 risk factors, Weaver 2021 sites)
    if b2.get("strategic_location", "none") != "none" and b2["subtype"] != "ischaemic":
        out.append(Violation("G1.11", f"strategic infarct site on a {b2['subtype']} stroke", "full"))
    if b2["nihss_severity"] in rule["applies_to_nihss_severity"] and b3["overall_vci"] == "major_vci":
        has_path = (b2["recurrence"] == "recurrent" or arch == "subcortical_svd"
                    or b2.get("strategic_location", "none") != "none"
                    or b1["age"] >= rule["low_reserve_age"] or b1["education_years"] <= rule["low_reserve_education_max"])
        if not has_path:
            out.append(Violation("G1.11", "major VCI after a mild stroke without recurrence, SVD, strategic infarct "
                                          "or low reserve", "full"))

    return out


# ------------------------------------------------------------------ Gate 2
def _num(x):
    try:
        return int(round(float(x)))
    except (TypeError, ValueError):
        return None


def load_real_rows(path, columns: dict, sex_coding: dict):
    """Read-only load of visit-1 stroke-survivor rows as anonymous (age, sex, edu, moca) tuples.

    openpyxl is imported lazily so that core sampling has no heavy dependency.
    """
    import openpyxl  # noqa: PLC0415  (lazy by design)

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb.worksheets[0]
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else "" for h in next(it)]
        missing = [c for c in columns.values() if c not in header]
        if missing:
            raise ValueError(f"non-identity check: workbook lacks expected columns {missing}")
        idx = {k: header.index(v) for k, v in columns.items()}
        rows = []
        for r in it:
            if str(_num(r[idx["visit"]])) != "1" or str(r[idx["role"]]).strip() != "SS":
                continue
            sex_raw = _num(r[idx["sex"]])
            rows.append((_num(r[idx["age"]]), sex_coding.get(str(sex_raw)), _num(r[idx["education"]]),
                         _num(r[idx["moca"]])))
        return rows
    finally:
        wb.close()


def too_close(profile: dict, real_rows) -> bool:
    b1, b3 = profile["1_basic_info"], profile["3_cognition"]
    for age, sex, edu, moca in real_rows:
        if sex is None or age is None or sex != b1["sex"] or abs(age - b1["age"]) > 1:
            continue
        if (edu is not None and edu == b1["education_years"]) or (moca is not None and moca == b3["moca_total"]):
            return True
    return False
