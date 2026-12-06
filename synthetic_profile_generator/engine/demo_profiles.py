"""Combine fictional role-play options into the seven blocks expected by the prompt renderer.

The option lists exercise the renderer. The ordering and counts have no population interpretation.
The module uses the Python standard library and reads no files.
"""
from __future__ import annotations

from itertools import product
from random import Random


# Each list describes a single aspect of a role, never an individual.
_AGES = (48, 57, 66, 75)
_HOUSEHOLDS = ("spouse", "other_family")
_SETTINGS = ("executive", "attention", "memory", "verbal_language", "visuospatial")
_COURSES = (("subacute", 4), ("chronic", 18))
_MOTOR_SIGNS = (
    ("left_hemisphere", "right_hemiparesis"),
    ("right_hemisphere", "left_hemiparesis"),
    ("posterior_circulation", "ataxia_or_imbalance"),
)


def _profile(index: int, choice: tuple) -> dict:
    overall, age, sex, education, caregiver, domain, course, motor, tired, risk = choice
    phase, months = course
    side, sign = motor
    more_support = overall == "major"
    domains = {key: "none" for key in _SETTINGS}
    domains[domain] = "moderate" if more_support else "mild"
    if more_support:
        # Give the role a second everyday difficulty to explore in conversation.
        domains["attention" if domain != "attention" else "memory"] = "mild"

    iadls = {item: "independent" for item in ("money", "medication", "appointments", "shopping")}
    iadls["appointments"] = "needs_reminders"
    if more_support:
        iadls["money"] = "done_by_others"
        iadls["medication"] = "needs_reminders"

    return {
        "id": f"SYN-{index:04d}",
        "1_basic_info": {
            "age": age,
            "sex": sex,
            "ethnicity": "other_or_unspecified",
            "education_years": education,
            "language": "English",
            "married": caregiver == "spouse",
            "living_with_family": True,
            "living_with_helper": False,
            "caregiver_role": caregiver,
            "hypertension": risk == "hypertension",
            "hyperlipidaemia": risk == "hyperlipidaemia",
            "diabetes": risk == "diabetes",
            "pre_stroke_work_and_roles": "",
        },
        "2_stroke_severity_course": {
            "subtype": "ischaemic",
            "recurrence": "first_ever",
            "time_since_stroke_months": months,
            "time_since_stroke_years": round(months / 12, 2),
            "phase": phase,
            "hemisphere_archetype": side,
            "strategic_location": "none",
            "nihss_score": 8 if more_support else 3,
            "nihss_severity": "moderate" if more_support else "mild",
            "mrs_current": 3 if more_support else 2,
            "residual_physical_signs": [sign],
            "residual_physical_problems": "",
        },
        "3_cognition": {
            "overall_vci": overall + "_vci",
            "domains": domains,
            "trajectory": "stable",
            "moca_total": 17 if more_support else 24,
        },
        "4_daily_life_func": {
            "need_assistance_level": "moderate_assist" if more_support else "independent",
            "cognitive_iadls": iadls,
            "rtw_readiness": "retired" if age >= 66 else ("not_ready" if more_support else "ready_with_adjustments"),
            "mobility_and_social_change": "",
            "who_helps_and_how": "",
        },
        "5_emotion_associated": {
            "depression": "none",
            "anxiety": "none",
            "fatigue": "mild" if tired else "none",
            "sleep_disturbance": "none",
            "personality_or_behaviour_change": "",
        },
        "6_communication": {
            "aphasia": "none",
            "word_finding_or_repair": "occasional" if domain == "verbal_language" else "rare",
            "follow_up": "needs_slower_or_repeated" if more_support else "normal",
            "topic_maintenance": "occasional_drift" if domain == "attention" else "stable",
            "conversational_stamina": "tires_second_half" if tired else "full_session",
            "turn_length": "mostly_short" if tired else "mixed",
        },
        "7_self_perception": {
            "awareness": "accurate",
            "own_words_main_complaint": "",
            "biggest_worry": "",
            "rehab_goal": "",
            "strategies_in_use": "",
        },
    }


def generate_profiles(n: int, seed: int, overall: str | None = None) -> list[dict]:
    """Return n fictional profiles in reproducible order, optionally restricted to mild or major VCI.

    Combinations are visited once per shuffled cycle. Requesting more than a cycle repeats
    clinical combinations with new case IDs. No frequency is fitted to patient data.
    """
    if type(n) is not int or n < 0:
        raise ValueError("n must be a non-negative integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if overall not in (None, "mild", "major"):
        raise ValueError("overall must be 'mild', 'major', or None")
    if not n:
        return []
    severities = (overall,) if overall is not None else ("mild", "major")
    choices = list(product(severities, _AGES, ("female", "male"), (10, 14), _HOUSEHOLDS,
                           _SETTINGS, _COURSES, _MOTOR_SIGNS, (False, True),
                           ("none", "hypertension", "hyperlipidaemia", "diabetes")))
    rng = Random(seed)
    profiles = []
    while len(profiles) < n:
        rng.shuffle(choices)
        for choice in choices[:n - len(profiles)]:
            profiles.append(_profile(len(profiles) + 1, choice))
    return profiles
