"""Stage 2 persona & daily-habit instantiator, strictly decoupled from Stage 1 evidence_bank.yaml.

Takes a validated Stage 1 PSCI profile skeleton (with empty free-text slots) and populates:
  - The 9 FREE_TEXT fields across Blocks 1, 2, 4, 5, 7
  - A top-level ``persona_instantiation`` object (daily_routine_and_habits, anchor_episode,
    habitual_mindset, interpersonal_style, matched_exemplar_ids, consistency_check, notice)

Supports two backends:
  - ``template`` (default): 100% deterministic, offline, skeleton-conditioned composer using
    ``persona_exemplars.yaml``.
  - ``llm``: OpenAI/OpenRouter-compatible Chat Completions call (stdlib ``urllib.request``)
    hydrated with retrieved few-shot exemplars, hard skeleton constraints, and retry-on-violation.

All outputs are audited by ``validate_persona_consistency()`` (Stage 2 Gate P2.1-P2.6).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .exporters import public_profile
from .validators import impairment_level

import yaml

# ------------------------------------------------------------------ Stage 2 hygiene regexes
FORBIDDEN_BUCKET3_SESSION = (
    re.compile(r"\bsession\s*\d+\b", re.I),
    re.compile(r"\blast week'?s session\b", re.I),
    re.compile(r"\bround of introductions\b", re.I),
    re.compile(r"\bSMART\b"),
    re.compile(r"\bSLEEPS\b"),
    re.compile(r"\bAS GOOD AS\b"),
    re.compile(r"\b3Cs\b"),
    re.compile(r"\bfive-sounds\b", re.I),
    re.compile(r"\bhomework\b", re.I),
    re.compile(r"\bhandout\b", re.I),
    re.compile(r"\btherapist explained\b", re.I),
    re.compile(r"\bprogramme slides?\b", re.I),
)

FORBIDDEN_BUCKET4_TODAY = (
    re.compile(r"\bstart of the morning session\b", re.I),
    re.compile(r"\bsecond half of the (?:review |last )?session\b", re.I),
    re.compile(r"\bafter the (?:tea )?break\b", re.I),
    re.compile(r"\bsitting at the screen for\b", re.I),
    re.compile(r"\blast night (?:he|she) had\b", re.I),
)

FORBIDDEN_BUCKET2_NEGATIVE_LIST = (
    re.compile(r"\bhas not thought (?:of|about)\b", re.I),
    re.compile(r"\bhas not tried\b", re.I),
    re.compile(r"\bnever tried\b", re.I),
    re.compile(r"\bwould not occur to (?:him|her) to\b", re.I),
    re.compile(r"\bhave not occurred to (?:him|her)\b", re.I),
)

FORBIDDEN_JARGON_IN_OWN_WORDS = (
    re.compile(r"\bvisuospatial\b", re.I),
    re.compile(r"\bexecutive dysfunction\b", re.I),
    re.compile(r"\banosognosia\b", re.I),
    re.compile(r"\bhemiparesis\b", re.I),
    re.compile(r"\bdysarthria\b", re.I),
    re.compile(r"\bcognitive iadls?\b", re.I),
    re.compile(r"\bboom-and-bust\b", re.I),
    re.compile(r"\bmoca\b", re.I),
    re.compile(r"\bnihss\b", re.I),
)

FORBIDDEN_PARTICIPANT_IDS = re.compile(r"\b(?:YC|EC|XC|AT|CW|EH)\d{3}\b")

FORBIDDEN_SOURCE_NAMES = tuple(
    re.compile(rf"\b{re.escape(name)}\b", re.I)
    for name in (
        "Chia Teck Huat", "Sim Lay Kuan", "Foo Swee Lian", "Quek Kah Hoe",
        "Suresh Menon", "Pang Poh Choo", "Teo Guat Hoon", "Toh Kim Seng",
        "Salmah binte Ahmad", "Kwek Kim Hock", "Hamzah bin Ibrahim", "Ho Ai Ling",
        "Wee Siew Eng", "Ganesan Rajan", "Yap Eng Chuan", "Koh Lay Hoon",
        "Lakshmi Pillai", "Phua Chee Keong", "Ang Lay Peng", "Low Beng Hock",
        "Leonard Rodrigues", "Chan Gek Lan", "Tay Li Ting", "Heng Teck Soon",
        "Mr Chia", "Mrs Sim", "Mrs Foo", "Mr Quek", "Mr Menon", "Mrs Pang",
        "Mrs Teo", "Mdm Teo", "Mr Toh", "Mrs Salmah", "Mr Kwek", "Mr Hamzah",
        "Mrs Ho", "Mrs Wee", "Mr Rajan", "Mr Yap", "Mrs Koh", "Mrs Pillai",
        "Mr Phua", "Mrs Ang", "Mr Low", "Mr Rodrigues", "Mrs Chan", "Mrs Tay", "Mr Heng",
    )
)

ACTIVE_WORK_PATTERNS = (
    re.compile(r"\bat work (?:he|she)\b", re.I),
    re.compile(r"\b(?:his|her) office this month\b", re.I),
    re.compile(r"\b(?:his|her) office until\b", re.I),
    re.compile(r"\bserving at the counter\b", re.I),
    re.compile(r"\bclient visits\b", re.I),
    re.compile(r"\bevening viewings\b", re.I),
)

SOLO_MOBILITY_OR_STOVE_PATTERNS = (
    re.compile(r"\bgoes to the market (?:on|alone)\b", re.I),
    re.compile(r"\bwalks to the coffee shop alone\b", re.I),
    re.compile(r"\bwent out alone\b", re.I),
    re.compile(r"\btakes the bus by (?:himself|herself)\b", re.I),
    re.compile(r"\bstanding at the stove\b", re.I),
    re.compile(r"\bcooks rice and reheats\b", re.I),
)

CO_RESIDENT_CAREGIVER_PATTERNS = (
    re.compile(r"\bhis wife\b", re.I),
    re.compile(r"\bher husband\b", re.I),
    re.compile(r"\bdaughter-in-law\b", re.I),
    re.compile(r"\bdomestic helper\b", re.I),
    re.compile(r"\blive-in helper\b", re.I),
)

INSOMNIA_PATTERNS = (
    re.compile(r"\blies awake\b", re.I),
    re.compile(r"\bwakes at about three or four\b", re.I),
    re.compile(r"\bbroken nights\b", re.I),
    re.compile(r"\bup two or three times\b", re.I),
    re.compile(r"\bsleeping tablets\b", re.I),
)

SEVERE_CRASH_PATTERNS = (
    re.compile(r"\bsleeps until the evening\b", re.I),
    re.compile(r"\bhardly get out of bed\b", re.I),
    re.compile(r"\bexhausted for days\b", re.I),
    re.compile(r"\bhits a wall\b", re.I),
)

STAGE2_NOTICE = (
    "Stage 2 synthetic narrative instantiation from authoring exemplars; "
    "not empirical Tier 1-4 evidence and not real participant data."
)

ROLE_PLAY_BOUNDARY_NOTE = (
    "Role-play boundary: rely only on the habits and coping methods already in use; "
    "do not spontaneously propose new structured rehabilitation strategies unless prompted and guided by the therapist."
)


@dataclass(frozen=True)
class PersonaViolation:
    rule: str
    message: str


def _text_hygiene_errors(text: str, label: str) -> list[PersonaViolation]:
    issues: list[PersonaViolation] = []
    for pat in FORBIDDEN_BUCKET3_SESSION:
        if pat.search(text):
            issues.append(PersonaViolation("P2.2", f"{label}: forbidden session/curriculum reference ({pat.pattern})"))
    for pat in FORBIDDEN_BUCKET4_TODAY:
        if pat.search(text):
            issues.append(PersonaViolation("P2.3", f"{label}: forbidden [Today] transient session framing ({pat.pattern})"))
    for pat in FORBIDDEN_BUCKET2_NEGATIVE_LIST:
        if pat.search(text):
            issues.append(PersonaViolation("P2.4", f"{label}: forbidden negative untried-strategy list ({pat.pattern})"))
    if FORBIDDEN_PARTICIPANT_IDS.search(text):
        issues.append(PersonaViolation("P2.5", f"{label}: forbidden participant ID pattern"))
    for pat in FORBIDDEN_SOURCE_NAMES:
        if pat.search(text):
            issues.append(PersonaViolation("P2.5", f"{label}: forbidden source character name ({pat.pattern})"))
    return issues


class ExemplarBank:
    """Loads and audits persona_exemplars.yaml (Stage 2 authoring exemplar bank)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with self.path.open(encoding="utf-8") as fh:
            self.raw = yaml.safe_load(fh)
        self.meta = self.raw["meta"]
        self.occupations = self.raw["occupations"]
        self.household_roles = self.raw["household_roles"]
        self.interpersonal_styles = self.raw["interpersonal_styles"]
        self.positive_mindsets = self.raw["positive_mindsets"]
        self.exemplars = self.raw["exemplars"]
        problems = self.audit()
        if problems:
            raise ValueError("persona exemplar bank audit failed:\n" + "\n".join(problems))

    def audit(self) -> list[str]:
        problems: list[str] = []
        if self.meta.get("stage") != "stage2_persona":
            problems.append("meta.stage must be 'stage2_persona'")
        for band in ("low", "mid", "high"):
            if not self.occupations.get(band):
                problems.append(f"occupations.{band} is empty")
        seen_ids: set[str] = set()
        for ex in self.exemplars:
            eid = ex.get("id")
            if not eid or eid in seen_ids:
                problems.append(f"duplicate or missing exemplar id: {eid!r}")
            seen_ids.add(str(eid))
            if not ex.get("bucket") or not ex.get("text"):
                problems.append(f"{eid}: missing bucket or text")
            for v in _text_hygiene_errors(str(ex.get("text", "")), f"exemplar:{eid}"):
                problems.append(f"{v.rule} {v.message}")
        for key, item in self.interpersonal_styles.items():
            for v in _text_hygiene_errors(str(item.get("text", "")), f"interpersonal:{key}"):
                problems.append(f"{v.rule} {v.message}")
        for key, item in self.positive_mindsets.items():
            for v in _text_hygiene_errors(str(item.get("text", "")), f"mindset:{key}"):
                problems.append(f"{v.rule} {v.message}")
        return problems


# ------------------------------------------------------------------ Stage 2 validator
def _collect_stage2_texts(profile: dict) -> dict[str, str]:
    b1 = profile.get("1_basic_info", {})
    b2 = profile.get("2_stroke_severity_course", {})
    b4 = profile.get("4_daily_life_func", {})
    b5 = profile.get("5_emotion_associated", {})
    b7 = profile.get("7_self_perception", {})
    pi = profile.get("persona_instantiation", {}) or {}
    texts = {
        "1_basic_info.pre_stroke_work_and_roles": str(b1.get("pre_stroke_work_and_roles", "")),
        "2_stroke_severity_course.residual_physical_problems": str(b2.get("residual_physical_problems", "")),
        "4_daily_life_func.mobility_and_social_change": str(b4.get("mobility_and_social_change", "")),
        "4_daily_life_func.who_helps_and_how": str(b4.get("who_helps_and_how", "")),
        "5_emotion_associated.personality_or_behaviour_change": str(b5.get("personality_or_behaviour_change", "")),
        "7_self_perception.own_words_main_complaint": str(b7.get("own_words_main_complaint", "")),
        "7_self_perception.biggest_worry": str(b7.get("biggest_worry", "")),
        "7_self_perception.rehab_goal": str(b7.get("rehab_goal", "")),
        "7_self_perception.strategies_in_use": str(b7.get("strategies_in_use", "")),
        "persona_instantiation.anchor_episode": str(pi.get("anchor_episode", "")),
        "persona_instantiation.habitual_mindset": str(pi.get("habitual_mindset", "")),
        "persona_instantiation.interpersonal_style": str(pi.get("interpersonal_style", "")),
    }
    habits = pi.get("daily_routine_and_habits") or []
    for idx, item in enumerate(habits):
        texts[f"persona_instantiation.daily_routine_and_habits[{idx}]"] = str(item)
    return texts


def validate_persona_consistency(profile: dict, *, require_trace: bool = False) -> list[PersonaViolation]:
    """Deterministic Stage 2 consistency gate (P2.1 through P2.6)."""
    violations: list[PersonaViolation] = []
    b1 = profile["1_basic_info"]
    b2 = profile["2_stroke_severity_course"]
    b4 = profile["4_daily_life_func"]
    b5 = profile["5_emotion_associated"]
    b6 = profile["6_communication"]
    b7 = profile["7_self_perception"]
    pi = profile.get("persona_instantiation")

    # P2.1 Completeness
    required_slots = (
        ("1_basic_info.pre_stroke_work_and_roles", b1.get("pre_stroke_work_and_roles")),
        ("2_stroke_severity_course.residual_physical_problems", b2.get("residual_physical_problems")),
        ("4_daily_life_func.mobility_and_social_change", b4.get("mobility_and_social_change")),
        ("4_daily_life_func.who_helps_and_how", b4.get("who_helps_and_how")),
        ("7_self_perception.own_words_main_complaint", b7.get("own_words_main_complaint")),
        ("7_self_perception.biggest_worry", b7.get("biggest_worry")),
        ("7_self_perception.rehab_goal", b7.get("rehab_goal")),
        ("7_self_perception.strategies_in_use", b7.get("strategies_in_use")),
    )
    for label, val in required_slots:
        if not isinstance(val, str) or not val.strip():
            violations.append(PersonaViolation("P2.1", f"missing or empty Stage 2 field {label}"))
    if "include ." in str(b2.get("residual_physical_problems", "")):
        violations.append(PersonaViolation("P2.1", "residual_physical_problems contains unmapped empty sign placeholder"))
    if not isinstance(pi, dict):
        violations.append(PersonaViolation("P2.1", "missing persona_instantiation block"))
        return violations
    habits = pi.get("daily_routine_and_habits")
    if not isinstance(habits, list) or not (2 <= len(habits) <= 4) or any(not isinstance(h, str) or not h.strip() for h in habits):
        violations.append(PersonaViolation("P2.1", "persona_instantiation.daily_routine_and_habits must be 2-4 non-empty strings"))
    for key in ("anchor_episode", "habitual_mindset", "interpersonal_style"):
        val = pi.get(key)
        if not isinstance(val, str) or not val.strip():
            violations.append(PersonaViolation("P2.1", f"missing persona_instantiation.{key}"))
    if ((require_trace or "matched_exemplar_ids" in pi)
            and (not isinstance(pi.get("matched_exemplar_ids"), list) or not pi["matched_exemplar_ids"])):
        violations.append(PersonaViolation("P2.1", "persona_instantiation.matched_exemplar_ids must be non-empty"))

    texts = _collect_stage2_texts(profile)
    # P2.2-P2.5 Text hygiene across all Stage 2 strings
    for label, text in texts.items():
        if text:
            violations.extend(_text_hygiene_errors(text, label))

    own_words = texts["7_self_perception.own_words_main_complaint"]
    for pat in FORBIDDEN_JARGON_IN_OWN_WORDS:
        if pat.search(own_words):
            violations.append(PersonaViolation("P2.5", f"clinical jargon in own_words_main_complaint ({pat.pattern})"))

    # P2.6 Cross-block clinical coherence
    all_joined = "\n".join(texts.values())
    habits_joined = "\n".join(str(h) for h in (habits or []))

    if b4["rtw_readiness"] in ("retired", "not_ready"):
        for pat in ACTIVE_WORK_PATTERNS:
            if pat.search(all_joined):
                violations.append(PersonaViolation("P2.6", f"rtw_readiness={b4['rtw_readiness']} conflicts with active work text ({pat.pattern})"))

    if b2["mrs_current"] >= 4 or b4["need_assistance_level"] == "dependent_physical":
        for pat in SOLO_MOBILITY_OR_STOVE_PATTERNS:
            if pat.search(all_joined):
                violations.append(PersonaViolation("P2.6", f"mRS {b2['mrs_current']} conflicts with solo outdoor/stove activity ({pat.pattern})"))
        if re.search(r"\bneighbour downstairs\b|\bcoffee shop\b", pi.get("anchor_episode", ""), re.I):
            violations.append(PersonaViolation("P2.6", f"mRS {b2['mrs_current']} anchor episode implies solo downstairs/outdoor trip"))
    if b2["mrs_current"] == 5 and re.search(r"\bgoing out mainly in a wheelchair\b", all_joined, re.I):
        violations.append(PersonaViolation("P2.6", "mRS 5 (bedbound) conflicts with regular wheelchair outings"))

    if b1["caregiver_role"] == "none" and not b1["living_with_family"] and not b1["living_with_helper"]:
        for pat in CO_RESIDENT_CAREGIVER_PATTERNS:
            if pat.search(all_joined):
                violations.append(PersonaViolation("P2.6", f"living alone with caregiver_role=none conflicts with co-resident mention ({pat.pattern})"))

    if b5["sleep_disturbance"] == "none":
        for pat in INSOMNIA_PATTERNS:
            if pat.search(habits_joined):
                violations.append(PersonaViolation("P2.6", f"sleep_disturbance=none conflicts with insomnia habit ({pat.pattern})"))

    if b5["fatigue"] == "none":
        for pat in SEVERE_CRASH_PATTERNS:
            if pat.search(habits_joined):
                violations.append(PersonaViolation("P2.6", f"fatigue=none conflicts with crash/exhaustion habit ({pat.pattern})"))

    if b6["aphasia"] in ("moderate", "severe") and own_words.strip():
        sentences = [s.strip() for s in re.split(r"[.!?]+", own_words.strip().strip('"')) if s.strip()]
        max_w = 8 if b6["aphasia"] == "severe" else 16
        if any(len(s.split()) > max_w for s in sentences):
            violations.append(PersonaViolation("P2.6", f"aphasia={b6['aphasia']} requires short own-word sentences (<={max_w} words each)"))
    if b6["aphasia"] == "severe" and re.search(r"\bover the phone\b", pi.get("anchor_episode", ""), re.I):
        violations.append(PersonaViolation("P2.6", "severe aphasia conflicts with solo phone conversation anchor"))
    if b2["hemisphere_archetype"] == "left_hemisphere" and re.search(r"\bleft side\b", own_words, re.I):
        violations.append(PersonaViolation("P2.6", "left_hemisphere lesion conflicts with 'left side' complaint"))
    if not b1["living_with_family"] and not b1["living_with_helper"] and b1["caregiver_role"] != "none":
        if not re.search(r"\b(?:visits|calls|drops by)\b", b4.get("who_helps_and_how", ""), re.I):
            violations.append(PersonaViolation("P2.7", "lives alone with non-resident caregiver requires visiting/calling phrasing"))

    # P2.7 Timeline, career-tenure, and pronoun coherence
    months = b2["time_since_stroke_months"]
    onset_age = b1["age"] - float(b2["time_since_stroke_years"])
    if months <= 2 and re.search(r"\bthree months ago\b|\boutpatient therapy ended\b|\bafter progress slowed\b", all_joined, re.I):
        violations.append(PersonaViolation("P2.7", f"subacute {months}m timeline conflicts with chronic phrasing"))
    if onset_age < 42 and re.search(r"\b(?:over|more than) twenty years\b|\bfor decades\b", all_joined, re.I):
        violations.append(PersonaViolation("P2.7", f"onset_age={onset_age:.1f} conflicts with multi-decade career/habit claim"))
    if re.search(r"\b(?:their|themselves)\b", pi.get("habitual_mindset", "") + " " + pi.get("interpersonal_style", "") + " " + b7.get("biggest_worry", "")):
        violations.append(PersonaViolation("P2.7", "singular-they pronoun clash in Stage 2 mindset/style/worry"))
    if b7["awareness"] == "underestimates" and re.search(r"\bdementia\b|\blosing my mind\b|\bcannot do anything\b", b7.get("biggest_worry", ""), re.I):
        violations.append(PersonaViolation("P2.7", "awareness=underestimates conflicts with dementia/catastrophic worry"))
    if re.search(r"financial worry to the domestic helper|burden on the domestic helper", b7.get("biggest_worry", ""), re.I):
        violations.append(PersonaViolation("P2.7", "inappropriate financial/emotional burden phrasing directed at domestic helper"))

    return violations


# ------------------------------------------------------------------ Exemplar retrieval
def _exemplar_compatible(ex: dict, profile: dict) -> bool:
    tags = ex.get("tags") or {}
    b1 = profile["1_basic_info"]
    b2 = profile["2_stroke_severity_course"]
    b3 = profile["3_cognition"]
    b4 = profile["4_daily_life_func"]
    b5 = profile["5_emotion_associated"]
    b7 = profile["7_self_perception"]

    if "mrs_max" in tags and b2["mrs_current"] > tags["mrs_max"]:
        return False
    if "mrs_min" in tags and b2["mrs_current"] < tags["mrs_min"]:
        return False
    if "rtw_in" in tags and b4["rtw_readiness"] not in tags["rtw_in"]:
        return False
    if "vci_in" in tags and b3["overall_vci"] not in tags["vci_in"]:
        return False
    if tags.get("requires_caregiver") and b1["caregiver_role"] == "none":
        return False
    if "sleep_disturbance" in tags and b5["sleep_disturbance"] != tags["sleep_disturbance"]:
        return False
    if "fatigue_in" in tags and b5["fatigue"] not in tags["fatigue_in"]:
        return False
    if "awareness_in" in tags and b7["awareness"] not in tags["awareness_in"]:
        return False
    if "iadl_medication_in" in tags and b4["cognitive_iadls"]["medication"] not in tags["iadl_medication_in"]:
        return False
    if "iadl_money_in" in tags and b4["cognitive_iadls"]["money"] not in tags["iadl_money_in"]:
        return False
    if "iadl_appointments_in" in tags and b4["cognitive_iadls"]["appointments"] not in tags["iadl_appointments_in"]:
        return False
    if tags.get("requires_physical_signs") and b2["residual_physical_signs"] == ["none_significant"]:
        return False
    if "domains_any" in tags:
        if not any(b3["domains"].get(d, "none") != "none" for d in tags["domains_any"]):
            return False
    return True


def _exemplar_score(ex: dict, profile: dict) -> int:
    tags = ex.get("tags") or {}
    score = 1
    b3 = profile["3_cognition"]
    b4 = profile["4_daily_life_func"]
    b5 = profile["5_emotion_associated"]
    b7 = profile["7_self_perception"]
    hints = " ".join(b7.get("salient_bottleneck_hints") or [])

    if "sleep_disturbance" in tags and b5["sleep_disturbance"] == "present":
        score += 3
    if "fatigue_in" in tags and b5["fatigue"] != "none":
        score += 3 if b5["fatigue"] == "marked" else 2
    if "rtw_in" in tags and b4["rtw_readiness"] in ("ready_or_returned", "ready_with_adjustments"):
        score += 3
    if "iadl_medication_in" in tags and "medication" in hints:
        score += 3
    if "iadl_money_in" in tags and "money" in hints:
        score += 3
    if "awareness_in" in tags and b7["awareness"] != "accurate":
        score += 2
    if "domains_any" in tags:
        for d in tags["domains_any"]:
            lvl = b3["domains"].get(d, "none")
            if lvl in ("moderate", "severe"):
                score += 2
            elif lvl == "mild":
                score += 1
    if tags.get("requires_physical_signs"):
        score += 2
    return score


def retrieve_exemplars(profile: dict, bank: ExemplarBank, k: int = 6) -> list[dict]:
    """Select up to k compatible, mechanism-diverse exemplars from persona_exemplars.yaml."""
    compatible = [ex for ex in bank.exemplars if _exemplar_compatible(ex, profile)]
    compatible.sort(key=lambda ex: (-_exemplar_score(ex, profile), ex["id"]))
    chosen: list[dict] = []
    seen_buckets: set[str] = set()
    for ex in compatible:
        if ex["bucket"] not in seen_buckets:
            chosen.append(ex)
            seen_buckets.add(ex["bucket"])
            if len(chosen) >= k:
                return chosen
    for ex in compatible:
        if ex not in chosen:
            chosen.append(ex)
            if len(chosen) >= k:
                break
    return chosen


# ------------------------------------------------------------------ Deterministic Stage 2 composer
def _profile_rng(seed: int, profile_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{profile_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _pronouns(sex: str) -> tuple[str, str, str, str]:
    if sex == "male":
        return ("he", "him", "his", "himself")
    return ("she", "her", "her", "herself")


def _localize_pronouns(text: str, sex: str) -> str:
    subj, obj, poss, refl = _pronouns(sex)
    text = re.sub(r"\bthemselves\b", refl, text)
    text = re.sub(r"\btheir\b", poss, text)
    text = re.sub(r"\bthem\b", obj, text)
    text = re.sub(r"\bthey can\b", f"{subj} can", text)
    text = re.sub(r"\bthey\b", subj, text)
    return text


_IADL_LABELS = {
    "money": "household bills and banking",
    "medication": "daily tablets",
    "appointments": "clinic appointments",
    "shopping": "grocery shopping",
}


def _join_natural(items: list[str]) -> str:
    labels = [_IADL_LABELS.get(k, k.replace("_", " ")) for k in items]
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def _caregiver_phrase(b1: dict, rng: random.Random) -> str:
    role = b1["caregiver_role"]
    sex = b1["sex"]
    _, _, poss, _ = _pronouns(sex)
    if role == "spouse":
        return "his wife" if sex == "male" else "her husband"
    if role == "adult_child":
        return rng.choice((f"{poss} adult daughter", f"{poss} adult son"))
    if role == "other_family":
        return rng.choice((f"{poss} sister", f"{poss} brother", f"{poss} cousin"))
    if role == "domestic_helper":
        return "the domestic helper"
    if b1["living_with_family"]:
        return "family members at home"
    if b1["living_with_helper"]:
        return "the household helper"
    return "no regular caregiver"


def _build_pre_stroke_work(b1: dict, b4: dict, bank: ExemplarBank, rng: random.Random) -> tuple[str, dict]:
    edu = b1["education_years"]
    band = "low" if edu <= 8 else ("mid" if edu <= 13 else "high")
    occ = rng.choice(bank.occupations[band])
    subj, _, poss, _ = _pronouns(b1["sex"])
    if b1["living_with_family"]:
        if b1["married"]:
            role_key = "married_with_family"
        elif b1["caregiver_role"] == "adult_child":
            role_key = None
        else:
            role_key = "unmarried_with_family"
    else:
        role_key = "living_alone"
    if role_key is None:
        hrole = rng.choice((
            f"lived with {poss} adult children and helped look after daily meals and family schedules before the stroke",
            f"shared a flat with {poss} adult child's family and stayed active with errands and grandchildren before the stroke",
        ))
    else:
        hrole = rng.choice(bank.household_roles[role_key]).replace("their spouse", "his wife" if b1["sex"] == "male" else "her husband").replace("their own", f"{poss} own")

    rtw = b4["rtw_readiness"]
    if rtw == "retired":
        status = f"{subj.capitalize()} is now retired."
    elif rtw == "not_ready":
        status = f"{subj.capitalize()} has not returned to paid work since the stroke."
    elif rtw == "ready_with_adjustments":
        status = f"{subj.capitalize()} has returned to work on adjusted duties and pace."
    else:
        status = f"{subj.capitalize()} has returned to regular work."

    article = "an" if occ["title"][0].lower() in "aeiou" else "a"
    text = f"Before the stroke, {subj} worked as {article} {occ['title']} and {occ['detail']}. At home, {subj} {hrole}. {status}"
    return text, occ


def _build_residual_physical(b2: dict, b4: dict) -> str:
    signs = list(b2["residual_physical_signs"])
    mrs = b2["mrs_current"]
    need = b4["need_assistance_level"]

    if signs == ["none_significant"]:
        if mrs == 0:
            return "No noticeable limb weakness, balance trouble, or speech slurring remains."
        return "Walks unaided with no limb paralysis, though overall pace and fine hand dexterity are slower than before."

    phrases = []
    for s in signs:
        if s == "right_hemiparesis":
            phrases.append(
                "right-sided arm and leg weakness that makes heavy lifting or unsteady transfers difficult"
                if mrs >= 3 else "mild weakness and clumsiness in the right hand and leg"
            )
        elif s == "left_hemiparesis":
            phrases.append(
                "left-sided weakness affecting transfers, walking balance, and two-handed tasks"
                if mrs >= 3 else "mild left-hand grip weakness and occasional foot drag when tired"
            )
        elif s in ("ataxia_or_imbalance", "gait_ataxia"):
            phrases.append("unsteady walking balance, especially on uneven ground or turns")
        elif s == "dysarthria":
            phrases.append("mildly slurred speech that becomes clearer when speaking more slowly")
        elif s == "left_spatial_neglect":
            phrases.append("a tendency to overlook objects, doorways, or food on the left side")
        elif s == "visual_field_loss":
            phrases.append("reduced vision to one side, requiring deliberate head turns when moving around")
        else:
            phrases.append(s.replace("_", " "))

    joined = "; ".join(phrases)
    if mrs >= 5:
        mobility = "Mostly bed-to-chair and needs full physical nursing assistance for daily care."
    elif mrs == 4 or need == "dependent_physical":
        mobility = "Uses a wheelchair outside the flat and needs physical assistance with bathing, dressing, and transfers."
    elif mrs == 3:
        mobility = "Walks short distances with a walking stick and needs steadying help for stairs or longer trips."
    else:
        mobility = "Walks independently around the flat and neighbourhood without physical assistance."
    return f"Residual physical difficulties include {joined}. {mobility}"


def _build_who_helps(b1: dict, b4: dict, cg: str) -> str:
    iadl = b4["cognitive_iadls"]
    done = [k for k, v in iadl.items() if v == "done_by_others"]
    rem = [k for k, v in iadl.items() if v == "needs_reminders"]
    need = b4["need_assistance_level"]
    subj, obj, poss, _ = _pronouns(b1["sex"])

    if b1["caregiver_role"] == "none":
        if not b1["living_with_family"] and not b1["living_with_helper"]:
            if rem:
                return (
                    f"Lives alone with no primary caregiver; relies on a wall calendar and mobile phone alarms "
                    f"to stay on top of {_join_natural(rem)}, and manages all other daily tasks independently."
                )
            return "Lives alone with no primary caregiver and manages everyday tasks independently."
        if rem:
            return (
                f"No designated primary caregiver; {cg} occasionally check in with reminders for "
                f"{_join_natural(rem)}, while {subj} handles daily routines independently."
            )
        return f"Lives with {cg} and manages daily self-care and household tasks without regular assistance."

    parts = []
    lives_alone_with_visiting = (not b1["living_with_family"]) and (not b1["living_with_helper"]) and b1["caregiver_role"] != "none"
    if lives_alone_with_visiting:
        parts.append(f"Lives alone in the flat; {cg} visits regularly and calls to check in.")
    if need in ("moderate_assist", "dependent_physical"):
        parts.append(f"{cg.capitalize()} provides daily hands-on help with bathing, dressing, and safe transfers.")
    elif need == "minimal_assist":
        parts.append(f"{cg.capitalize()} helps with heavier chores and keeps an eye on safe mobility.")
    if done:
        parts.append(f"{cg.capitalize()} takes charge of {_join_natural(done)} so nothing is missed or doubled up.")
    if rem:
        parts.append(f"{cg.capitalize()} gives verbal prompts and phone reminders for {_join_natural(rem)}.")
    if not parts:
        parts.append(f"{cg.capitalize()} stays in close touch and checks in on routines, though {subj} handles daily tasks independently.")
    if b1["living_with_helper"] and b1["caregiver_role"] != "domestic_helper":
        parts.append("A domestic helper in the flat handles routine cleaning, laundry, and meal preparation.")
    return " ".join(parts)


def _build_mobility_social(b1: dict, b2: dict, b4: dict, cg: str, rng: random.Random) -> str:
    mrs = b2["mrs_current"]
    signs = set(b2["residual_physical_signs"])
    subj, obj, poss, refl = _pronouns(b1["sex"])
    has_cg = b1["caregiver_role"] != "none"

    if mrs >= 5:
        return (
            f"Remains mostly bedbound in the flat with constant nursing and care support from "
            f"{cg if has_cg else 'caregivers'}, leaving the bedroom only for essential medical transport; "
            f"social contact is limited to brief bedside family visits."
        )
    if mrs == 4:
        return (
            f"Stays mostly inside the flat by the window or television, going out mainly in a wheelchair with "
            f"{cg if has_cg else 'escorted transport'} for clinic appointments; rarely sees former friends or neighbours."
        )
    if mrs == 3:
        if has_cg:
            return (
                f"Goes out to the neighbourhood coffee shop or clinic about twice a week escorted by {cg}; "
                f"stopped attending former standing community activities and avoids journeys with bus transfers."
            )
        return (
            f"Limits outings to short familiar trips near the block and avoids crowded journeys or bus transfers; "
            f"social contact has narrowed to occasional phone calls and visits."
        )
    if "left_spatial_neglect" in signs or "visual_field_loss" in signs:
        return (
            f"Sticks to familiar routes near the flat because crowded crossings and turns on the weaker side feel stressful; "
            f"has cut back on group outings since the stroke."
        )
    if b4["rtw_readiness"] in ("ready_or_returned", "ready_with_adjustments"):
        return rng.choice((
            f"Travels independently along familiar routes to work and clinic visits, but has stepped back from "
            f"long weekend gatherings and sports because recovery takes longer afterwards.",
            f"Commutes along regular work routes without physical help, though {subj} skips noisy evening dinners "
            f"and weekend outings to conserve energy for the working week.",
        ))
    return rng.choice((
        f"Walks around the neighbourhood and visits the nearby coffee shop or park in the morning, "
        f"though {subj} sees old colleagues and friends much less often than before the stroke.",
        f"Manages familiar neighbourhood errands in the morning, but has dropped former weekend clubs "
        f"and rarely replies promptly to messages from old friends.",
        f"Takes short morning walks around the block and attends clinic visits independently, "
        f"but avoids unfamiliar bus transfers and long social gatherings.",
        f"Stays mostly around the neighbourhood estate for simple errands and morning coffee, "
        f"while keeping a quiet distance from former community groups.",
    ))


def _build_daily_habits(b1: dict, b2: dict, b4: dict, b5: dict, b7: dict, cg: str, rng: random.Random) -> list[str]:
    habits: list[str] = []
    subj, obj, poss, _ = _pronouns(b1["sex"])
    mrs = b2["mrs_current"]
    rtw = b4["rtw_readiness"]
    has_cg = b1["caregiver_role"] != "none"

    # Bullet 1: Daytime structure
    if rtw in ("ready_or_returned", "ready_with_adjustments"):
        habits.append(
            f"Weekday routine: starts early in the morning to tackle harder tasks before interruptions build up, "
            f"and keeps evenings quiet at home."
        )
    elif mrs >= 5:
        habits.append(
            f"Usual day: stays mostly in bed or a supportive bedside chair with full care from "
            f"{cg if has_cg else 'caregivers'}, resting frequently between meals and brief family visits."
        )
    elif mrs == 4:
        habits.append(
            f"Usual day: gets up with help from {cg if has_cg else 'regular care'}, spends much of the morning "
            f"seated by the window or television, rests after lunch, and waits for family visits or calls."
        )
    else:
        habits.append(
            rng.choice((
                f"Usual day: wakes early for a quiet breakfast and a short walk downstairs or simple morning chores, "
                f"then spends much of the afternoon watching television or phone videos at home.",
                f"Usual day: keeps mornings for simple flat routines, breakfast, and clinic or neighbourhood errands, "
                f"then stays indoors through the warmer afternoon hours.",
            ))
        )

    # Bullet 2: Energy & pacing (strictly conditional on fatigue)
    if b5["fatigue"] == "marked":
        if rtw in ("ready_or_returned", "ready_with_adjustments"):
            habits.append(
                f"Energy habit: drinks four or five cups of coffee and skips midday breaks to finish faster; "
                f"by mid-afternoon starts re-reading lines, slipping on details, and snapping at small interruptions."
            )
        elif mrs <= 2:
            habits.append(
                f"Energy habit: on mornings that feel decent, gets up early to push through chores in one stretch "
                f"until late morning, then ends up needing long afternoon rest and struggling through the next day."
            )
        else:
            habits.append(
                f"Energy habit: tires quickly after bathing, short assisted walks, or brief conversations and needs "
                f"quiet rest periods between activities."
            )
    elif b5["fatigue"] == "mild":
        habits.append(
            f"Energy habit: sharpest in the morning and noticeably slower after lunch, yet still tends to leave "
            f"demanding phone calls or errands for the afternoon out of pre-stroke habit."
        )
    else:
        habits.append(
            f"Energy habit: keeps a steady daytime pace without sudden afternoon crashes, pacing light tasks across the morning and afternoon."
        )

    # Bullet 3: Sleep & evening routine (strictly conditional on sleep_disturbance)
    if b5["sleep_disturbance"] == "present":
        if b7["awareness"] == "underestimates" and has_cg:
            habits.append(
                f"Sleep and evening habit: dozes in a chair after breakfast and naps in the afternoon, drinks strong "
                f"tea through the evening while watching television past midnight, and wakes at night to pass urine, "
                f"though {subj} tells others sleep is fine."
            )
        elif rtw in ("ready_or_returned", "ready_with_adjustments"):
            habits.append(
                f"Sleep and evening habit: stays up late scrolling messages on the phone, wakes around three or four "
                f"in the morning to check the screen, and relies on an afternoon sofa nap and late coffee to get through."
            )
        else:
            habits.append(
                f"Sleep and evening habit: dozes in front of the television late into the evening, drinks strong tea "
                f"after dinner, wakes in the early hours to make tea or pace briefly, and rises late the next morning."
            )
    else:
        habits.append(
            f"Sleep and evening habit: winds down around half past ten after television or quiet reading and sleeps "
            f"through the night without needing long daytime naps."
        )

    # Optional Bullet 4: Home rehab exercise habit if residual physical signs exist
    signs = b2["residual_physical_signs"]
    months = b2["time_since_stroke_months"]
    if signs != ["none_significant"] and mrs <= 4:
        if signs == ["dysarthria"]:
            habits.append(
                "Speech practice habit: was shown simple slow-pacing and clear-articulation exercises at clinic, "
                "and practises reading aloud briefly a couple of times a week"
                + (f" when prompted by {cg}." if has_cg else ".")
            )
        elif b2["phase"] == "subacute":
            habits.append(
                "Rehab exercise habit: was given a home exercise sheet at hospital discharge and practises "
                "a few times a week between outpatient rehabilitation visits"
                + (f", with {cg} reminding {obj}." if has_cg else ".")
            )
        else:
            habits.append(
                "Rehab exercise habit: was given a home exercise sheet when outpatient therapy ended, but after progress "
                "slowed now practises only once or twice a week"
                + (f" when reminded by {cg}." if has_cg else ".")
            )

    return habits[:4]


def _build_personality_change(b3: dict, b5: dict, b7: dict, cg: str, has_cg: bool) -> str:
    parts = []
    if b5["fatigue"] == "marked" or b3["domains"]["executive"] in ("moderate", "severe"):
        parts.append("Quicker to snap or grow irritable when tired or interrupted mid-task.")
    if b5["depression"] != "none":
        parts.append("More easily discouraged when an everyday task goes wrong and quieter around old friends.")
    if b5["anxiety"] != "none":
        parts.append("More tense about making visible mistakes or having another stroke.")
    if b7["awareness"] == "underestimates" and has_cg:
        parts.append(f"Tends to brush off reminders from {cg} as fussing or exaggeration.")
    return " ".join(parts[:2])


def _choose_lead_mechanism(profile: dict) -> str:
    b2 = profile["2_stroke_severity_course"]
    b3 = profile["3_cognition"]
    b4 = profile["4_daily_life_func"]
    b5 = profile["5_emotion_associated"]
    b6 = profile["6_communication"]
    b7 = profile["7_self_perception"]
    hints = " ".join(b7.get("salient_bottleneck_hints") or [])

    if b4["rtw_readiness"] in ("ready_or_returned", "ready_with_adjustments"):
        return "work_compensation"
    if b6["aphasia"] in ("moderate", "severe"):
        return "aphasia_communication"
    if b4["cognitive_iadls"]["medication"] == "done_by_others" and profile["1_basic_info"]["caregiver_role"] != "none":
        return "medication_takeover"
    if b2["mrs_current"] <= 2 and profile["1_basic_info"]["caregiver_role"] != "none" and (
        "executive" in hints or "attention" in hints or b3["domains"]["executive"] != "none"
    ):
        return "household_cooking"
    if b4["cognitive_iadls"]["money"] in ("done_by_others", "needs_reminders") and profile["1_basic_info"]["caregiver_role"] != "none":
        return "money_and_bills"
    if b2["mrs_current"] <= 3 and ("left_spatial_neglect" in b2["residual_physical_signs"] or b3["domains"]["visuospatial"] != "none"):
        return "mobility_orientation"
    if b5["fatigue"] == "marked":
        return "fatigue_pacing"
    if b5["sleep_disturbance"] == "present":
        return "sleep_routine"
    return "memory_names"


def _build_mechanism_core(profile: dict, cg: str, occ: dict, bank: ExemplarBank, rng: random.Random) -> dict:
    """Build cohesive anchor_episode, own_words_main_complaint, biggest_worry, rehab_goal,
    strategies_in_use, habitual_mindset, and interpersonal_style."""
    b1 = profile["1_basic_info"]
    b2 = profile["2_stroke_severity_course"]
    b3 = profile["3_cognition"]
    b4 = profile["4_daily_life_func"]
    b5 = profile["5_emotion_associated"]
    b6 = profile["6_communication"]
    b7 = profile["7_self_perception"]

    subj, obj, poss, refl = _pronouns(b1["sex"])
    has_cg = b1["caregiver_role"] != "none"
    mech = _choose_lead_mechanism(profile)
    awareness = b7["awareness"]
    short_speech = b6["aphasia"] in ("moderate", "severe") or b6["turn_length"] == "mostly_short"

    if mech == "work_compensation":
        ctx = occ.get("context", "office_admin")
        rec_time = "Earlier this week" if b2["time_since_stroke_months"] <= 1 else "Last month"
        if ctx == "retail_trade":
            anchor = (
                f"{rec_time} at the shop counter {subj} took a telephone order without jotting it down and later "
                f"gave wrong change during a busy afternoon rush, leaving {obj} rattled and worried about being moved off the till."
            )
            strategies = (
                f"Asks regular customers to repeat orders and keeps a pencil tucked in {poss} pocket, though {subj} seldom writes orders down when busy."
            )
            goal = "Handle customer orders and counter change calmly without missing details during busy hours."
        elif ctx == "transport_logistics":
            anchor = (
                f"{rec_time} {subj} missed a last-minute route update sent by phone while checking delivery "
                f"dockets, arriving at the wrong loading bay and staying late to sort out the schedule."
            )
            strategies = (
                f"Checks the morning delivery sheet before starting out and screenshots route notes on {poss} phone, though mid-shift changes still slip past."
            )
            goal = "Track route updates and delivery schedules accurately without missing last-minute changes."
        elif ctx == "technical_hands_on":
            anchor = (
                f"{rec_time} {subj} forgot where rearranged stock fittings were placed and brought the wrong parts "
                f"to a maintenance job after taking verbal instructions in the corridor."
            )
            strategies = (
                f"Carries a small pocket notebook for job numbers and double-checks parts lists before leaving the storeroom, though verbal requests still slip."
            )
            goal = "Follow multi-step job checklists and track stock locations accurately during busy shifts."
        elif ctx == "teaching_service":
            anchor = (
                f"{rec_time} {subj} blanked on a colleague's name during a staff briefing and double-booked a parent "
                f"meeting after agreeing to it in the hallway between classes."
            )
            strategies = (
                f"Prepares lesson notes early in the morning before school starts and keeps fixed dates in a phone calendar, though hallway requests still slip."
            )
            goal = "Keep up with lesson planning and parent follow-ups without bringing work home every evening."
        else:  # office_admin
            anchor = rng.choice((
                f"{rec_time} {subj} missed a follow-up request that a colleague gave verbally in the corridor while "
                f"{subj} was busy checking afternoon figures, leading to a double-booked slot that left {obj} embarrassed "
                f"and staying past seven to re-check every sheet.",
                f"{rec_time} {subj} forgot to log a client call arranged by telephone and missed the scheduled dial-in, "
                f"leaving {obj} mortified even though the manager was understanding.",
            ))
            strategies = (
                f"Writes a morning task list and sticks reminders around the monitor—though the notes have multiplied "
                f"until {subj} barely reads them—and triple-checks figures late into the evening."
            )
            goal = "Keep track of daily requests and finish work accurately without staying late every evening."
        mindset = bank.positive_mindsets["self_reliant_privacy"]["text"]
        worry = (
            f"Worries that colleagues will notice the slips and conclude {subj} can no longer hold the job as {('an' if occ['title'][0].lower() in 'aeiou' else 'a')} {occ['title']}."
        )
        if awareness == "over_worried":
            complaint = (
                "My mind keeps slipping on names and details. I am afraid this is only going to get worse."
                if short_speech else
                "Even when I double-check my work I still miss things in the afternoon, and I worry my memory is getting worse."
            )
        elif awareness == "underestimates":
            complaint = (
                "Mostly okay, just busy afternoons. Sometimes small slips only."
                if short_speech else
                "Work is mostly fine, just a bit slower when everyone asks me for things at once in the afternoon."
            )
        else:
            complaint = (
                "Too many things at once and I lose track. Afternoons are harder."
                if short_speech else
                "When people catch me with verbal requests while I am busy, I forget what they asked and have to spend extra time re-checking everything."
            )

    elif mech == "aphasia_communication":
        rec_time = "Earlier this week" if b2["time_since_stroke_months"] <= 1 else "A few weeks ago"
        anchor = (
            f"{rec_time} {subj} tried to explain a clinic appointment change"
            + (f" to {cg} at the table" if has_cg else " face to face at the clinic counter")
            + f", knew the exact detail in mind, but could not bring up the right words and gave up halfway."
        )
        strategies = (
            f"Pauses to point or use gestures when a word stalls"
            + (f", and often lets {cg} step in to finish the sentence." if has_cg else ", and relies on short familiar phrases.")
        )
        mindset = bank.positive_mindsets["mental_only_habit"]["text"]
        worry = "Worries that speaking slowly makes other people lose patience or treat them as unable to understand."
        goal = "Get through everyday conversations with family without freezing on common words."
        if b6["aphasia"] == "severe":
            if awareness == "underestimates":
                complaint = "Talk slow only. Still okay."
            elif awareness == "over_worried":
                complaint = "Words stuck. Cannot talk. Very scared."
            else:
                complaint = "Know inside. Words cannot come out."
        elif awareness == "underestimates":
            complaint = "Words come slow sometimes. Mostly okay lah."
        elif awareness == "over_worried":
            complaint = "Words stuck. Cannot say what I want. Scared it will stay like this."
        else:
            complaint = "In my head I know the word. Cannot come out fast. Very frustrating."

    elif mech == "medication_takeover":
        rec_time = "Earlier this week" if b2["time_since_stroke_months"] <= 1 else "Some weeks ago"
        family_target = "the family" if b1["caregiver_role"] == "domestic_helper" else cg
        anchor = (
            f"{rec_time} {subj} took morning tablets a second time after forgetting the first dose; since then "
            f"{cg} keeps the pillbox and hands out each dose on time, which still leaves {obj} feeling watched and upset."
        )
        strategies = (
            f"Keeps a wall calendar near the dining table for clinic dates, while relying on {cg} to hand over "
            f"daily tablets and remind about appointments."
        )
        mindset = bank.positive_mindsets["passive_wait_for_family"]["text"] if b3["overall_vci"] == "major_vci" else bank.positive_mindsets["mental_only_habit"]["text"]
        if awareness == "underestimates":
            worry = f"Worries that {family_target} will keep restricting {poss} independence over a minor tablet mix-up."
        else:
            worry = (
                f"Worries about becoming a burden on {family_target} and wonders whether these memory slips mean dementia is setting in."
            )
        goal = (
            "Stay comfortable during family visits and follow familiar daily routines with less confusion."
            if b2["mrs_current"] >= 5 else
            f"Manage daily tablets more reliably without constant reminders or tension with {cg}."
        )
        if awareness == "underestimates":
            complaint = (
                "I remember okay. Family worries too much about the medicine."
                if short_speech else
                "I only missed once or twice, but my family insists on holding the pillbox and makes too much of it."
            )
        elif awareness == "over_worried":
            complaint = (
                "I forgot I already took my pills. I am scared my brain is failing."
                if short_speech else
                "After I took my morning pills twice by mistake, I keep wondering whether I am losing my mind."
            )
        else:
            complaint = (
                "Hard to remember if I took my pills. Easy to mix up."
                if short_speech else
                "I keep forgetting whether I have already taken my morning medicine, and I hate having to depend on reminders for it."
            )

    elif mech == "household_cooking":
        lives_alone = (not b1["living_with_family"]) and (not b1["living_with_helper"])
        rec_time = "Earlier this week" if b2["time_since_stroke_months"] <= 1 else "About a month ago"
        discovered_by = f"the burnt smell caught {poss} attention" if lives_alone else f"{cg} smelt it burning"
        anchor = rng.choice((
            f"{rec_time} {subj} tried to prepare a full meal late in the afternoon while already tired, "
            f"lost track of the steps while chopping, and left a pot on the stove until {discovered_by}; "
            f"{subj} has felt hesitant to try again since.",
            f"{rec_time} {subj} set out to organise weekend marketing and cook two dishes in one stretch, "
            f"forgot two key ingredients at the market, and grew flustered trying to juggle the stove and washing up at the same time.",
        ))
        strategies = (
            f"Sticks to simple breakfast and reheating while {cg} handles marketing and dinner; prefers keeping "
            f"familiar recipes in mind rather than writing steps on paper."
        )
        mindset = bank.positive_mindsets["all_or_nothing"]["text"]
        if awareness == "underestimates":
            worry = f"Worries that {cg} will keep stopping {obj} from using the kitchen over a single late afternoon mishap."
        else:
            worry = f"Worries that the ruined meal proves {subj} can no longer look after the household safely."
        goal = "Put one home-cooked dish back on the family table safely at weekend lunch."
        if awareness == "underestimates":
            complaint = (
                "Just got distracted once. I can still cook fine."
                if short_speech else
                "That stove mishap was just a one-off because I started late; my family treats me as more fragile than I am."
            )
        elif awareness == "over_worried":
            complaint = (
                "I nearly burned the soup. Scared I cannot do anything safely now."
                if short_speech else
                "Ever since the soup nearly boiled dry, I worry that I will cause an accident if I try cooking alone."
            )
        else:
            complaint = (
                "Too many steps at once and I get lost. Easier one thing at a time."
                if short_speech else
                "When a meal has several steps I lose track of what comes next, especially later in the day when I am tired."
            )

    elif mech == "money_and_bills":
        rec_time = "Earlier this week" if b2["time_since_stroke_months"] <= 1 else "A few weeks ago"
        bill_checker = "family members" if b1["caregiver_role"] == "domestic_helper" else cg
        family_target = "the family" if b1["caregiver_role"] == "domestic_helper" else cg
        anchor = (
            f"{rec_time} {subj} misread a household bill total and almost paid the wrong amount; since then "
            f"{bill_checker} {'check' if bill_checker == 'family members' else 'checks'} the statements each week so no payment goes astray."
        )
        strategies = (
            f"Puts paper bills in a tray on the table and asks {bill_checker} to double-check amounts before paying."
        )
        mindset = bank.positive_mindsets["self_reliant_privacy"]["text"]
        if awareness == "underestimates":
            worry = f"Worries that {family_target} will take over household finances unnecessarily over one small misreading."
        else:
            worry = f"Worries about making a costly mistake with savings or becoming a financial worry to {family_target}."
        goal = "Check ordinary household expenses calmly without mixing up figures."
        if awareness == "underestimates":
            complaint = "Numbers are fine, just small print is tiring." if short_speech else "I have handled money all my life; that one bill was just small print and poor light."
        elif awareness == "over_worried":
            complaint = "I keep mixing up numbers. Scared I will lose control of our bills." if short_speech else "Making mistakes on simple bills frightens me—I worry my thinking is going downhill."
        else:
            complaint = "Figures take longer now. Easy to misread when tired." if short_speech else "Checking bills takes much longer than it used to, and I easily misread totals if I rush."

    elif mech == "mobility_orientation":
        months = b2["time_since_stroke_months"]
        when_phrase = "Earlier this month" if months <= 2 else "Three months ago"
        signs_set = set(b2["residual_physical_signs"])
        has_left_side = bool(signs_set & {"left_spatial_neglect", "left_hemiparesis"})
        has_visual = "visual_field_loss" in signs_set
        if b2["mrs_current"] <= 3 and has_cg:
            anchor = (
                f"{when_phrase} {subj} walked back from the nearby coffee shop, took a wrong turning near the "
                f"neighbouring block without a mobile phone, and needed help getting home; since then {cg} prefers "
                f"to accompany {obj} on outings."
            )
            strategies = f"Carries a mobile phone when reminded by {cg}, though {subj} often forgets to check it or leaves it on the table."
            goal = "Walk down to the neighbourhood coffee shop safely and feel steady getting around familiar blocks."
        else:
            side_desc = "on the left side" if has_left_side else ("to one side" if has_visual else "on a tight turn")
            anchor = (
                f"Recently {subj} bumped into a doorway frame {side_desc} while turning in the corridor "
                f"and felt shaken by how easily a stumble could happen."
            )
            strategies = "Moves slowly through familiar rooms and holds onto furniture or rails when turning."
            goal = "Move around the flat more safely without bumping into doorways or losing balance."
        mindset = bank.positive_mindsets["timetable_oriented"]["text"]
        worry = "Worries about falling again or losing the freedom to go downstairs independently."
        if awareness == "underestimates":
            complaint = "Just a small slip only. Family makes too much fuss." if short_speech else "It was just a wrong turn and a small slip; everyone worries far more than they need to."
        elif awareness == "over_worried":
            complaint = "Scared I will get lost or fall again." if short_speech else "I keep worrying I will fall or lose my way again if I step out on my own."
        else:
            if has_left_side:
                complaint = "Easy to lose direction or miss the left side." if short_speech else "I sometimes overlook things on my left side and feel unsure on turns outside the flat."
            elif has_visual:
                complaint = "Miss things to one side. Hard to judge turns." if short_speech else "I sometimes miss steps or doorways to one side of my vision and feel uneasy on crowded crossings."
            else:
                complaint = "Easy to lose direction on unfamiliar turns." if short_speech else "I lose my bearings easily on unfamiliar turns and have to pause to work out the layout."

    elif mech == "fatigue_pacing":
        anchor = (
            f"Two weeks ago {subj} pushed through a busy morning of errands and chores without stopping, then felt "
            f"dizzy and drained for the next two days and had to cancel plans."
        )
        strategies = (
            f"Tries to finish everything early while energy feels decent and drinks extra coffee or tea to keep going."
        )
        mindset = bank.positive_mindsets["rest_as_laziness"]["text"]
        worry = "Worries that stamina will never return to pre-stroke levels and that needing rest looks lazy."
        goal = "Get through ordinary daily routines without crashing for days afterwards."
        if awareness == "underestimates":
            complaint = "Just tired after busy mornings. Still can push through." if short_speech else "Everyone gets tired when they work hard; I just need to push through and get things done."
        elif awareness == "over_worried":
            complaint = "No energy left. Scared I will never get better." if short_speech else "Being wiped out for days after one busy morning makes me afraid my body will never recover."
        else:
            complaint = "Energy drops fast. Push too hard then cannot move next day." if short_speech else "If I push through a good morning I pay for it for the next two days, and it is hard to know when to stop."

    elif mech == "sleep_routine":
        anchor = (
            f"Last week {subj} woke around four in the morning unable to fall back asleep, turned on the lights to "
            f"make tea, and felt groggy and slow for the rest of the day."
        )
        strategies = "Takes daytime naps to make up for broken nights and drinks strong tea or coffee to stay alert."
        mindset = bank.positive_mindsets["timetable_oriented"]["text"]
        worry = "Wonders why daytime drowsiness never clears and whether sleeping tablets will be needed."
        goal = "Sleep through the night more steadily and feel clearer in the daytime."
        if awareness == "underestimates":
            complaint = "Sleep is okay, just sleepy in daytime." if short_speech else "I go to bed early enough, so I do not know why I feel so sleepy all day."
        elif awareness == "over_worried":
            complaint = "Cannot sleep well. Brain feels foggy every day." if short_speech else "Night after night of broken sleep leaves my head foggy, and I worry it is harming my recovery."
        else:
            complaint = "Wake up at night, then whole day feel groggy." if short_speech else "My nights are broken and I end up napping in the afternoon, which leaves me foggy the next day."

    else:  # memory_names
        rec_time = "Earlier this week" if b2["time_since_stroke_months"] <= 1 else "Two weeks ago"
        if b2["mrs_current"] >= 4:
            anchor = (
                f"{rec_time} a familiar relative visited the flat, and {subj} blanked on the visitor's name "
                f"throughout the visit, only recalling it later that evening."
                if has_cg else
                f"{rec_time} {subj} blanked on the name of a regular nurse during a home call and felt frustrated "
                f"when the name only came back an hour later."
            )
        else:
            anchor = rng.choice((
                f"{rec_time} {subj} ran into a familiar neighbour downstairs, blanked on the person's name, and "
                f"talked around it politely; the name only came back an hour later at home.",
                f"{rec_time} {subj} misplaced keys and reading glasses twice in one afternoon, searching the flat "
                f"for half an hour before finding them tucked inside a kitchen cupboard.",
            ))
        strategies = (
            f"Repeats important errands quietly to {refl} or relies on a wall calendar"
            + (f" and reminders from {cg}." if has_cg else " and phone notes.")
        )
        mindset = bank.positive_mindsets["mental_only_habit"]["text"]
        worry = "Wonders whether forgetting familiar names and errands will keep getting worse."
        goal = "Remember familiar names and daily errands without feeling embarrassed in front of others."
        if awareness == "underestimates":
            complaint = "Just normal ageing lah. Everyone forgets names." if short_speech else "Forgetting a few names happens to everyone at my age; it is not really a big issue."
        elif awareness == "over_worried":
            complaint = "Keep forgetting names. Scared it is dementia." if short_speech else "Blanking on names I have known for years scares me—I keep wondering if this is dementia starting."
        else:
            complaint = "Names slip away fast. Come back only later." if short_speech else "Recent details and familiar names slip away right when I need them, even though they often come back later."

    # Interpersonal style calibrated to cognitive/communication profile
    if b3["overall_vci"] == "major_vci" or b6["turn_length"] == "mostly_short":
        style_key = "general_ok_concrete_honest"
    elif b5["anxiety"] != "none" or awareness == "over_worried":
        style_key = "guarded_self_conscious"
    elif b1["education_years"] >= 14:
        style_key = "polite_softening"
    else:
        style_key = "plain_practical"

    onset_age = b1["age"] - float(b2["time_since_stroke_years"])
    mindset_out = _localize_pronouns(mindset, b1["sex"])
    if onset_age < 42:
        mindset_out = mindset_out.replace("for decades", "for years")
    return {
        "anchor_episode": anchor,
        "own_words_main_complaint": complaint,
        "biggest_worry": _localize_pronouns(worry, b1["sex"]),
        "rehab_goal": goal,
        "strategies_in_use": strategies,
        "habitual_mindset": mindset_out,
        "interpersonal_style": _localize_pronouns(bank.interpersonal_styles[style_key]["text"], b1["sex"]),
    }


def build_llm_prompt(profile: dict, bank: ExemplarBank, k: int = 5) -> dict:
    """Build a skeleton-constrained few-shot LLM prompt packet from persona_exemplars.yaml."""
    profile = public_profile(profile)
    exemplars = retrieve_exemplars(profile, bank, k=k)
    b1 = profile["1_basic_info"]
    b2 = profile["2_stroke_severity_course"]
    b3 = profile["3_cognition"]
    b4 = profile["4_daily_life_func"]
    b5 = profile["5_emotion_associated"]
    b6 = profile["6_communication"]
    b7 = profile["7_self_perception"]

    hard_constraints = [
        f"Demographics: age {b1['age']}, {b1['sex']}, ethnicity {b1['ethnicity']}, education {b1['education_years']} years, married={b1['married']}, living_with_family={b1['living_with_family']}, living_with_helper={b1['living_with_helper']}, caregiver_role={b1['caregiver_role']}.",
        f"Stroke: {b2['subtype']} ({b2['recurrence']}), {b2['phase']} ({b2['time_since_stroke_months']} months), index NIHSS {b2['nihss_score']}, current mRS {b2['mrs_current']}, lesion {b2['hemisphere_archetype']}, signs={b2['residual_physical_signs']}.",
        f"Cognition: {impairment_level(b3['overall_vci'], b3['moca_total'])} cognitive impairment, MoCA {b3['moca_total']}, domains={b3['domains']}, trajectory={b3['trajectory']}.",
        f"Daily-life function: BADL={b4['need_assistance_level']}, cognitive_iadls={b4['cognitive_iadls']}, rtw_readiness={b4['rtw_readiness']}.",
        f"Mood & symptoms: depression={b5['depression']}, anxiety={b5['anxiety']}, fatigue={b5['fatigue']}, sleep_disturbance={b5['sleep_disturbance']}.",
        f"Communication: aphasia={b6['aphasia']}, word_finding={b6['word_finding_or_repair']}, follow_up={b6['follow_up']}, stamina={b6['conversational_stamina']}, turn_length={b6['turn_length']}.",
        f"Self-perception: awareness={b7['awareness']}, salient_bottleneck_hints={b7['salient_bottleneck_hints']}.",
    ]
    if b4["rtw_readiness"] in ("retired", "not_ready"):
        hard_constraints.append("HARD RULE: Patient is NOT currently in paid work; do not describe active office/shop work duties.")
    if b2["mrs_current"] >= 4:
        hard_constraints.append("HARD RULE: mRS >= 4; do not describe solo outdoor mobility, bus travel, or standing stove cooking.")
    if b1["caregiver_role"] == "none" and not b1["living_with_family"] and not b1["living_with_helper"]:
        hard_constraints.append("HARD RULE: Lives alone with caregiver_role=none; do not invent a spouse, adult child at home, or domestic helper.")
    if b5["sleep_disturbance"] == "none":
        hard_constraints.append("HARD RULE: sleep_disturbance=none; do not describe insomnia, broken nights, or sleeping tablets.")
    if b5["fatigue"] == "none":
        hard_constraints.append("HARD RULE: fatigue=none; do not describe daytime crashes or multi-day exhaustion.")
    if b6["aphasia"] in ("moderate", "severe"):
        hard_constraints.append("HARD RULE: Moderate/severe aphasia; keep every sentence in own_words_main_complaint <= 16 words.")

    system = (
        "You instantiate realistic, understated Singapore-English everyday habits and personal background "
        "for a synthetic post-stroke cognitive impairment (PSCI) patient skeleton.\n"
        "Strict rules:\n"
        "1. Obey EVERY hard clinical constraint from the Stage 1 skeleton.\n"
        "2. Write plain, concrete everyday prose (no clinical jargon such as visuospatial, executive dysfunction, "
        "anosognosia, hemiparesis, dysarthria, MoCA, NIHSS, cognitive IADL, or boom-and-bust in own_words_main_complaint).\n"
        "3. Every worry or allusion must be backed by the concrete anchor_episode (zero dangling references).\n"
        "4. Express fixed habits positively in habitual_mindset; NEVER list untried rehabilitation strategies "
        "(forbid phrases like 'has not thought of', 'has not tried', 'never tried').\n"
        "5. STRICTLY EXCLUDE programme/session progress (Session 1, SMART, SLEEPS, AS GOOD AS, 3Cs, homework, handouts) "
        "and transient [Today] session-timing states ('start of the morning session', 'after the break').\n"
        "6. Return ONLY a valid JSON object with keys: pre_stroke_work_and_roles, residual_physical_problems, "
        "mobility_and_social_change, who_helps_and_how, personality_or_behaviour_change, own_words_main_complaint, "
        "biggest_worry, rehab_goal, strategies_in_use, daily_routine_and_habits (list of 2-4 strings), "
        "anchor_episode, habitual_mindset, interpersonal_style."
    )
    exemplar_lines = "\n".join(f"- {ex['text']}" for ex in exemplars)
    user = (
        f"Profile ID: {profile['id']}\n\n"
        "Hard Stage 1 Skeleton Constraints:\n"
        + "\n".join(f"- {c}" for c in hard_constraints)
        + "\n\nStyle & Behavioral Mechanism Exemplars (adapt style and realism; do not copy verbatim or invent conflicting facts):\n"
        + exemplar_lines
        + "\n\nReturn JSON only."
    )
    return {
        "profile_id": profile["id"],
        "system": system,
        "user": user,
        "hard_constraints": hard_constraints,
    }


def _apply_payload(out: dict, payload: dict, backend_label: str, exemplar_ids: list[str]) -> dict:
    out["1_basic_info"]["pre_stroke_work_and_roles"] = str(payload["pre_stroke_work_and_roles"]).strip()
    out["2_stroke_severity_course"]["residual_physical_problems"] = str(payload["residual_physical_problems"]).strip()
    out["4_daily_life_func"]["mobility_and_social_change"] = str(payload["mobility_and_social_change"]).strip()
    out["4_daily_life_func"]["who_helps_and_how"] = str(payload["who_helps_and_how"]).strip()
    out["5_emotion_associated"]["personality_or_behaviour_change"] = str(payload.get("personality_or_behaviour_change", "")).strip()
    out["7_self_perception"]["own_words_main_complaint"] = str(payload["own_words_main_complaint"]).strip()
    out["7_self_perception"]["biggest_worry"] = str(payload["biggest_worry"]).strip()
    out["7_self_perception"]["rehab_goal"] = str(payload["rehab_goal"]).strip()
    out["7_self_perception"]["strategies_in_use"] = str(payload["strategies_in_use"]).strip()
    out["persona_instantiation"] = {
        "stage": "stage2_persona",
        "backend": backend_label,
        "daily_routine_and_habits": [str(x).strip() for x in payload["daily_routine_and_habits"]],
        "anchor_episode": str(payload["anchor_episode"]).strip(),
        "habitual_mindset": str(payload["habitual_mindset"]).strip(),
        "interpersonal_style": str(payload["interpersonal_style"]).strip(),
        "matched_exemplar_ids": list(exemplar_ids),
        "consistency_check": "pending",
        "notice": STAGE2_NOTICE,
    }
    return out


def _call_llm_json(prompt: dict, llm_cfg: dict, feedback: str = "") -> dict:
    api_key_env = llm_cfg.get("api_key_env", "OPENROUTER_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"LLM backend requires environment variable {api_key_env}")
    api_base = llm_cfg.get("api_base", "https://openrouter.ai/api/v1").rstrip("/")
    model = llm_cfg.get("model") or "openai/gpt-4o-mini"
    user_msg = prompt["user"] if not feedback else f"{prompt['user']}\n\nPrevious attempt failed validation:\n{feedback}\nFix every violation and return JSON only."
    body = json.dumps({
        "model": model,
        "temperature": float(llm_cfg.get("temperature", 0.4)),
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": user_msg},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{api_base}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=int(llm_cfg.get("timeout", 60))) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc
    content = data["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
    return json.loads(content)


def instantiate_profile(
    profile: dict,
    bank: ExemplarBank,
    seed: int = 20261205,
    backend: str = "template",
    llm_cfg: dict | None = None,
    *, include_audit: bool = False,
) -> dict:
    """Instantiate Stage 2 persona & daily habits for one Stage 1 profile without mutating input."""
    out = copy.deepcopy(profile) if include_audit else public_profile(profile)
    exemplars = retrieve_exemplars(out, bank, k=5)
    exemplar_ids = [ex["id"] for ex in exemplars] or [bank.exemplars[0]["id"]]

    if backend == "template":
        rng = _profile_rng(seed, str(out.get("id", "SYN-0001")))
        b1, b2, b3, b4, b5, b7 = (
            out["1_basic_info"], out["2_stroke_severity_course"], out["3_cognition"],
            out["4_daily_life_func"], out["5_emotion_associated"], out["7_self_perception"],
        )
        cg = _caregiver_phrase(b1, rng)
        has_cg = b1["caregiver_role"] != "none"
        work_text, occ = _build_pre_stroke_work(b1, b4, bank, rng)
        core = _build_mechanism_core(out, cg, occ, bank, rng)
        payload = {
            "pre_stroke_work_and_roles": work_text,
            "residual_physical_problems": _build_residual_physical(b2, b4),
            "mobility_and_social_change": _build_mobility_social(b1, b2, b4, cg, rng),
            "who_helps_and_how": _build_who_helps(b1, b4, cg),
            "personality_or_behaviour_change": _build_personality_change(b3, b5, b7, cg, has_cg),
            "own_words_main_complaint": core["own_words_main_complaint"],
            "biggest_worry": core["biggest_worry"],
            "rehab_goal": core["rehab_goal"],
            "strategies_in_use": core["strategies_in_use"],
            "daily_routine_and_habits": _build_daily_habits(b1, b2, b4, b5, b7, cg, rng),
            "anchor_episode": core["anchor_episode"],
            "habitual_mindset": core["habitual_mindset"],
            "interpersonal_style": core["interpersonal_style"],
        }
        _apply_payload(out, payload, "template", exemplar_ids)
        violations = validate_persona_consistency(out, require_trace=True)
        if violations:
            msg = "; ".join(f"{v.rule}: {v.message}" for v in violations)
            raise ValueError(f"Stage 2 template consistency failed for {out.get('id')}: {msg}")
        out["persona_instantiation"]["consistency_check"] = "pass"
        return out if include_audit else public_profile(out)

    if backend == "llm":
        cfg = dict(llm_cfg or {})
        max_retries = int(cfg.get("max_retries", 3))
        prompt = build_llm_prompt(out, bank, k=5)
        feedback = ""
        last_violations: list[PersonaViolation] = []
        for _ in range(max_retries):
            payload = _call_llm_json(prompt, cfg, feedback=feedback)
            candidate = copy.deepcopy(out)
            _apply_payload(candidate, payload, f"llm:{cfg.get('model', 'default')}", exemplar_ids)
            last_violations = validate_persona_consistency(candidate, require_trace=True)
            if not last_violations:
                candidate["persona_instantiation"]["consistency_check"] = "pass"
                return candidate if include_audit else public_profile(candidate)
            feedback = "\n".join(f"- {v.rule}: {v.message}" for v in last_violations)
        msg = "; ".join(f"{v.rule}: {v.message}" for v in last_violations)
        raise ValueError(f"Stage 2 LLM consistency failed after {max_retries} attempts for {out.get('id')}: {msg}")

    raise ValueError(f"unknown persona backend: {backend!r} (choose 'template' or 'llm')")


def instantiate_batch(
    profiles: list[dict],
    bank: ExemplarBank,
    seed: int = 20261205,
    backend: str = "template",
    llm_cfg: dict | None = None,
    *, include_audit: bool = False,
) -> list[dict]:
    """Instantiate Stage 2 personas for a list of Stage 1 profiles."""
    return [instantiate_profile(p, bank, seed=seed, backend=backend, llm_cfg=llm_cfg, include_audit=include_audit)
            for p in profiles]


def write_prompt_packets(directory: str | Path, profiles: list[dict], bank: ExemplarBank) -> list[Path]:
    """Export hydrated LLM few-shot instantiation prompt packets (JSON + Markdown) per profile."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for p in profiles:
        packet = build_llm_prompt(p, bank, k=5)
        pid = str(p["id"]).lower().replace("-", "_")
        md_path = out_dir / f"{pid}_prompt.md"
        md_text = (
            f"# Stage 2 Persona Instantiation Prompt — {p['id']}\n\n"
            f"## System Prompt\n\n{packet['system']}\n\n"
            f"## User Prompt\n\n{packet['user']}\n"
        )
        md_path.write_text(md_text, encoding="utf-8")
        json_path = out_dir / f"{pid}_prompt.json"
        json_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.extend([md_path, json_path])
    return written
