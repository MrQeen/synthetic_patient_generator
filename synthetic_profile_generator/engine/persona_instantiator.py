"""Create everyday narratives locally for a synthetic seven-section profile."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import yaml

from copy import deepcopy


class ExemplarBank:
    """Read the fictional role, routine and scene templates used by the renderer."""

    def __init__(self, path: str | Path):
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.occupations = data["occupations"]
        self.activities = data["activities"]
        self.styles = data["conversation_styles"]
        self.scenes = data["domain_scenes"]
        if not all([self.occupations, self.activities, self.styles]):
            raise ValueError("Role, activity and conversation-style lists must be nonempty.")
        for domain in ("attention", "memory", "executive", "visuospatial", "verbal_language"):
            options = self.scenes.get(domain, [])
            if not options or any(not all(row.get(k) for k in ("complaint", "episode", "goal", "habit"))
                                  for row in options):
                raise ValueError(f"Incomplete scene templates for {domain}")


def _pick_scene(domains, bank, rng):
    severity = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}
    weights = {key: severity.get(domains.get(key), 0) for key in bank.scenes}
    greatest = max(weights.values())
    selected = rng.choice([key for key in weights if weights[key] == greatest])
    return rng.choice(bank.scenes[selected])


def instantiate_profile(profile: dict, bank: ExemplarBank, seed: int = 42) -> dict:
    """Return a copy with everyday details selected from the profile and supplied seed."""
    out = deepcopy(profile)
    bits = hashlib.sha256(f"{seed}|{out['id']}".encode()).digest()
    rng = random.Random(int.from_bytes(bits, "big"))
    basic = out["1_basic_info"]
    stroke = out["2_stroke_severity_course"]
    cognitive = out["3_cognition"]
    daily = out["4_daily_life_func"]
    emotion = out["5_emotion_associated"]
    communication = out["6_communication"]
    view = out["7_self_perception"]
    scene = _pick_scene(cognitive["domains"], bank, rng)
    basic["pre_stroke_work_and_roles"] = "Before the stroke, I " + rng.choice(bank.occupations) + "."
    signs = {
        "right_hemiparesis": "weakness on the right side",
        "left_hemiparesis": "weakness on the left side",
        "ataxia_or_imbalance": "difficulty with balance",
        "left_spatial_neglect": "difficulty noticing things on the left",
        "visual_field_loss": "a gap in the field of vision",
        "dysarthria": "less clear speech",
    }
    details = [signs[i] for i in stroke["residual_physical_signs"] if i in signs]
    stroke["residual_physical_problems"] = (
        "Everyday physical difficulties include " + ", ".join(details) + "."
        if details else "No prominent physical signs are described."
    )
    daily["who_helps_and_how"] = {
        "spouse": "My spouse is the person I usually ask for help.",
        "adult_child": "An adult child is the person I usually ask for help.",
        "other_family": "A family member helps with the parts I find difficult.",
        "domestic_helper": "A helper is available for daily tasks.",
        "none": "There is no regular caregiver.",
    }[basic["caregiver_role"]]
    mobility = int(stroke["mrs_current"])
    if mobility >= 5:
        daily["mobility_and_social_change"] = "Most of my day is spent in bed. Short conversations are part of my routine."
    elif mobility >= 4:
        daily["mobility_and_social_change"] = "I need help getting around and usually spend time with people at home."
    elif mobility == 3:
        daily["mobility_and_social_change"] = "I can walk, and I rely on some help with everyday activities."
    else:
        daily["mobility_and_social_change"] = "I move around independently and have kept some familiar social routines."
    emotion["personality_or_behaviour_change"] = {
        "none": "No specific change in everyday manner is described.",
        "mild": "I sometimes shorten activities when I start to tire.",
        "marked": "I leave pauses between activities because I tire easily.",
    }[emotion["fatigue"]]
    view["own_words_main_complaint"] = scene["complaint"]
    view["biggest_worry"] = "I worry about having the same difficulty again."
    view["rehab_goal"] = "I would like to " + scene["goal"] + "."
    view["strategies_in_use"] = scene["habit"]
    activity = rng.choice(bank.activities)
    if mobility >= 4:
        activity = rng.choice(["listening to music", "listening to a short story"])
    routines = ["I enjoy " + activity + ".", scene["habit"]]
    if emotion["fatigue"] != "none":
        routines.append("I make time for a short rest between activities.")
    aphasia = communication["aphasia"]
    out["persona_instantiation"] = {
        "daily_routine_and_habits": routines,
        "anchor_episode": scene["episode"],
        "habitual_mindset": "I like having time to try familiar things.",
        "interpersonal_style": ("Uses short replies and appreciates extra response time."
                                if aphasia in ("moderate", "severe") else rng.choice(bank.styles)),
    }
    return out


def instantiate_batch(profiles: list[dict], bank: ExemplarBank, seed: int = 42) -> list[dict]:
    return [instantiate_profile(profile, bank, seed) for profile in profiles]
