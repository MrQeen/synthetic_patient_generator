"""Translate the public, role-visible fields of a saved synthetic profile."""
from __future__ import annotations

import json
from pathlib import Path
from . import scale_templates

SECTION_KEYS = ("1_basic_info", "2_stroke_severity_course", "3_cognition", "4_daily_life_func",
                "5_emotion_associated", "6_communication", "7_self_perception")
MISSING = object()


class UnresolvedValueError(ValueError):
    pass


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_path(root, path, default=None):
    value = root
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def put_path(root, path, value):
    parts = path.split(".")
    for part in parts[:-1]:
        root = root.setdefault(part, {})
    root[parts[-1]] = value


def humanize_key(key):
    text = key.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def case_content(profile, routing):
    """Select the field paths shared by the public schema and input case."""
    if not isinstance(profile, dict) or not all(isinstance(profile.get(k), dict) for k in SECTION_KEYS):
        raise ValueError("Expected a synthetic profile with seven JSON object sections.")
    out = {k: {} for k in SECTION_KEYS}
    if isinstance(profile.get("id"), str):
        out["id"] = profile["id"]
    for path, rule in routing["fields"].items():
        value = get_path(profile, path, MISSING)
        if value is MISSING:
            continue
        # Select the value at the named clinical field, never an arbitrary subtree.
        if rule["form"] == "dictionary_list":
            if value is not None and (not isinstance(value, list) or not all(isinstance(x, str) for x in value)):
                raise ValueError(f"{path} must be a list of category strings.")
            if isinstance(value, list):
                value = list(value)
        elif value is not None and not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"{path} must contain a scalar value.")
        put_path(out, path, value)
    return out


class ProfileTranslator:
    def __init__(self, routing, dictionary, *, allow_unresolved=False):
        self.routing = routing
        self.dictionary = dictionary
        self.allow_unresolved = allow_unresolved
        self.unresolved = set()

    def resolve(self, path, value):
        if not value or value in self.dictionary.get("sentinels", {}).get(path, []):
            return value
        entry = self.dictionary["entries"].get(path, {}).get(value)
        if entry:
            return entry["phrase"]
        if self.allow_unresolved:
            self.unresolved.add(path)
            return f"{humanize_key(path.rsplit('.', 1)[-1])} recorded as {value.replace('_', ' ')}."
        raise UnresolvedValueError(f"No dictionary phrase for {path} = {value!r}. Add a phrase or use --allow-unresolved.")

    def translate(self, profile):
        self.unresolved.clear()
        result = case_content(profile, self.routing)
        for path, rule in self.routing["fields"].items():
            value = get_path(result, path, MISSING)
            if value is MISSING or value is None:
                continue
            form = rule["form"]
            if form == "dictionary":
                if not isinstance(value, str):
                    raise ValueError(f"{path} must be a category string.")
                val = self.resolve(path, value)
            elif form == "dictionary_list":
                val = [self.resolve(path, item) for item in value]
            elif form == "nihss_at_onset":
                val = scale_templates.nihss_at_onset(value, get_path(profile, "2_stroke_severity_course.nihss_severity"))
            elif form in ("mrs_current", "moca_screening"):
                val = scale_templates.TEMPLATES[form](value)
            else:
                continue
            put_path(result, path, val)
        return result
