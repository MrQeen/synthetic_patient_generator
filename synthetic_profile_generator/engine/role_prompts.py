"""Render English patient and therapist role prompts from a synthetic seven-block profile."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import prompt_scales
from .validators import impairment_level

ASSETS = Path(__file__).resolve().parents[1] / "prompt_assets"
DEFAULT_SCENARIO = "check_in_general"
VERSION = "2.0.0"
ROLES = ("patient", "therapist")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def scenario_names():
    return sorted(p.stem for p in (ASSETS / "scenarios").glob("*.json"))


def _one_line(text):
    return " ".join(str(text).split())


def _sentence(text):
    t = _one_line(text)
    return t if not t or t[-1] in ".!?" else t + "."


def _get(profile, path, *, optional=False):
    node = profile
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            if optional:
                return ""
            raise ValueError(f"missing profile field {path}")
        node = node[part]
    return node


def _instance_id(case):
    if (not isinstance(case, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", case)
            or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9]", case, re.I)):
        raise ValueError(f"invalid synthetic profile id {case!r}")
    return case.lower().replace("-", "_")


def _names(profile):
    b = profile["1_basic_info"]
    name = _one_line(b.get("name") or "")
    preferred = _one_line(b.get("preferred_name") or "") or name
    ref = preferred or "the patient"
    return {
        "name": name, "preferred": preferred, "patient_ref": ref, "Patient_ref": ref[:1].upper() + ref[1:],
        "patient_possessive": ref + ("'" if preferred and ref.endswith("s") else "'s"),
        "vocative": ", " + preferred if preferred else "",
    }


@dataclass
class PromptAssets:
    dictionary: dict
    layout: dict
    scenario: dict
    templates: dict[str, str]

    @classmethod
    def load(cls, scenario=DEFAULT_SCENARIO):
        if scenario not in scenario_names():
            raise ValueError(f"unknown scenario {scenario!r}. Available: {', '.join(scenario_names())}")
        return cls(_json(ASSETS / "clinical_sp_dictionary.json"), _json(ASSETS / "profile_layout.json"),
                   _json(ASSETS / "scenarios" / (scenario + ".json")),
                   {role: (ASSETS / f"{role}_template.txt").read_text(encoding="utf-8") for role in ROLES})

    def phrase(self, path, value):
        """An unknown code is a schema error. No guessing or dictionary updates at runtime."""
        if isinstance(value, str):
            if value in self.dictionary["sentinels"].get(path, ()):
                return ""
            entry = self.dictionary["entries"].get(path, {}).get(value)
            if entry and isinstance(entry.get("phrase"), str) and entry["phrase"].strip():
                return entry["phrase"]
        raise ValueError(f"no dictionary phrase for {path} = {value!r} in clinical_sp_dictionary.json")

    def _item(self, item, profile, names):
        fmt, paths = item["format"], item["fields"]
        vals = [_get(profile, p, optional=fmt in ("text", "empty_own_view") or
                     p in ("1_basic_info.name", "1_basic_info.preferred_name")) for p in paths]
        first = vals[0]
        label = item["label"]
        if fmt == "dictionary":
            body = self.phrase(paths[0], first)
        elif fmt == "dictionary_list":
            if not isinstance(first, list):
                raise ValueError(f"{paths[0]} must be a list")
            body = "; ".join(t.rstrip(".") for code in first if (t := self.phrase(paths[0], code)))
        elif fmt == "identity":
            name, pref = names["name"] or names["preferred"], names["preferred"]
            if pref:
                label = "Name"
                body = name + (f", addressed as {pref}" if pref != name else "") + f" (case {first})"
            else:
                body = f"Case {first} (personal name not assigned)"
        elif fmt == "age_sex":
            body = f"{first} years old, {vals[1]}"
        elif fmt == "title":
            body = first.replace("_", " ").capitalize()
        elif fmt == "education":
            body = f"{first} years of formal education"
        elif fmt == "language":
            body = first.replace("_", " ") + "; the conversation is in English"
        elif fmt == "household":
            married, family, helper = vals
            living = {(True, True): "lives with family and a live-in domestic helper",
                      (True, False): "lives with family, no live-in domestic helper",
                      (False, True): "lives with a live-in domestic helper, not with family",
                      (False, False): "lives alone"}[family, helper]
            body = ("Married" if married else "Not married") + "; " + living
        elif fmt == "comorbidities":
            conditions = ("high blood pressure (hypertension)", "high blood cholesterol or lipids (hyperlipidaemia)", "diabetes")
            active = "; ".join(c for c, present in zip(conditions, vals) if present is True)
            body = active[:1].upper() + active[1:] if active else "No hypertension, hyperlipidaemia or diabetes recorded"
        elif fmt == "elapsed":
            body = "The stroke happened " + prompt_scales.time_since_stroke(*vals)
        elif fmt == "nihss_at_onset":
            body = prompt_scales.nihss_at_onset(*vals)
        elif fmt == "mrs_current":
            body = prompt_scales.mrs_current(first)
        elif fmt == "moca_screening":
            body = prompt_scales.moca_screening(first)
        elif fmt == "text":
            body = first or ""
        elif fmt == "empty_own_view":
            body = ("" if any(vals) else "None are pre-set in this profile; answer from the everyday facts in "
                    "Sections 3.4 and 3.5 and do not invent complicated past events")
        else:
            raise ValueError(f"unknown format {fmt!r} in profile_layout.json")
        return f"- {label}: {_sentence(body)}" if body else ""

    def render(self, profile):
        if not isinstance(profile, dict):
            raise ValueError("expected a single generator profile object")
        _instance_id(profile.get("id"))
        for s in self.layout["sections"]:
            if not isinstance(profile.get(s["block"]), dict):
                raise ValueError(f"{profile['id']}: missing profile block {s['block']}")
        cognition = profile["3_cognition"]
        if "impairment_level" not in cognition and {"overall_vci", "moca_total"} <= set(cognition):
            # Profiles saved before the three-level label was added.
            level = impairment_level(cognition["overall_vci"], cognition["moca_total"])
            profile = {**profile, "3_cognition": {**cognition, "impairment_level": level}}
        names = _names(profile)
        sc = self.scenario

        def fill(text):
            return text.format_map(names)

        def bullets(values):
            return "\n".join("- " + _sentence(fill(t)) for t in values)

        patient, therapist = sc["patient"], sc["therapist"]
        shared = {k: fill(v) for k, v in sc["shared"].items()}
        common = fill("Sections 3.1 to 3.3 are the project and clinical team's assessment record of {patient_ref}. "
                      "{Patient_ref} has not seen this record, and the scale scores in it have not been explained "
                      "item by item to {patient_ref}.")
        private = fill("Sections 3.4 to 3.7 describe {patient_possessive} everyday life, associated problems, own "
                       "view and way of talking; they are given only to you.")
        parts = {"patient": ["# 3 Patient profile", "", common + " " + private],
                 "therapist": ["# 3 Patient profile", "", common]}
        for section in self.layout["sections"]:
            lines = [line for item in section["items"] if (line := self._item(item, profile, names))]
            audience = section["audience"]
            for role in {"shared": ROLES, "patient_only": ("patient",)}[audience]:
                other = "therapist" if role == "patient" else "patient"
                who = f"also given to the {other}" if audience == "shared" else "given only to you"
                parts[role].extend(["", f"## {section['id']} {section['title']} ({who})", *lines])

        pref = names["preferred"]
        supplied = {**names, **shared}
        p_args = dict(patient_identity=f"You play {pref}, the patient described below." if pref else
                      "You play the patient described below. No personal name is given in this profile; never use the case number as a name.",
                      situation=bullets(patient["situation"]), today=fill(patient["today"]), ending=fill(patient["ending"]),
                      activity_rules="\n\n[Activity rules]\n" + bullets(patient["rules"]) if patient.get("rules") else "")
        t_args = {k: bullets(therapist[k]) for k in ("objectives", "reference_materials", "suggested_progression",
                                                      "when_to_finish", "activity_guidance")}
        t_args.update(therapist_identity=_sentence(fill(sc["therapist_identity"])),
                      participant_identity=f"{pref} is one of your participants." if pref else
                      "The patient described in Section 3 is one of your participants; no personal name is recorded, so do not use the case number as a name.",
                      opening_utterance=_one_line(fill(therapist["opening_utterance"])))
        return {role: self.templates[role].format(**supplied, **args, profile_section="\n".join(parts[role]))
                for role, args in (("patient", p_args), ("therapist", t_args))}


def check_dictionary():
    """Compare every code to the generator's declared vocabulary, including list-valued physical signs."""
    from .dag_sampler import FIELD_VALUES, NUMERIC_FIELDS
    from .validators import ANY_FOCAL_SIGNS

    assets = PromptAssets.load()
    fields = {**FIELD_VALUES, "2_stroke_severity_course.residual_physical_signs": ANY_FOCAL_SIGNS | {"none_significant"}}
    items = [it for s in assets.layout["sections"] for it in s["items"]]
    mapped = {p for it in items for p in it["fields"]} | set(assets.layout["hidden_fields"])
    paths = {it["fields"][0] for it in items if it["format"] in ("dictionary", "dictionary_list")}
    entries, sentinels = assets.dictionary["entries"], assets.dictionary["sentinels"]
    if unmapped := ((set(fields) | NUMERIC_FIELDS) - mapped):
        raise ValueError(f"unmapped generator fields: {sorted(unmapped)}")
    if set(entries) != paths or not set(sentinels) <= paths:
        raise ValueError("dictionary fields disagree with profile_layout.json")
    count = 0
    for path in sorted(paths):
        omitted = set(sentinels.get(path, ()))
        if (set(entries[path]) | omitted) != fields[path] or set(entries[path]) & omitted:
            raise ValueError(f"dictionary vocabulary disagrees with generator for {path}")
        for value in entries[path]:
            assets.phrase(path, value)
            count += 1
    return len(paths), count


def write_role_prompts(directory, profiles, scenario=DEFAULT_SCENARIO):
    """Export one cohort/scenario. Identical reruns are safe. Never merge or overwrite different cohorts."""
    root = Path(directory).resolve()
    if any(p.casefold() == "patient_simulator" for p in root.parts):
        raise ValueError("refusing to write inside patient_simulator/")
    if not profiles:
        raise ValueError("no synthetic profiles to render")
    assets = PromptAssets.load(scenario)
    entries, files = [], {}
    for profile in profiles:
        if not isinstance(profile, dict):
            raise ValueError("expected a generator profile object")
        iid = _instance_id(profile.get("id"))
        if f"{iid}/patient.txt" in files:
            raise ValueError(f"duplicate profile id {iid}. Use a single generator batch per export.")
        texts = assets.render(profile)
        for role, text in texts.items():
            files[f"{iid}/{role}.txt"] = text.encode("utf-8")
        entries.append({"id": iid, "profile_id": profile["id"], "scenario_id": assets.scenario["id"],
                        **{k: assets.scenario[k] for k in ("category", "mode", "max_rounds")},
                        **{r + "_sha256": _digest(files[f"{iid}/{r}.txt"]) for r in ROLES}})
    manifest = {"version": f"synthetic-role-prompts/{VERSION}",
                "instances": sorted(entries, key=lambda e: e["id"])}
    files["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Check every destination first. Unrelated files may coexist, and a run interrupted
    # before writing its manifest can resume without replacing any existing data.
    pending = []
    upgrade_manifest = False
    for rel, data in files.items():
        dst = root / rel
        if dst.exists():
            if not dst.is_file() or dst.read_bytes() != data:
                if rel == "manifest.json" and dst.is_file() and _same_legacy_manifest(dst, manifest):
                    upgrade_manifest = True
                    continue
                raise ValueError(f"existing file differs: {dst}. Choose a fresh output directory.")
        else:
            pending.append((dst, data))
    for dst, data in pending:
        dst.parent.mkdir(exist_ok=True, parents=True)
        with dst.open("xb") as fh:
            fh.write(data)
    if upgrade_manifest:
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as fh:
            temp = Path(fh.name)
        try:
            temp.write_bytes(files["manifest.json"])
            temp.replace(root / "manifest.json")
        finally:
            temp.unlink(missing_ok=True)
    return manifest


def _same_legacy_manifest(path, fresh):
    """Only upgrade an unextended v1 manifest that describes the exact same cases and prompt bytes."""
    try:
        old = _json(path)
        if set(old) != {"version", "instances", "dictionary_version", "dictionary_sha256", "scenario_sha256"}:
            return False
        if old["version"] != "synthetic-role-prompts/1.0.0":
            return False
        converted = []
        for original in old["instances"]:
            e = dict(original)
            e["profile_id"] = e.pop("source_profile_id")
            e.pop("profile_content_sha256")
            converted.append(e)
        return converted == fresh["instances"]
    except (ValueError, TypeError, KeyError):
        return False
