"""Validate and apply per-case narrative patches without changing the source profile."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from . import renderer
from .translator import SECTION_KEYS, get_path, load_json, put_path


MODES = ("check", "draft")
# Only the personal narratives are subject to the language restrictions.
CODE = re.compile(r"\b[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b")
FORBIDDEN = re.compile(
    r"\b(?:NIHSS|mRS|MoCA|SDMT|DASS(?:-21)?|VCI|IADLs?|SMART|3Cs|SUAVE|SLEEPS|AS GOOD AS)\b"
    r"|(?i:\b(?:dementia|infarct|ischaemi[ca]|haemorrhag(?:ic|e)|hemiparesis|ataxia|dysarthria|"
    r"aphasi[ac]|visuospatial|subcortical|lacunar|cortical|parietal|frontotemporal|thalamus|"
    r"posterior circulation|Rankin|Montreal|executive function|care team|SYN-\d+|0\.\d+|"
    r"session\s*\d+|today's session|last week's session|homework|handout)\b)"
)
FIRST_PERSON = re.compile(r"\b(?:I|my|mine|me|myself|we|our|ours|us)\b", re.I)
PLACEHOLDER = re.compile(r"(?:n/?a|none|null|unknown|tbd|not (?:given|specified|provided|applicable)|[-.]+)\.?", re.I)


def slot_paths(routing: dict) -> list[str]:
    paths = [k for k, v in routing["fields"].items() if "narrative_section" in v]
    if len(paths) != 9 or len({k.split(".")[-1] for k in paths}) != 9:
        raise ValueError("Expected nine distinct registered narrative slots")
    return paths


def missing(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def read_patches(path: Path | None, paths: list[str]) -> dict:
    if path is None:
        return {}
    doc = load_json(path)
    if not isinstance(doc, dict) or not isinstance(doc.get("profiles"), list):
        raise ValueError("Expected a narrative patch document with a profiles list")
    result = {}
    for item in doc["profiles"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError("Every patch requires a case id")
        pid, patch = item["id"], item.get("patch")
        if pid in result:
            raise ValueError(f"Duplicate patch id: {pid}")
        if not isinstance(patch, dict) or set(patch).difference(paths):
            raise ValueError(f"{pid}: only the nine narrative keys may be patched")
        result[pid] = item
    return result


def basis_hash(profile: dict, routing: dict, *, extended=False) -> str:
    # IDs can recur across sampling batches. Bind exported patches to structured inputs.
    basis = {key: get_path(profile, key) for key, rule in routing["fields"].items() if "narrative_section" not in rule}
    if extended:
        # Some input versions bind the patch to extra structured fields.
        # Include them in the comparison only. They are never exported.
        def visit(section, prefix):
            for name, value in section.items():
                path = f"{prefix}.{name}"
                if isinstance(value, dict):
                    visit(value, path)
                elif path not in routing["fields"]:
                    basis.setdefault(path, value)
        for section in SECTION_KEYS:
            visit(profile[section], section)
    return hashlib.sha256(json.dumps(basis, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def problems(profile: dict, key: str, text, *, allow_first_person=False) -> list[str]:
    if missing(text):
        return ["missing"]
    if not isinstance(text, str):
        return ["expected_string"]
    issues = []
    if any(c in text for c in "\r\n\t\x00") or len(text.splitlines()) != 1:
        issues.append("not_single_line")
    if PLACEHOLDER.fullmatch(text.strip()):
        issues.append("placeholder")
    if CODE.search(text) or FORBIDDEN.search(text):
        issues.append("code_or_restricted_term")
    if not allow_first_person and key.endswith(".own_words_main_complaint") and FIRST_PERSON.search(text):
        issues.append("use_third_person")
    # Narrow high-confidence contradictions only. This is not clinical adjudication.
    if get_path(profile, "1_basic_info.married") is False and re.search(
            r"\b(?:her|his|their) (?:husband|wife|spouse)\b", text, re.I):
        issues.append("spouse_conflict")
    if get_path(profile, "1_basic_info.living_with_helper") is False and re.search(
            r"\b(?:a|the|her|his|their) live[- ]in (?:domestic )?(?:helper|maid)\b", text, re.I):
        issues.append("helper_conflict")
    if get_path(profile, "4_daily_life_func.need_assistance_level") == "dependent_physical" and re.search(
            r"\b(?:he|she) (?:walks|goes out|goes shopping) (?:alone|unaided|independently|on (?:his|her) own)\b",
            text, re.I):
        issues.append("mobility_conflict")
    return issues


def prepare(profile: dict, routing: dict, patch: dict | None, *, allow_first_person=False) -> tuple[dict, dict]:
    """Apply supplied text first. Never let generated output replace a populated slot."""
    result = copy.deepcopy(profile)
    paths = slot_paths(routing)
    digest = basis_hash(profile, routing)
    report = {"id": profile["id"], "basis_sha256": digest, "missing_before": [], "from_patch": [],
              "issues": []}
    if (patch and patch.get("basis_sha256", digest) != digest
            and patch["basis_sha256"] != basis_hash(profile, routing, extended=True)):
        raise ValueError(f"{profile['id']}: patch belongs to a different structured profile")
    for key in paths:
        previous = get_path(result, key)
        if missing(previous):
            report["missing_before"].append(key)
        supplied = patch["patch"].get(key) if patch else None
        if not missing(supplied):
            if missing(previous):
                put_path(result, key, supplied)
                report["from_patch"].append(key)
            elif previous != supplied:
                report["issues"].append(f"{key}:would_overwrite")
        val = get_path(result, key)
        if not missing(val):
            reasons = problems(result, key, val, allow_first_person=allow_first_person)
            report["issues"].extend(f"{key}:{reason}" for reason in reasons)
    report["missing_after"] = [k for k in paths if missing(get_path(result, k))]
    report["issues"].extend(f"{k}:missing" for k in report["missing_after"])
    return result, report


def verify_rendered(profile, translated, section3, routing) -> list[str]:
    """Check the actual Section 3 text and audience before publishing any case."""
    issues = []
    sections = {s["id"]: s for s in section3["sections"]}
    if list(sections) != renderer.SECTION_ORDER or len(section3["sections"]) != len(renderer.SECTION_ORDER):
        issues.append("section_order")
    for sid, section in sections.items():
        if section["audience"] != ("shared" if sid in renderer.SHARED else "patient_only"):
            issues.append(f"{sid}:wrong_audience")
        if any(CODE.search(item["text"]) or CODE.search(item["label"]) for item in section["items"]):
            issues.append(f"{sid}:untranslated_code")
    for key in slot_paths(routing):
        value = get_path(profile, key)
        if missing(value):
            continue
        if get_path(translated, key) != value:
            issues.append(f"{key}:changed")
        rule = routing["fields"][key]
        lines = [(sid, item["text"]) for sid, s in sections.items()
                 for item in s["items"] if item["label"] == rule["label"]]
        if lines != [(rule["narrative_section"], renderer.sentence(value))]:
            issues.append(f"{key}:not_rendered_once")
        if rule["narrative_section"] in renderer.PRIVATE and any(
                item["text"] == renderer.sentence(value) for sid in renderer.SHARED
                for item in sections.get(sid, {}).get("items", [])):
            issues.append(f"{key}:private_text_shared")
    return issues
