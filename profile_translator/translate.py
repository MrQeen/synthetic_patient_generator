"""Translate saved seven-section synthetic profiles into English research role prompts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core import renderer
from core.linter import lint_phrase
from core.translator import ProfileTranslator, SECTION_KEYS, load_json

SPEC = Path(__file__).resolve().parent / "spec"


def collect_profiles(inputs):
    profiles = []
    for raw in inputs:
        path = Path(raw)
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        for file in files:
            doc = load_json(file)
            if isinstance(doc, dict) and all(key in doc for key in SECTION_KEYS):
                batch = [doc]
            elif isinstance(doc, list):
                batch = doc
            elif isinstance(doc, dict) and isinstance(doc.get("profiles"), list):
                batch = doc["profiles"]
            elif path.is_dir():
                continue
            else:
                raise ValueError(f"{file.name} must contain a case or batch with a profiles list.")
            for index, case in enumerate(batch, 1):
                if not isinstance(case, dict) or not all(isinstance(case.get(key), dict) for key in SECTION_KEYS):
                    raise ValueError(f"{file.name}, item {index}: expected seven JSON object sections.")
                profiles.append(case)
    if not profiles:
        raise ValueError("No synthetic profiles found in the selected inputs.")
    return profiles


def write_json(path, value):
    renderer.write_text_lf(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def check_dictionary(dictionary, routing):
    reference = load_json(SPEC / "clinical_sp_dictionary.json")
    required = {field for field, rule in routing["fields"].items() if rule["form"] in {"dictionary", "dictionary_list"}}
    issues = []
    entries = dictionary.get("entries", {})
    for field in sorted(required):
        for value in reference["entries"].get(field, {}):
            if value not in entries.get(field, {}):
                issues.append(f"Missing {field} = {value}.")
        if not entries.get(field):
            issues.append(f"No phrases for {field}.")
    for field, values in entries.items():
        for value, entry in values.items():
            phrase = entry.get("phrase") if isinstance(entry, dict) else None
            if not isinstance(phrase, str):
                issues.append(f"{field} = {value}: expected a phrase string.")
            else:
                issues.extend(f"{field} = {value}: {problem}" for problem in lint_phrase(phrase, field, value))
    return issues


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", action="append", help="Saved case, batch or directory of JSON profiles. Repeatable.")
    ap.add_argument("--output", type=Path, default=Path("work/translation"))
    ap.add_argument("--dictionary", type=Path, default=SPEC / "clinical_sp_dictionary.json")
    ap.add_argument("--scenario", default="check_in_general", help="Bundled scenario name or a scenario JSON path.")
    ap.add_argument("--emit-instances", action="store_true", help="Also write complete patient and therapist prompts.")
    ap.add_argument("--instance-id-template", default="{case}", help='Use "{case}_{scenario}" to keep scenarios apart.')
    ap.add_argument("--allow-unresolved", action="store_true", help="Render unknown categorical values literally.")
    ap.add_argument("--check-coverage", action="store_true", help="Check coverage of the bundled vocabulary and phrase style.")
    args = ap.parse_args(argv)
    try:
        routing = load_json(SPEC / "field_routing.json")
        dictionary = load_json(args.dictionary)
        if args.check_coverage:
            problems = check_dictionary(dictionary, routing)
            print(json.dumps({"issues": problems}, indent=2))
            return int(bool(problems))
        if not args.input:
            ap.error("--input is required when translating")
        translator = ProfileTranslator(routing, dictionary, allow_unresolved=args.allow_unresolved)
        scenario = None
        if args.emit_instances:
            scenario_path = Path(args.scenario)
            if not scenario_path.suffix:
                if not renderer.SAFE_ID_RE.fullmatch(args.scenario):
                    raise ValueError("Invalid scenario name. Alternatively, pass an explicit JSON file.")
                scenario_path = SPEC / "scenarios" / (args.scenario + ".json")
            scenario = load_json(scenario_path)
        prepared = []
        case_ids = set()
        instance_ids = set()
        for i, case in enumerate(collect_profiles(args.input), 1):
            if not case.get("id"):
                case = {**case, "id": f"case_{i:04d}"}
            if not isinstance(case["id"], str) or "/" in case["id"] or chr(92) in case["id"]:
                raise ValueError("Case identifiers must be text without path separators.")
            label = renderer.instance_id_for(case["id"])
            iid = renderer.instance_id_for(case["id"], args.instance_id_template, scenario["id"]) if scenario else label
            if label.casefold() in case_ids or iid.casefold() in instance_ids:
                raise ValueError(f"Duplicate case or prompt identifier: {label} / {iid}")
            case_ids.add(label.casefold())
            instance_ids.add(iid.casefold())
            prepared.append((label, iid, translator.translate(case)))
        manifest = []
        for label, iid, translated in prepared:
            out = args.output
            write_json(out / "translated_profiles" / (label + ".translated.json"), translated)
            write_json(out / "section3" / (label + ".section3.json"), renderer.build_section3_json(translated, routing))
            if scenario:
                patient = renderer.render_patient(translated, scenario, routing)
                therapist = renderer.render_therapist(translated, scenario, routing)
                renderer.write_text_lf(out / "instances" / iid / "patient.txt", patient)
                renderer.write_text_lf(out / "instances" / iid / "therapist.txt", therapist)
                manifest.append(renderer.manifest_entry(iid, scenario, patient, therapist, profile_id=translated["id"]))
        if scenario:
            renderer.write_manifest(args.output / "instances", manifest, "role-prompts/1")
        print(f"Wrote {len(prepared)} translated case(s) to {args.output}.")
        return 0
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
