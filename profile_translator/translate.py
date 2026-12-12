"""Translate saved seven-section synthetic profiles into English research role prompts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core import persona, renderer
from core.linter import lint_phrase
from core.translator import ProfileTranslator, SECTION_KEYS, get_path, load_json

SPEC = Path(__file__).resolve().parent / "spec"


def collect_profiles(inputs, *, strict=False):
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
            elif path.is_dir() and not strict:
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
    ap.add_argument("--persona-mode", choices=persona.MODES, default="check",
                    help="Check all nine narratives before export (default), or preview incomplete drafts.")
    ap.add_argument("--patches", type=Path, help="Apply per-case narrative patches to missing fields only.")
    ap.add_argument("--allow-first-person", action="store_true",
                    help="Accept first-person complaints such as the bundled fictional examples.")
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
        strict = args.persona_mode == "check"
        slots = persona.slot_paths(routing)
        patches = persona.read_patches(args.patches, slots)
        prepared, reports, exported = [], [], []
        out = args.output
        patch_path = out / "persona_patches.json"
        if args.patches and args.patches.resolve() == patch_path.resolve():
            raise ValueError("Choose a separate output directory to preserve the supplied patches.")
        case_ids = set()
        instance_ids = set()
        for i, case in enumerate(collect_profiles(args.input, strict=strict), 1):
            if not case.get("id"):
                if strict or args.patches:
                    raise ValueError("A stable case ID is required for checks and patch matching.")
                case = {**case, "id": f"case_{i:04d}"}
            if not isinstance(case["id"], str) or not case["id"].strip() or "/" in case["id"] or chr(92) in case["id"]:
                raise ValueError("Case identifiers must be text without path separators.")
            if any(isinstance(get_path(case, field), str) for field, rule in routing["fields"].items()
                   if rule["form"] in ("moca_screening", "mrs_current", "nihss_at_onset")):
                raise ValueError("Use the original profile with numeric scores, not a translated profile.")
            label = renderer.instance_id_for(case["id"])
            iid = renderer.instance_id_for(case["id"], args.instance_id_template, scenario["id"]) if scenario else label
            if label.casefold() in case_ids or iid.casefold() in instance_ids:
                raise ValueError(f"Duplicate case or prompt identifier: {label} / {iid}")
            case_ids.add(label.casefold())
            instance_ids.add(iid.casefold())
            case, report = persona.prepare(case, routing, patches.get(case["id"]),
                                           allow_first_person=args.allow_first_person)
            reports.append(report)
            if strict and report["issues"]:
                continue
            translated = translator.translate(case)
            report["issues"].extend(f"{field}:unresolved_term" for field in sorted(translator.unresolved))
            sections = renderer.build_section3_json(translated, routing)
            report["issues"].extend(persona.verify_rendered(case, translated, sections, routing))
            prepared.append((label, iid, translated, sections))
            if not report["issues"]:
                exported.append({"id": case["id"], "basis_sha256": report["basis_sha256"],
                                 "patch": {k: get_path(case, k) for k in slots}})
        if args.patches and not any(r["id"] in patches for r in reports):
            raise ValueError("No patch ID matches the selected profiles.")
        ready = all(not r["issues"] for r in reports)
        quality = {
            "mode": args.persona_mode, "ready": ready, "profiles": len(reports),
            "missing_before": sum(len(r["missing_before"]) for r in reports),
            "missing_after": sum(len(r["missing_after"]) for r in reports),
            "filled_from_patch": sum(len(r["from_patch"]) for r in reports),
            "failed_profiles": sum(bool(r["issues"]) for r in reports), "cases": reports,
        }
        bundle = {"profiles": exported}
        if strict and ready and patch_path.exists() and load_json(patch_path) != bundle:
            raise ValueError("Existing patches differ. Choose a fresh output directory.")
        write_json(out / "completeness_report.json", quality)
        if not ready:
            print("Incomplete cases. See", out / "completeness_report.json", file=sys.stderr)
            if strict:
                return 2
        manifest = []
        for label, iid, translated, sections in prepared:
            write_json(out / "translated_profiles" / (label + ".translated.json"), translated)
            write_json(out / "section3" / (label + ".section3.json"), sections)
            if scenario:
                patient = renderer.render_patient(translated, scenario, routing)
                therapist = renderer.render_therapist(translated, scenario, routing)
                renderer.write_text_lf(out / "instances" / iid / "patient.txt", patient)
                renderer.write_text_lf(out / "instances" / iid / "therapist.txt", therapist)
                manifest.append(renderer.manifest_entry(iid, scenario, patient, therapist, profile_id=translated["id"]))
        if scenario:
            renderer.write_manifest(args.output / "instances", manifest, "role-prompts/1")
        if strict and not patch_path.exists():
            write_json(patch_path, bundle)
        print(f"Wrote {len(prepared)} translated case(s) to {args.output}.")
        return 0
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
