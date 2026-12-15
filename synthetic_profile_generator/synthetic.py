#!/usr/bin/env python3
"""Synthetic PSCI patient profile generator (CLI entry point).

Modes
  natural  --n N                         sample N profiles from the population prior
  quota    --quota-file presets/x.yaml   exact counts per stratum (e.g. Axis A severity x Axis B VCI)
  query    --n N --where key=val ...     lock any fields, sample the rest conditionally

Examples
  python synthetic.py --mode natural --n 10 --seed 1
  python synthetic.py --n 3 --seed 42 --with-persona --role-prompts-dir output/role_prompts
  python synthetic.py --mode quota --quota-file presets/quota_diverse_10.yaml
  python synthetic.py --mode natural --n 20 --seed 1 --out out/natural.json
  python synthetic.py --mode quota --quota-file presets/quota_3x2_backbone.yaml --out out/q.json --out-md out/q.md
  python synthetic.py --mode query --n 5 --where stroke.phase=chronic stroke.severity=moderate \\
      cognition.overall=major_vci cognition.domains.executive=severe --out out/query.json
  python synthetic.py --diagnostics 5000 --seed 20261205 --report out/monte_carlo.md
  python synthetic.py --write-ledger docs/evidence_extraction_ledger.md

Without --out, profiles are saved individually in this module's output/profile/ directory.
The corresponding batch JSON, with run metadata, is saved under output/profile/batches/.
Use --out-dir to change the directory, --out FILE for a single batch file, or --out - for JSON on stdout.
The optional non-identity check (--check-against <participants_profile.xlsx>) opens the workbook read-only
and prints aggregate counts only.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import count
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_PROFILE_DIR = HERE / "output" / "profile"
sys.path.insert(0, str(HERE))

from engine import diagnostics, exporters, persona_instantiator, validators  # noqa: E402
from engine.dag_sampler import ConditionError, EvidenceBank, generate, locks_from_mapping, parse_conditions  # noqa: E402
from engine.role_prompts import DEFAULT_SCENARIO, scenario_names, write_role_prompts  # noqa: E402


def load_quota(path):
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    plan = []
    for i, cell in enumerate(spec.get("cells") or []):
        n = int(cell["n"])
        if n < 0:
            raise ConditionError("quota counts must be >= 0")
        plan.append((cell.get("id") or f"cell_{i + 1}", locks_from_mapping(cell.get("where") or {}), n))
    if not plan:
        raise ConditionError(f"{path}: no cells")
    return spec, plan


def write_profile_directory(directory, meta, profiles):
    """Write standalone seven-block profiles and the matching batch. Keep earlier runs intact."""
    directory = Path(directory).resolve()
    batches = directory / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    seed = meta["seed"] if isinstance(meta["seed"], int) else "custom"
    prefix = f"{meta['mode']}_seed{seed}"
    for ordinal in count(1):
        tag = prefix if ordinal == 1 else f"{prefix}_run{ordinal}"
        paths = []
        for profile in profiles:
            stroke = profile["2_stroke_severity_course"]
            vci = profile["3_cognition"]["overall_vci"].replace("_", "-")
            paths.append(directory / f"{tag}_{profile['id']}_{stroke['nihss_severity']}-stroke_{vci}_{stroke['phase']}.json")
        batch = batches / f"{tag}.json"
        if any(path.exists() for path in paths):
            continue
        try:
            batch.touch(exist_ok=False)  # Reserve this tag for concurrent runs as well.
        except FileExistsError:
            continue
        break

    created = [batch]
    try:
        for path, profile in zip(paths, profiles):
            with path.open("x", encoding="utf-8") as fh:
                created.append(path)
                json.dump(exporters.public_profile(profile), fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        exporters.write_json(batch, meta, profiles)
    except (OSError, TypeError, ValueError):
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return batch, paths


def build_parser():
    ap = argparse.ArgumentParser(description="Synthetic PSCI profile generator", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("Examples", 1)[1] if "Examples" in __doc__ else None)
    ap.add_argument("--mode", choices=("natural", "quota", "query"), default="natural")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--population-mode", choices=("clinical_spectrum", "rehab_eligible"))
    ap.add_argument("--w-tyb", type=float, help="TYB mixture weight for rehab_eligible (default from evidence bank)")
    ap.add_argument("--quota-file")
    ap.add_argument("--where", nargs="*", default=[], help="query locks: key=val, key=a|b, key>=n, key<=n")
    ap.add_argument("--evidence-bank", default=str(HERE / "evidence_bank.yaml"))
    output = ap.add_mutually_exclusive_group()
    output.add_argument("--out", help="write one batch JSON here, or use - for stdout")
    output.add_argument("--out-dir", type=Path, help="directory for individual profiles and batches/ (default: output/profile next to this script)")
    ap.add_argument("--out-md", help="English 7-block clinician review card (Markdown)")
    ap.add_argument("--export-simulator-dir", help="write patient_simulator case drafts here (never into patient_simulator/)")
    ap.add_argument("--check-against", help="local participants profile .xlsx for the Gate 2 non-identity check (read-only)")
    ap.add_argument("--diagnostics", type=int, metavar="N", help="run the Monte Carlo check with N draws per population mode")
    ap.add_argument("--report", help="Markdown path for --diagnostics (JSON written alongside)")
    ap.add_argument("--write-ledger", metavar="PATH", help="regenerate the evidence extraction ledger and exit")
    ap.add_argument("--with-persona", action="store_true",
                    help="run Stage 2 persona & daily-habit instantiation after Stage 1 sampling (default: off)")
    ap.add_argument("--persona-backend", choices=("template", "llm"), default="template",
                    help="Stage 2 backend when --with-persona is set (default: template)")
    ap.add_argument("--persona-exemplars", default=str(HERE / "persona_exemplars.yaml"),
                    help="Path to Stage 2 persona_exemplars.yaml")
    ap.add_argument("--emit-prompts-dir", help="export hydrated Stage 2 LLM few-shot prompts here (never into patient_simulator/)")
    ap.add_argument("--role-prompts-dir", type=Path, metavar="DIR",
                    help="write English patient.txt and therapist.txt for every profile, plus a simulator manifest (offline)")
    ap.add_argument("--scenario", choices=scenario_names(),
                    help=f"scenario for --role-prompts-dir (default: {DEFAULT_SCENARIO})")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.scenario and not args.role_prompts_dir:
        print("error: --scenario requires --role-prompts-dir", file=sys.stderr)
        return 2
    if args.role_prompts_dir:
        role_dir = args.role_prompts_dir.resolve()
        for file in (args.out if args.out != "-" else None, args.out_md):
            if file:
                target = Path(file).resolve()
                if target == role_dir / "manifest.json" or (
                    target.parent.parent == role_dir and target.name.casefold() in ("patient.txt", "therapist.txt")
                ):
                    print(f"error: {file} is reserved for the role prompt export", file=sys.stderr)
                    return 2
    bank = EvidenceBank(args.evidence_bank)

    if args.write_ledger:
        print(f"ledger written: {exporters.write_ledger(args.write_ledger, bank)}")
        return 0

    if args.diagnostics:
        seed = 20261205 if args.seed is None else args.seed
        modes = [args.population_mode] if args.population_mode else ["rehab_eligible", "clinical_spectrum"]
        results = [diagnostics.run(bank, args.diagnostics, seed, m, args.w_tyb) for m in modes]
        text = diagnostics.render(results)
        if args.report:
            rp = Path(args.report)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(text, encoding="utf-8")
            rp.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(f"diagnostics written: {rp}")
        else:
            print(text)
        return 0 if all(r["all_checks_pass"] for r in results) else 1

    quota_spec = {}
    try:
        if args.mode == "quota":
            if not args.quota_file:
                raise ConditionError("--mode quota needs --quota-file")
            quota_spec, plan = load_quota(args.quota_file)
        elif args.mode == "query":
            if not args.where:
                raise ConditionError("--mode query needs at least one --where condition")
            plan = [("query", parse_conditions(args.where), args.n)]
        else:
            plan = [("natural", {}, args.n)]
    except ConditionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for path in (args.export_simulator_dir, args.out_dir, args.emit_prompts_dir, args.role_prompts_dir):
        if path and any(part.casefold() == "patient_simulator" for part in Path(path).resolve().parts):
            print("error: refusing to write inside patient_simulator/ (read-only reference)", file=sys.stderr)
            return 2

    seed = args.seed if args.seed is not None else quota_spec.get("seed", 20261205)
    pop = args.population_mode or quota_spec.get("population_mode") or "rehab_eligible"
    w_tyb = args.w_tyb if args.w_tyb is not None else quota_spec.get("w_tyb")

    real_rows = None
    if args.check_against:
        real_rows = validators.load_real_rows(args.check_against, bank.validation["gate2_columns"],
                                              bank.validation["gate2_sex_coding"])

    try:
        profiles, stats = generate(bank, plan, seed=seed, population_mode=pop, w_tyb=w_tyb, real_rows=real_rows)
    except ConditionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    meta = {
        "mode": args.mode,
        "query": args.where if args.mode == "query" else None,
        **stats,
        "n_profiles": len(profiles),
    }
    if args.emit_prompts_dir:
        ex_bank = persona_instantiator.ExemplarBank(args.persona_exemplars)
        prompt_paths = persona_instantiator.write_prompt_packets(args.emit_prompts_dir, profiles, ex_bank)
        print(f"LLM prompt packets written: {len(prompt_paths)} files in {Path(args.emit_prompts_dir).resolve()}", file=sys.stderr)
    if args.with_persona:
        ex_bank = persona_instantiator.ExemplarBank(args.persona_exemplars)
        profiles = persona_instantiator.instantiate_batch(profiles, ex_bank, seed=seed, backend=args.persona_backend)
    if args.role_prompts_dir:
        try:
            write_role_prompts(args.role_prompts_dir, profiles, args.scenario or DEFAULT_SCENARIO)
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"{len(profiles)} patient/therapist prompt pair(s) in {args.role_prompts_dir.resolve()}", file=sys.stderr)
    if args.out == "-":
        print(json.dumps(exporters.batch_payload(meta, profiles), ensure_ascii=False, indent=1))
    elif args.out:
        exporters.write_json(args.out, meta, profiles)
        print(f"profiles written: {args.out}")
    else:
        batch, paths = write_profile_directory(args.out_dir or DEFAULT_PROFILE_DIR, meta, profiles)
        print(f"{len(paths)} individual profiles written to: {batch.parent.parent}")
        print(f"batch JSON written: {batch}")
    if args.out_md:
        exporters.write_review_cards(args.out_md, meta, profiles)
        print(f"review cards written: {args.out_md}", file=sys.stderr)
    if args.export_simulator_dir:
        target = Path(args.export_simulator_dir).resolve()
        paths = exporters.write_simulator_drafts(target, meta, profiles, bank.validation["simulator_reference_year"])
        print(f"simulator drafts written: {len(paths)} files in {target}", file=sys.stderr)
    g1 = stats["gate1_conflicts_by_rule"]
    print(f"summary: {len(profiles)} profiles | conditional restarts {stats['conditional_restarts']} | "
          f"Gate 1 conflicts {sum(g1.values())} {g1} | local redraws {stats['gate1_local_redraws']} | "
          f"full redraws {stats['gate1_full_restarts']}", file=sys.stderr)
    if real_rows is not None:
        g2 = stats["gate2"]
        print(f"non-identity check: {g2['real_rows_compared']} real rows compared, {g2['too_close_redraws']} draws "
              f"rejected and redrawn, {g2['kept_profiles_too_close']} of {len(profiles)} kept profiles too close",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
