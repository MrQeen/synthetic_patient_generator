#!/usr/bin/env python3
"""Build fictional profile variations and write optional patient and therapist role prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.demo_profiles import generate_profiles
from engine.role_prompts import DEFAULT_SCENARIO, scenario_names, write_role_prompts


def _serialize(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1, help="Number of fictional profiles")
    parser.add_argument("--seed", type=int, default=42, help="An integer that selects reproducible variations")
    parser.add_argument("--with-persona", action="store_true", help="Add fictional everyday details to the structured profile")
    parser.add_argument("--mode", choices=["query"], help="Optional query mode for a cognition filter")
    parser.add_argument("--where", choices=["cognition.overall=mild", "cognition.overall=major"],
                        help="Generate only variations in one cognition category")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="Write one batch JSON (default: output/profiles.json)")
    output.add_argument("--out-dir", type=Path, help="Write one JSON per profile in this directory")
    parser.add_argument("--role-prompts-dir", type=Path, help="Export English patient and therapist prompts here")
    parser.add_argument("--scenario", choices=scenario_names(), default=DEFAULT_SCENARIO)
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be a positive integer")
    try:
        category = args.where.split("=", 1)[1] if args.where else None
        profiles = generate_profiles(args.n, args.seed, category)
        if args.with_persona:
            from engine.persona_instantiator import ExemplarBank, instantiate_batch
            templates = ExemplarBank(Path(__file__).with_name("persona_exemplars.yaml"))
            profiles = instantiate_batch(profiles, templates, seed=args.seed)
        if args.out_dir is not None:
            outputs = {args.out_dir / (p["id"].lower().replace("-", "_") + ".json"): _serialize(p) for p in profiles}
        else:
            batch = {"run": {"seed": args.seed, "n_profiles": len(profiles),
                             "with_persona": args.with_persona}, "profiles": profiles}
            outputs = {args.out or Path("output/profiles.json"): _serialize(batch)}
        for path, data in outputs.items():
            if path.exists() and (not path.is_file() or path.read_bytes() != data):
                raise ValueError(f"Existing output differs at {path}; choose a fresh output path.")
        if args.role_prompts_dir:
            write_role_prompts(args.role_prompts_dir, profiles, args.scenario)
        for path, data in outputs.items():
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as out:
                    out.write(data)
        print(f"Wrote {len(profiles)} fictional profile(s) to {args.out_dir or next(iter(outputs))}")
        if args.role_prompts_dir:
            print(f"Wrote {len(profiles)} patient/therapist prompt pair(s) to {args.role_prompts_dir}")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
