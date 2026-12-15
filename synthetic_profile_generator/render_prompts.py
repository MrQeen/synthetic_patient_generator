#!/usr/bin/env python3
"""Render paired role prompts offline from saved synthetic profile JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine.role_prompts import DEFAULT_SCENARIO, check_dictionary, scenario_names, write_role_prompts


def load_profiles(source):
    if source.is_dir():
        # The generator also puts a duplicate batch under batches/. Read only top-level JSON files.
        return [p for file in sorted(source.glob("*.json")) if file.is_file() for p in load_profiles(file)]
    obj = json.loads(source.read_text(encoding="utf-8-sig"))
    if isinstance(obj, dict):
        if isinstance(obj.get("profiles"), list):
            return obj["profiles"]
        if "1_basic_info" in obj:
            return [obj]
    raise ValueError(f"{source.name}: expected a single generator profile or a batch with a 'profiles' list")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--input", type=Path, help="A saved generator profile, batch JSON or directory of individual profiles")
    action.add_argument("--check-dictionary", action="store_true", help="Verify the published phrases against the generator vocabulary")
    parser.add_argument("--scenario", choices=scenario_names(), default=DEFAULT_SCENARIO)
    parser.add_argument("--out-dir", type=Path, default=Path("output/role_prompts"),
                        help="Directory for manifest.json and one subdirectory per profile (default: output/role_prompts)")
    args = parser.parse_args(argv)
    try:
        if args.check_dictionary:
            fields, entries = check_dictionary()
            print(f"Dictionary coverage OK: {entries} phrases across {fields} categorical fields.")
        else:
            manifest = write_role_prompts(args.out_dir, load_profiles(args.input), args.scenario)
            print(f"{len(manifest['instances'])} prompt pair(s) in {args.out_dir.resolve()}")
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
