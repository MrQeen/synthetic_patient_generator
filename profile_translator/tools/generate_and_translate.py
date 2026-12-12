"""Generate fictional examples and translate them in a single offline run."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1]
GENERATOR = MODULE.parent / "synthetic_profile_generator" / "synthetic.py"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12, help="Number of fictional profiles (default 12).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-root", type=Path, help="Fresh destination for the generated and translated cases.")
    parser.add_argument("--patches", type=Path, help="Use supplied patches in place of the fictional templates.")
    parser.add_argument("--scenario", default="check_in_general")
    parser.add_argument("--emit-instances", action="store_true", help="Write patient and therapist role prompts.")
    parser.add_argument("--persona-mode", choices=("check", "draft"), default="check")
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be positive")
    out = args.out_root or Path("work") / f"batch_{args.n}_seed{args.seed}"
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose a new output directory to keep earlier runs intact.")
    if args.patches and not args.patches.is_file():
        parser.error("The patch document does not exist.")
    raw = out / "profiles"
    translated = out / "translated"
    make = [sys.executable, "-B", str(GENERATOR), "--n", str(args.n), "--seed", str(args.seed),
            "--out-dir", str(raw)]
    if not args.patches:
        make.append("--with-persona")
    status = subprocess.run(make).returncode
    if status:
        return status

    translate = [sys.executable, "-B", str(MODULE / "translate.py"), "--input", str(raw),
                 "--output", str(translated), "--scenario", args.scenario,
                 "--persona-mode", args.persona_mode, "--allow-first-person"]
    if args.patches:
        translate.extend(["--patches", str(args.patches)])
    if args.emit_instances:
        translate.append("--emit-instances")
    status = subprocess.run(translate).returncode
    report = translated / "completeness_report.json"
    if not report.is_file():
        return status or 1
    quality = json.loads(report.read_text(encoding="utf-8"))
    written = len(list((translated / "section3").glob("*.section3.json")))
    summary = {"n": args.n, "seed": args.seed, "persona_mode": args.persona_mode,
               "narratives": "patches" if args.patches else "templates",
               "profiles_written": len(list(raw.glob("*.json"))), "section3_files": written,
               "missing_after": quality["missing_after"], "failed_profiles": quality["failed_profiles"],
               "ready": quality["ready"] and args.n == quality["profiles"] == written and status == 0}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Summary: {out / 'run_summary.json'}")
    if status:
        return status
    if not summary["ready"] and args.persona_mode == "check":
        return 2
    return 0 if written == args.n else 1


if __name__ == "__main__":
    raise SystemExit(main())
