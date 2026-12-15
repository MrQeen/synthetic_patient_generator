#!/usr/bin/env python3
"""Stage 2 CLI: instantiate everyday habits, coping strategies, and anchor episodes for Stage 1 profiles.

Strictly decoupled from Stage 1 (evidence_bank.yaml). Reads Stage 1 JSON skeletons and applies
engine/persona_instantiator.py using persona_exemplars.yaml.

Examples:
  python instantiate_persona.py --in output/profile/batches/quota_seed2026120510.json \\
      --out-dir output/persona --out-md output/persona/review_cards_persona_quota_seed2026120510.md \\
      --export-simulator-dir output/persona/simulator_drafts --emit-prompts-dir output/persona/llm_prompts
  python instantiate_persona.py --in-dir output/profile --backend llm --model openai/gpt-4o-mini \\
      --out output/persona/llm_batch.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PERSONA_DIR = HERE / "output" / "persona"
DEFAULT_EXEMPLARS = HERE / "persona_exemplars.yaml"
sys.path.insert(0, str(HERE))

from engine import exporters, persona_instantiator  # noqa: E402
from engine.dag_sampler import EvidenceBank  # noqa: E402


def _load_stage1_inputs(in_file: str | None, in_dir: str | None) -> tuple[dict, list[dict], str]:
    if in_file:
        path = Path(in_file)
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "profiles" in data:
            return dict(data.get("run") or {}), list(data["profiles"]), path.stem
        if isinstance(data, dict) and "1_basic_info" in data:
            return {}, [data], path.stem
        raise ValueError(f"{path}: expected a batch JSON with 'profiles' or a single profile JSON")

    directory = Path(in_dir)
    profiles = []
    for p in sorted(directory.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "1_basic_info" in obj:
            obj.pop("generation", None)
            profiles.append(obj)
    if not profiles:
        raise ValueError(f"{directory}: no standalone Stage 1 profile JSONs found")
    return {}, profiles, directory.name


def _write_persona_directory(directory: Path, meta: dict, profiles: list[dict], tag: str) -> tuple[Path, list[Path]]:
    directory = directory.resolve()
    batches = directory / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    batch_path = batches / f"persona_{tag}.json"
    exporters.write_json(batch_path, meta, profiles)
    paths: list[Path] = []
    for profile in profiles:
        stroke = profile["2_stroke_severity_course"]
        vci = profile["3_cognition"]["overall_vci"].replace("_", "-")
        path = directory / f"persona_{tag}_{profile['id']}_{stroke['nihss_severity']}-stroke_{vci}_{stroke['phase']}.json"
        path.write_text(json.dumps(exporters.public_profile(profile), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return batch_path, paths


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 2 PSCI persona & daily-habit instantiator")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="in_file", help="Stage 1 batch JSON (or single profile JSON)")
    src.add_argument("--in-dir", help="Directory containing standalone Stage 1 profile JSONs")
    out = ap.add_mutually_exclusive_group()
    out.add_argument("--out", help="Write a single Stage 2 batch JSON here, or '-' for stdout")
    out.add_argument("--out-dir", type=Path, help="Directory for Stage 2 standalone JSONs and batches/ (default: output/persona)")
    ap.add_argument("--out-md", help="Stage 2 English 7-block + habits Markdown review cards")
    ap.add_argument("--export-simulator-dir", help="Write enriched patient_simulator case drafts here (never into patient_simulator/)")
    ap.add_argument("--emit-prompts-dir", help="Write hydrated LLM few-shot instantiation prompts here (JSON + Markdown)")
    ap.add_argument("--exemplars", default=str(DEFAULT_EXEMPLARS), help="Path to persona_exemplars.yaml")
    ap.add_argument("--evidence-bank", default=str(HERE / "evidence_bank.yaml"), help="Read-only reference for simulator_reference_year")
    ap.add_argument("--backend", choices=("template", "llm"), default="template")
    ap.add_argument("--seed", type=int, help="Deterministic seed for template backend (default: Stage 1 run seed or 20261205)")
    ap.add_argument("--model", help="LLM model ID when --backend llm")
    ap.add_argument("--api-base", default="https://openrouter.ai/api/v1", help="OpenAI-compatible base URL when --backend llm")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="Environment variable holding API key when --backend llm")
    ap.add_argument("--max-retries", type=int, default=3)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    for path in (args.export_simulator_dir, args.out_dir, args.emit_prompts_dir, args.out if args.out != "-" else None):
        if path and any(part.casefold() == "patient_simulator" for part in Path(path).resolve().parts):
            print("error: refusing to write inside patient_simulator/ (read-only reference)", file=sys.stderr)
            return 2

    bank = persona_instantiator.ExemplarBank(args.exemplars)
    ev_bank = EvidenceBank(args.evidence_bank)
    run_meta, profiles, tag = _load_stage1_inputs(args.in_file, args.in_dir)
    seed = args.seed if args.seed is not None else int(run_meta.get("seed", 20261205))

    if args.emit_prompts_dir:
        written = persona_instantiator.write_prompt_packets(args.emit_prompts_dir, profiles, bank)
        print(f"LLM prompt packets written: {len(written)} files in {Path(args.emit_prompts_dir).resolve()}", file=sys.stderr)

    llm_cfg = {
        "model": args.model,
        "api_base": args.api_base,
        "api_key_env": args.api_key_env,
        "max_retries": args.max_retries,
    }
    instantiated = persona_instantiator.instantiate_batch(
        profiles, bank, seed=seed, backend=args.backend, llm_cfg=llm_cfg
    )

    meta = dict(run_meta)
    meta.setdefault("mode", "stage2_only")
    meta.setdefault("seed", seed)
    meta["persona_seed"] = seed

    if args.out == "-":
        print(json.dumps(exporters.batch_payload(meta, instantiated), ensure_ascii=False, indent=1))
    elif args.out:
        exporters.write_json(args.out, meta, instantiated)
        print(f"Stage 2 profiles written: {args.out}")
    else:
        batch, paths = _write_persona_directory(args.out_dir or DEFAULT_PERSONA_DIR, meta, instantiated, tag)
        print(f"{len(paths)} Stage 2 profiles written to: {batch.parent.parent}")
        print(f"Stage 2 batch JSON written: {batch}")

    if args.out_md:
        exporters.write_review_cards(args.out_md, meta, instantiated)
        print(f"Stage 2 review cards written: {args.out_md}", file=sys.stderr)

    if args.export_simulator_dir:
        target = Path(args.export_simulator_dir).resolve()
        sim_paths = exporters.write_simulator_drafts(target, meta, instantiated, ev_bank.validation["simulator_reference_year"])
        print(f"Stage 2 simulator drafts written: {len(sim_paths)} files in {target}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
