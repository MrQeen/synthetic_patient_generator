"""Clinical output views, simulator case drafts and the separate evidence ledger."""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from .validators import impairment_level

BLOCK_TITLES = {
    "1_basic_info": "1. Basic Info & Cognitive Reserve",
    "2_stroke_severity_course": "2. Stroke Severity & Course [Axis A]",
    "3_cognition": "3. Cognition [Axis B, VICCCS]",
    "4_daily_life_func": "4. Daily-Life Function",
    "5_emotion_associated": "5. Emotion & Associated Symptoms",
    "6_communication": "6. Communication",
    "7_self_perception": "7. Self-Perception & Awareness",
}
FREE_TEXT = {
    "1_basic_info": ["pre_stroke_work_and_roles"],
    "2_stroke_severity_course": ["residual_physical_problems"],
    "4_daily_life_func": ["mobility_and_social_change", "who_helps_and_how"],
    "5_emotion_associated": ["personality_or_behaviour_change"],
    "7_self_perception": ["own_words_main_complaint", "biggest_worry", "rehab_goal", "strategies_in_use"],
}
FREE_TEXT_PROMPTS = {
    "pre_stroke_work_and_roles": "Pre-stroke work and main roles",
    "residual_physical_problems": "Residual physical problems in plain words",
    "mobility_and_social_change": "Changes in mobility and social life",
    "who_helps_and_how": "Who helps, and with what",
    "personality_or_behaviour_change": "Personality or behaviour change (may stay empty)",
    "own_words_main_complaint": "Main complaint in the patient's own words (1-2 sentences)",
    "biggest_worry": "Biggest worry",
    "rehab_goal": "Rehabilitation goal",
    "strategies_in_use": "Strategies already in use",
}
INDEPENDENCE_LABELS = {  # draft mapping to the simulator background field; experts to confirm wording
    "independent": "Able to live independently",
    "complex": "Requires some assistance with complex activities",
    "basic": "Requires some assistance with basic activities",
    "dependent": "Dependent on others for most activities",
}


PERSONA_CONTENT = ("daily_routine_and_habits", "anchor_episode", "habitual_mindset", "interpersonal_style")
# Also strip legacy annotations in imported clinical blocks. The whitelist at the profile
# and run boundaries keeps new internal diagnostics out of ordinary clinical exports.
_ANNOTATIONS = frozenset({
    "provenance", "generation", "validation", "expert_review_required", "review_required",
    "clinical_review_required", "expert_review_status", "review_status", "review_trace", "review_traces",
    "source", "sources", "source_file", "source_fields", "source_block", "source_id", "source_ids",
    "source_sha256", "source_profile_id", "source_ref", "source_refs", "source_path", "source_note",
    "source_description", "generation_source", "generated_by", "evidence", "tiers", "tier",
    "generator", "generator_version", "evidence_id", "evidence_ids", "evidence_tier", "evidence_tiers",
    "evidence_source", "evidence_sources", "evidence_bank_version", "matched_exemplar_ids",
    "dictionary_version", "routing_version", "translator_version", "evidence_note", "consistency_check",
})


def _clinical_content(value):
    if isinstance(value, dict):
        return {key: _clinical_content(item) for key, item in value.items() if key.casefold() not in _ANNOTATIONS}
    if isinstance(value, list):
        return [_clinical_content(item) for item in value]
    return value


def public_profile(profile: dict) -> dict:
    """Project a fresh or legacy profile to its case material without mutating the sampler record."""
    out = {"id": profile["id"]}
    if isinstance(profile.get("stratum"), dict):
        out["stratum"] = {k: profile["stratum"][k] for k in ("cell", "locks") if k in profile["stratum"]}
    out.update({block: _clinical_content(profile[block]) for block in BLOCK_TITLES})
    if isinstance(profile.get("persona_instantiation"), dict):
        pi = profile["persona_instantiation"]
        out["persona_instantiation"] = {k: _clinical_content(pi[k]) for k in PERSONA_CONTENT if k in pi}
    return out


def batch_payload(meta: dict, profiles: list) -> dict:
    """Keep reproducible sampling settings distinct from private calculation and validation records."""
    run = {k: meta[k] for k in ("mode", "seed", "population_mode", "w_tyb", "query") if meta.get(k) is not None}
    if "cells" in meta:
        run["cells"] = [{k: cell[k] for k in ("cell", "locks", "target_n", "achieved_n") if k in cell}
                        for cell in meta["cells"]]
    run["n_profiles"] = len(profiles)
    if any("persona_instantiation" in p for p in profiles):
        run["with_persona"] = True
        persona_seed = meta.get("persona_seed", (meta.get("persona_stage2") or {}).get("seed"))
        if persona_seed is not None and persona_seed != run.get("seed"):
            run["persona_seed"] = persona_seed
    return {"run": run, "profiles": [public_profile(p) for p in profiles]}


def write_json(path, meta: dict, profiles: list):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = batch_payload(meta, profiles)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _value_text(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v) if v else "-"
    return str(v).replace("_", " ")


def render_review_cards(meta: dict, profiles: list) -> str:
    lines = ["# Synthetic PSCI Profiles", ""]
    for profile in profiles:
        p = public_profile(profile)
        pi = p.get("persona_instantiation")
        lines.extend(["---", "", f"## {p['id']}", ""])
        if p.get("stratum"):
            stratum = p["stratum"]
            locks = stratum.get("locks") or []
            lines.extend([f"Stratum: `{stratum.get('cell', '-')}`" + (f" ({'; '.join(locks)})" if locks else ""), ""])
        for block, title in BLOCK_TITLES.items():
            lines.extend([f"### {title}", "", "| Field | Value |", "|---|---|"])
            for key, value in p[block].items():
                label = key.replace("_", " ")
                if key in FREE_TEXT.get(block, ()):
                    if isinstance(value, str) and value.strip():
                        lines.append(f"| {label} | {value.replace('|', '/')} |")
                elif isinstance(value, dict):
                    for sub, v in value.items():
                        lines.append(f"| {label}: {sub.replace('_', ' ')} | {_value_text(v)} |")
                elif key == "salient_bottleneck_hints":
                    lines.append(f"| salient bottleneck hints (for orientation) | {'; '.join(value)} |")
                else:
                    lines.append(f"| {label} | {_value_text(value)} |")
            lines.append("")
        if pi:
            lines.extend(["### Persona and daily habits", "", "| Field | Value |", "|---|---|"])
            for key, val in pi.items():
                text = " / ".join(map(str, val)) if isinstance(val, list) else str(val)
                lines.append(f"| {key.replace('_', ' ')} | {text.replace('|', '/')} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def write_review_cards(path, meta, profiles):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_review_cards(meta, profiles), encoding="utf-8")
    return path


def _independence(p):
    b2 = p["2_stroke_severity_course"]
    need = p["4_daily_life_func"]["need_assistance_level"]
    iadl = p["4_daily_life_func"]["cognitive_iadls"].values()
    if need == "dependent_physical" or b2["mrs_current"] >= 4:
        return INDEPENDENCE_LABELS["dependent"]
    if need in ("moderate_assist", "minimal_assist"):
        return INDEPENDENCE_LABELS["basic"]
    if any(v != "independent" for v in iadl):
        return INDEPENDENCE_LABELS["complex"]
    return INDEPENDENCE_LABELS["independent"]


def _role_notes(p):
    b1, b2, b3, b4, b5, b6, b7 = (
        p["1_basic_info"], p["2_stroke_severity_course"], p["3_cognition"],
        p["4_daily_life_func"], p["5_emotion_associated"], p["6_communication"], p["7_self_perception"],
    )
    married_str = "married" if b1["married"] else "unmarried"
    living_parts = []
    if b1["living_with_family"]:
        living_parts.append("lives with family")
    if b1["living_with_helper"]:
        living_parts.append("lives with domestic helper")
    if not living_parts:
        living_parts.append("lives alone")
    comorb = [k for k in ("hypertension", "hyperlipidaemia", "diabetes") if b1.get(k)]
    comorb_str = ", ".join(comorb) if comorb else "none"

    if b2["phase"] == "subacute" or b2["chronic_subphase"] == "6_to_12m":
        timing_str = f"{b2['phase']} phase ({b2['time_since_stroke_months']} months post-stroke)"
    else:
        timing_str = f"chronic phase ({b2['time_since_stroke_years']} years post-stroke)"

    impaired = [f"{d.replace('_', ' ')} ({lvl})" for d, lvl in b3["domains"].items() if lvl != "none"]
    intact = [d.replace("_", " ") for d, lvl in b3["domains"].items() if lvl == "none"]
    iadl = b4["cognitive_iadls"]
    iadl_str = ", ".join(f"{k}: {v.replace('_', ' ')}" for k, v in iadl.items())
    signs_str = ", ".join(s.replace("_", " ") for s in b2["residual_physical_signs"])
    hints_str = "; ".join(b7.get("salient_bottleneck_hints") or [])

    return [
        f"Household and caregiver: {married_str}, {', '.join(living_parts)}; primary caregiver role: "
        f"{b1['caregiver_role'].replace('_', ' ')}. Vascular comorbidities: {comorb_str}.",
        f"Stroke and course: {b2['subtype']}, {b2['recurrence'].replace('_', ' ')}, {timing_str}; "
        f"index NIHSS {b2['nihss_score']} ({b2['nihss_severity']}), current mRS {b2['mrs_current']}; "
        f"lesion archetype: {b2['hemisphere_archetype'].replace('_', ' ')}; residual signs: {signs_str}.",
        f"Cognition: {impairment_level(b3['overall_vci'], b3['moca_total'])} cognitive impairment (MoCA {b3['moca_total']}), "
        f"impaired domains: {', '.join(impaired) or 'none'}; "
        f"intact domains: {', '.join(intact) or 'none'}; trajectory {b3['trajectory']}.",
        f"Daily-life function: physical BADL {b4['need_assistance_level'].replace('_', ' ')}; "
        f"cognitive IADLs ({iadl_str}); return-to-work readiness: {b4['rtw_readiness'].replace('_', ' ')}.",
        f"Mood and symptoms: depression {b5['depression']}, anxiety {b5['anxiety']}, fatigue {b5['fatigue']}, "
        f"sleep disturbance {b5['sleep_disturbance']}.",
        f"Conversation: aphasia {b6['aphasia']}; word finding or repair {b6['word_finding_or_repair'].replace('_', ' ')}; "
        f"follow-up {b6['follow_up'].replace('_', ' ')}; topic {b6['topic_maintenance'].replace('_', ' ')}; "
        f"stamina {b6['conversational_stamina'].replace('_', ' ')}; turn length {b6['turn_length'].replace('_', ' ')}.",
        f"Self-perception: awareness of difficulties {b7['awareness'].replace('_', ' ')}; "
        f"salient focus areas: {hints_str}.",
    ]


def simulator_case(p: dict, meta: dict, reference_year: int) -> dict:
    """Draft case skeleton shaped like patient_simulator/construct_ins/cases/*.json."""
    p = public_profile(p)
    b1, b2, b3 = p["1_basic_info"], p["2_stroke_severity_course"], p["3_cognition"]
    b7 = p["7_self_perception"]
    pi = p.get("persona_instantiation") if isinstance(p.get("persona_instantiation"), dict) else None
    case_id = p["id"].lower().replace("-", "_")
    years_back = int(round(float(b2["time_since_stroke_years"])))
    daily = dict(p["4_daily_life_func"])
    if not (pi and str(daily.get("mobility_and_social_change", "")).strip()):
        daily["mobility_and_social_change"] = (
            f"Current mRS is {b2['mrs_current']}. Physical assistance is classified as "
            f"{_value_text(daily['need_assistance_level'])}. Change in social participation was not specified.")
    assisted = [task for task, status in daily["cognitive_iadls"].items() if status != "independent"]
    if not (pi and str(daily.get("who_helps_and_how", "")).strip()):
        if b1["caregiver_role"] == "none":
            daily["who_helps_and_how"] = (
                f"No primary caregiver assigned; uses self-management cues/reminders for: {', '.join(assisted)}."
                if assisted else "No primary caregiver assigned; independent in all four cognitive daily tasks."
            )
        else:
            daily["who_helps_and_how"] = (
                f"Primary caregiver role: {_value_text(b1['caregiver_role'])}. "
                + (f"Tasks with recorded support: {', '.join(assisted)}. The person helping with each task is unspecified."
                   if assisted else "No support was assigned for the four cognitive daily tasks.")
            )

    known_facts = [
        {"text": f"Current physical assistance level: {_value_text(p['4_daily_life_func']['need_assistance_level'])}."},
        {"text": f"Primary caregiver role: {_value_text(b1['caregiver_role'])}."},
        {"text": f"Time since stroke: {b2['time_since_stroke_months']} months."},
    ]
    initial_memories: list[dict] = []
    role_notes = _role_notes(p)
    unknowns = [
        "SDMT and DASS-21 scores were not simulated.",
        "Personal history, past conversations and individual wishes were not supplied.",
    ]

    if pi:
        for text in (
            b1.get("pre_stroke_work_and_roles"),
            b2.get("residual_physical_problems"),
            daily.get("who_helps_and_how"),
            daily.get("mobility_and_social_change"),
            *(pi.get("daily_routine_and_habits") or []),
        ):
            if text and str(text).strip():
                known_facts.append({"text": str(text).strip()})
        for text in (
            pi.get("anchor_episode"),
            f"Coping habits in use: {b7['strategies_in_use']}" if b7.get("strategies_in_use") else "",
            f"Biggest worry: {b7['biggest_worry']}" if b7.get("biggest_worry") else "",
            f"Personal goal: {b7['rehab_goal']}" if b7.get("rehab_goal") else "",
        ):
            if text and str(text).strip():
                initial_memories.append({"text": str(text).strip()})
        role_notes.extend([
            f"Pre-stroke work and roles: {b1['pre_stroke_work_and_roles']}",
            f"Daily routine and habits: {' '.join(pi.get('daily_routine_and_habits') or [])}",
            f"Anchor episode (personal memory; bring up naturally only when relevant): {pi['anchor_episode']}",
            f"Coping habits in use and mindset: {b7['strategies_in_use']} {pi['habitual_mindset']}",
            f"Patient's own perspective — main complaint: {b7['own_words_main_complaint']} | "
            f"biggest worry: {b7['biggest_worry']} | personal goal: {b7['rehab_goal']}",
            f"Interpersonal style: {pi['interpersonal_style']}",
            "Role-play boundary: rely only on the habits and coping methods already in use; "
            "do not spontaneously propose new structured rehabilitation strategies unless prompted and guided by the therapist.",
        ])
        unknowns = [
            "SDMT and DASS-21 scores were not simulated.",
            "Prior programme sessions and unspoken personal history beyond the profile were not supplied.",
        ]

    article = "an" if str(b1["age"]).startswith(("8", "11", "18")) else "a"
    return {
        "schema_version": 1,
        "id": f"synthetic_{case_id}",
        "title": f"Synthetic PSCI profile {p['id']} (draft)",
        "summary": (f"An English-language rehabilitation case for {article} {b1['age']}-year-old "
                    f"stroke survivor with {impairment_level(b3['overall_vci'], b3['moca_total'])} cognitive impairment and "
                    f"a simulated MoCA score of {b3['moca_total']}. The session explores "
                    "one everyday goal chosen by the patient."),
        "patient_profile": {
            "schema_version": 1,
            "participant_id": p["id"],
            "role": "stroke_survivor",
            "assessment_date": None,
            "simulation_date": None,
            "background": {
                "age": b1["age"],
                "gender": b1["sex"],
                "language": "English",
                "education_years": b1["education_years"],
                "lives_with_family": b1["living_with_family"],
                "lives_with_helper": b1["living_with_helper"],
                "caregiver_role": b1["caregiver_role"],
                "independence": _independence(p),
                "stroke_year": reference_year - years_back,
            },
            "assessments": {
                "moca": {"total": b3["moca_total"]},
                "sdmt": {"total": None},
                "dass21": {"depression": None, "anxiety": None, "stress": None},
            },
            "daily_life_function": daily,
            "known_facts": known_facts,
            "initial_memories": initial_memories,
            "unknowns": unknowns,
        },
        "session": {"initial_history": [], "evaluation_note": "Initial goal-setting discussion. No prior dialogue is assumed."},
        "scenario": "smart_goal",
        "patient_role_notes": role_notes,
    }


def write_simulator_drafts(directory, meta, profiles, reference_year: int):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in profiles:
        case = simulator_case(p, meta, reference_year)
        path = d / f"{case['id']}.json"
        path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


# ------------------------------------------------------------------ evidence ledger
def _spec_value(spec: dict) -> str:
    skip = {"source", "tier", "expert_review_required", "note", "dist", "formula"}
    parts = []
    if "dist" in spec:
        parts.append(spec["dist"])
    for k, v in spec.items():
        if k in skip:
            continue
        parts.append(f"{k}={v}")
    return "; ".join(parts).replace("|", "/")


def render_ledger(bank) -> str:
    today = _dt.date.today().isoformat()
    lines = [
        "# Evidence Extraction Ledger",
        "",
        f"Auto-generated from `evidence_bank.yaml` (version {bank.meta['version']}) on {today} by "
        "`python synthetic.py --write-ledger`. Do not edit by hand; edit the YAML and regenerate.",
        "",
        "The ledger follows the logic of a systematic-review data-extraction table: one row per extracted "
        "parameter, with the source, the extracted value, the evidence tier and whether expert review is required. "
        "It can serve as the appendix that documents how each synthetic-profile parameter was obtained.",
        "",
        "## Evidence tiers",
        "",
        "| Tier | Meaning |",
        "|---|---|",
        "| Tier 1 | Systematic review, meta-analysis or pooled multi-cohort estimate, value read directly |",
        "| Tier 2 | Guideline or scientific statement, national statistics, single cohort, statute; or an arithmetic derivation from Tier 1-2 numbers (derivation shown, expert review required) |",
        "| Tier 3 | TYB local aggregate (group-level only; cells < 5 suppressed) |",
        "| Tier 4 (expert_prior, expert_review_required: true) | No direct stratified empirical value found; placeholder for clinical expert review |",
        "",
        "## Population modes",
        "",
        "| Mode | w_tyb | Eligibility | Description |",
        "|---|---|---|---|",
    ]
    for name, m in bank.modes.items():
        lines.append(f"| `{name}` | {m['w_tyb']} | {m['eligibility']} (Tier {m['eligibility_tier']}) | "
                     f"{' '.join(m['description'].split())} |")
    lines += ["", "## Parameters", "",
              "| # | Parameter / effect | Field | Slot | Extracted value | Source | Tier | Expert review | Note |",
              "|---|---|---|---|---|---|---|---|---|"]
    n = 0
    for key, slot, spec in bank.iter_specs():
        n += 1
        field = bank.params[key].get("field", "")
        if slot.startswith("effect:"):
            value = f"OR {spec['or']} on `{spec['covariate']}`" + (f" (target {spec['target']})" if spec.get("target") else "")
            label = f"{key} / {spec['id']}"
            slot_name = "effect"
        else:
            value = _spec_value(spec)
            label = key
            slot_name = slot
        review = "yes" if (spec.get("expert_review_required") or spec.get("tier") == 4) else "no"
        note = " ".join((str(spec.get("note", "")) + " " + str(spec.get("formula", ""))).split()).replace("|", "/")
        lines.append(f"| {n} | `{label}` | `{field}` | {slot_name} | {value} | {spec['source']} | {spec['tier']} | {review} | {note} |")
    lines += ["", "## Sources", "", "| ID | Citation | DOI / PMID / PMCID / URL | Design | Sample or scope | What was read |", "|---|---|---|---|---|---|"]
    for sid, s in bank.sources.items():
        link = " · ".join(str(x) for x in (s.get("doi"), s.get("pmid"), s.get("pmcid"), s.get("url")) if x) or "-"
        cell = lambda x: " ".join(str(x).split()).replace("|", "/")
        lines.append(f"| {sid} | {cell(s['citation'])} | {cell(link)} | {cell(s.get('design',''))} | {cell(s.get('sample_size','—'))} | {cell(s.get('read',''))} |")
    if bank.raw.get("evidence_gaps"):
        lines += ["", "## Limits on transport and remaining evidence gaps", ""]
        for key, reason in bank.raw["evidence_gaps"].items():
            lines.append(f"- **{key}** — {reason}")
    tiers = {}
    for _, _, spec in bank.iter_specs():
        tiers[spec["tier"]] = tiers.get(spec["tier"], 0) + 1
    lines += ["", "## Tier counts", "", "| Tier | Entries |", "|---|---|"]
    for t in sorted(tiers):
        lines.append(f"| {t} | {tiers[t]} |")
    lines += ["", "Every Tier 4 entry carries `expert_review_required: true`; the evidence bank loader refuses to run "
              "otherwise, and refuses any Tier 1-2 entry whose source lacks a DOI, URL or PMID.", ""]
    return "\n".join(lines)


def write_ledger(path, bank):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_ledger(bank), encoding="utf-8")
    return path
