# Synthetic PSCI Patient Generator & Profile Translator

End-to-end pipeline for generating clinically coherent **post-stroke cognitive impairment (PSCI)** synthetic patient profiles via an **evidence-anchored 5-layer DAG engine** and translating each patient—with dual-LLM personal narrative completion and private `[Patient Agenda]` derivation—into **its own standalone, clean JSON file** (`schema: "psci_patient_profile/1.0"`), ready to splice directly into simulated-patient (`patient.txt`) and therapist (`therapist.txt`) scenario prompts.

> **One Patient = One Clean `.json` File**
> Every generated patient is saved as an individual standalone JSON file (e.g., `output/syn_0001.json`, `output/syn_0002.json`, `output/syn_0003.json`). Multiple patients are **never** merged into a single JSON file or `"cases"` array.

---

## Architecture Overview

This repository integrates the full two-module pipeline:

1. **[`synthetic_profile_generator/`](synthetic_profile_generator/README.md) — Full 5-Layer Evidence-Anchored DAG Generator (`v2.0.1`)**
   - Samples structured 7-block PSCI clinical skeletons (`1_basic_info` through `7_self_perception`) from [`evidence_bank.yaml`](synthetic_profile_generator/evidence_bank.yaml) with explicit Tier 1–4 literature/aggregate provenance (`rehab_eligible` and `clinical_spectrum` population priors).
   - Supports unconditional population sampling (`natural`), exact conditional posterior rejection sampling (`query` with `--where` locks), and stratified cell quotas (`quota` with [`presets/`](synthetic_profile_generator/presets/)).
   - Enforces **Gate 1** clinical coherence rules (`G1.1`–`G1.11`, e.g., lesion laterality vs. hemiparesis/aphasia, VICCCS domain-to-MoCA/IADL alignment, mild-stroke major-VCI causal pathways), optional **Gate 2** non-identity screening, and optional **Stage 2** deterministic/LLM persona instantiation ([`persona_exemplars.yaml`](synthetic_profile_generator/persona_exemplars.yaml), `P2.1`–`P2.7`).
2. **[`profile_translator/`](profile_translator/README.md) — Clinical Dictionary + Dual-LLM Narrative & Agenda Translator (`v0.1.0`)**
   - Translates all 32 categorical clinical fields into natural actor/clinician English via a **105-entry Gate-A-verified dictionary** ([`clinical_sp_dictionary.json`](profile_translator/spec/clinical_sp_dictionary.json)) plus deterministic score templates (acute-onset NIHSS, current mRS, screening MoCA).
   - Completes the **9 personal narrative fields** (`persona_patch`) and derives **0–5 private `[Patient Agenda]` priorities** using OpenAI (`OPENAI_API_KEY`, default `gpt-4o` with Strict Structured Outputs), OpenRouter (`OPENROUTER_API_KEY`), or deterministic offline templates (`--persona-mode local`).
   - Packages drop-in Markdown `replacement` blocks enforcing strict patient/therapist information asymmetry (`3.1`–`3.3` shared clinical record vs. `3.4`–`3.7`/`3.8` + `[Patient Agenda]` patient-only).

---

## 1. Prerequisites & Installation

1. **Python 3.10 or newer** (`python --version` or `python3 --version`).
2. **Clone this repository and install dependencies** from the repository root:

   ```bash
   git clone https://github.com/MrQeen/synthetic_patient_generator.git
   cd synthetic_patient_generator
   pip install -r requirements.txt
   ```

   *(Only `PyYAML>=6.0` is required; OpenAI/OpenRouter HTTP calls use Python's standard library `urllib.request` with zero heavy SDK dependencies.)*

---

## 2. Setting `OPENAI_API_KEY`

Configure your API key once using **either** a `.env` file (recommended for double-click launchers) or a terminal environment variable:

### Option A — Create a `.env` file in the repository root (Recommended)

Create a plain-text file named **`.env`** in the root folder of this repository (next to `run_generate_profile.bat` and `run_generate_profile.command`):

```ini
OPENAI_API_KEY=your_openai_api_key_here
```

- **Optional model override:** Add `OPENAI_MODEL=gpt-4o` (or another OpenAI model supporting structured outputs) on a second line in `.env` to override the default model (`gpt-4o`).
- **OpenRouter alternative:** If you prefer OpenRouter instead of OpenAI, set `OPENROUTER_API_KEY=your_openrouter_key_here` in `.env`. When both are set, `OPENAI_API_KEY` takes priority by default (`--provider openrouter` forces OpenRouter).

### Option B — Set an environment variable in your terminal

- **Windows (PowerShell):**
  ```powershell
  $env:OPENAI_API_KEY = "your_openai_api_key_here"
  ```
- **Windows (Command Prompt):**
  ```bat
  set OPENAI_API_KEY=your_openai_api_key_here
  ```
- **macOS / Linux (bash / zsh):**
  ```bash
  export OPENAI_API_KEY="your_openai_api_key_here"
  ```

> **Privacy & Git Safety:** Both `.env` and `output/` are listed in `.gitignore`, so your API keys and generated patient files stay strictly on your local machine.

---

## 3. One-Click Generation (Windows & macOS)

Once `OPENAI_API_KEY` is configured, you can generate a complete, ready-to-use patient JSON file in one step:

### Windows (`run_generate_profile.bat`)

1. **Double-click `run_generate_profile.bat`** in File Explorer *(or run `.\run_generate_profile.bat` in PowerShell / Command Prompt)*.
2. A console window opens, samples **1 new synthetic PSCI patient** from the 5-layer DAG (`rehab_eligible` prior, fresh random 9-digit seed), runs dual-LLM narrative & `[Patient Agenda]` generation, removes temporary intermediate files, and prints the output path.
3. Press any key to close the window (when double-clicked).

### macOS / Linux (`run_generate_profile.command`)

1. **Double-click `run_generate_profile.command`** in Finder *(if macOS Gatekeeper prompts on first download, Control-click -> **Open**, or run in Terminal)*:
   ```bash
   ./run_generate_profile.command
   ```
2. Terminal runs the exact same 5-layer DAG + dual-LLM pipeline and prints the saved `.json` file path.

### Where Your Patient File Appears

- **First click:** Saves **`output/syn_0001.json`** (1 standalone JSON file for 1 patient).
- **Repeated clicks:** Never overwrites existing patients! If `output/syn_0001.json` already exists, the next single-patient click automatically writes **`output/syn_0001_seed<seed>_<YYYYMMDD_HHMMSS>.json`** alongside it.

---

## 4. Generating Multiple Patients & Customizing Parameters

Both one-click launchers (`run_generate_profile.bat` / `run_generate_profile.command`) and the Python entrypoint (`profile_translator/tools/generate_profiles.py`) accept optional CLI flags. **No matter how many patients you generate, every patient is saved to its own separate `.json` file.**

### Generate `N` Separate Patient JSON Files (`--n`)

```bash
# Windows
.\run_generate_profile.bat --n 5

# macOS / Linux
./run_generate_profile.command --n 5

# Or directly with Python into a specific output folder
python -B profile_translator/tools/generate_profiles.py --n 5 --out-dir output/cohort_5
```

Result inside `output/cohort_5/` (or `output/` when empty, or `output/batch_<timestamp>_seed<seed>/` if `output/` already has earlier files):

```text
output/cohort_5/
├── syn_0001.json   # Patient 1 only (psci_patient_profile/1.0)
├── syn_0002.json   # Patient 2 only (psci_patient_profile/1.0)
├── syn_0003.json   # Patient 3 only (psci_patient_profile/1.0)
├── syn_0004.json   # Patient 4 only (psci_patient_profile/1.0)
└── syn_0005.json   # Patient 5 only (psci_patient_profile/1.0)
```

### Reproducible Seeds, Conditional DAG Queries (`--where`), & Quotas

Because the full 5-layer DAG generator is bundled, you can lock clinical attributes, filter VCI severity, switch population priors, or sample exact stratified quotas:

```bash
# Reproducible single patient at an explicit file path (--out is strictly for --n 1)
python -B profile_translator/tools/generate_profiles.py --n 1 --seed 42 --out output/patient_seed42.json

# Filter mild or major VCI shorthand (3 separate per-patient JSON files)
python -B profile_translator/tools/generate_profiles.py --n 3 --cognition mild --seed 101 --out-dir output/mild_3

# 5-layer DAG conditional query (--where): lock chronic moderate stroke + major VCI + severe executive deficit
python -B profile_translator/tools/generate_profiles.py \
  --n 4 \
  --seed 20261215 \
  --where stroke.phase=chronic stroke.severity=moderate cognition.overall=major_vci cognition.domains.executive=severe \
  --out-dir output/chronic_exec_4

# Wider clinical spectrum prior (includes non-English languages, mRS up to 5, severe aphasia)
python -B profile_translator/tools/generate_profiles.py \
  --n 5 \
  --population-mode clinical_spectrum \
  --where basic.age>=60 basic.age<=75 \
  --out-dir output/spectrum_5

# Stratified quota preset (10 diverse patients -> 10 separate syn_0001.json .. syn_0010.json files)
python -B profile_translator/tools/generate_profiles.py \
  --quota-file synthetic_profile_generator/presets/quota_diverse_10.yaml \
  --out-dir output/quota_10
```

### Offline Mode (Zero API Calls)

To test the entire pipeline offline without an API key (uses deterministic local narrative templates and rule-based `[Patient Agenda]` extraction):

```bash
python -B profile_translator/tools/generate_profiles.py --n 3 --seed 42 --persona-mode local --out-dir output/offline_3
```

### Translating Existing Stage-1 Raw Profiles (`profile_translator/translate.py`)

If you already generated raw Stage-1 7-block skeleton JSONs using `synthetic_profile_generator/synthetic.py`, pass `--patients-only` to `profile_translator/translate.py` to translate them into clean per-patient `<case>.json` files:

```bash
# 1. Run Stage-1 5-layer DAG sampler standalone (writes raw 7-block skeletons)
python -B synthetic_profile_generator/synthetic.py --mode natural --n 3 --seed 7 --out output/raw_stage1_batch.json

# 2. Translate raw batch into 3 separate clean per-patient JSON files (output/translated_patients/syn_0001.json .. syn_0003.json)
python -B profile_translator/translate.py \
  --input output/raw_stage1_batch.json \
  --persona-mode llm \
  --agenda-mode llm \
  --patients-only \
  --output output/translated_patients
```

### CLI Reference (`generate_profiles.py` / Launchers)

| Flag | Default | Description |
|---|---|---|
| `--n N` | `1` | Number of synthetic patients to generate (produces `N` separate `.json` files) |
| `--seed SEED` | random 9-digit | Integer seed for reproducible DAG sampling |
| `--out FILE` | auto | Explicit `.json` path for a **single** patient (`--n 1` only; rejected when `--n > 1`) |
| `--out-dir DIR` | `output/` | Directory for per-patient `<case>.json` files |
| `--persona-mode {llm,local,check,draft}` | `llm` | `llm` completes the 9 narrative fields via API; `local` completes them offline |
| `--agenda-mode {auto,llm,local}` | `auto` | `auto` uses `llm` when `--persona-mode llm`, else `local` |
| `--no-agenda` | off | Omit `[Patient Agenda]` derivation |
| `--provider {auto,openai,openrouter}` | `auto` | Checks `OPENAI_API_KEY` first, then `OPENROUTER_API_KEY` |
| `--population-mode {rehab_eligible,clinical_spectrum}` | `rehab_eligible` | 5-layer DAG population eligibility & TYB mixture prior |
| `--cognition {mild,major}` | none | Shorthand lock for `cognition.overall=mild_vci` or `major_vci` |
| `--where EXPR [EXPR ...]` | none | 5-layer DAG conditional locks (e.g., `stroke.phase=chronic`, `basic.age>=65`, `stroke.hemisphere=left_hemisphere\|right_hemisphere`) |
| `--quota-file YAML` | none | Stratified quota preset (e.g., `synthetic_profile_generator/presets/quota_diverse_10.yaml`) |
| `--keep-intermediate` | off | Retain Stage-1 raw batch and legacy translation subfolders alongside per-patient JSONs |

---

## 5. Single-Patient JSON Schema (`psci_patient_profile/1.0`)

Each generated `.json` file describes **strictly one patient** with 14 clean top-level fields (and **no `"cases"` array**):

```json
{
  "schema": "psci_patient_profile/1.0",
  "translator_version": "0.1.0",
  "created_at_utc": "2026-12-15T16:15:00+00:00",
  "provider": "openai",
  "profile_id": "SYN-0001",
  "case_key": "syn_0001",
  "replacement": {
    "patient_section3_markdown": "# 3 Patient profile\n\nUse this full record to portray the person...\n\n## 3.1 Basic information (background for the role)\n...",
    "patient_agenda_markdown": "[Patient Agenda]\nThe following points reflect what matters to this person...\n- ...",
    "therapist_section3_markdown": "# 3 Patient profile\n\nClinical information available to the therapist...\n\n## 3.1 Basic information\n...",
    "anchors": {
      "patient_section3": {
        "start_heading": "# 3 Patient profile",
        "before_heading": "# 4 Patient rules"
      },
      "patient_agenda": {
        "start_heading": "[Patient Agenda]",
        "before_heading": "# 5 Session"
      },
      "therapist_section3": {
        "start_heading": "# 3 Patient profile",
        "before_heading": "# 4 Therapist rules"
      }
    },
    "hashes": {
      "agenda_sha256": "...",
      "patient_section3_sha256": "...",
      "therapist_section3_sha256": "..."
    }
  },
  "patient_agenda": {
    "schema": "patient_agendas/1",
    "audience": "patient_only",
    "source": "llm",
    "guidance": "...",
    "items": ["..."],
    "count": 3,
    "basis_sha256": "...",
    "agenda_sha256": "..."
  },
  "persona_patch": {
    "schema": "acl_sp_manual_6_seeds/1.0",
    "id": "SYN-0001",
    "basis_sha256": "...",
    "patch": {
      "1_basic_info.pre_stroke_work_and_roles": "...",
      "2_stroke_severity_course.residual_physical_problems": "...",
      "4_daily_life_func.mobility_and_social_change": "...",
      "4_daily_life_func.who_helps_and_how": "...",
      "5_emotion_associated.personality_or_behaviour_change": "...",
      "7_self_perception.own_words_main_complaint": "...",
      "7_self_perception.biggest_worry": "...",
      "7_self_perception.rehab_goal": "...",
      "7_self_perception.strategies_in_use": "..."
    }
  },
  "section3": { "schema": "section3/1", "profile_id": "SYN-0001", "...": "..." },
  "translated_profile": { "id": "SYN-0001", "1_basic_info": {}, "...": "..." },
  "raw_profile": { "id": "SYN-0001", "1_basic_info": {}, "...": "..." },
  "hashes": {
    "agenda_sha256": "...",
    "patient_section3_sha256": "...",
    "therapist_section3_sha256": "...",
    "persona_basis_sha256": "...",
    "agenda_basis_sha256": "...",
    "raw_profile_sha256": "...",
    "translated_profile_sha256": "...",
    "section3_json_sha256": "..."
  },
  "completeness": { "id": "SYN-0001", "ready": true, "...": "..." }
}
```

---

## 6. How to Use a Patient JSON to Replace Scenario Prompts (`patient.txt` & `therapist.txt`)

Profile-neutral scenario prompt pairs (`patient.txt` and `therapist.txt`) keep scenario instructions in Sections 1, 2, 4 (`[General rules]`), and 5, while isolating all patient-specific clinical facts and priorities into three drop-in Markdown blocks inside `patient_doc["replacement"]`:

| Replacement Field | Target Prompt & Section | Visibility & Contents |
|---|---|---|
| `replacement["patient_section3_markdown"]` | **`patient.txt`**: `# 3 Patient profile` up to `# 4 Patient rules` | **Patient Actor:** Intro + `3.1`–`3.3 (background for the role)` + `3.4`–`3.7 (patient only)` (+ `3.8` if Stage-2 routines/anchors exist) |
| `replacement["patient_agenda_markdown"]` | **`patient.txt`**: `[Patient Agenda]` at the end of Section 4, right before `# 5 Session` | **Patient Only:** `[Patient Agenda]` guidance + 1–5 bullet priorities (or `""` if 0 items, cleanly omitting the block) |
| `replacement["therapist_section3_markdown"]` | **`therapist.txt`**: `# 3 Patient profile` up to `# 4 Therapist rules` | **Therapist Only (Shared Record):** Therapist intro + `3.1`–`3.3` clinical summary only (never exposes private complaints, worries, or agenda) |

### Method A — Using the Built-In `splice_scenario_prompts()` Helper (Recommended)

Run from the repository root (or add the repository root to `PYTHONPATH`):

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("profile_translator").resolve()))
from core.bundle import compute_finalized_manifest_hashes, splice_scenario_prompts

# 1. Load one generated single-patient JSON file
patient_doc = json.loads(Path("output/syn_0001.json").read_text(encoding="utf-8"))

# 2. Load any profile-neutral scenario prompt pair (patient.txt & therapist.txt)
scenario_dir = Path("path/to/scenario_template")
patient_template = (scenario_dir / "patient.txt").read_text(encoding="utf-8")
therapist_template = (scenario_dir / "therapist.txt").read_text(encoding="utf-8")

# 3. Splice Section 3 + [Patient Agenda] into patient.txt, and shared Section 3.1-3.3 into therapist.txt
new_patient_txt, new_therapist_txt = splice_scenario_prompts(
    patient_template,
    therapist_template,
    patient_doc["replacement"],
)

# 4. Save the instantiated prompts with UTF-8 + LF line endings
out_dir = Path("output/instantiated_scenarios") / f"{scenario_dir.name}_{patient_doc['case_key']}"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "patient.txt").write_bytes(new_patient_txt.encode("utf-8"))
(out_dir / "therapist.txt").write_bytes(new_therapist_txt.encode("utf-8"))

# Optional: compute SHA-256 manifest hashes (patient_sha256, therapist_sha256, agenda_sha256, etc.)
manifest_hashes = compute_finalized_manifest_hashes(new_patient_txt, new_therapist_txt)
print("Saved prompts to:", out_dir)
print("Manifest hashes:", manifest_hashes)
```

To instantiate **multiple generated patients** across the same scenario template, simply loop over each patient's `.json` file:

```python
for patient_file in sorted(Path("output/cohort_5").glob("*.json")):
    doc = json.loads(patient_file.read_text(encoding="utf-8"))
    p_txt, t_txt = splice_scenario_prompts(patient_template, therapist_template, doc["replacement"])
    case_dir = Path("output/instantiated_cohort") / doc["case_key"]
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "patient.txt").write_bytes(p_txt.encode("utf-8"))
    (case_dir / "therapist.txt").write_bytes(t_txt.encode("utf-8"))
```

### Method B — Zero-Dependency Standalone Splicing via `replacement["anchors"]`

If you copy generated `<case>.json` files into a separate simulator or evaluation repo, you can splice them using only Python's standard library (`json`, `re`, `pathlib`) without importing `profile_translator`:

```python
import json
import re
from pathlib import Path


def replace_section(text: str, start_heading: str, before_heading: str, new_block: str) -> str:
    pattern = re.compile(
        rf"(?ms)^({re.escape(start_heading)}\n).*?(?=^{re.escape(before_heading)}(?:\n|\Z))"
    )
    out, count = pattern.subn(lambda _: new_block.strip() + "\n\n", text)
    if count != 1:
        raise ValueError(f"Expected 1 {start_heading!r} before {before_heading!r}, found {count}")
    return out


def apply_patient_json(patient_txt: str, therapist_txt: str, patient_json_path: str | Path) -> tuple[str, str]:
    doc = json.loads(Path(patient_json_path).read_text(encoding="utf-8"))
    rep = doc["replacement"]
    anc = rep["anchors"]

    p_txt = patient_txt.replace("\r\n", "\n").replace("\r", "\n")
    t_txt = therapist_txt.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Replace # 3 Patient profile in patient.txt
    p_txt = replace_section(
        p_txt,
        anc["patient_section3"]["start_heading"],
        anc["patient_section3"]["before_heading"],
        rep["patient_section3_markdown"],
    )

    # 2. Replace (or omit if empty) [Patient Agenda] at the end of # 4 Patient rules before # 5 Session
    m4 = re.search(rf"(?m)^{re.escape(anc['patient_section3']['before_heading'])}\n", p_txt)
    m5 = re.search(rf"(?m)^{re.escape(anc['patient_agenda']['before_heading'])}(?:\n|\Z)", p_txt)
    sec4 = p_txt[m4.start():m5.start()]
    ag = re.search(rf"(?m)^{re.escape(anc['patient_agenda']['start_heading'])}(?:\n|\Z)", sec4)
    sec4_base = sec4[:ag.start()].rstrip() if ag else sec4.rstrip()
    agenda_md = rep["patient_agenda_markdown"].strip()
    p_txt = p_txt[:m4.start()] + sec4_base + ("\n\n" + agenda_md + "\n\n" if agenda_md else "\n\n") + p_txt[m5.start():]

    # 3. Replace # 3 Patient profile (shared 3.1-3.3 only) in therapist.txt
    t_txt = replace_section(
        t_txt,
        anc["therapist_section3"]["start_heading"],
        anc["therapist_section3"]["before_heading"],
        rep["therapist_section3_markdown"],
    )
    return p_txt.rstrip("\n") + "\n", t_txt.rstrip("\n") + "\n"
```

---

## 7. Repository Layout & Offline Tests

```text
synthetic_patient_generator/
├── run_generate_profile.bat         # Windows one-click launcher (CRLF)
├── run_generate_profile.command     # macOS / Linux one-click launcher (LF, chmod +x)
├── requirements.txt                 # PyYAML>=6.0
├── synthetic_profile_generator/     # Full 5-layer DAG PSCI generator (v2.0.1)
│   ├── synthetic.py                 # Stage-1 CLI (natural / query / quota / diagnostics)
│   ├── instantiate_persona.py       # Stage-2 persona & daily-habit instantiator
│   ├── render_prompts.py            # Offline role-prompt renderer & dictionary check
│   ├── evidence_bank.yaml           # Tier 1-4 clinical parameter bank
│   ├── persona_exemplars.yaml       # Stage-2 authoring exemplars
│   ├── presets/                     # quota_diverse_10.yaml, quota_3x2_backbone.yaml
│   ├── engine/                      # dag_sampler, distributions, validators, exporters, diagnostics
│   └── tests/                       # 85 unit & statistical validation tests
└── profile_translator/              # Clinical dictionary & dual-LLM translator (v0.1.0)
    ├── translate.py                 # Translator CLI (--patients-only, --check-coverage)
    ├── tools/generate_profiles.py   # End-to-end per-patient clean JSON generator
    ├── core/                        # bundle.py, translator.py, persona.py, agenda.py, llm_reviewer.py
    ├── spec/                        # 105-entry dictionary, 60-leaf field routing, scenarios
    └── tests/                       # 75 offline unit & mock-transport tests
```

Run the complete verification suites offline (0 real API calls, 0 network requests):

```bash
# 1. Verify dictionary coverage across all 32 categorical fields (105 Gate-A-verified phrases)
python -B synthetic_profile_generator/render_prompts.py --check-dictionary
python -B profile_translator/translate.py --check-coverage

# 2. Run all unit tests for both modules
python -B -m unittest discover -s synthetic_profile_generator/tests -v
python -B -m unittest discover -s profile_translator/tests -v
```

---

## Research Notice & License

All generated patient profiles and narratives are **100% synthetic research materials** sampled from published aggregate distributions and authoring priors; they contain zero real participant identifiers or individual patient records and are not validated for clinical diagnosis or treatment decisions.

Released under the [MIT License](LICENSE).
