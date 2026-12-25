# Synthetic PSCI Patient Generator & Profile Translator

Generate fictional post-stroke cognitive impairment (PSCI) profiles and translate their structured fields into English for simulated rehabilitation conversations. Each run saves one pair of files per case.

| File | Contents |
|---|---|
| `output/synthetic/<case>.json` | Seven structured blocks, the sampling stratum and its conditions |
| `output/translated/<case>.translated.json` | The translated profile, 13 narrative fields including Section 3.8, and a private `patient_agenda` |

**Try one case offline** from the repository root after [installation](#1-prerequisites--installation). Local mode uses templates and needs no API key.

```bash
python -B profile_translator/tools/generate_profiles.py --n 1 --stratum mild_stroke_moca12_17_subacute --seed 101 --persona-mode local --out-dir output/readme_example
```

See the [worked example](#worked-example) for the scores and JSON. The one-click launchers use the LLM workflow described below. For Chinese instructions, see [中文生成器说明](synthetic_profile_generator/README.md#中文生成器说明).

## Profile consistency update (2026-12-25)

The generator now checks 15 groups of [Gate 1 rules](synthetic_profile_generator/engine/validators.py). They encode assumptions for synthetic cases and still require clinical review.

| Rule | Effect on generated profiles |
|---|---|
| `G1.9` | At mRS 1 or 2, the profile may record reminders for money, medication, appointments or shopping. It cannot record someone else doing these tasks. |
| `G1.12` | Memory, executive, attention and visuospatial scores constrain independent activities. In mild VCI, someone else cannot manage the patient's money or medication. |
| `G1.13` | The generator pairs moderate or severe verbal language impairment with a left-hemisphere lesion, aphasia, slower or repeated input and at least occasional word-finding difficulty or repair. |
| `G1.14` | Severe attention impairment excludes stable topic maintenance and full-session stamina. |
| `G1.15` | The generator excludes mRS 0. For a first-ever mild stroke it also excludes moderate assistance and physical dependence in basic daily activities. |

**Implications for sampling.** Under `G1.2`, major VCI requires another person to manage money or medication. Together with `G1.9`, this limits `major_vci` to mRS ≥ 3. The sampler rejects `--where cognition.overall=major "stroke.mrs<=2"` before drawing. This association is built into the model. It cannot serve as independent clinical evidence.

**Reproducibility.** The [12-cell preset](synthetic_profile_generator/presets/quota_2x3x2_moca_strata.yaml) and joint redraw of cognitive domains and MoCA noise are unchanged. `G1.7` still applies the population-specific MoCA floor. The new checks change which draws survive, so a seed from an earlier revision may yield different cases. Record the Git commit, seed, population mode, preset or query, and keep the original JSON for exact replay. The evidence bank remains at `v2.0.1`.

## Architecture Overview

This repository integrates the full two-module pipeline:

1. **[`synthetic_profile_generator/`](synthetic_profile_generator/README.md) — Full 5-Layer Evidence-Anchored DAG Generator (`v2.0.1`)**
   - Samples structured 7-block PSCI clinical skeletons (`1_basic_info` through `7_self_perception`) from [`evidence_bank.yaml`](synthetic_profile_generator/evidence_bank.yaml) with explicit Tier 1–4 literature/aggregate provenance (`rehab_eligible` and `clinical_spectrum` population priors).
   - Samples by quota, by query (`--where`) or without quota targets (`--mode natural`). All modes apply Gate 1.
   - Supports optional Gate 2 non-identity screening and Stage 2 persona generation with [authoring examples](synthetic_profile_generator/persona_exemplars.yaml) and consistency checks `P2.1`–`P2.7`.
2. **[`profile_translator/`](profile_translator/README.md) — Clinical Dictionary + Mandatory Section 3.8 Narrative & Agenda Translator (`v0.1.0`)**
   - Translates all 32 categorical clinical fields into natural actor/clinician English via a **106-entry Gate-A-verified dictionary** ([`clinical_sp_dictionary.json`](profile_translator/spec/clinical_sp_dictionary.json)) plus deterministic score templates (acute-onset NIHSS, current mRS, screening MoCA), and strips internal Stage-1 sampling hints (`7_self_perception.salient_bottleneck_hints`) from the translated output.
   - **Mandatorily generates and validates all 13 personal narrative fields**—the 9 clinical-block narrative fields plus all 4 **Section 3.8** fields stored under **`8_personal_routines_and_style`** (`everyday_rhythm`, `familiar_moment`, `habitual_outlook`, `interpersonal_style`)—and derives **0–5 private `patient_agenda` priorities** using OpenAI (`OPENAI_API_KEY`, default `gpt-4o` with Strict Structured Outputs), OpenRouter (`OPENROUTER_API_KEY`), or deterministic offline templates (`--persona-mode local`).
   - Renders and splices `# 3 Patient profile` and `[Patient Agenda]` directly from `<case>.translated.json` while enforcing strict patient/therapist information asymmetry: **`3.1`–`3.8` (`3.8` is ALWAYS mandatorily generated and never optional or omitted) + `[Patient Agenda]` in `patient.txt`**, versus **shared `3.1`–`3.3` only in `therapist.txt`** (strictly withholding `3.4`–`3.8` and `[Patient Agenda]`).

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

> **Privacy.** Git ignores `.env` and `output/`. LLM mode sends inputs to the configured provider. Use `--persona-mode local` for offline generation and keep real participant records out of this workflow.

---

## 3. One-Click Generation & Two-Folder Output Layout (Windows & macOS)

Once `OPENAI_API_KEY` is configured, you can generate paired `synthetic/` and `translated/` patient JSON files in one step:

### Windows (`run_generate_profile.bat`)

1. **Double-click `run_generate_profile.bat`** in File Explorer *(or run `.\run_generate_profile.bat` in PowerShell / Command Prompt)*.
2. A console window opens, samples **1 new stratified synthetic PSCI patient** from the 5-layer DAG (`rehab_eligible` prior, Axis A × Axis B × phase stratum, fresh random 9-digit seed), completes all **13 mandatory narrative fields** (including mandatory Section 3.8) and `patient_agenda`, removes temporary working files, and prints the saved paths.
3. Press any key to close the window (when double-clicked).

### macOS / Linux (`run_generate_profile.command`)

1. **Double-click `run_generate_profile.command`** in Finder *(if macOS Gatekeeper prompts on first download, Control-click -> **Open**, or run in Terminal)*:
   ```bash
   ./run_generate_profile.command
   ```
2. Terminal runs the exact same stratified 5-layer DAG + dual-LLM pipeline and prints the saved paths.

### Output Folder Layout (Strictly Two Folders, Zero Extra Files)

Under `output/` (or any custom `--out-dir`), the pipeline creates **only two folders** and **zero extra sidecar/wrapper files**:

```text
output/
├── synthetic/
│   ├── syn_0001.json              # Patient 1 raw 5-layer DAG data file (with full Axis A × Axis B stratum)
│   └── syn_0002.json              # Patient 2 raw 5-layer DAG data file (on next click or --n 2)
└── translated/
    ├── syn_0001.translated.json   # Patient 1 clean translated JSON (1_basic_info..8_personal_routines_and_style + patient_agenda)
    └── syn_0002.translated.json   # Patient 2 clean translated JSON
```

- **First click:** Saves **`output/synthetic/syn_0001.json`** and **`output/translated/syn_0001.translated.json`**.
- **Repeated clicks:** Never overwrites existing patients and never creates nested timestamp folders! Subsequent runs into the same `--out-dir` automatically advance to the next available patient index (`syn_0002`, `syn_0003`, …) with matching stems across `synthetic/` and `translated/`.

---

## 4. Axis A × Axis B Stratification (`stratum`) & Customizing Parameters

### How the default quota works

The default in `generate_profiles.py` and the two launchers is **2 stroke groups × 3 MoCA strata × 2 recovery phases** (`subacute` and `chronic`). The [120-case preset](synthetic_profile_generator/presets/quota_2x3x2_moca_strata.yaml) allocates 10 cases to each cell. Its explicit MoCA ≥ 12 condition also applies in `clinical_spectrum`, where natural sampling can produce scores of 8–11. These counts are design choices for coverage. Use `--mode natural` to draw without fixed cell counts.

An acute NIHSS band does not fix the VCI category in the generator. For a mild index stroke with major VCI, `G1.11` requires at least one modelled pathway such as recurrence, small-vessel disease, strategic infarction or low cognitive reserve. A severe stroke with mild VCI is also possible.

| Axis | Stratum | Definition |
|---|---|---|
| A, stroke group | `mild_stroke` | Index NIHSS 0–4 |
| A, stroke group | `modsev_stroke` | Index NIHSS ≥ 5, written into the quota as NIHSS 5–15 and NIHSS ≥ 16 in a fixed 7:3 mix |
| B, MoCA stratum | `moca22_25` | MoCA 22–25, `mild_vci`; mild cognitive impairment in the profile |
| B, MoCA stratum | `moca18_21` | MoCA 18–21, `mild_vci`; moderate cognitive impairment in the profile |
| B, MoCA stratum | `moca12_17` | MoCA 12–17, `major_vci` (12 is the `rehab_eligible` MoCA floor); major cognitive impairment in the profile |

**Three levels of cognitive impairment.** Every profile states its overall level in `3_cognition.impairment_level`: `mild` (MoCA 22–25), `moderate` (MoCA 18–21) or `major` (`major_vci`, MoCA 17 or below). This is a definition of this study. It is not taken from the MoCA publisher, whose bands are 18–25 mild, 10–17 moderate and below 10 severe, nor from VICCCS-2, which has no moderate level. The label is derived after sampling and changes no other value: a moderate profile still follows the everyday-function rules of `mild_vci`. `overall_vci` stays in the JSON as a sampler code and no longer appears in the prompts. Lock the level with `--where cognition.level=moderate`.

The MoCA strata group screening scores for sampling. `stroke_severity` (three NIHSS bands) and `cognitive_status` (mild / major VCI) stay in every `stratum` as descriptive fields. The cut-offs and their clinical sources are listed in [`presets/quota_2x3x2_moca_strata.yaml`](synthetic_profile_generator/presets/quota_2x3x2_moca_strata.yaml). This design replaced the earlier 3 stroke severities × 2 cognitive statuses × 2 phases default on 2026-12-18. The earlier cell names (e.g. `mild_stroke_major_vci`) remain valid for `--stratum`.

```json
{
  "stratum": {
    "cell": "modsev_stroke_moca18_21_chronic",
    "stroke_severity": "moderate",
    "cognitive_status": "mild_vci",
    "phase": "chronic",
    "locks": [
      "2_stroke_severity_course.nihss_severity=moderate",
      "3_cognition.overall_vci=mild_vci",
      "3_cognition.moca_total<=21",
      "2_stroke_severity_course.phase=chronic"
    ]
  }
}
```

*(Even when `--mode natural`, `--where`, or legacy Stage-1 files are used, `enrich_stratum()` derives `stroke_severity`, `cognitive_status`, `phase`, and canonical `cell` directly from the profile so `stratum` is never blank; that derived `cell` keeps the severity × VCI × phase form, e.g. `moderate_stroke_mild_vci_chronic`.)*

### Targeting Specific Strata, Generating `N` Patients, & DAG Queries

Both launchers (`run_generate_profile.bat` / `run_generate_profile.command`) and `profile_translator/tools/generate_profiles.py` accept all CLI options:

```bash
# Generate 5 stratified patients -> output/synthetic/syn_0001..0005.json & output/translated/syn_0001..0005.translated.json
.\run_generate_profile.bat --n 5
./run_generate_profile.command --n 5

# Balanced 12-patient cohort covering all 12 (2 stroke groups × 3 MoCA strata × 2 phases) strata (1 per cell)
python -B profile_translator/tools/generate_profiles.py --n 12 --seed 20261215 --out-dir output/balanced_12

# Target a specific 6-cell Axis A × Axis B combination (automatically balances subacute / chronic):
#   Choices: mild_stroke_moca22_25, mild_stroke_moca18_21, mild_stroke_moca12_17,
#            modsev_stroke_moca22_25, modsev_stroke_moca18_21, modsev_stroke_moca12_17
#   (the earlier names, e.g. mild_stroke_major_vci or severe_stroke_mild_vci, are still accepted)
python -B profile_translator/tools/generate_profiles.py --n 2 --stratum mild_stroke_moca12_17 --seed 101 --out-dir output/mild_moca12_17

# Target an exact 12-cell stratum (locking stroke group, MoCA stratum, AND recovery phase)
python -B profile_translator/tools/generate_profiles.py --n 1 --stratum modsev_stroke_moca22_25_subacute --out-dir output/custom_cell

# Full 120-patient quota of the default design (12 cells × 10; each modsev cell = 7 × NIHSS 5–15 + 3 × NIHSS ≥ 16)
python -B profile_translator/tools/generate_profiles.py \
  --quota-file synthetic_profile_generator/presets/quota_2x3x2_moca_strata.yaml \
  --out-dir output/moca_strata_120

# Use the 3×2 backbone quota preset (explicitly splits mild_stroke_major_vci into recurrent & strategic-infarct pathways)
python -B profile_translator/tools/generate_profiles.py \
  --quota-file synthetic_profile_generator/presets/quota_3x2_backbone.yaml \
  --out-dir output/backbone_12

# Fine-grained 5-layer DAG conditional query (--where)
python -B profile_translator/tools/generate_profiles.py \
  --n 4 \
  --seed 20261215 \
  --where stroke.phase=chronic stroke.severity=moderate cognition.overall=major_vci cognition.domains.executive=severe \
  --out-dir output/chronic_exec_4

# Wider clinical spectrum prior (includes non-English languages, mRS up to 5, severe aphasia)
python -B profile_translator/tools/generate_profiles.py \
  --n 5 \
  --population-mode clinical_spectrum \
  --where "basic.age>=60" "basic.age<=75" \
  --out-dir output/spectrum_5

# Sample without quota targets. Population eligibility and Gate 1 still apply.
python -B profile_translator/tools/generate_profiles.py --n 5 --mode natural --seed 7 --out-dir output/natural_5
```

### Offline Mode (Zero API Calls)

To test the entire pipeline offline without an API key (uses deterministic local narrative templates for all **13 mandatory narrative fields including Section 3.8** and rule-based `patient_agenda` derivation):

```bash
python -B profile_translator/tools/generate_profiles.py --n 3 --seed 42 --persona-mode local --out-dir output/offline_3
```

### Translating Existing Raw Stage-1 Profiles (`profile_translator/translate.py --clean-dir`)

If you already generated raw Stage-1 JSON files in a folder or batch file, pass `--clean-dir` to `profile_translator/translate.py` to output **only** clean `<case>.translated.json` files (with mandatory Section 3.8, embedded `patient_agenda`, no `salient_bottleneck_hints`, and zero sidecar report files):

```bash
python -B profile_translator/translate.py \
  --input output/synthetic \
  --persona-mode llm \
  --agenda-mode llm \
  --clean-dir output/translated
```

### CLI Reference (`generate_profiles.py` / Launchers)

| Flag | Default | Description |
|---|---|---|
| `--n N` | `1` | Number of patients to generate (writes `N` files in `synthetic/` and `N` matching files in `translated/`) |
| `--seed SEED` | random 9-digit | Integer seed for reproducible DAG sampling and stratum shuffling |
| `--out-dir DIR` (`--out-root`) | `output/` | Output root directory containing strictly `synthetic/` and `translated/` |
| `--out FILE` | none | Explicit `.json` path for a **single** translated patient (`--n 1` only) |
| `--stratum NAME` | 12-cell auto | Target a 6-cell Axis A × Axis B stratum (e.g., `modsev_stroke_moca18_21`) or 12-cell stratum (`..._subacute` / `..._chronic`); the earlier severity × VCI names are still accepted |
| `--mode {quota,query,natural}` | `quota` (12-cell) | Use `--mode natural` to sample without quota targets |
| `--quota-file YAML` | none | Custom quota YAML preset (e.g., `synthetic_profile_generator/presets/quota_2x3x2_moca_strata.yaml` or `quota_3x2_backbone.yaml`) |
| `--where EXPR [EXPR ...]` | none | 5-layer DAG conditional locks (e.g., `stroke.phase=chronic`, `basic.age>=65`) |
| `--cognition {mild,major}` | none | Shorthand conditional lock for `cognition.overall=mild_vci` or `major_vci` |
| `--population-mode {rehab_eligible,clinical_spectrum}` | `rehab_eligible` | 5-layer DAG population eligibility & TYB mixture prior |
| `--persona-mode {llm,local,check,draft}` | `llm` | Completes & validates all **13 mandatory narrative fields** (9 clinical + 4 Section 3.8 fields) via API (`llm`) or offline (`local`) |
| `--agenda-mode {auto,llm,local}` | `auto` | `auto` uses `llm` when `--persona-mode llm`, else `local` |
| `--no-agenda` | off | Leave `patient_agenda.items` empty (`[]`) |
| `--provider {auto,openai,openrouter}` | `auto` | Checks `OPENAI_API_KEY` first, then `OPENROUTER_API_KEY` |
| `--keep-intermediate` | off | Retain intermediate run work directory and sidecar reports for debugging |

---

## 5. Clean Translated JSON Structure (`output/translated/<case>.translated.json`)

Each file in `output/translated/<case>.translated.json` represents **strictly one patient** with **11 flat, clean top-level keys**—no outer wrapper, no embedded raw profile copy, and no hash/report clutter:

- **`7_self_perception` is streamlined to 5 keys:** Internal Stage-1 sampling hints (`salient_bottleneck_hints`) are **completely removed** from `<case>.translated.json`, leaving only `awareness`, `own_words_main_complaint`, `biggest_worry`, `rehab_goal`, and `strategies_in_use`.
- **`8_personal_routines_and_style` (Section 3.8) is ALWAYS mandatory:** Every translated patient JSON is guaranteed to include non-empty, validated third-person prose for all 4 Section 3.8 items (`everyday_rhythm`, `familiar_moment`, `habitual_outlook`, `interpersonal_style`), bringing mandatory personal narrative fields to **13 total** (`pre_stroke_work_and_roles`, `residual_physical_problems`, `mobility_and_social_change`, `who_helps_and_how`, `personality_or_behaviour_change`, the 4 `7_self_perception` personal narrative fields, and the 4 `8_personal_routines_and_style` fields).
- **`patient_agenda` is merged directly into the translated JSON:** No separate `patient_agendas.json` file is needed.

### Worked example

The offline command at the top of this page produces `output/readme_example/translated/syn_0001.translated.json` in a fresh directory. With seed 101, the raw case has **NIHSS 1, MoCA 14 and mRS 3**. Another person manages money and shopping, while medication and appointments require reminders. Severe attention impairment is paired with occasional topic drift and shorter, slower answers in the second half of a session.

<details>
<summary>View the complete translated JSON for this synthetic case</summary>

```json
{
  "id": "SYN-0001",
  "stratum": {
    "cell": "mild_stroke_moca12_17_subacute",
    "stroke_severity": "mild",
    "cognitive_status": "major_vci",
    "phase": "subacute",
    "locks": [
      "2_stroke_severity_course.nihss_severity=mild",
      "3_cognition.overall_vci=major_vci",
      "3_cognition.moca_total>=12",
      "2_stroke_severity_course.phase=subacute"
    ]
  },
  "1_basic_info": {
    "age": 84,
    "sex": "male",
    "ethnicity": "chinese",
    "education_years": 7,
    "language": "English",
    "married": false,
    "living_with_helper": true,
    "living_with_family": true,
    "caregiver_role": "An adult child is the main family caregiver.",
    "hypertension": false,
    "hyperlipidaemia": true,
    "diabetes": false,
    "pre_stroke_work_and_roles": "Before the stroke, he worked as a hawker stall cook and cooked and served regular customers at a neighbourhood hawker stall. At home, he shared a flat with his adult child's family and stayed active with errands and grandchildren before the stroke. He is now retired."
  },
  "2_stroke_severity_course": {
    "phase": "Subacute phase: about 1 to 6 months after the stroke, while recovery and adjustment to daily life are still actively under way.",
    "chronic_subphase": "not_applicable",
    "time_since_stroke_months": 2,
    "time_since_stroke_years": 0.17,
    "subtype": "Haemorrhagic stroke: a blood vessel in the brain burst and bled into or around the brain tissue (a brain bleed), rather than being blocked.",
    "recurrence": "First-ever stroke: no stroke before this one.",
    "nihss_severity": "Mild stroke at onset (National Institutes of Health Stroke Scale, NIHSS, 0 to 4 on hospital admission): a small initial neurological deficit.",
    "nihss_score": "NIHSS 1 at acute stroke onset (hospital admission), a mild initial neurological deficit on the National Institutes of Health Stroke Scale (0-42, higher is worse). This score shows how severe the stroke was at onset, not the present level of everyday disability; present function is given by the mRS below.",
    "hemisphere_archetype": "Posterior circulation stroke: the back of the brain (brainstem, cerebellum, occipital lobe or thalamus) was affected, often bringing poor balance and coordination (ataxia), loss of part of the visual field, or slurred speech.",
    "strategic_location": "none",
    "mrs_current": "mRS 3 on the modified Rankin Scale of current everyday independence (0-6): moderate disability; requires some help, but able to walk without assistance.",
    "residual_physical_signs": [
      "Ataxia or imbalance: unsteady walking and poorer balance or coordination, with a higher risk of falls.",
      "Dysarthria (a motor speech problem): speech sounds slurred or unclear out loud, but word choice and grammar stay intact; in this text-only dialogue write complete, well-formed sentences and do not imitate aphasia, garbled words or stuttering symbols."
    ],
    "residual_physical_problems": "Residual physical difficulties include unsteady walking balance, especially on uneven ground or turns; mildly slurred speech that becomes clearer when speaking more slowly. Walks short distances with a walking stick and needs steadying help for stairs or longer trips."
  },
  "3_cognition": {
    "overall_vci": "major_vci",
    "impairment_level": "Major cognitive impairment (post-stroke dementia level): thinking problems are clinically significant and clearly disrupt everyday activities such as handling money, medicines or appointments, apart from any physical weakness.",
    "major_vci_pathway": [
      "low_cognitive_reserve"
    ],
    "domains": {
      "executive": "Executive function intact: planning, organising and switching between tasks are not recorded as impaired.",
      "attention": "Severely reduced attention and processing speed: very slow to process information and able to hold focus only briefly; needs short, simple input one piece at a time.",
      "memory": "Memory intact: no recorded problem remembering recent events, conversations or plans.",
      "verbal_language": "Mildly reduced verbal language: converses clearly overall, with occasional hesitation finding a specific word or explaining a complex idea.",
      "visuospatial": "Moderately reduced visuospatial skills: often misjudges distance and space and has trouble finding the way or arranging objects, even in partly familiar places."
    },
    "moca_total": "MoCA 14/30 (Montreal Cognitive Assessment) from the clinical screening before the programme. This is a team record only: the score is not known to or recited by the patient, actual strengths and weaknesses follow the domain descriptions above, and item subscores are not inferred from the total.",
    "trajectory": "Cognition improving: thinking skills have been getting gradually better in recent months."
  },
  "4_daily_life_func": {
    "need_assistance_level": "Needs a little physical help or supervision with some basic self-care or walking, such as someone standing by during bathing or on stairs.",
    "cognitive_iadls": {
      "money": "Money, bills and banking are now handled by someone else.",
      "medication": "Takes own medicines but needs reminders, an alarm or a pill-box check to avoid missed or double doses.",
      "appointments": "Keeps appointments with reminders, a calendar or prompting from others; dates or times are sometimes forgotten without them.",
      "shopping": "Shopping is now done by someone else."
    },
    "rtw_readiness": "Retired from paid work; returning to work is not a current issue.",
    "mobility_and_social_change": "Goes out to the neighbourhood coffee shop or clinic about twice a week escorted by his adult daughter; stopped attending former standing community activities and avoids journeys with bus transfers.",
    "who_helps_and_how": "His adult daughter helps with heavier chores and keeps an eye on safe mobility. His adult daughter takes charge of household bills and banking and grocery shopping so nothing is missed or doubled up. His adult daughter gives verbal prompts and phone reminders for daily tablets and clinic appointments. A domestic helper in the flat handles routine cleaning, laundry, and meal preparation."
  },
  "5_emotion_associated": {
    "depression": "No low mood or depressive symptoms recorded; mood is generally steady.",
    "anxiety": "No notable anxiety recorded.",
    "fatigue": "No notable post-stroke fatigue recorded.",
    "sleep_disturbance": "No sleep problem recorded.",
    "personality_or_behaviour_change": "Tends to brush off reminders from his adult daughter as fussing or exaggeration."
  },
  "6_communication": {
    "aphasia": "No aphasia: understanding and sentence structure are intact.",
    "word_finding_or_repair": "Occasionally pauses for a word or rephrases a point, mostly in longer explanations.",
    "follow_up": "Follows more easily when the other person slows down, asks one thing at a time or repeats a point; this is a comprehension need, not a habit of asking for repetition, and an explicit request to repeat comes only sometimes, after long or complex questions.",
    "topic_maintenance": "Occasionally drifts to a related side topic on open-ended questions, and returns easily when gently guided.",
    "conversational_stamina": "Engaged at first, but tends to tire in the second half of a session: answers get shorter, slower or less detailed.",
    "turn_length": "Reply length varies: short answers to simple questions and a few sentences on familiar or meaningful topics."
  },
  "7_self_perception": {
    "awareness": "Reduced awareness of difficulties: tends to underestimate or play down problems that others notice, and may say things are fine or the same as before the stroke.",
    "own_words_main_complaint": "Blames small print for misreading the bill.",
    "biggest_worry": "Worries that his adult daughter will take over household finances unnecessarily over one small misreading.",
    "rehab_goal": "Check ordinary household expenses calmly without mixing up figures.",
    "strategies_in_use": "Puts paper bills in a tray on the table and asks his adult daughter to double-check amounts before paying."
  },
  "8_personal_routines_and_style": {
    "everyday_rhythm": "Usual day: keeps mornings for simple flat routines, breakfast, and clinic or neighbourhood errands, then stays indoors through the warmer afternoon hours. Energy habit: keeps a steady daytime pace without sudden afternoon crashes, pacing light tasks across the morning and afternoon. Sleep and evening habit: winds down around half past ten after television or quiet reading and sleeps through the night without needing long daytime naps. Rehab exercise habit: was given a home exercise sheet at hospital discharge and practises a few times a week between outpatient rehabilitation visits, with his adult daughter reminding him.",
    "familiar_moment": "A few weeks ago he misread a household bill total and almost paid the wrong amount; since then his adult daughter checks the statements each week so no payment goes astray.",
    "habitual_outlook": "Values self-reliance and equates asking for adjustments or outside services with admitting he can no longer manage.",
    "interpersonal_style": "Rarely raises complaints unprompted and answers broad questions with a brief \"everything is fine\", but answers honestly when asked one plain, concrete question at a time."
  },
  "patient_agenda": {
    "guidance": "These are things you care about. When it feels natural, they may show in what you say, choose or turn down. It’s fine if none come up. There’s no need to keep track or make anything happen. Don’t change the subject, force a disagreement or bring something up at the end just to cover it.",
    "items": [
      "Feeling sure of the figures when you look at household bills.",
      "Keeping a say in household spending even when your daughter helps with the bills.",
      "How much you value self-reliance."
    ]
  }
}
```

</details>

---

## 6. How to Use `<case>.translated.json` to Replace Scenario Prompts (`patient.txt` & `therapist.txt`)

Profile-neutral scenario prompt pairs (`patient.txt` and `therapist.txt`) keep scenario instructions in Sections 1, 2, 4 (`[General rules]`), and 5, while dynamically rendering `# 3 Patient profile` and `[Patient Agenda]` directly from `output/translated/<case>.translated.json` with strict role visibility:

| Rendered Section | Source Key in `<case>.translated.json` | `patient.txt` | `therapist.txt` |
|---|---|---|---|
| **`3.1 Basic information`** | `1_basic_info` | Included (`background for the role`) | Included (shared record) |
| **`3.2 Stroke and course`** | `2_stroke_severity_course` (+ comorbidities from `1_basic_info`) | Included (`background for the role`) | Included (shared record) |
| **`3.3 Cognitive profile`** | `3_cognition` | Included (`background for the role`) | Included (shared record) |
| **`3.4 Impact on daily life`** | `4_daily_life_func` | Included (`patient only`) | **Withheld** |
| **`3.5 Associated problems`** | `5_emotion_associated` | Included (`patient only`) | **Withheld** |
| **`3.6 The patient's own view`** | `7_self_perception` (5 clean keys; no `salient_bottleneck_hints`) | Included (`patient only`) | **Withheld** |
| **`3.7 Communication`** | `6_communication` | Included (`patient only`) | **Withheld** |
| **`3.8 Personal routines, experiences and interaction style`** | `8_personal_routines_and_style` (**4 mandatory items**: `Everyday rhythm`, `A familiar moment`, `Habitual outlook`, `Interpersonal style`) | **ALWAYS included (`patient only`; mandatory, never omitted)** | **Strictly withheld (0 lines)** |
| **`[Patient Agenda]`** (end of `# 4 Patient rules`, before `# 5 Session`) | `patient_agenda` (`guidance` + `items`) | Included when `items` non-empty (cleanly omitted if `[]`) | **Strictly withheld** |

### Method A — Direct Splicing with `splice_scenario_prompts()` (Recommended)

`splice_scenario_prompts()` accepts `output/translated/<case>.translated.json` directly, automatically builds mandatory `3.1`–`3.8` (`patient.txt`), `[Patient Agenda]` (`patient.txt`), and shared `3.1`–`3.3` (`therapist.txt`), asserts that mandatory Section 3.8 is present in `patient.txt` and completely absent from `therapist.txt`, and returns UTF-8 LF-normalized prompt texts:

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("profile_translator").resolve()))
from core.bundle import compute_finalized_manifest_hashes, splice_scenario_prompts

# 1. Load one clean translated patient JSON file
translated_path = Path("output/translated/syn_0001.translated.json")
translated_doc = json.loads(translated_path.read_text(encoding="utf-8"))

# 2. Load any profile-neutral scenario prompt pair (patient.txt & therapist.txt)
scenario_dir = Path("path/to/scenario_template")
patient_template = (scenario_dir / "patient.txt").read_text(encoding="utf-8")
therapist_template = (scenario_dir / "therapist.txt").read_text(encoding="utf-8")

# 3. Splice # 3 Patient profile (mandatory 3.1-3.8) + [Patient Agenda] into patient.txt,
#    and shared # 3 Patient profile (3.1-3.3 only, zero 3.8 leakage) into therapist.txt
new_patient_txt, new_therapist_txt = splice_scenario_prompts(
    patient_template,
    therapist_template,
    translated_doc,
)

# 4. Save the instantiated prompts with UTF-8 + LF line endings
case_stem = translated_path.name.removesuffix(".translated.json")
out_dir = Path("output/instantiated_scenarios") / f"{scenario_dir.name}_{case_stem}"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "patient.txt").write_bytes(new_patient_txt.encode("utf-8"))
(out_dir / "therapist.txt").write_bytes(new_therapist_txt.encode("utf-8"))

# Optional: compute SHA-256 manifest hashes (patient_sha256, therapist_sha256, agenda_sha256, etc.)
manifest_hashes = compute_finalized_manifest_hashes(new_patient_txt, new_therapist_txt)
print("Saved prompts to:", out_dir)
print("Manifest hashes:", manifest_hashes)
```

To instantiate **an entire cohort of translated patients** across a scenario template:

```python
for tr_file in sorted(Path("output/translated").glob("*.translated.json")):
    doc = json.loads(tr_file.read_text(encoding="utf-8"))
    p_txt, t_txt = splice_scenario_prompts(patient_template, therapist_template, doc)
    case_stem = tr_file.name.removesuffix(".translated.json")
    case_dir = Path("output/instantiated_cohort") / case_stem
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "patient.txt").write_bytes(p_txt.encode("utf-8"))
    (case_dir / "therapist.txt").write_bytes(t_txt.encode("utf-8"))
```

### Method B — Inspecting Pre-Rendered Markdown Replacement Blocks (`build_replacement_blocks()`)

If you want to inspect or cache the exact Markdown strings (`patient_section3_markdown` with mandatory `3.1`–`3.8`, `patient_agenda_markdown`, `therapist_section3_markdown` with `3.1`–`3.3` only, heading anchors, and SHA-256 hashes) before splicing:

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("profile_translator").resolve()))
from core.bundle import build_replacement_blocks, splice_scenario_prompts

translated_doc = json.loads(Path("output/translated/syn_0001.translated.json").read_text(encoding="utf-8"))
blocks = build_replacement_blocks(translated_doc)

# Mandatory Section 3.8 is always present in patient_section3_markdown and absent in therapist_section3_markdown:
assert "## 3.8 Personal routines, experiences and interaction style (patient only)" in blocks["patient_section3_markdown"]
assert "## 3.8" not in blocks["therapist_section3_markdown"]

# blocks can also be passed directly into splice_scenario_prompts():
# new_patient_txt, new_therapist_txt = splice_scenario_prompts(patient_template, therapist_template, blocks)
```

---

## 7. Repository Layout & Offline Tests

```text
synthetic_patient_generator/
├── run_generate_profile.bat         # Windows one-click launcher (CRLF)
├── run_generate_profile.command     # macOS / Linux one-click launcher (LF, chmod +x)
├── requirements.txt                 # PyYAML>=6.0
├── synthetic_profile_generator/     # Full 5-layer DAG PSCI generator (v2.0.1)
│   ├── synthetic.py                 # Stage-1 CLI (quota / query / natural / diagnostics)
│   ├── instantiate_persona.py       # Stage-2 persona & daily-habit instantiator
│   ├── render_prompts.py            # Offline role-prompt renderer & dictionary check
│   ├── evidence_bank.yaml           # Tier 1-4 clinical parameter bank
│   ├── persona_exemplars.yaml       # Stage-2 authoring exemplars
│   ├── presets/                     # quota_2x3x2_moca_strata.yaml, quota_3x2_backbone.yaml, quota_diverse_10.yaml
│   ├── engine/                      # dag_sampler, distributions, validators, exporters, diagnostics
│   └── tests/                       # Unit tests, Gate 1 checks and sampling diagnostics
└── profile_translator/              # Clinical dictionary & mandatory-3.8 translator (v0.1.0)
    ├── translate.py                 # Translator CLI (--clean-dir, --patients-only, --check-coverage)
    ├── tools/generate_profiles.py   # End-to-end two-folder (synthetic/ & translated/) generator
    ├── core/                        # bundle.py, translator.py, renderer.py, persona.py, agenda.py
    ├── spec/                        # 106-entry dictionary, 65-leaf field routing, scenarios
    └── tests/                       # Offline unit and mock-transport tests
```

Run the complete verification suites offline (0 real API calls, 0 network requests):

```bash
# 1. Verify dictionary coverage across all 32 categorical fields (106 Gate-A-verified phrases)
python -B synthetic_profile_generator/render_prompts.py --check-dictionary
python -B profile_translator/translate.py --check-coverage

# 2. Run all unit tests for both modules
python -B -m unittest discover -s synthetic_profile_generator/tests -v
python -B -m unittest discover -s profile_translator/tests -v

# 3. Check 5,000 synthetic draws per population mode and save aggregate Markdown and JSON
python -B synthetic_profile_generator/synthetic.py --diagnostics 5000 --seed 20261205 --report output/checks/monte_carlo.md
```

Check the final Gate 1 violation count and combined diagnostic status for **each** population mode. Rejected proposals are counted separately. The mRS reference probabilities now exclude 0 and are renormalised over eligible scores. These checks assess the implementation and sampling behaviour. The optional source-file hash test skips automatically when the separate literature archive is absent.

---

## Research Notice & License

All generated patient profiles and narratives are **100% synthetic research materials** sampled from published aggregate distributions and authoring priors; they contain zero real participant identifiers or individual patient records and are not validated for clinical diagnosis or treatment decisions.

Released under the [MIT License](LICENSE).
