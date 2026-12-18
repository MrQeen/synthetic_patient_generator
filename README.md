# Synthetic PSCI Patient Generator & Profile Translator

End-to-end pipeline for generating clinically coherent **post-stroke cognitive impairment (PSCI)** synthetic patient profiles via an **evidence-anchored 5-layer DAG engine** and translating each patient—with **mandatory 13-slot personal narrative completion (including mandatory Section 3.8)** and private **`patient_agenda`** derivation—into **strictly two clean folders** (`output/synthetic/` and `output/translated/`), ready to splice directly into simulated-patient (`patient.txt`) and therapist (`therapist.txt`) scenario prompts.

> **Two Clean Folders (`output/synthetic/` & `output/translated/`), One Patient per File, Zero Extra Files**
> - **`output/synthetic/<case>.json`** — Each patient's raw 5-layer DAG generated data file (e.g., `syn_0001.json`, `syn_0002.json`), including full **Axis A (`stroke_severity`) × Axis B (`cognitive_status`) × `phase` stratification (`stratum`)**.
> - **`output/translated/<case>.translated.json`** — Each patient's clean, flat translated JSON file (e.g., `syn_0001.translated.json`, `syn_0002.translated.json`) containing **`1_basic_info`** through **`8_personal_routines_and_style`** (mandatory Section 3.8) plus **`patient_agenda`**—with **no** outer wrapper, **no** embedded duplicate raw profile, **no** `salient_bottleneck_hints` clutter in `7_self_perception`, and **zero** extra sidecar files.

---

## Architecture Overview

This repository integrates the full two-module pipeline:

1. **[`synthetic_profile_generator/`](synthetic_profile_generator/README.md) — Full 5-Layer Evidence-Anchored DAG Generator (`v2.0.1`)**
   - Samples structured 7-block PSCI clinical skeletons (`1_basic_info` through `7_self_perception`) from [`evidence_bank.yaml`](synthetic_profile_generator/evidence_bank.yaml) with explicit Tier 1–4 literature/aggregate provenance (`rehab_eligible` and `clinical_spectrum` population priors).
   - Supports **12-cell Axis A (stroke group: index NIHSS 0–4 vs ≥ 5) × Axis B (MoCA stratum: 22–25 / 18–21 / 12–17) × `stroke.phase` stratified quota sampling** (default in the one-click pipeline), custom quota presets ([`presets/`](synthetic_profile_generator/presets/)), exact conditional posterior rejection sampling (`query` with `--where` locks), and unconstrained population sampling (`--mode natural`).
   - Enforces **Gate 1** clinical coherence rules (`G1.1`–`G1.11`, e.g., lesion laterality vs. hemiparesis/aphasia, VICCCS domain-to-MoCA/IADL alignment, mild-stroke major-VCI causal pathways), optional **Gate 2** non-identity screening, and optional **Stage 2** deterministic/LLM persona instantiation ([`persona_exemplars.yaml`](synthetic_profile_generator/persona_exemplars.yaml), `P2.1`–`P2.7`).
2. **[`profile_translator/`](profile_translator/README.md) — Clinical Dictionary + Mandatory Section 3.8 Narrative & Agenda Translator (`v0.1.0`)**
   - Translates all 32 categorical clinical fields into natural actor/clinician English via a **105-entry Gate-A-verified dictionary** ([`clinical_sp_dictionary.json`](profile_translator/spec/clinical_sp_dictionary.json)) plus deterministic score templates (acute-onset NIHSS, current mRS, screening MoCA), and strips internal Stage-1 sampling hints (`7_self_perception.salient_bottleneck_hints`) from the translated output.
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

> **Privacy & Git Safety:** Both `.env` and `output/` are listed in `.gitignore`, so your API keys and generated patient files stay strictly on your local machine.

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

### Why `stratum` Combines Stroke Severity (Axis A) and Cognitive Status (Axis B)

In clinical post-stroke cognitive impairment (PSCI) cohorts, **acute index-stroke neurological severity (Axis A: `stroke.severity` — admission NIHSS `mild` 0–4, `moderate` 5–15, `severe` > 15)** and **post-stroke cognitive status (Axis B: `cognition.overall` — `mild_vci` vs. `major_vci`)** have a **probabilistic association rather than a 1-to-1 deterministic relationship**:

- **Mild stroke with Major VCI (`mild_stroke_major_vci`):** A patient with a mild acute motor/NIHSS presentation can still develop Major VCI (post-stroke dementia level) through clinically established pathways enforced by **Gate 1 rule `G1.11`**—specifically recurrent stroke (`recurrent_stroke`), cumulative subcortical small-vessel disease (`subcortical_svd`), a strategic thalamic or medial-temporal infarct (`strategic_infarct`), or low pre-stroke cognitive reserve (`low_cognitive_reserve`).
- **Severe stroke with Mild VCI (`severe_stroke_mild_vci`):** Conversely, a patient with a severe acute focal deficit can remain at the Mild VCI level when key language/executive networks and cognitive reserve are relatively preserved.

If you sample unconditionally (`--mode natural`), draws cluster in modal combinations and leave `stratum.locks` empty. Therefore, `generate_profiles.py` (and both one-click launchers) **defaults to 12-cell stratified quota sampling** across **2 stroke groups × 3 MoCA strata × 2 recovery phases (`subacute`, `chronic`)**, using exact conditional rejection sampling in the 5-layer DAG so **every patient in both `synthetic/` and `translated/` carries an explicit, non-empty `stratum`**:

| Axis | Stratum | Definition |
|---|---|---|
| A, stroke group | `mild_stroke` | Index NIHSS 0–4 |
| A, stroke group | `modsev_stroke` | Index NIHSS ≥ 5, written into the quota as NIHSS 5–15 and NIHSS ≥ 16 in a fixed 7:3 mix |
| B, MoCA stratum | `moca22_25` | MoCA 22–25, `mild_vci` |
| B, MoCA stratum | `moca18_21` | MoCA 18–21, `mild_vci` |
| B, MoCA stratum | `moca12_17` | MoCA 12–17, `major_vci` (12 is the `rehab_eligible` MoCA floor) |

The MoCA strata are screening-score strata, not a diagnostic grading. `stroke_severity` (three NIHSS bands) and `cognitive_status` (mild / major VCI) stay in every `stratum` as descriptive fields. The cut-offs and their clinical sources are listed in [`presets/quota_2x3x2_moca_strata.yaml`](synthetic_profile_generator/presets/quota_2x3x2_moca_strata.yaml). This design replaced the earlier 3 stroke severities × 2 cognitive statuses × 2 phases default on 2026-12-18; the earlier cell names (e.g. `mild_stroke_major_vci`) remain valid for `--stratum`.

```json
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
  --where basic.age>=60 basic.age<=75 \
  --out-dir output/spectrum_5

# Unconstrained epidemiological prior (--mode natural; stratum metadata is still auto-populated)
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
| `--mode {quota,query,natural}` | `quota` (12-cell) | Sampling mode; pass `--mode natural` for unconstrained epidemiological sampling |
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

```json
{
  "id": "SYN-0001",
  "stratum": {
    "cell": "mild_stroke_major_vci_subacute",
    "stroke_severity": "mild",
    "cognitive_status": "major_vci",
    "phase": "subacute",
    "locks": [
      "2_stroke_severity_course.nihss_severity=mild",
      "3_cognition.overall_vci=major_vci",
      "2_stroke_severity_course.phase=subacute"
    ]
  },
  "1_basic_info": {
    "age": 69,
    "sex": "male",
    "ethnicity": "chinese",
    "education_years": 10,
    "language": "English",
    "married": true,
    "living_with_helper": false,
    "living_with_family": true,
    "caregiver_role": "Spouse or partner is the main caregiver.",
    "hypertension": true,
    "hyperlipidaemia": true,
    "diabetes": false,
    "pre_stroke_work_and_roles": "Retired store supervisor who used to check delivery dockets and handle household utility bills with his wife."
  },
  "2_stroke_severity_course": {
    "phase": "Subacute phase: between 2 weeks and 6 months after the stroke, when active recovery and rehabilitation are still under way.",
    "time_since_stroke_months": 4,
    "time_since_stroke_years": 0.33,
    "subtype": "Ischaemic stroke: a blood clot or narrowed artery blocked blood flow to part of the brain.",
    "recurrence": "Recurrent stroke: has had at least one earlier stroke before the most recent event.",
    "nihss_severity": "Mild stroke at onset (National Institutes of Health Stroke Scale, NIHSS, 0 to 4 on hospital admission): limited initial neurological deficit.",
    "nihss_score": "NIHSS 3 at acute stroke onset (hospital admission), a mild initial neurological deficit on the National Institutes of Health Stroke Scale (0-42, higher is worse). This score shows how severe the stroke was at onset, not the present level of everyday disability; present function is given by the mRS below.",
    "hemisphere_archetype": "Subcortical or small-vessel stroke pattern: affects deep white-matter pathways; commonly slows thinking and executive control without classic cortical aphasia or neglect.",
    "strategic_location": "none",
    "mrs_current": "mRS 2 on the modified Rankin Scale of current everyday independence (0-6): slight disability; unable to carry out all previous activities, but able to look after own affairs without assistance.",
    "residual_physical_signs": [
      "Mild balance unsteadiness when turning quickly or walking on uneven ground."
    ],
    "residual_physical_problems": "Walks independently indoors and around the block at an unhurried pace, pausing briefly when turning corners."
  },
  "3_cognition": {
    "overall_vci": "Major vascular cognitive impairment (post-stroke dementia level): thinking problems are clinically significant and clearly disrupt everyday activities such as handling money, medicines or appointments, apart from any physical weakness.",
    "major_vci_pathway": [
      "recurrent_stroke",
      "subcortical_svd"
    ],
    "domains": {
      "executive": "Moderately reduced executive function: clear difficulty planning multi-step tasks, organising steps in order, or adapting when plans change.",
      "attention": "Mildly reduced attention and processing speed: takes slightly longer to follow rapid conversation or multi-part instructions, especially when tired.",
      "memory": "Moderately reduced memory: often forgets recent conversations, messages or errands unless written down and prompted.",
      "verbal_language": "Verbal language intact: understanding, word-finding and sentence formation are not recorded as impaired.",
      "visuospatial": "Visuospatial skills intact: judging space, layout and object position is not recorded as impaired."
    },
    "moca_total": "MoCA 18/30 (Montreal Cognitive Assessment) from the clinical screening before the programme. This is a team record only: the score is not known to or recited by the patient, actual strengths and weaknesses follow the domain descriptions above, and item subscores are not inferred from the total.",
    "trajectory": "Cognition stable: thinking abilities have remained steady over recent weeks."
  },
  "4_daily_life_func": {
    "need_assistance_level": "Independent in basic self-care such as washing, dressing and eating, while needing reminders or supervision for complex household tasks.",
    "cognitive_iadls": {
      "money": "Needs help or double-checking for bills, banking and larger payments, while handling small cash purchases.",
      "medication": "Needs a pillbox setup or reminders from someone else to take medicines accurately on schedule.",
      "appointments": "Needs someone else to track clinic dates and remind them ahead of time.",
      "shopping": "Can pick up a few familiar items nearby with a short written list, while larger shopping is shared."
    },
    "rtw_readiness": "Retired from paid work; returning to work is not a current issue.",
    "mobility_and_social_change": "Still goes downstairs for morning kopitiam tea on familiar paths, though he avoids crowded bus interchanges and busy errands.",
    "who_helps_and_how": "His wife sets out his weekly pillbox, checks utility bills before payment, and writes clinic dates on the kitchen wall calendar."
  },
  "5_emotion_associated": {
    "depression": "Mild low mood: occasional discouragement about slower thinking, without pervasive hopelessness.",
    "anxiety": "Mild situational worry about making mistakes with tablets or household bills.",
    "fatigue": "Mild post-stroke fatigue: manageable during quiet morning routines, with mental tiredness building late in the afternoon.",
    "sleep_disturbance": "No significant sleep disturbance recorded.",
    "personality_or_behaviour_change": "Slightly quieter and more cautious when given multi-step instructions, preferring one clear point at a time."
  },
  "6_communication": {
    "aphasia": "No aphasia: understanding and sentence structure are intact.",
    "word_finding_or_repair": "Word-finding pauses or self-corrections are rare.",
    "follow_up": "Follows clear everyday questions well, needing an occasional recap only when several steps are bundled together.",
    "topic_maintenance": "Stays on topic well.",
    "conversational_stamina": "Maintains steady focus through most of a session, slowing slightly toward the end.",
    "turn_length": "Reply length varies: short answers to simple questions and a few sentences on familiar or meaningful topics."
  },
  "7_self_perception": {
    "awareness": "Partial awareness: notices some everyday slips such as forgetting a message, while underestimating how much structure comes from family reminders.",
    "own_words_main_complaint": "Says his head feels slower when juggling two tasks at once and that recent reminders slip away if nobody writes them down.",
    "biggest_worry": "Worries about mixing up his morning tablets again and making his wife hover over every small routine.",
    "rehab_goal": "Wants a simple, reliable way to check off his own morning tablets and daily errands without constant prompting.",
    "strategies_in_use": "Checks the kitchen wall calendar over breakfast and carries a small folded note slip when picking up bread downstairs."
  },
  "8_personal_routines_and_style": {
    "everyday_rhythm": "Keeps mornings for breakfast, light flat tidying and a short walk downstairs, then rests indoors through the warmer mid-afternoon hours before watching evening news with his wife.",
    "familiar_moment": "A few weeks ago he reached for his morning tablets twice after losing track of whether he had eaten breakfast, prompting his wife to keep the weekly pillbox beside the kettle.",
    "habitual_outlook": "Values practical self-reliance in familiar household routines and dislikes feeling supervised over small everyday tasks.",
    "interpersonal_style": "Polite and understated at first, giving brief reassuring answers to broad questions while opening up honestly when asked concrete, one-step questions about daily routines."
  },
  "patient_agenda": {
    "guidance": "These are things you care about. When it feels natural, they may show in what you say, choose or turn down. It’s fine if none come up. There’s no need to keep track or make anything happen. Don’t change the subject, force a disagreement or bring something up at the end just to cover it.",
    "items": [
      "Having a say in your own morning tablet routine without constant reminders.",
      "Showing your wife you can still handle simple daily errands safely."
    ]
  }
}
```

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
│   └── tests/                       # 87 unit & statistical validation tests
└── profile_translator/              # Clinical dictionary & mandatory-3.8 translator (v0.1.0)
    ├── translate.py                 # Translator CLI (--clean-dir, --patients-only, --check-coverage)
    ├── tools/generate_profiles.py   # End-to-end two-folder (synthetic/ & translated/) generator
    ├── core/                        # bundle.py, translator.py, renderer.py, persona.py, agenda.py
    ├── spec/                        # 105-entry dictionary, 64-leaf field routing, scenarios
    └── tests/                       # 83 offline unit & mock-transport tests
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
