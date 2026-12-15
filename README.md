# Synthetic Patient Generator & Profile Translator

Generate a fictional post-stroke cognitive rehabilitation patient profile and translate it—with dual-LLM narrative persona completion and patient agenda derivation—into **one single consolidated JSON file** (`psci_profile_bundle/1.0`) ready to splice directly into simulated-patient and therapist scenario prompts.

This repository combines two coordinated modules:

- **[`synthetic_profile_generator/`](synthetic_profile_generator/README.md)** — Samples a structured 7-block fictional stroke rehabilitation case (`1_basic_info` through `7_self_perception`). The public generator uses unweighted fictional combinations whose frequencies do not estimate clinical prevalence.
- **[`profile_translator/`](profile_translator/README.md)** — Translates the coded 7-block profile into natural clinical English using a 105-entry Gate-A-verified dictionary, completes the 9 personal narrative fields and up to 5 private `[Patient Agenda]` priorities via LLM (or offline templates), and packages drop-in Markdown replacement blocks for `patient.txt` (Section 3 + `[Patient Agenda]`) and `therapist.txt` (shared Section 3.1–3.3).

---

## 1. Quick Setup

1. **Install Python 3.10+** and install dependencies from the repository root:

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your OpenAI API key** using either method:
   - **Option A (`.env` file in the repository root, recommended for one-click scripts):**
     Create a file named `.env` in the root of this repository containing:
     ```ini
     OPENAI_API_KEY=your_openai_api_key_here
     ```
     *(Optional: add `OPENAI_MODEL=gpt-4o` to override the default OpenAI model. `OPENROUTER_API_KEY` is also supported if you prefer OpenRouter.)*
   - **Option B (terminal environment variable):**
     ```bash
     # macOS / Linux
     export OPENAI_API_KEY=your_openai_api_key_here
     ```
     ```powershell
     # Windows PowerShell
     $env:OPENAI_API_KEY = "your_openai_api_key_here"
     ```

   > `.env` and `output/` are git-ignored so your API key and generated bundles stay local.

---

## 2. One-Click Usage

Once `OPENAI_API_KEY` is set, generate a complete single-JSON patient profile bundle in `output/` with one click:

- **Windows:** Double-click **`run_generate_profile.bat`** (or run `.\run_generate_profile.bat` in PowerShell / Command Prompt).
- **macOS / Linux:** Double-click **`run_generate_profile.command`** in Finder, or run in Terminal:
  ```bash
  ./run_generate_profile.command
  # or:
  bash run_generate_profile.command
  ```

Both launchers run `synthetic_profile_generator` + `profile_translator` in dual-LLM mode (`--persona-mode llm --agenda-mode llm`), clean up temporary intermediate files, save **one consolidated JSON file** into `output/` (e.g., `output/syn_0001_profile_bundle.json`), and print its exact path.

---

## 3. Consolidated Single-JSON Schema (`psci_profile_bundle/1.0`)

Each generated bundle is a self-contained JSON document with `schema: "psci_profile_bundle/1.0"`. When generating a single case (`--n 1`, `single_profile: true`), the case fields are available both at the top level and inside `cases[0]`; when generating multiple cases (`--n N`), iterate over `cases`:

```json
{
  "schema": "psci_profile_bundle/1.0",
  "translator_version": "0.1.0",
  "created_at_utc": "2026-12-15T15:30:00+00:00",
  "provider": "openai",
  "profile_count": 1,
  "single_profile": true,
  "profile_id": "SYN-0001",
  "case_key": "syn_0001",
  "replacement": {
    "patient_section3_markdown": "# 3 Patient profile\n\nUse this full record to portray the person...",
    "patient_agenda_markdown": "[Patient Agenda]\nThe following points reflect what matters to this person...\n- ...",
    "therapist_section3_markdown": "# 3 Patient profile\n\nClinical information available to the therapist...",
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
    "schema": "patient_agenda/1.0",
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
  "section3": { "schema": "section3/1", "...": "..." },
  "translated_profile": { "id": "SYN-0001", "...": "..." },
  "raw_profile": { "id": "SYN-0001", "...": "..." },
  "hashes": { "...": "..." },
  "completeness": { "ready": true, "...": "..." },
  "usage": { "api_calls": 2, "...": "..." },
  "cases": [ { "...": "same per-case structure" } ]
}
```

### Splicing `replacement` Blocks into Scenario Prompts

The `replacement` object maintains strict information asymmetry between patient and therapist prompts:

| Key | Target File & Location | Contents |
|---|---|---|
| `replacement.patient_section3_markdown` | `patient.txt`: replaces `# 3 Patient profile` up to `# 4 Patient rules` | Patient actor intro + `3.1`–`3.3 (background for the role)` + `3.4`–`3.7 (patient only)` (+ `3.8` when personal routines/anchors are present) |
| `replacement.patient_agenda_markdown` | `patient.txt`: replaces `[Patient Agenda]` at the end of Section 4, right before `# 5 Session` | `[Patient Agenda]` guidance + 1–5 bullet items (or `""` when 0 items, omitting the block) |
| `replacement.therapist_section3_markdown` | `therapist.txt`: replaces `# 3 Patient profile` up to `# 4 Therapist rules` | Therapist intro + shared `3.1`–`3.3` clinical summary only (no private patient complaints, worries, or agenda) |

You can splice these blocks directly in your own replacement script using `replacement.anchors`, or call the built-in Python helper:

```python
import json
from pathlib import Path
from profile_translator.core.bundle import splice_scenario_prompts

bundle = json.loads(Path("output/syn_0001_profile_bundle.json").read_text(encoding="utf-8"))
new_patient_txt, new_therapist_txt = splice_scenario_prompts(
    Path("path/to/scenario/patient.txt").read_text(encoding="utf-8"),
    Path("path/to/scenario/therapist.txt").read_text(encoding="utf-8"),
    bundle["replacement"],
)
```

---

## 4. Command-Line Options

Run `profile_translator/tools/generate_one_bundle.py` directly for custom seeds, batch sizes, cognition filters, or offline testing:

```bash
# Default: 1 profile, random seed, dual-LLM mode -> output/syn_0001_profile_bundle.json
python -B profile_translator/tools/generate_one_bundle.py

# Fixed seed and custom output file path
python -B profile_translator/tools/generate_one_bundle.py --seed 42 --out output/seed42_bundle.json

# Filter by cognition category (mild or major) or generate N cases into one bundle
python -B profile_translator/tools/generate_one_bundle.py --n 3 --cognition mild --seed 17 --out output/mild3_bundle.json

# Offline local mode (0 API calls; uses local deterministic templates & rules)
python -B profile_translator/tools/generate_one_bundle.py --seed 42 --persona-mode local --out output/offline_bundle.json
```

| Flag | Default | Description |
|---|---|---|
| `--n N` | `1` | Number of synthetic profiles to sample and bundle |
| `--seed SEED` | random 9-digit | Integer seed for reproducible profile sampling |
| `--out FILE` | `output/<case>_profile_bundle.json` | Exact path for the consolidated output JSON file |
| `--out-dir DIR` | `output/` | Output directory when `--out` is omitted |
| `--persona-mode {llm,local,check,draft}` | `llm` | `llm` completes the 9 narrative fields via API; `local` completes them offline |
| `--agenda-mode {auto,llm,local}` | `auto` | `auto` uses `llm` when `--persona-mode llm`, otherwise `local` |
| `--no-agenda` | off | Omit `[Patient Agenda]` derivation |
| `--provider {auto,openai,openrouter}` | `auto` | Auto-detects `OPENAI_API_KEY` first, then `OPENROUTER_API_KEY` |
| `--cognition {mild,major}` | none | Restrict generated profiles to mild or major VCI |
| `--keep-intermediate` | off | Keep intermediate Stage-1 raw JSON and folder outputs alongside the bundle |

To translate an existing Stage-1 profile JSON directly without running the generator:

```bash
python -B profile_translator/translate.py \
  --input path/to/raw_profile.json \
  --persona-mode llm \
  --agenda-mode llm \
  --single-json \
  --bundle-out output/translated_bundle.json
```

---

## 5. Running Tests

Both test suites run completely offline with zero real API calls:

```bash
python -B -m unittest discover -s synthetic_profile_generator/tests -v
python -B -m unittest discover -s profile_translator/tests -v
```

---

## License

Released under the [MIT License](LICENSE).
