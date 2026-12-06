# Fictional stroke rehabilitation role prompts

Create two English prompts for the same fictional rehabilitation conversation. Give `patient.txt` to the model playing the patient and `therapist.txt` to the model playing the therapist. This demonstration runs offline.

## Generate your first prompt pair

From this directory, use Python 3.10 or later. Install the dependency once, then run the generator.

```bash
python -m pip install -r requirements.txt
python synthetic.py --n 1 --seed 42 --with-persona --out output/profiles.json --role-prompts-dir output/check_in
```

Open `output/check_in/syn_0001/patient.txt` and `output/check_in/syn_0001/therapist.txt`. The JSON file contains the structured profile. The prompt directory also contains a manifest with the case and scenario identifiers and the hashes of the written prompt files.

Use `--n` to change the number of profiles. Use `--out-dir output/individual` in place of `--out output/profiles.json` to write one JSON per case. Omitting `--with-persona` leaves the narrative fields empty. The optional `--where cognition.overall=mild` or `--where cognition.overall=major` sets the cognitive category.

## Reuse profiles in another scenario

```bash
python render_prompts.py --input output/profiles.json --scenario smart_goal_s5 --out-dir output/goals
```

| Scenario | Conversation |
| --- | --- |
| `check_in_general` | Discuss daily functioning at home. |
| `smart_goal_s5` | Plan a personal SMART goal for the coming week. |

The patient receives all seven profile sections. The therapist receives the basic profile, stroke course and cognitive assessment, and can ask about the remaining information. The [field dictionary](prompt_assets/clinical_sp_dictionary.json) maps coded values to English phrases. The [layout](prompt_assets/profile_layout.json), [patient template](prompt_assets/patient_template.txt), [therapist template](prompt_assets/therapist_template.txt) and [scenario definitions](prompt_assets/scenarios/) determine how each prompt is assembled.

## What the cases represent

The demo combines authored categorical choices and everyday fictional details. A fixed seed reproduces a run with the same release. Categories can repeat when requesting many cases. The output does not estimate clinical frequencies, establish diagnostic thresholds, or reproduce the original study population or analysis.

```bash
python render_prompts.py --check-dictionary
python -m unittest discover -s tests -v
```
