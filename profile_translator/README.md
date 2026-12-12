# Profile translator

Turn seven-section synthetic stroke profiles into English patient and therapist role prompts. Translation runs offline on Python 3.10 or newer using the bundled [phrase dictionary](spec/clinical_sp_dictionary.json), [field rules](spec/field_routing.json) and [scenarios](spec/scenarios).

## Quick start

Run from the repository root. To create 12 fictional cases, fill their narratives from local templates, check the results and export both sets of prompts, run the following commands. The generator uses PyYAML. Translating existing files needs only Python.

```sh
python -m pip install -r requirements.txt
python profile_translator/tools/generate_and_translate.py --n 12 --seed 42 --emit-instances --out-root output/demo
```

Open `output/demo/run_summary.json` to check the counts. The first prompt pair is in `output/demo/translated/instances/syn_0001/`. Give each role its own file. Both receive the shared background and clinical screening sections. Only the patient receives the private sections about daily life, emotion, communication and self-perception. Choose a fresh destination for each batch.

To translate an existing batch, pass the original profiles with numeric scores. The bundled templates use the patient's voice, so the example below accepts a first-person complaint.

```sh
python profile_translator/translate.py --input output/demo/profiles --output output/goals --scenario smart_goal_s5 --allow-first-person --emit-instances
```

## Complete and check a case

The default `--persona-mode check` requires nine single-line descriptions covering previous work, physical difficulties, changes in mobility and social life, help at home, changes in behaviour, the person's main complaint, biggest worry, rehabilitation goal and strategies already used. Describe the complaint in the third person unless using `--allow-first-person`. The one-step example accepts the first-person style of the bundled templates.

To preview incomplete inputs, select `--persona-mode draft`. Check `completeness_report.json` for missing fields, conflicts, untranslated codes and placement in the shared or private sections. A failed check returns status 2 and blocks the whole batch in check mode. Drafts can be written even if `ready` is false. These checks cover structure and a few explicit contradictions. They do not establish clinical plausibility.

To supply missing text, pass `--patches` with a JSON file like this partial example. Match the case ID and use the full field paths marked with `narrative_section` in the field rules.

```json
{
  "profiles": [
    {
      "id": "SYN-0001",
      "patch": {
        "7_self_perception.rehab_goal": "She would like to do her own shopping again."
      }
    }
  ]
}
```

Patches fill gaps only. The translator flags conflicts with existing text. Successful checks export a reusable patch bundle with a SHA-256 fingerprint of each case's structured fields. Reuse it with the same original profiles and a different output directory. For the one-step command, passing `--patches` replaces the template step. Use the same seed and generator version when replaying a batch.

## Input and output

Pass one JSON profile, a batch with a `profiles` list, a JSON array of profiles, or a directory of individual JSON profiles. The public field list describes the 57 fields the role prompts use across seven clinical sections. Fields outside this list are ignored. Each section must be a JSON object. A categorical field is looked up by its full field path and raw value. Numbers, text and scale scores are processed according to the rules. Inputs are read without modification.

| Generated file | Use |
| --- | --- |
| `completeness_report.json` | Inspect case-level checks and counts before using a batch |
| `persona_patches.json` | Reuse checked narratives with matching structured cases |
| `translated_profiles/<case>.translated.json` | Read the translated values for a case |
| `section3/<case>.section3.json` | Access shared and patient-only sections programmatically |
| `instances/<case>/patient.txt` and `therapist.txt` | Use complete role prompts when `--emit-instances` is set |
| `instances/manifest.json` | Match prompt files to profiles and scenarios and verify their SHA-256 hashes |

To save two scenarios for the same cases in one folder, pass `--instance-id-template "{case}_{scenario}"` on both runs. Existing output files for the same case and scenario can be replaced. Use synthetic inputs only. These research scenarios have no established diagnostic or treatment validity.

## Vocabulary and tests

The bundled dictionary provides 105 phrases for 32 categorical fields. The generator includes its own copy. For an extension, copy the translator dictionary, add the field and value, and pass its path with `--dictionary`. Unknown categorical values cause an error by default. Use `--allow-unresolved --persona-mode draft` to preview a literal description for an unrecognised code.

To check the phrase style and coverage against the bundled vocabulary and run the offline tests:

```sh
python profile_translator/translate.py --check-coverage
python -m unittest discover -s profile_translator/tests -v
```

The tests create their own small synthetic cases and require no pre-existing case files.
