# Profile translator

Turn a saved, seven-section synthetic stroke profile into English patient and therapist role prompts. This tool runs offline with Python 3.10 or newer, the bundled [phrase dictionary](spec/clinical_sp_dictionary.json), [field rules](spec/field_routing.json) and [scenarios](spec/scenarios). It can read a case from any compatible generator. No API credentials, network connection or sampling parameters are needed.

## Quick start

Run these commands from the root of the repository. The first creates three example profiles with the sibling generator. If you already have synthetic profiles, start with the second command and use their path as `--input`.

```sh
python synthetic_profile_generator/synthetic.py --n 3 --seed 42 --out work/profiles.json
python profile_translator/translate.py --input work/profiles.json --output work/translation --scenario check_in_general --emit-instances
```

For the first case, open `work/translation/instances/syn_0001/patient.txt` and `therapist.txt` in the same directory. Give each role its own file. Both receive the shared background and clinical screening sections. The patient's account of daily life, emotion, communication and self-perception is available only to the patient role. The supplied scenarios are `check_in_general` and `smart_goal_s5`.

## Input and output

Pass one JSON profile, a batch with a `profiles` list, a JSON array of profiles, or a directory of individual JSON profiles. The public field list describes the 57 fields the role prompts use across seven clinical sections. Fields outside this list are ignored. Each section must be a JSON object. A categorical field is looked up by its full field path and raw value. Numbers, text and scale scores are processed according to the rules. Inputs are read without modification.

| Generated file | Use |
| --- | --- |
| `translated_profiles/<case>.translated.json` | Read the translated values for a case |
| `section3/<case>.section3.json` | Access shared and patient-only sections programmatically |
| `instances/<case>/patient.txt` and `therapist.txt` | Use complete role prompts when `--emit-instances` is set |
| `instances/manifest.json` | Match prompt files to profiles and scenarios and verify their SHA-256 hashes |

To save two scenarios for the same cases in one folder, pass `--instance-id-template "{case}_{scenario}"` on both runs. Existing output files for the same case and scenario can be replaced. Use synthetic inputs only. These research scenarios have no established diagnostic or treatment validity.

## Vocabulary and tests

The bundled dictionary provides 105 phrases for 32 categorical fields. The generator includes its own copy. For an extension, copy the translator dictionary, add the field and value, and pass its path with `--dictionary`. Unknown categorical values cause an error by default. The optional `--allow-unresolved` flag writes a literal description for an unrecognised code.

To check the phrase style and coverage against the bundled vocabulary and run the offline tests:

```sh
python profile_translator/translate.py --check-coverage
python -m unittest discover -s profile_translator/tests -v
```

The tests create their own small synthetic cases and require no pre-existing case files.
