#!/usr/bin/env bash
set -uo pipefail

# One-click PSCI synthetic patient generator + translator (macOS / Linux)
# Outputs strictly two clean folders under output/ (zero extra files):
#   output/synthetic/<case>.json            (raw 5-layer DAG profile with Axis A x Axis B stratum)
#   output/translated/<case>.translated.json (clean translated profile with mandatory Section 3.8 & patient_agenda)

cd "$(dirname "$0")" || exit 1
ROOT_DIR="$(pwd)"

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

GEN_SCRIPT="$ROOT_DIR/synthetic_profile_generator/synthetic.py"
PROFILE_SCRIPT="$ROOT_DIR/profile_translator/tools/generate_profiles.py"
OUT_DIR="$ROOT_DIR/output"

if [ ! -f "$GEN_SCRIPT" ]; then
  echo "[ERROR] Generator script not found: $GEN_SCRIPT" >&2
  exit 1
fi
if [ ! -f "$PROFILE_SCRIPT" ]; then
  echo "[ERROR] Profile translator script not found: $PROFILE_SCRIPT" >&2
  exit 1
fi

PYTHON_BIN=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "========================================================================" >&2
  echo " [ERROR] Python 3.10+ (python3) was not found on PATH." >&2
  echo "========================================================================" >&2
  echo " Install Python 3.10+ from https://www.python.org/ or via Homebrew:" >&2
  echo "   brew install python" >&2
  echo " Then install dependencies:" >&2
  echo "   pip3 install -r requirements.txt" >&2
  echo "========================================================================" >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c "import yaml" >/dev/null 2>&1; then
  echo "========================================================================" >&2
  echo " [ERROR] Missing dependency: PyYAML is not installed for $PYTHON_BIN." >&2
  echo "========================================================================" >&2
  echo " Install dependencies from the repository root:" >&2
  echo "   $PYTHON_BIN -m pip install -r requirements.txt" >&2
  echo "========================================================================" >&2
  exit 1
fi

if [ "$#" -eq 0 ]; then
  "$PYTHON_BIN" -B -c "import sys; sys.path.insert(0, '$ROOT_DIR/profile_translator'); import translate as t; cfg = t.load_config(); _, _, k = t.resolve_llm_config(cfg); raise SystemExit(0 if k else 2)" >/dev/null 2>&1
  if [ "$?" -eq 2 ]; then
    echo "========================================================================" >&2
    echo " [ERROR] OPENAI_API_KEY is not configured." >&2
    echo "========================================================================" >&2
    echo " Set your API key using ONE of these two methods:" >&2
    echo "" >&2
    echo "   1. Create a .env file in this folder:" >&2
    echo "        $ROOT_DIR/.env" >&2
    echo "      containing:" >&2
    echo "        OPENAI_API_KEY=your_openai_api_key_here" >&2
    echo "      (or OPENROUTER_API_KEY=your_openrouter_key_here)" >&2
    echo "" >&2
    echo "   2. Or export it in your terminal before running:" >&2
    echo "        export OPENAI_API_KEY=your_openai_api_key_here" >&2
    echo "========================================================================" >&2
    exit 2
  fi
  "$PYTHON_BIN" -B -u "$PROFILE_SCRIPT" \
    --persona-mode llm \
    --agenda-mode llm \
    --out-dir "$OUT_DIR"
else
  "$PYTHON_BIN" -B -u "$PROFILE_SCRIPT" "$@"
fi
EXIT_CODE=$?
exit "$EXIT_CODE"
