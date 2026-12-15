#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")" || exit 1
ROOT_DIR="$(pwd)"

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

GEN_SCRIPT="$ROOT_DIR/synthetic_profile_generator/synthetic.py"
BUNDLE_SCRIPT="$ROOT_DIR/profile_translator/tools/generate_one_bundle.py"
OUT_DIR="$ROOT_DIR/output"

if [ ! -f "$GEN_SCRIPT" ]; then
  echo "[ERROR] Generator script not found: $GEN_SCRIPT" >&2
  exit 1
fi
if [ ! -f "$BUNDLE_SCRIPT" ]; then
  echo "[ERROR] Bundle translator script not found: $BUNDLE_SCRIPT" >&2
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

load_env_file() {
  local env_file="$1"
  [ -f "$env_file" ] || return 0
  local line key val
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in
      ""|\#*) continue ;;
    esac
    case "$line" in
      "export "*) line="${line#export }" ;;
    esac
    case "$line" in
      *=*)
        key="${line%%=*}"
        val="${line#*=}"
        key="${key#"${key%%[![:space:]]*}"}"
        key="${key%"${key##*[![:space:]]}"}"
        val="${val#"${val%%[![:space:]]*}"}"
        val="${val%"${val##*[![:space:]]}"}"
        if [[ "$val" == \"*\" && "$val" == *\" ]]; then
          val="${val:1:${#val}-2}"
        elif [[ "$val" == \'*\' && "$val" == *\' ]]; then
          val="${val:1:${#val}-2}"
        fi
        if [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && [ -z "${!key:-}" ]; then
          export "$key=$val"
        fi
        ;;
    esac
  done < "$env_file"
}

load_env_file "$ROOT_DIR/.env"
load_env_file "$ROOT_DIR/profile_translator/.env"

NEED_KEY_CHECK=1
for arg in "$@"; do
  case "$arg" in
    -h|--help|--persona-mode|--persona-mode=*)
      NEED_KEY_CHECK=0
      ;;
  esac
done

if [ "$NEED_KEY_CHECK" -eq 1 ] && [ -z "${OPENAI_API_KEY:-}" ] && [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "========================================================================" >&2
  echo " [ERROR] OPENAI_API_KEY is not configured." >&2
  echo "========================================================================" >&2
  echo " Set your OpenAI API key using ONE of these two methods:" >&2
  echo "" >&2
  echo "   1. Create a .env file in this folder:" >&2
  echo "        $ROOT_DIR/.env" >&2
  echo "      containing:" >&2
  echo "        OPENAI_API_KEY=your_openai_api_key_here" >&2
  echo "" >&2
  echo "   2. Or export it in your terminal before running:" >&2
  echo "        export OPENAI_API_KEY=your_openai_api_key_here" >&2
  echo "========================================================================" >&2
  exit 2
fi

if [ "$#" -eq 0 ]; then
  "$PYTHON_BIN" -B -u "$BUNDLE_SCRIPT" \
    --persona-mode llm \
    --agenda-mode llm \
    --out-dir "$OUT_DIR"
else
  "$PYTHON_BIN" -B -u "$BUNDLE_SCRIPT" \
    --out-dir "$OUT_DIR" \
    "$@"
fi
EXIT_CODE=$?
exit "$EXIT_CODE"
