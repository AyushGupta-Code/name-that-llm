#!/usr/bin/env bash
set -euo pipefail

COMPETITION="name-that-llm"
DATA_DIR="${1:-data}"

check_credentials() {
  if [[ -f "${HOME}/.kaggle/kaggle.json" ]] || [[ -f "${HOME}/.config/kaggle/kaggle.json" ]]; then
    return 0
  fi
  if [[ -n "${KAGGLE_API_TOKEN:-}" ]]; then
    return 0
  fi
  if [[ -n "${KAGGLE_USERNAME:-}" && -n "${KAGGLE_KEY:-}" ]]; then
    return 0
  fi
  return 1
}

if ! check_credentials; then
  cat <<'EOF'
Kaggle API credentials were not found.

Setup steps:
  1. Join the competition and accept its rules:
     https://www.kaggle.com/competitions/name-that-llm/rules
  2. Create a Kaggle API token at:
     https://www.kaggle.com/settings  (API -> Create New Token)
  3. Either save kaggle.json to ~/.kaggle/kaggle.json (chmod 600)
     or export KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY).
  4. Re-run: ./scripts/download_data.sh
EOF
  exit 1
fi

mkdir -p "${DATA_DIR}"
echo "Downloading ${COMPETITION} dataset into ${DATA_DIR}/ ..."
uv run kaggle competitions download -c "${COMPETITION}" -p "${DATA_DIR}"

ZIP_PATH="${DATA_DIR}/${COMPETITION}.zip"
if [[ -f "${ZIP_PATH}" ]]; then
  echo "Extracting ${ZIP_PATH} ..."
  uv run python -m zipfile -e "${ZIP_PATH}" "${DATA_DIR}"
  rm -f "${ZIP_PATH}"
fi

echo "Done. Files in ${DATA_DIR}/:"
ls -lh "${DATA_DIR}"
