#!/usr/bin/env bash
# Lanza el notebook en Kaggle (GPU T4) desde la terminal, sin navegador.
# Requisitos: ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token),
#             cuenta con telefono verificado (necesario para GPU), `pip install kaggle`.
# Uso:  tools/kaggle_run.sh dataset  /ruta/trainset.zip   # sube el dataset (una vez)
#       tools/kaggle_run.sh push                          # lanza/relanza el kernel
#       tools/kaggle_run.sh status | output
set -euo pipefail
cd "$(dirname "$0")/.."
USER_ID=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')
DS_SLUG="anorak-luad-trainset"
# Variantes: NB=otro.ipynb K_SLUG=luad-repa K_TITLE="LUAD REPA" tools/kaggle_run.sh push   (el titulo debe dar ese slug)
K_SLUG="${K_SLUG:-luad-generative-patches-dit-flow-matching}"; K_TITLE="${K_TITLE:-LUAD generative patches (DiT + flow matching)}"
NB="${NB:-LUAD_generative_patches.ipynb}"; K_SOURCES="${K_SOURCES:-}"   # K_SOURCES: kernels cuya salida se monta, p. ej. '"usuario/slug"'
case "${1:-}" in
  dataset)
    TMP=$(mktemp -d); cp "$2" "$TMP/trainset.zip"
    cat > "$TMP/dataset-metadata.json" <<JSON
{"title": "ANORAK LUAD trainset", "id": "$USER_ID/$DS_SLUG", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}
JSON
    kaggle datasets create -p "$TMP" --dir-mode skip ;;
  push)
    TMP=$(mktemp -d); cp "$NB" "$TMP/notebook.ipynb"
    cat > "$TMP/kernel-metadata.json" <<JSON
{"id": "$USER_ID/$K_SLUG", "title": "$K_TITLE",
 "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook",
 "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$USER_ID/$DS_SLUG"], "competition_sources": [], "kernel_sources": [$K_SOURCES]}
JSON
    kaggle kernels push -p "$TMP" --accelerator NvidiaTeslaT4 ;;
  status) kaggle kernels status "$USER_ID/$K_SLUG" ;;
  output) mkdir -p kaggle_out/$K_SLUG && kaggle kernels output "$USER_ID/$K_SLUG" -p kaggle_out/$K_SLUG ;;
  *) echo "uso: $0 {dataset <zip>|push|status|output}"; exit 1 ;;
esac
