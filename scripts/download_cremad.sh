#!/usr/bin/env bash
# CREMA-D — Cao et al. (2014), https://github.com/CheyneyComputerScience/CREMA-D
# Licence : Open Database License (ODbL 1.0) pour la base, DbCL 1.0 pour le contenu.
# Les médias sont stockés avec Git LFS (~ 6 Go pour AudioWAV + VideoFlash).
set -euo pipefail
OUT=${1:-data/CREMA-D}
command -v git-lfs >/dev/null || { echo "Installer git-lfs d'abord (https://git-lfs.com)"; exit 1; }
git lfs install --skip-repo
if [ ! -d "$OUT/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/CheyneyComputerScience/CREMA-D.git "$OUT"
fi
cd "$OUT"
git lfs pull --include "AudioWAV/*,VideoFlash/*"
echo "AudioWAV : $(ls AudioWAV | wc -l) fichiers ; VideoFlash : $(ls VideoFlash | wc -l) fichiers"
