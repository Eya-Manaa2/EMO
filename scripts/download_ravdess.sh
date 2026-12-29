#!/usr/bin/env bash
# RAVDESS — Livingstone & Russo (2018), Zenodo 10.5281/zenodo.1188976, licence CC BY-NC-SA 4.0.
# Télécharge les 24 archives "Video_Speech_Actor_XX.zip" (~13 Go) et ne garde que les fichiers
# audio+vidéo de parole (01-01-*.mp4) ; les fichiers vidéo muets (02-*) sont ignorés.
set -euo pipefail
OUT=${1:-data/RAVDESS}
TMP=${TMPDIR:-/tmp}/ravdess_zips
mkdir -p "$OUT" "$TMP"
for i in $(seq -w 1 24); do
  z="$TMP/Video_Speech_Actor_$i.zip"
  if [ ! -d "$OUT/Actor_$i" ]; then
    [ -f "$z" ] || curl -L --fail -o "$z" "https://zenodo.org/records/1188976/files/Video_Speech_Actor_$i.zip?download=1"
    unzip -q -o "$z" "*/01-01-*.mp4" -d "$OUT"
    rm -f "$z"
  fi
  echo "Actor_$i : $(ls "$OUT/Actor_$i" | wc -l) clips"
done
