#!/usr/bin/env bash
# Pack the minimum input of scripts/eda_spark.py from a local Sen1Floods11 copy.
#     scripts/cluster/pack_eda_inputs.sh [data root] [output tar]
# Only the train and valid split files and, for their chips, S1Hand and
# LabelHand (682 GeoTIFFs, about 536 MB). No test, Bolivia, S2, JRC or weak
# data. Paths inside the tar start at v1.1/, the layout the Spark jobs expect.
set -euo pipefail
ROOT="${1:-${SEN1FLOODS11_ROOT:-$HOME/data/sen1floods11}}"
OUT="${2:-sen1floods11_eda_inputs.tar}"
SPLITS=v1.1/splits/flood_handlabeled
HAND=v1.1/data/flood_events/HandLabeled

cd "$ROOT"
list="$(mktemp "${TMPDIR:-/tmp}/eda_inputs.XXXXXX")"
trap 'rm -f "$list"' EXIT
for split in train valid; do
  echo "$SPLITS/flood_${split}_data.csv"
  cut -d, -f1 "$SPLITS/flood_${split}_data.csv" | sed '/^$/d; s/_S1Hand\.tif$//' | while read -r chip; do
    echo "$HAND/S1Hand/${chip}_S1Hand.tif"
    echo "$HAND/LabelHand/${chip}_LabelHand.tif"
  done
done > "$list"
if grep -q '/Bolivia_' "$list"; then echo "refusing: a held-out Bolivia chip is listed" >&2; exit 1; fi
missing=0
while read -r path; do [ -f "$path" ] || { echo "missing $ROOT/$path" >&2; missing=1; }; done < "$list"
[ "$missing" = 0 ] || exit 1
cd - >/dev/null
COPYFILE_DISABLE=1 tar -cf "$OUT" -C "$ROOT" -T "$list"   # no macOS ._ metadata files
echo "$(wc -l < "$list" | tr -d ' ') files -> $OUT ($(du -h "$OUT" | cut -f1))"
