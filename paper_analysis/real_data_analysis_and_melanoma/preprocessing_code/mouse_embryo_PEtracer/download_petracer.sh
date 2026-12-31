#!/bin/bash
# Download the three E9.5 files of Zenodo record 23088914 (44 GB) and check them against the md5 sums published there.
# A stopped download continues where it was; a file that is already complete is only checked. A file gets its final name only after its md5 is right.
# Usage: bash download_petracer.sh [folder]      default: <project>/final_figure_data/real_data_analysis_and_melanoma/raw_data/PEtracer_zenodo_23088914
set -euo pipefail
FOLDER=${1:-${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}/final_figure_data/real_data_analysis_and_melanoma/raw_data/PEtracer_zenodo_23088914}
URL=${PETRACER_URL:-https://zenodo.org/records/23088914/files}
mkdir -p "$FOLDER"; cd "$FOLDER"

failed=0
while read -r md5 name; do
    if [ ! -e "$name" ]; then
        # --fail: an error page of the server is never saved; -C -: continue the partial file
        curl --fail --location --silent --show-error --retry 30 --retry-delay 5 -C - -o "$name.partial" "$URL/$name?download=1" || { echo "$name: download stopped, run the script again to continue"; failed=1; continue; }
        file="$name.partial"
    else
        file="$name"
    fi
    if [ "$(md5sum "$file" | cut -d' ' -f1)" = "$md5" ]; then
        [ "$file" = "$name" ] || mv "$file" "$name"
        echo "$name: complete, md5 correct"
    else
        echo "$name: WRONG md5; delete $FOLDER/$file and run the script again"; failed=1
    fi
done <<'FILES'
77643a7ca61b4c37606f1df870584245 E9.5-R1.h5td
ce22bea6e4dd211e7e03f0cefbcb8a69 E9.5-R2.h5td
f36209ed4584fe613251cd22e595a988 E9.5-R3.h5td
FILES
exit $failed
