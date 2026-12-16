#!/bin/bash
# Extract diffusion-scalar connectomes from existing Clinica tractography.
# Author: Shahzad Ali | Last modified: 2026-11-16.
# Usage: bash scripts/extract_all_microstructure_connectomes.sh CAPS_DIR OUT_DIR [SUBJECT_LIST]

set -uo pipefail   # deliberately not -e: one subject's failure must not abort the batch

CAPS_DIR="${1:?Usage: $0 CAPS_DIR OUT_DIR [SUBJECT_LIST]}"
OUT_DIR="${2:?Usage: $0 CAPS_DIR OUT_DIR [SUBJECT_LIST]}"
SUBJECT_LIST="${3:-}"

ATLAS="desikan"   # must stay desikan -- the 84-node scheme used everywhere else
METRICS=(FA MD RD AD)

mkdir -p "$OUT_DIR"
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

LOG_FILE="$OUT_DIR/extraction_log.tsv"
if [[ ! -f "$LOG_FILE" ]]; then
    printf "subject\tsession\tmetric\tstatus\tmessage\n" > "$LOG_FILE"
fi

log() {  # subject session metric status message
    printf "%s\t%s\t%s\t%s\t%s\n" "$1" "$2" "$3" "$4" "$5" >> "$LOG_FILE"
}

process_subject_session () {
    local subj="$1" ses="$2"

    local conn_dir="$CAPS_DIR/subjects/$subj/$ses/dwi/connectome_based_processing"
    local dti_dir="$CAPS_DIR/subjects/$subj/$ses/dwi/dti_based_processing/native_space"

    local tck="$conn_dir/${subj}_${ses}_space-T1w_desc-preproc_model-CSD_tractography.tck"
    local parc="$conn_dir/${subj}_${ses}_space-T1w_desc-preproc_atlas-${ATLAS}_parcellation.nii.gz"

    if [[ ! -f "$tck" || ! -f "$parc" ]]; then
        log "$subj" "$ses" "ALL" "SKIP" "missing tractography or ${ATLAS} parcellation"
        return
    fi

    for metric in "${METRICS[@]}"; do
        local scale_img="$dti_dir/${subj}_${ses}_space-T1w_desc-preproc_${metric}.nii.gz"
        local out_tsv="$OUT_DIR/${subj}_${ses}_atlas-${ATLAS}_metric-${metric}_connectivity.tsv"

        if [[ -f "$out_tsv" ]]; then
            log "$subj" "$ses" "$metric" "SKIP" "already exists"
            continue
        fi

        if [[ ! -f "$scale_img" ]]; then
            log "$subj" "$ses" "$metric" "SKIP" "missing native-space ${metric} map"
            continue
        fi

        local per_streamline="$TMP_DIR/${subj}_${ses}_${metric}_per_streamline.txt"

        if ! tcksample "$tck" "$scale_img" "$per_streamline" -stat_tck mean -quiet -force 2>>"$OUT_DIR/errors.log"; then
            log "$subj" "$ses" "$metric" "FAIL" "tcksample failed -- see errors.log"
            rm -f "$per_streamline"
            continue
        fi

        if ! tck2connectome "$tck" "$parc" "$out_tsv" \
                -scale_file "$per_streamline" \
                -stat_edge mean \
                -symmetric -zero_diagonal -quiet -force 2>>"$OUT_DIR/errors.log"; then
            log "$subj" "$ses" "$metric" "FAIL" "tck2connectome failed -- see errors.log"
            rm -f "$out_tsv" "$per_streamline"
            continue
        fi

        rm -f "$per_streamline"
        log "$subj" "$ses" "$metric" "OK" "-"
    done
}

n_pairs=0
t_start=$(date +%s)

if [[ -n "$SUBJECT_LIST" ]]; then
    echo "Using subject list: $SUBJECT_LIST"
    # -1 for the "participant_id  session_id" header row
    n_total=$(( $(grep -cve '^\s*$' "$SUBJECT_LIST") - 1 ))
    while IFS=$'\t' read -r subj ses; do
        [[ -z "$subj" ]] && continue
        [[ "$subj" == "participant_id" ]] && continue   # skip header row
        n_pairs=$((n_pairs + 1))
        echo "[$n_pairs/$n_total] $subj $ses"
        process_subject_session "$subj" "$ses"
    done < "$SUBJECT_LIST"
else
    echo "No subject list given -- auto-discovering from $CAPS_DIR/subjects"
    for subj_dir in "$CAPS_DIR"/subjects/sub-*; do
        [[ -d "$subj_dir" ]] || continue
        subj=$(basename "$subj_dir")
        for ses_dir in "$subj_dir"/ses-*; do
            [[ -d "$ses_dir" ]] || continue
            ses=$(basename "$ses_dir")
            n_pairs=$((n_pairs + 1))
            echo "[$n_pairs] $subj $ses"
            process_subject_session "$subj" "$ses"
        done
    done
fi

t_end=$(date +%s)
echo ""
echo "Processed ${n_pairs} subject/session pairs in $(( (t_end - t_start) / 60 )) min."
echo "Outputs: $OUT_DIR"
echo "Log:     $LOG_FILE"
echo ""
n_ok=$(awk -F'\t' '$4=="OK"' "$LOG_FILE" | wc -l | tr -d ' ')
n_fail=$(awk -F'\t' '$4=="FAIL"' "$LOG_FILE" | wc -l | tr -d ' ')
n_skip=$(awk -F'\t' '$4=="SKIP"' "$LOG_FILE" | wc -l | tr -d ' ')
echo "OK: ${n_ok}   FAIL: ${n_fail}   SKIP: ${n_skip}"
if [[ "$n_fail" -gt 0 ]]; then
    echo "Failures found -- check $LOG_FILE and $OUT_DIR/errors.log for details."
fi
