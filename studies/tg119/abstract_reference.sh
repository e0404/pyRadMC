#!/usr/bin/bash
# Reference run of the abstract study (RUNBOOK_abstract.md, step 2): 1THA210 on its own
# field, machine y, both arms, 0 T and 1.5 T, seed 1, timed one at a time; then scored
# at 8M/32M and graded. Compare results/1THA210/reference_y.log with the runbook's table.
cd "$(dirname "$0")" || exit 1
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 TG119_PTV_OVERRIDE_HU=0 TG119_OBJECTIVES=1THA210
export TG119_TUNED_OBJECTIVES=0  # the class solution, even once 1THA210 is tuned
LOG=results/1THA210/reference_y.log
mkdir -p results/1THA210
: > "$LOG"
F15="--field 1.5 --air-margin 3"
timed() {
    tag=$1; shift
    echo "$tag clocks $(nvidia-smi --query-gpu=clocks.gr,clocks_throttle_reasons.active --format=csv,noheader)" >> "$LOG"
    t0=$(date +%s)
    "$@" 2>&1 | grep -E "beamlet Dij|leaf model|start \(|after beamlet|iterations|setup|Traceback|Error" | sed "s/^/$tag /" >> "$LOG"
    echo "$tag elapsed $(( $(date +%s) - t0 )) s" >> "$LOG"
}
timed bly0 python run.py arc --dao beamlet --machine y --seed 1 --tag _bly0 --evaluate 0
timed bly15 python run.py arc --dao beamlet --machine y --seed 1 --tag _bly15 --evaluate 0 $F15
timed dly0 python pipeline.py --tag dly0_s1 --seed 1 --coarse-iterations 150 --fine-iterations 60 --machine y
timed dly15 python pipeline.py --tag dly15_s1 --seed 1 --coarse-iterations 150 --fine-iterations 60 --machine y $F15
for tag in bly0 bly15; do
    python rescore.py "arc_$tag" --arm dlg --stage final 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    python rescore.py "arc_$tag" --arm dlg --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
done
for tag in dly0_s1 dly15_s1; do
    python rescore.py "arc_$tag" 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    python rescore.py "arc_$tag" --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
done
python patient_report.py arc_dly0_s1 arc_bly0_beamlet_dlg arc_dly15_s1 arc_bly15_beamlet_dlg >> "$LOG" 2>&1
echo DONE >> "$LOG"
