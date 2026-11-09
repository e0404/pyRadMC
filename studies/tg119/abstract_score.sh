#!/usr/bin/bash
# Score one patient's abstract plans (RUNBOOK_abstract.md, step 5):
#     bash abstract_score.sh <patient> [seeds of the MC arm, default "1 2 3"]
# Each plan at 2M/8M, then 8M/32M (--check), on fixed seeds of its own; then the limit
# report of every plan at D95 = 60 Gy into results/<patient>/abstract_report.txt, and the
# slices, DVHs and apertures of seed 1 and the baselines into results/<patient>/
# abstract_figure.png and .pdf, each panel alone in results/<patient>/abstract_figures/.
# Timing does not matter here, so it may share the machine; not with a timed run.
cd "$(dirname "$0")" || exit 1
PATIENT=${1:?usage: abstract_score.sh <patient> [seeds]}
SEEDS=${2:-"1 2 3"}
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 TG119_PTV_OVERRIDE_HU=0 TG119_OBJECTIVES=$PATIENT
LOG="results/$PATIENT/abstract_scores.log"
plans=()
for name in 0 15; do
    for seed in $SEEDS; do
        tag="m${name}_s$seed"
        python rescore.py "arc_$tag" 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
        python rescore.py "arc_$tag" --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
        plans+=("arc_$tag")
    done
    python rescore.py "arc_b${name}" --arm dlg --stage final 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    python rescore.py "arc_b${name}" --arm dlg --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    plans+=("arc_b${name}_beamlet_dlg")
done
python patient_report.py "${plans[@]}" > "results/$PATIENT/abstract_report.txt" 2>&1
python abstract_figures.py 2>&1 | grep -E "wrote|left out|Error|Traceback" >> "$LOG"
echo DONE >> "$LOG"
