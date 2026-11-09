#!/usr/bin/bash
# Score one patient's option C plans (RUNBOOK_abstract.md, "Option C"):
#     bash abstract_c_score.sh <patient> [seeds of the MC arm, default "1 2 3"]
# As abstract_score.sh, each plan rescored on its own head (the 1.5 T plans on
# TG119_HEAD=unity); the limit report into results/<patient>/abstract_c_report.txt and
# the figure into results/<patient>/abstract_figure_c.png and abstract_figures_c/.
cd "$(dirname "$0")" || exit 1
PATIENT=${1:?usage: abstract_c_score.sh <patient> [seeds]}
SEEDS=${2:-"1 2 3"}
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 TG119_PTV_OVERRIDE_HU=0 TG119_OBJECTIVES=$PATIENT
LOG="results/$PATIENT/abstract_c_scores.log"
plans=()
for name in 0 15; do
    if [ "$name" = 0 ]; then export TG119_HEAD=standard TG119_BEAM=6x-fff
    else export TG119_HEAD=unity TG119_BEAM=7x-fff; fi
    for seed in $SEEDS; do
        tag="c${name}_s$seed"
        python rescore.py "arc_$tag" 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
        python rescore.py "arc_$tag" --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
        plans+=("arc_$tag")
    done
    python rescore.py "arc_cb${name}" --arm dlg --stage final 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    python rescore.py "arc_cb${name}" --arm dlg --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    plans+=("arc_cb${name}_beamlet_dlg")
done
export TG119_HEAD=standard TG119_BEAM=6x  # the report and the figure read any plan's
python patient_report.py "${plans[@]}" > "results/$PATIENT/abstract_c_report.txt" 2>&1
python abstract_figures.py --set c 2>&1 | grep -E "wrote|left out|Error|Traceback" >> "$LOG"
echo DONE >> "$LOG"
