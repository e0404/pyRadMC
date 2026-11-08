#!/usr/bin/bash
# Option C reference run (RUNBOOK_abstract.md, "Option C"): 1THA210 as abstract_reference.sh
# (its own field, class objectives, seed 1, timed one at a time), on the stacked MLC at 0 T
# and the turned head at 1.5 T on their FFF beams (6x-fff, 7x-fff), the baseline for the
# production count; then scored at
# 8M/32M and graded next to option A's reference plans (machine y). Into
# results/1THA210/reference_c.log, abstract_figure_c.png and abstract_figures_c/.
cd "$(dirname "$0")" || exit 1
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 TG119_PTV_OVERRIDE_HU=0 TG119_OBJECTIVES=1THA210
export TG119_TUNED_OBJECTIVES=0  # the class solution, as option A's reference
LOG=results/1THA210/reference_c.log
mkdir -p results/1THA210
: > "$LOG"
F15="--field 1.5 --air-margin 3"
ITERATIONS=1000  # abstract_plans.sh's count
timed() {
    tag=$1; shift
    echo "$tag clocks $(nvidia-smi --query-gpu=clocks.gr,clocks_throttle_reasons.active --format=csv,noheader)" >> "$LOG"
    t0=$(date +%s)
    "$@" 2>&1 | grep -E "beamlet Dij|leaf model|start \(|after beamlet|iterations|setup|Traceback|Error" | sed "s/^/$tag /" >> "$LOG"
    echo "$tag elapsed $(( $(date +%s) - t0 )) s" >> "$LOG"
}
export TG119_HEAD=standard TG119_BEAM=6x-fff
timed cd0 python pipeline.py --tag cd0_s1 --seed 1 --coarse-iterations 150 --fine-iterations 60 --machine dual
timed cbd0 python run.py arc --dao beamlet --machine dual --seed 1 --tag _cbd0 --evaluate 0 \
    --beamlet-iterations "$ITERATIONS"
export TG119_HEAD=unity TG119_BEAM=7x-fff
timed cu15 python pipeline.py --tag cu15_s1 --seed 1 --coarse-iterations 150 --fine-iterations 60 --machine y $F15
timed cbu15 python run.py arc --dao beamlet --machine y --seed 1 --tag _cbu15 --evaluate 0 \
    --beamlet-iterations "$ITERATIONS" $F15
for head in standard unity; do
    if [ "$head" = standard ]; then beam=6x-fff; mc=cd0_s1; b=cbd0; else beam=7x-fff; mc=cu15_s1; b=cbu15; fi
    export TG119_HEAD=$head TG119_BEAM=$beam
    python rescore.py "arc_$mc" 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    python rescore.py "arc_$mc" --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    python rescore.py "arc_$b" --arm dlg --stage final 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
    python rescore.py "arc_$b" --arm dlg --stage final --check 2>&1 | grep -E "final|Error|Traceback" >> "$LOG"
done
export TG119_HEAD=standard TG119_BEAM=6x
python patient_report.py arc_cd0_s1 arc_cbd0_beamlet_dlg arc_cu15_s1 arc_cbu15_beamlet_dlg \
    arc_dly0_s1 arc_bly0_beamlet_dlg arc_dly15_s1 arc_bly15_beamlet_dlg >> "$LOG" 2>&1
python abstract_figures.py --set c mc0=arc_cd0_s1 b0=arc_cbd0_beamlet_dlg mc15=arc_cu15_s1 \
    b15=arc_cbu15_beamlet_dlg 2>&1 | grep -E "wrote|left out|Error|Traceback" >> "$LOG"
echo DONE >> "$LOG"
