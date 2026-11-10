#!/usr/bin/bash
# Production plans of one patient for the abstract (RUNBOOK_abstract.md, step 4):
#     bash abstract_plans.sh <patient> [seeds of the MC arm, default "1 2 3"]
# Machine y (x MLC, tracking y jaws), the patient's field and tuned objectives, PTV
# density override; 0 T and 1.5 T (3 cm air); MC DAO per seed, beamlet DAO seed 1 for
# BEAMLET_ITERATIONS iterations (a count, not seconds: its plan does not follow the load),
# its Dij, objective and leaf projection on the GPU (--beamlet-device), as the MC arm's.
# One plan at a time, each timed with the GPU clocks before it, into
# results/<patient>/abstract_plans.log. Nothing else may use the GPU meanwhile.
cd "$(dirname "$0")" || exit 1
PATIENT=${1:?usage: abstract_plans.sh <patient> [seeds]}
SEEDS=${2:-"1 2 3"}
BEAMLET_ITERATIONS=1000  # 1THA210: every limit met by 557; the beamlet loss settles by about 2000
# beamlet Dij histories per beamlet: the loss on an independent Dij exceeded the optimized one
# by 21 / 11 / 3.8 / 2.9 % at 10k / 20k / 40k / 80k (1THA210, 0 T, 1000 iterations)
BEAMLET_HISTORIES=40000
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 TG119_PTV_OVERRIDE_HU=0 TG119_OBJECTIVES=$PATIENT
mkdir -p "results/$PATIENT"
LOG="results/$PATIENT/abstract_plans.log"
timed() {
    tag=$1; shift
    echo "$tag clocks $(nvidia-smi --query-gpu=clocks.gr,clocks_throttle_reasons.active --format=csv,noheader)" >> "$LOG"
    t0=$(date +%s)
    "$@" 2>&1 | grep -E "beamlet Dij|Dij on|leaf model|iterations|setup|Traceback|Error" | sed "s/^/$tag /" >> "$LOG"
    echo "$tag elapsed $(( $(date +%s) - t0 )) s" >> "$LOG"
}
for field in 0 1.5; do
    if [ "$field" = 0 ]; then extra=""; name=0; else extra="--field 1.5 --air-margin 3"; name=15; fi
    for seed in $SEEDS; do
        timed "m${name}_s$seed" python pipeline.py --tag "m${name}_s$seed" --seed "$seed" \
            --coarse-iterations 150 --fine-iterations 60 --machine y $extra
    done
    timed "b${name}" python run.py arc --dao beamlet --machine y --seed 1 --tag "_b${name}" \
        --evaluate 0 --beamlet-iterations "$BEAMLET_ITERATIONS" --beamlet-device \
        --dao-histories "$BEAMLET_HISTORIES" $extra
done
echo DONE >> "$LOG"
