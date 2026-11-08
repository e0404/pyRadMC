#!/usr/bin/bash
# Option C production plans of one patient (RUNBOOK_abstract.md, "Option C"):
#     bash abstract_c_plans.sh <patient> [seeds of the MC arm, default "1 2 3"]
# 0 T on the stacked MLC (machine dual, an Ethos-like layout), 1.5 T (3 cm air) on the
# turned head (TG119_HEAD=unity: 0.72 cm leaves along the gantry axis, machine y's jaws as
# x diaphragms, a Unity-like layout); both generic geometries, not the clinical heads, with
# FFF beams (TG119_BEAM: 6x-fff at 0 T, the Unity-like 7x-fff at 1.5 T; case.py).
# Otherwise as abstract_plans.sh: the patient's field and tuned objectives, PTV density
# override, MC DAO per seed, beamlet DAO seed 1 for BEAMLET_ITERATIONS iterations, one
# plan at a time with the GPU clocks before it, into results/<patient>/abstract_c_plans.log.
cd "$(dirname "$0")" || exit 1
PATIENT=${1:?usage: abstract_c_plans.sh <patient> [seeds]}
SEEDS=${2:-"1 2 3"}
BEAMLET_ITERATIONS=1000  # as option A
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 TG119_PTV_OVERRIDE_HU=0 TG119_OBJECTIVES=$PATIENT
mkdir -p "results/$PATIENT"
LOG="results/$PATIENT/abstract_c_plans.log"
timed() {
    tag=$1; shift
    echo "$tag clocks $(nvidia-smi --query-gpu=clocks.gr,clocks_throttle_reasons.active --format=csv,noheader)" >> "$LOG"
    t0=$(date +%s)
    "$@" 2>&1 | grep -E "beamlet Dij|leaf model|iterations|setup|Traceback|Error" | sed "s/^/$tag /" >> "$LOG"
    echo "$tag elapsed $(( $(date +%s) - t0 )) s" >> "$LOG"
}
for field in 0 1.5; do
    if [ "$field" = 0 ]; then
        export TG119_HEAD=standard TG119_BEAM=6x-fff; machine=dual; extra=""; name=0
    else
        export TG119_HEAD=unity TG119_BEAM=7x-fff; machine=y; extra="--field 1.5 --air-margin 3"; name=15
    fi
    for seed in $SEEDS; do
        timed "c${name}_s$seed" python pipeline.py --tag "c${name}_s$seed" --seed "$seed" \
            --coarse-iterations 150 --fine-iterations 60 --machine "$machine" $extra
    done
    timed "cb${name}" python run.py arc --dao beamlet --machine "$machine" --seed 1 \
        --tag "_cb${name}" --evaluate 0 --beamlet-iterations "$BEAMLET_ITERATIONS" $extra
done
echo DONE >> "$LOG"
