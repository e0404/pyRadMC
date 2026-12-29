#!/bin/sh
# Run TOPAS inputs; results land next to them.
# usage: run.sh DIR [NAME...]        without names, every input in DIR
# TOPAS_PREFIX: installation (default ~/topas/install); G4DATA: datasets (default
# ~/geant4/G4DATA); JOBS: runs at a time (default 1; use the core count for origins_*,
# which take one thread each).
set -eu
cd "$1"
shift
prefix="${TOPAS_PREFIX:-$HOME/topas/install}"
export TOPAS_G4_DATA_DIR="${G4DATA:-$HOME/geant4/G4DATA}"
export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
export topas="$prefix/bin/topas"
[ $# -gt 0 ] || set -- $(ls -- *.txt | sed 's/\.txt$//')
printf '%s\n' "$@" | xargs -P "${JOBS:-1}" -I{} sh -c \
  'if nice -n 10 "$topas" "{}.txt" > "{}.log" 2>&1; then echo "{} done"; else echo "{} FAILED, see {}.log"; fi'
