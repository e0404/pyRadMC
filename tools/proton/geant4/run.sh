#!/bin/sh
# Build the programs and dump every element the prototype anchors on.
# usage: run.sh OUTPUT_DIR
# GEANT4_PREFIX: installation (default ~/geant4/install); G4DATA: datasets (default
# ~/geant4/G4DATA; not GEANT4_DATA_DIR, which geant4.sh sets whether the data are there or not).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(mkdir -p "$1" && cd "$1" && pwd)
export GEANT4_DATA_DIR="${G4DATA:-$HOME/geant4/G4DATA}"
prefix="${GEANT4_PREFIX:-$HOME/geant4/install}"
export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
build=$(mktemp -d)
cmake -S "$here" -B "$build" -DCMAKE_PREFIX_PATH="$prefix" \
  > "$build/configure.log"
cmake --build "$build" -j 4 > "$build/build.log"
cd "$build"
for target in "1 1" "6 12" "7 14" "8 16" "15 31" "20 40"; do
  z=${target% *}
  # $target is two arguments on purpose.
  ./emission proton $target 5000 > "$out/emission_proton_$z.txt" 2> "emission_proton_$z.err" &
  ./emission neutron $target 5000 > "$out/emission_neutron_$z.txt" 2> "emission_neutron_$z.err" &
  ./elastic $target 200000 > "$out/elastic_$z.txt" 2> "elastic_$z.err" &
  ./neutron $target > "$out/neutron_$z.txt" 2> "neutron_$z.err" &
done
wait
for file in "$out"/emission_*.txt "$out"/elastic_*.txt "$out"/neutron_*.txt; do
  grep -q "^XS\|^EL\|^NX" "$file" || { echo "no data in $file; logs in $build" >&2; exit 1; }
done
