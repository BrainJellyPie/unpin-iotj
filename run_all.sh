#!/usr/bin/env bash
# All steps after the download of the input data. usage: ./run_all.sh [number of parallel processes, 1]
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
W=${1:-1}

parallel_run() { # one experiment, shared by all processes
  local script=$1 pids=() k
  shift
  for ((k = 0; k < W; k++)); do
    python "experiments/$script.py" "$k" "$W" "$@" &
    pids+=($!)
  done
  for k in "${pids[@]}"; do wait "$k"; done
}

python data_prep/cities.py
python data_prep/climate.py
python unpin/make_training_maps.py 0
python unpin/make_training_maps.py 1
python unpin/networks.py 3000 UNPIN:0 CenterNet:0 PCAUNet:0 HRNet:0 SwinUNet:0 SuperPoint:0 P2PNet:0 UTAE:0
python unpin/thresholds.py

for e in main_comparison ablation further_tests conditions kernel_smoothing protections correlation_attacker \
  true_site_errors gis_maps; do
  parallel_run "$e"
done
for e in trained_attacker weather_service longer_training numerical_checks; do
  python "experiments/$e.py"
done

python analysis/tables.py
python figures/examples.py
for f in figures/fig*.py; do python "$f"; done
