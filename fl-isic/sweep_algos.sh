#!/bin/bash
# Federated strategies on ISIC: one job per method, setting, T and seed, all at
# the same 20-epoch budget as pooled, then summarize.py once every job ends.
#   bash sweep_algos.sh                                  # defaults below
#   ALGOS="fedprox scaffold" TS="291" SEEDS="0" bash sweep_algos.sh
#   MUS="0.001 0.01 0.1" ALGOS=fedprox TS=97 SEEDS=0 OUT=results_algos_tune bash sweep_algos.sh
#   bash sweep_algos.sh --epochs 40                      # extra arguments go to isic.py
#
# ALGOS  fedavg fedprox scaffold fedavgm fedadam fedyogi fedadagrad
# TS     local steps per round; 20, 291 and 970 are 291, 20 and 6 rounds
# MUS    FedProx mu values (default 0.01)
# SLRS   server lr for fedavgm/fedadam/fedyogi/fedadagrad (default: isic.py's,
#        0.1 for fedavgm and 0.01 for the adaptive ones)
# KEEP   1 (default): every hospital keeps its Adam state across rounds
#        (--keep-opt), which fixed FedAvg's many-rounds drop. 0: fresh Adam
#        each round; use a different OUT, summarize.py doesn't separate the two.
# OUT    results folder, default results_algos. Pooled's 20-epoch rows are
#        copied in from results/ the first time, as the reference.
set -e
cd "$(dirname "$0")"
ALGOS=${ALGOS:-"fedavg fedprox scaffold fedavgm fedadam fedyogi fedadagrad"}
TS=${TS:-"20 291 970"}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results_algos}
KEEP=${KEEP:-1}
mkdir -p logs "$OUT"
if [ ! -e "$OUT/isic.csv" ]; then
  for f in isic.csv isic_predictions.csv; do
    awk -F, 'NR==1 || $1=="pooled"' "results/$f" > "$OUT/$f"
  done
fi
keep=(); [ "$KEEP" = 1 ] && keep=(--keep-opt)

ids=()
submit() {  # name, then isic.py arguments
  local name=$1; shift
  local id
  if ! id=$(sbatch --parsable -J "$name" isic.sbatch "$@" "${keep[@]}" --out "$OUT" "${EXTRA[@]}"); then
    echo "sbatch refused $name ($*); stopping." >&2
    echo "already submitted from this call: ${#ids[@]} jobs: ${ids[*]:-none} (no summary job)" >&2
    exit 1
  fi
  ids+=("$id")
}
EXTRA=("$@")
for a in $ALGOS; do
  case $a in
    fedprox) settings=(); for mu in ${MUS:-0.01}; do settings+=("--mu $mu"); done ;;
    fedavgm|fedadam|fedyogi|fedadagrad)
      settings=(); if [ -n "$SLRS" ]; then for l in $SLRS; do settings+=("--server-lr $l"); done
      else settings=(""); fi ;;
    fedavg|scaffold) settings=("") ;;
    *) echo "unknown method $a" >&2; exit 1 ;;
  esac
  for setting in "${settings[@]}"; do
    for T in $TS; do
      for s in $SEEDS; do
        # $setting is split on purpose: "--mu 0.01" is two arguments
        # shellcheck disable=SC2086
        submit "isic-$a-T$T" --method "$a" $setting --T "$T" --seed "$s"
      done
    done
  done
done
echo "submitted ${#ids[@]} jobs: ${ids[*]}"
dep=$(IFS=:; echo "${ids[*]}")
sbatch -J isic-algos-summary -N1 --cpus-per-task=4 --mem=16G -t 4:00:00 \
  -o logs/%x-%j.out --dependency="afterany:$dep" \
  --wrap "module load anaconda3 && conda activate ~/scratch/envs/flamby && cd $PWD && python summarize.py $OUT"
