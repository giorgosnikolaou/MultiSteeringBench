#!/usr/bin/env bash
# Run every model, method and attribute set of the benchmark, one experiment at a time.
#
#   bash scripts/run_all.sh
#   MODELS=Qwen3-8B METHODS=caa,orbit ATTRIBUTES=pair_01,humorous bash scripts/run_all.sh
#
# MODELS, METHODS and ATTRIBUTES take comma-separated subsets; NAME names the final-evaluation
# run (default: benchmark). Any arguments are passed to scripts/run.py (for example --dry-run).
# A failed experiment does not stop the loop; failures are listed at the end.
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

all_models=$(ls configs/model | sed 's/\.yaml$//' | paste -sd, -)
all_sets="humorous,expert,sycophancy,cautious,concise,empathetic,uppercase,$(
  grep -oE '^[a-z0-9_]+:' configs/mast.yaml | tr -d : | paste -sd, -)"
IFS=, read -r -a models <<< "${MODELS:-$all_models}"
IFS=, read -r -a methods <<< "${METHODS:-caa,spillover_caa,orbit,k_steering,lat,icv}"
IFS=, read -r -a sets <<< "${ATTRIBUTES:-$all_sets}"
NAME="${NAME:-benchmark}"

failed=()
for model in "${models[@]}"; do
  for method in "${methods[@]}"; do
    for set in "${sets[@]}"; do
      echo "=== $model / $method / $set"
      uv run python scripts/run.py --model "$model" --method "$method" --attributes "$set" \
        --name "$NAME" "$@" || failed+=("$model/$method/$set")
    done
  done
done

total=$(( ${#models[@]} * ${#methods[@]} * ${#sets[@]} ))
echo "Finished $total experiments; ${#failed[@]} failed."
for experiment in "${failed[@]}"; do
  echo "  FAILED $experiment"
done
(( ${#failed[@]} == 0 ))
