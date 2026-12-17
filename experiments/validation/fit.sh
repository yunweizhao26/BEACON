#!/usr/bin/env bash
# Run from the repository root. Each fit writes to a new directory.
set -eu
analysis=${1:?Choose classifiers, training_evidence or sampling}
root=${2:?Specify the validation results directory}
fits=$root/$analysis/fits
contexts=(k562 tcell_resting tcell_stimulated rpe1)
seeds=(42 14 100)

fit_seeds() {
    local module=$1 destination=$2 seed
    shift 2
    for seed in "${seeds[@]}"; do
        python -m "experiments.validation.$module" --config config.toml \
            --seed "$seed" --device cuda --out "$fits/$destination/seed_$seed" "$@"
    done
}

case "$analysis" in
    classifiers)
        for context in "${contexts[@]}"; do
            fit_seeds fit_classifiers "$context" --context "$context"
        done
        ;;
    training_evidence)
        for context in k562 rpe1; do
            for matrix in "$root/$analysis/training/${context}__"*.npz; do
                if [[ ! -f "$matrix" ]]; then
                    echo "Run prepare_training first for $context." >&2
                    exit 1
                fi
                name=${matrix##*/}
                fit_seeds fit_training "${name%.npz}" --context "$context" --training "$matrix"
            done
        done
        ;;
    sampling)
        for ratio in 1 5 20; do
            for dataset in 1501 1605 1709 1801; do
                for coverage in 0.2 0.8; do
                    for split in "${seeds[@]}"; do
                        fit_seeds fit_sampling "fixed/d${dataset}_c${coverage}_s${split}_r$ratio" \
                            --dataset "$dataset" --coverage "$coverage" --split-seed "$split" --ratio "$ratio"
                    done
                done
            done
            for context in "${contexts[@]}"; do
                fit_seeds fit_sampling "external/${context}_r$ratio" --context "$context" --ratio "$ratio"
            done
        done
        ;;
    *) echo "Choose classifiers, training_evidence or sampling." >&2; exit 1 ;;
esac
