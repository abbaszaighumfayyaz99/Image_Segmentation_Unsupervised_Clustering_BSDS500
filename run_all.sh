#!/usr/bin/env bash
# run_all.sh: reproduce every result of this homework, in order.
# Run from the Homework_3 folder with the virtual environment active:
#   bash run_all.sh           full pipeline (about 1 hour; the validation grid search takes most of it)
#   bash run_all.sh --reuse   reuse results/validation_grid.csv instead of repeating the grid search
# The console output of every step is saved in logs/<script>.log

set -euo pipefail
mkdir -p logs

run () {
    echo ">>> python $*"
    python "$@" 2>&1 | tee "logs/$(basename "$1" .py).log"
}

run src/download_data.py          # dataset download + split check
run src/explore_data.py           # dataset statistics + example annotations
run src/resize_check.py           # effect of the 0.5 resizing on the annotations
run src/segment.py                # sanity check of the three methods (train image)
run src/metrics.py                # sanity check of the metrics (train image, label invariance)

if [[ "${1:-}" == "--reuse" ]]; then
    run src/validate.py --reuse   # parameter selection from the saved validation grid
else
    run src/validate.py           # full validation grid search + parameter selection
fi

run src/evaluate_test.py          # single evaluation on the test split
run src/analyze_test.py           # results table, significance tests, examples
run src/scene_analysis.py         # scores vs scene properties
run src/position_figure.py        # colour-only vs colour+position figure
echo "All steps finished. Results in results/, configs/, splits/, logs/"