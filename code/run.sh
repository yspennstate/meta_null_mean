#!/bin/sh
# Usage: sh run.sh path/to/summary_stats.zip
set -e
if [ ! -f "$1" ]; then
    echo "usage: sh run.sh path/to/summary_stats.zip" >&2
    exit 2
fi
ZIP=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")"
mkdir -p logs/pd
PY=${PYTHON:-python3}
for mode in logistic pathwise cond events; do
    $PY ivw_check.py $mode > logs/sim_$mode.log
done
mv sim_cond.json logs/sim_cond.json
$PY ivw_check.py cox > logs/sim_cox.log
$PY sim_score.py > logs/sim_score.log
$PY pd_formula.py "$ZIP" > logs/pd/formula.log
for name in meanz q2 jack hits2 i2; do
    $PY pd_$name.py "$ZIP" > logs/pd_$name.log
done
$PY make_fig.py
