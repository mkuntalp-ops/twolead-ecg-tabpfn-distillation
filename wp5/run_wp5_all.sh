#!/bin/zsh
# WP5 full run (frozen protocol 02_EK_DENEY_PROTOKOLU.md). Usage from project root: zsh revizyon_v22/wp5/run_wp5_all.sh A|B
set -e
PY=/Volumes/KIOXIA/AI/tabpfn_env/bin/python3
L=revizyon_v22/results/wp5_revision/logs; mkdir -p $L
COHORTS=(ptbxl_quota5000 ptbxl_natural5000 chapman_quota5000 ptbxl_natural15160 chapman_natural)
if [[ $1 == A ]]; then
  for c in $COHORTS; do $PY revizyon_v22/wp5/wp5_xgb.py --cohort $c >> $L/xgb_$c.log 2>&1; done
  for c in $COHORTS; do $PY revizyon_v22/wp5/wp5_mlp.py --cohort $c >> $L/mlp_$c.log 2>&1; done
  echo "chain A done $(date)" >> $L/status.log
else
  for c in $COHORTS; do $PY revizyon_v22/wp5/wp5_mlp_tuned.py --cohort $c >> $L/mlptuned_$c.log 2>&1; done
  echo "chain B done $(date)" >> $L/status.log
fi
