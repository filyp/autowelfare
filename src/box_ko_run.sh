#!/bin/bash
# BOX: run after setup_box.sh.  bash box_ko_run.sh   (env from ~/work/env: MODEL, COND, NAME)
# 1. --check on 2 jobs (nothing-blocked knockout must reproduce the normal pass; timings)  2. the real run
source ~/work/env
R=$(cat ~/work/big_dir); source $R/venv/bin/activate; export HF_HOME=$R/hf
cd ~/work/ko
python knockout.py --model $MODEL --jobs jobs.jsonl --check 2 > check_$NAME.log 2>&1 || { echo CHECK_FAILED >> check_$NAME.log; touch failed_$NAME; exit 1; }
python knockout.py --model $MODEL --jobs jobs.jsonl --cond $COND --out rows_$NAME.jsonl > run_$NAME.log 2>&1 && touch done_$NAME || touch failed_$NAME
