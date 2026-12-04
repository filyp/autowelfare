#!/bin/bash
# BOX: emotion vectors + read-out, queued behind the knockout run on the same GPU (waits for its done/failed file).
source ~/work/env
R=$(cat ~/work/big_dir); source $R/venv/bin/activate; export HF_HOME=$R/hf
cd ~/work/ko
until [ -e done_$NAME ] || [ -e failed_$NAME ]; do sleep 10; done
python emotion_box.py --model $MODEL --stories stories.jsonl --read read_jobs.jsonl --out emo_out > emo.log 2>&1 && touch emo_done || touch emo_failed
