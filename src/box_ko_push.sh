#!/bin/bash
# LOCAL: push the knockout experiment to a rented box and start setup + run, detached.
#   bash src/box_ko_push.sh <ip> <name> <cond> [model]      e.g.  ... 1.2.3.4 a knockout Qwen/Qwen3.8-27B-FP8
set -e
IP=$1; NAME=$2; COND=$3; MODEL=${4:-Qwen/Qwen3.8-27B-FP8}
ROOT=$(cd "$(dirname "$0")/.." && pwd); U=/srv/projects/unlearning-explorations
K=$HOME/.shadeform/managed_key; RS="ssh -i $K -o StrictHostKeyChecking=no"; SSH="ssh -n -i $K -o StrictHostKeyChecking=no"
$SSH shadeform@$IP "mkdir -p ~/work/ko"
printf 'export MODEL_ID=%s\nexport MODEL=%s\nexport COND=%s\nexport NAME=%s\nexport NEED_GB=150\n' "$MODEL" "$MODEL" "$COND" "$NAME" | $RS shadeform@$IP "cat > ~/work/env"
rsync -a -e "$RS" $U/requirements.txt $U/src/experimental_v6/box/setup_box.sh shadeform@$IP:~/work/
rsync -a -e "$RS" $ROOT/src/knockout.py $ROOT/src/box_ko_run.sh $ROOT/results/knockout/jobs.jsonl shadeform@$IP:~/work/ko/
timeout 20 $SSH shadeform@$IP "cd ~/work && setsid nohup bash -c 'bash setup_box.sh > setup.log 2>&1 && bash ko/box_ko_run.sh > ko/outer_$NAME.log 2>&1' > /dev/null 2>&1 < /dev/null &" || true
echo "pushed and started on $IP ($NAME, $COND, $MODEL)"
