#!/usr/bin/env bash
# Runs the MLM - JimsAI paper experiments one after another (one CPU job at a time).
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
until [ -f experiments/neural/checkpoints/base_yo.pt ]; do sleep 60; done          # E4 Yoruba (already running)
$PY experiments/neural/live_train.py --lang pcm --budget 465063 \
    --checkpoints 100000,250000,465063 --baselines all --label pcm > experiments/neural/live_pcm.log 2>&1                 # E4
$PY experiments/neural/live_train.py --budget 1000000 --checkpoints 1000000 --baselines none \
    --qnorm --label qnorm1M > experiments/neural/live_qnorm1M.log 2>&1                                                     # row utilisation
$PY experiments/neural/live_train.py --budget 1000000 --checkpoints 1000000 --baselines none \
    --qnorm --mem-heads 4 --k 8 --label qnorm_h4_1M > experiments/neural/live_qnorm_h4_1M.log 2>&1
$PY experiments/neural/babylm_train.py --label babylm10M_shuffled > experiments/neural/babylm10M_shuffled.log 2>&1        # E3
echo QUEUE_DONE > experiments/neural/queue.done
