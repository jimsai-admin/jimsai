#!/usr/bin/env bash
# Depth test (new file; never edit a running script). Runs after the transfer test.
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
until [ -f experiments/neural/results/transfer_pcm.json ]; do sleep 60; done
$PY experiments/neural/attach_vocab.py babylm10M_shuffled > experiments/neural/attach_vocab.log 2>&1
$PY experiments/neural/babylm_train.py --layers 6 --budget 5000000 --checkpoints 1000000,2500000 \
    --label babylm_d6_5M > experiments/neural/babylm_d6_5M.log 2>&1
$PY experiments/neural/lambada_eval.py babylm10M_shuffled babylm_d6_5M > experiments/neural/lambada_depth.log 2>&1
$PY experiments/neural/ewok_eval.py babylm10M_shuffled babylm_d6_5M > experiments/neural/ewok_depth.log 2>&1
echo DONE > experiments/neural/queue4.done
