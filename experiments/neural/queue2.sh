#!/usr/bin/env bash
# Follow-on queue (new file: a running bash script must never be edited in place).
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
until [ -f experiments/neural/checkpoints/base_qnorm1M.pt ] && [ -f experiments/neural/checkpoints/base_qnorm_h4_1M.pt ]; do sleep 60; done
$PY experiments/neural/babylm_train.py --label babylm10M_shuffled > experiments/neural/babylm10M_shuffled.log 2>&1   # E3
echo QUEUE_DONE > experiments/neural/queue.done                                                                   # releases transfer_test
