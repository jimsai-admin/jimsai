#!/usr/bin/env bash
# School stage: starts when the 16-layer growth run frees its GPU slot (2 GPU sessions max).
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
until [ -f results/kaggle_grow16/run_info.json ]; do sleep 60; done
../../.venv/Scripts/python.exe kaggle_lab.py run --label school --with-ckpt --accelerator NvidiaTeslaT4 --timeout-h 3 \
    --args "--corpus squad_school --init-from new_grow --seq 256 --batch 64 --passes 2 --checkpoints 10000000,20000000,30000000,40000000" > kaggle_school.log 2>&1
