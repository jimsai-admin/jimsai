#!/usr/bin/env bash
# Growth experiment arms B and C, started as Kaggle GPU slots free up (max 2 at once).
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
( until [ -f results/kaggle_d6s256_p20/run_info.json ]; do sleep 60; done
  $PY kaggle_lab.py run --label grow_b --with-ckpt --accelerator NvidiaTeslaT4 --timeout-h 2 \
      --args "--init-from d6s256_p5 --seq 256 --batch 64 --passes 5 --checkpoints 12000000,24000000,36000000,48000000" > kaggle_grow_b.log 2>&1 ) &
( until [ -f results/kaggle_grow_a/run_info.json ]; do sleep 60; done
  $PY kaggle_lab.py run --label grow_c --accelerator NvidiaTeslaT4 --timeout-h 3 \
      --args "--layers 10 --seq 256 --pos alibi --batch 64 --passes 10 --checkpoints 12000000,24000000,36000000,48000000,60000000,72000000,96000000" > kaggle_grow_c.log 2>&1 ) &
wait
