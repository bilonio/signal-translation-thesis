#!/bin/zsh
# Final U-Net runs (fixed epochs, 3 seeds, all 20 folds) and the sensitivity grid
# (kernel x learning rate, 2 seeds, 5 participants). Run from the repo root.
export PYTHONPATH=$PWD PROJECT_ROOT=$PWD
PY=${PY:-python}  # override with PY=/path/to/python
mkdir -p logs
for seed in 0 1 2; do
  $PY src/u_net.py --fixed-epochs --seed $seed --tag final_s$seed > logs/final_s$seed.log 2>&1 || echo "final seed $seed failed"
done
for k in 3 5 7; do for lr in 1e-4 1e-3 1e-2; do for seed in 0 1; do
  $PY src/u_net.py --fixed-epochs --seed $seed --kernel-size $k --learning-rate $lr \
    --participants id01 id02 id03 id04 id05 --tag grid_k${k}_lr${lr}_s$seed > logs/grid_k${k}_lr${lr}_s$seed.log 2>&1 || echo "grid $k $lr $seed failed"
done; done; done
echo ALL DONE
