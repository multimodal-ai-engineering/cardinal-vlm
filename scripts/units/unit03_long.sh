#!/bin/sh
# Unit 3 follow-up: the 200-step version was seed-dependent. Longer run, 3 seeds x 3 arms.
out=runs/units/unit03_no_rope_long.txt
: > $out
for s in 0 1 2; do
  echo "seed $s" >> $out
  SEED=$s STEPS=1200 LR=1e-3 VIS_POS=sincos uv run python -W ignore -m scripts.units.unit03_probe left rope,no_rope,no_rope_no_vis_pos 2>&1 | grep -E '^(rope|no_rope)' >> $out
done
echo done >> $out
