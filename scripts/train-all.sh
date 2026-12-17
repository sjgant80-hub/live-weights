#!/bin/sh
# the training queue, one model at a time (each spreads over every core)
set -e
cd "$(dirname "$0")/.."
node scripts/train.mjs needle attn --steps 1200 --seed 3 --out out/needle-attn.json
node scripts/train.mjs rules attn --steps 1000 --seed 6 --out out/rules-attn.json
node scripts/train.mjs rules frozen --steps 300 --seed 7 --out out/rules-frozen.json
node scripts/train.mjs text ttt --steps 1200 --batch 11 --seed 8 --out out/text-ttt.json
echo ALL-TRAINED
