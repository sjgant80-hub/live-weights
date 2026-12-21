# How each model was trained, round by round

Every round below changed what the outer loop trains on or what the baseline is, and each says the named cause it fixed.
Training seeds are `seed × 10^7 + step × batch + i`, all below 10^9; the sealed run draws from 2·10^9.

## needle-ttt (the TTT layer, haystack)
- **Round 1** · 1,500 steps, haystacks of 24–96 tokens, 1–3 pairs (seed 1). Development check: the single needle was found
  100% at 256 tokens, 92% at 1,024, **22% at 4,096 (red)**. Named cause: filler tokens still wrote with η≈0.003, only 10×
  below the needle (0.029); nothing in ≤96-token haystacks pushed filler writes to zero, so thousands of them wash it out.
- **Round 2** · +700 steps from round 1, haystacks log-uniform 24–512 tokens (seed 2). Development check: **92% at
  4,096**, 100% at 1,024; filler η fell to ≈0.001. This was round 1's sealed model. Round 1's sealed run: 88% at 4,096,
  but **20% at 16,384 (red)**.
- **Round 3** · +600 steps from round 2 (seed 9), each haystack started from the state left after reading 0–32,768
  filler tokens first (log-uniform; read by the fused kernel with the current weights, the outer gradient starting at
  the haystack). Named cause it fixes, measured on the round-2 model before training: at 16,384 tokens the needle was
  missed even when asked 64–1,024 tokens after it (3 of 11), so it was not decay on the way to the question. Thousands
  of filler writes had already filled the fast weights when the needle arrived, and its write did not land. Development
  check (seeds 1.5·10^9): 1,024 tokens 100/100, 4,096 99/100, **16,384 64/100** (round 2: 16/100), 32,768 32/100
  (round 2: 14/100). Filler η halved again (1.17e-3 → 5.65e-4); every needle placed within 4,096 tokens of the question
  was found (by distance: 2^9–2^11 tokens 24/24). The misses left are needles 8–16k tokens before the question (22/43):
  the needle wearing away under the filler after it, which no ≤512-token training haystack puts a cost on. That
  is the next cause. This was round 2's sealed model (kept as data/models/needle-ttt-r2.json). Round 2's sealed run:
  **16,384 tokens 53% (T5 pass), 32,768 tokens 28% (red)**.
- **Round 4 (sealed in round 3)** · on a GPU (one rented RTX A4000, ~1.6 h, ~$0.30): scripts/gpu/train_needle.py, the
  same arithmetic in PyTorch, held first to the tape's loss and outer gradient on three streams (one from a prefix state)
  in float64: worst relative gap 1.65e-13. Named cause it fixes: the 32k misses were needles 8-16k tokens before the
  question, wearing away under the filler after them; no ≤512-token training haystack put a cost on that. Two arms from
  round 2's weights, 500 steps each, batch 64, lr 1.5e-3, the same seed:
  - **long** (the sealed model): half the steps put the pairs in the first 16-256 tokens and 2,000-8,000 filler tokens
    after them, the outer gradient taken back through every inner step of that stretch (checkpointed every 256 tokens);
    half are round 2's haystacks. All from the state after 0-32,768 filler tokens.
  - **short** (the ablation, data/models/needle-ttt-short.json): round 2's haystacks only.
  Development check in Node (seeds 1.5·10^9, 100 streams): long 100/100 at 256, 1,024, 4,096, 16,384 and 32,768 tokens
  (its step-300 checkpoint: 99/100 at 65,536, 28/40 at 131,072, 16/40 at 262,144); short 100 at 4,096, 84 at 16,384,
  **47 at 32,768**. The training draws for this round are numpy streams (default_rng(31)), not the sealed generator.
  Round 3's sealed run (seeds 4·10^9): 32,768 tokens **100%** (T6 pass), ablation on the same streams: round 2's weights
  30.5%, short 44.5%, long 100%; 131,072 tokens 89%, 262,144 tokens 56%. Secondary frozen check on round 2's own sealed
  streams (seeds 3·10^9): 200/200 at 16,384 and 200/200 at 32,768 (round 2's weights: 106 and 56). Kept as
  data/models/needle-ttt-r3.json. Measured beyond the claims in round 3's run: 131,072 tokens 89%, 262,144 tokens 56%.
- **Round 5 (sealed in round 4)** · GPU (one rented RTX 3090), the cheap long-span gradient. Named cause, measured on round
  3's weights first (512 streams at 262,144 tokens, by distance from needle to question, on the GPU): 128k-256k tokens
  away 97/260 found; 64k-128k away 73/131 at 262,144 tokens but 97/121 at 131,072, so the needle is also WRITTEN weaker
  after 130k+ filler tokens. Training had read at most 32,768 tokens before a needle and charged at most 8,000 after it.
  Two arms from round 3's weights, 500 steps x batch 64, lr 1.5e-3, seed 41, side by side:
  - **far** (the sealed model): a third of the steps write the pairs in a 64-token block inside a no-gradient read, after
    0-262,144 filler tokens, then read 8,192-262,144 more, then take the gradient over a window of 256-4,096 filler
    tokens and the question; a third are round 3's long haystacks; a third round 2's short ones; every prefix up to
    262,144 tokens. The long reads replay a CUDA graph of the scan (equal to the eager scan to 0.0, checked on the pod).
  - **control** (data/models/needle-ttt-control.json): round 3's arm continued, prefixes up to 32,768.
  GPU monitor at 262,144 tokens (the pod's own streams): far 75% at step 100, 97.7% at 200-500; control 74%. On the pod,
  far at 524,288 tokens 64% and at 1,048,576 35% (the misses: needles 256k-1M tokens before the question). Development
  check in Node (seeds 1.5·10^9, 100 streams): far 100 at 4,096, 100 at 32,768, **99 at 262,144**.

## needle-attn, rules-attn (the KV-cache baseline)
- **Round 1** · unit-normalised q and k like the TTT layer. Named cause of its 45%: with a fixed 1/√d scale its attention
  logits were capped at ±0.18, so it could not sharpen onto one key. A standard transformer does not normalise them.
- **Round 2** · raw q·k/√d: 100% on its training haystacks. On the rule stream it sat at 52%: with no position
  information it cannot prefer the new rule's pairs over the old one's.
- **Round 3** · ALiBi recency bias with a learned slope, started at the standard single-head 2^-8 (a first try started
  at e^-3 = 0.05/token and buried distant needles). 1,200 steps (needle) and 1,000 steps (rules): the sealed models.
  Trained with no memory limit; at least as many parameters as the TTT layer (12,612 each at d = h = 32).

## needle-frozen, rules-frozen
The TTT layer with the inner step switched off, trained 300 steps each: they stay at chance on both tasks, as they must.

## rules-ttt
1,200 steps, 40 pairs, the rule replaced at a random pair from 8 to 32 (seed 5).

## text-ttt (your data)
- **Round 1** · 500 steps on 64-character windows of 24 public-domain books, 32 wide, memory 32×64. On 12,000 held-out
  characters it read **worse than the same weights frozen (4.06 vs 3.41 bits per character)**: it helped for the first
  256 characters, then the fast weights drifted. Named cause: trained only at depth ≤ 64, the forgetting gate stayed ~1e-4.
  (A first attempt at 48 wide ran at 14 s per step on this CPU, 4.7 hours for the run, and was stopped: 32 wide.)
- **Round 2** · +300 steps, windows 64–512. Ahead up to ~1,000 characters, still drifting past it (3.71 vs 3.37).
- **Round 3** · +300 steps, each window started from the state after a 0–4,096-character prefix read by the fused kernel
  (the outer gradient truncated at the window). Ahead through 4,096; behind past 8,000.
- **Round 4** · +200 steps, prefixes up to 16,384 characters. On 20,000 held-out characters: **3.328 vs 3.425 frozen,
  ahead in every 4,000-character stretch and improving as it reads**. This is the sealed model.
