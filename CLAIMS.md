# Live Weights: the claims, registered before the sealed run

This file is committed, with the seal (`SEAL.json`), before the sealed run is made. The verdicts are worked out by
`src/claims.mjs` from the recorded run (`data/run.json`), and the bars in that file are the bars below. A claim that
fails stays on the page, failed, in red. No bar is moved after the run.

The sealed run draws every stream from seeds at 2,000,000,000 and above. Training never drew a seed above 100,000,000;
the development run used seeds from 1,500,000,000. The models are the files in `data/models/`, hashed into the seal.

## The models

- **TTT**: the test-time-training layer. Hidden state: a two-layer tanh network M (d→h→d). On every token, one gradient
  step on its own loss ‖M(k)−v‖², with a per-token step size η, momentum β and forgetting α (Titans-style).
- **Frozen**: the same layer with the inner step switched off, trained separately the same way.
- **KV-cache**: a standard attention layer that keeps every token's key and value, raw (unnormalised) queries and keys
  scaled by 1/√d, an ALiBi recency bias with a learned slope, and a feed-forward block sized so it has at least as many
  trained parameters as the TTT layer. It is trained with no memory limit. "Equal memory" gives it a window of exactly as many tokens
  as fit in the TTT state's floats (4·d·h / 2d = 64 tokens at d = h = 32); "no limit" lets it keep everything.

## The claims

**T1 · Memory.** The TTT state is the same number of bytes at 1,000 and at 1,000,000 tokens read; the KV-cache (no
limit) at 1,000,000 tokens is at least 500× its size at 1,000. Measured from the runners' own Float32 buffers.

**T2 · The needle.** One key and its value hidden at a uniformly random place in a haystack of filler; at the end the
key is asked. On haystacks of 1,024 and 4,096 tokens (200 streams each), with the KV-cache holding at least as many
parameters and the same state memory, the TTT layer answers right at least 50% of the time at each length, and at
least 3× as often as the KV-cache.

**T3 · The rule changes.** Streams of 60 pairs (a, R(a)) under a random rule R; at pair 30 the rule is replaced by
one in which every answer changes (400 streams). The TTT layer's pre-shift level is its mean accuracy over pairs
20–29. Within 12 pairs after the shift it is back to at least 80% of that level (and stays there for 5 pairs running),
and from that pair to the end of the stream it beats the frozen baseline's accuracy by at least 0.3 at every pair.

**T4 · The double-backprop kernel.** The arithmetic mutation gate (`scripts/deep-gate.mjs`: + ↔ −, × ↔ ÷, += ↔ −=,
max ↔ min, the maths functions, and every witness operator) over `src/tape.mjs` and `src/ttt.mjs`, the code that takes
the gradient through the inner gradient step, leaves 0 surviving mutants, and every exported function survives the
hostile-input battery.

## Round 2: one claim added, registered before round 2's sealed run

Round 1's sealed run (seeds from 2,000,000,000; kept as `data/run-r1.json`) passed T1–T4 and found the needle only 20%
of the time at 16,384 tokens, a red kept on the page. The named cause, measured before this round: at 16,384 tokens the
needle is missed even when the key is asked 64 to 1,024 tokens after it (3 of 11), so it is not the needle fading on
its way to the question. Thousands of filler writes have already filled the fast weights when the needle arrives, and
its write does not land. Round 2 changes the training, not the bars: the TTT haystack model is trained further with
every haystack starting from the state left after reading 0 to 32,768 filler tokens first.

Round 2's sealed run draws every stream from seeds at 3,000,000,000 and above, so no number is judged on a stream that
round 1's run, or anything before it, has seen. T1–T4 are judged again on it, with the same bars, and one claim is added:

**T5 · The long needle.** As T2, at haystacks of 16,384 tokens (200 streams): with the KV-cache holding at least as
many parameters and the same state memory, the TTT layer answers right at least 50% of the time, and at least 3× as
often as the KV-cache.

## Round 3: one claim added, registered before round 3's sealed run

Round 2's sealed run (seeds from 3,000,000,000; kept as `data/run-r2.json`, a frozen check only) passed T1–T5 and found
the needle 28% of the time at 32,768 tokens, a red kept on the page. Its named cause: the needles still missed are the
ones placed 8,000–16,000 tokens before the question. They wear away under the filler that comes after them, and no
training haystack had more than 512 tokens, so training never put a cost on that decay. Round 3 changes the training:
the outer loop runs on a GPU (`scripts/gpu/train_needle.py`, held to the tape's loss and outer gradient to 1e-9 in
float64 before it trains), and half its steps put 2,000–8,000 filler tokens after the needle, with the outer gradient
taken back through every one of their inner steps, from the same prefix state as round 2.

Round 3's sealed run draws every stream from seeds at 4,000,000,000 and above. T1–T5 are judged again on it with the
same bars and the same words, and one claim is added:

**T6 · The longer needle.** As T5, at haystacks of 32,768 tokens (200 streams): with the KV-cache holding at least as
many parameters and the same state memory, the TTT layer answers right at least 50% of the time, and at least 3× as
often as the KV-cache.

**The ablation (measured).** On the same 32,768-token streams as T6: round 2's weights, and round 2's training
continued on the GPU for the same number of steps at the same batch (`needle-ttt-short`), against round 3's long
training. It shows what the long post-needle haystacks add, apart from more training.

## Round 4: one claim added, registered before round 4's sealed run

Round 3's sealed run (seeds from 4,000,000,000; kept as `data/run-r3.json`, a frozen check only) passed T1–T6, then
measured the needle fading past 131,072 tokens: 89% there and 56% at 262,144. Its cause, measured on round 3's weights
before this round (512 streams at 262,144 tokens, by distance from the needle to the question): needles 128,000–256,000
tokens before the question were found 37% of the time (97 of 260); and at the same distance, 64,000–128,000 tokens, they
were found 80% of the time in a 131,072-token haystack but 56% in a 262,144-token one. Both halves of the stream matter:
the needle is written weaker after 130,000 filler tokens than after 30,000, and it wears away over the span after it.
Training had never read more than 32,768 tokens before a needle, nor charged anything beyond 8,000 after it.

Round 4 changes the training. On a GPU, a third of its steps write the needle inside a read with no gradient, after
0–262,144 filler tokens, then read 8,192–262,144 more filler tokens, then take the gradient over a window of 256–4,096
filler tokens and the question: every filler write in the window is charged for wearing the needle further, and the
gates are shared by every filler token. The long reads replay a CUDA graph of the same scan, held to it exactly. The
other two thirds are round 3's haystacks, from prefixes of up to 262,144 tokens.

Round 4's sealed run draws every stream from seeds at 5,000,000,000 and above. T1–T6 are judged again on it with the same
bars and the same words, and one claim is added:

**T7 · The far needle.** At haystacks of 262,144 tokens (200 streams): with the KV-cache holding at least as many
parameters and the same state memory, the TTT layer answers right at least **80%** of the time, and at least 3× as often
as the KV-cache. The bar is above the 50% of T2–T6 because the red was a fade: recall at 262,144 tokens must stay near
what it is at 32,768.

**The ablation (measured).** On the same 262,144-token streams as T7: round 3's weights, and round 3's training continued
on the GPU for the same number of steps at the same batch (`needle-ttt-control`), against round 4's far training.

## Measured, not claimed

The KV-cache with no memory limit on the needle (it keeps everything, so it is expected to find it); the needle at
524,288 tokens (100 streams) and 1,048,576 tokens (50 streams), the TTT layer and the equal-memory KV-cache only; the
ablation at 262,144 tokens; the needle at five fixed depths; the frozen layer on the needle; bits per character on held-out text,
TTT against the same weights frozen; the equal-memory KV-cache on the rule change.
