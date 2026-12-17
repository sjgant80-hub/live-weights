**Live: https://sjgant80-hub.github.io/live-weights/**

# Live Weights

A layer that rewrites its own weights on every token it reads: test-time training (Titans-style fast weights) in the
browser, on WebGPU, at constant memory. Feed it your own text, watch the loss fall as it learns your stream, train its
slow weights on it, and export the adapted model with an offline runner. Nothing leaves the tab.

The first screen is the split screen: a KV-cache transformer and the TTT layer read the same stream (a million-token
haystack with one needle, or a rule-set that keeps changing) and the memory graph diverges as you watch.

| | round 3's sealed run (seeds from 4·10⁹, seal `c2a3275a3313`) |
| --- | --- |
| **T1 · pass** | state memory at a million tokens: KV-cache **256 MB**, TTT layer **16.3 KB** (the same at every length) |
| **T2 · pass** | needle found, same parameters (12,612) and same memory: **100% vs 10.5%** at 1,024 tokens, **100% vs 5%** at 4,096 |
| **T3 · pass** | back to 80% of its old accuracy **10 pairs** after the rule changes; frozen weights never are |
| **T4 · pass** | double-backprop kernel: **222/222** mutants killed (arithmetic gate); **581/581** over all five kernels |
| **T5 · pass** | the needle at 16,384 tokens: **100% vs 4.5%** (round 1: 20%; round 2: 53%) |
| **T6 · pass** | the needle at 32,768 tokens: **100% vs 7.5%** (round 2: 28%, the red round 3 fixed) |
| ablation | same 32,768-token streams: round 2's weights 30.5% · round 2's training run 500 more steps 44.5% · round 3's long post-needle training **100%** |
| beyond the claims | 131,072 tokens: TTT 89% (KV-cache 6%) · 262,144 tokens: TTT 56% (KV-cache 6%) |
| measured | KV-cache with no memory limit: 100% at 1,024, 59.5% at 4,096 · held-out text: TTT 3.328 vs frozen 3.425 bits/char |

The verdicts and the numbers are on the live page, worked out in your browser from [data/run.json](data/run.json).
The claims were registered in [CLAIMS.md](CLAIMS.md) and frozen in [SEAL.json](SEAL.json) before the sealed run. Round 1's run (T1–T4 pass, 16,384 tokens 20%) and round 2's (T1–T5
pass, 32,768 tokens 28%) are kept as [data/run-r1.json](data/run-r1.json) and [data/run-r2.json](data/run-r2.json); every training round and its named cause is in [data/training/HISTORY.md](data/training/HISTORY.md).

```
node --test test/*.test.mjs                 # every kernel's tests, the page build, the house standard
node scripts/train.mjs needle ttt           # the outer loop: AdamW through every inner gradient step, on worker threads
python scripts/gpu/train_needle.py --parity out/parity-ref.json   # the GPU trainer, held to the tape first (parity-ref.mjs)
node scripts/deep-gate.mjs                  # the arithmetic mutation gate over the five kernels
node scripts/seal.mjs                       # freeze kernels, claims, models before the sealed run
node scripts/sealed-run.mjs                 # the sealed run → data/run.json
node scripts/make-page.mjs                  # build index.html (single file, every kernel inlined byte for byte)
```

<details><summary>How it is built</summary>

- `src/tape.mjs`: reverse-mode autodiff whose backward rules are its own ops, so it differentiates its own gradients
  (double backprop). Every op checked first- and second-order against finite differences.
- `src/ttt.mjs`: the TTT layer (a two-layer tanh network as the hidden state; one gradient step on ‖M(k)−v‖² per token,
  with per-token step size, momentum and forgetting), the frozen baseline, the KV-cache attention baseline with at least
  as many parameters, outer training, export.
- `src/fused.mjs`: the live path, the same arithmetic as flat loops; equal to the tape to 1e-11.
- `page/gpu.js`: the step in WGSL (token-parallel prep, a sequential scan with the fast weights in workgroup memory, a
  token-parallel head); held to the gated kernel on every load.
- `src/nn.mjs`: gemm and AdamW, forked from [platonic-stitch](https://github.com/sjgant80-hub/platonic-stitch).

Built from [the house standard](https://github.com/sjgant80-hub/house-standard).

</details>

MIT licence (holder Simon Gant). Built by Kar. Supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
