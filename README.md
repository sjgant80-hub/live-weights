**Live: https://sjgant80-hub.github.io/live-weights/**

# Live Weights

A layer that rewrites its own weights on every token it reads: test-time training (Titans-style fast weights) in the
browser, on WebGPU, at constant memory. Feed it your own text, watch the loss fall as it learns your stream, train its
slow weights on it, and export the adapted model with an offline runner. Nothing leaves the tab.

The first screen is the split screen: a KV-cache transformer and the TTT layer read the same stream (a million-token
haystack with one needle, or a rule-set that keeps changing) and the memory graph diverges as you watch.

| | |
| --- | --- |
| **T1** | memory: TTT state the same size at 1,000 and 1,000,000 tokens; KV-cache grows ≥ 500× |
| **T2** | the needle at 1,024 and 4,096 tokens, same parameters and same memory: TTT ≥ 50% and ≥ 3× the KV-cache |
| **T3** | a rule change mid-stream: TTT back within 12 pairs, ahead of frozen weights by ≥ 0.3 from there |
| **T4** | the double-backprop kernel: 0 surviving mutants under the arithmetic mutation gate |

The verdicts and the numbers are on the live page, worked out in your browser from [data/run.json](data/run.json).
The claims were registered in [CLAIMS.md](CLAIMS.md) and frozen in [SEAL.json](SEAL.json) before the sealed run.

```
node --test test/*.test.mjs                 # every kernel's tests, the page build, the house standard
node scripts/train.mjs needle ttt           # the outer loop: AdamW through every inner gradient step, on worker threads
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
