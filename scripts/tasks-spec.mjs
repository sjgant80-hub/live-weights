// tasks-spec.mjs — what each task trains on: the model shape and how a training sequence is drawn from a seed.
// Shared by the trainer, its workers and the sealed run, so every one of them draws the same streams.
import * as K from '../src/tasks.mjs';
import { rng32 } from '../src/nn.mjs';
import { readFileSync, existsSync } from 'node:fs';

let TEXT = null;
export const textIds = () => (TEXT ??= K.encode(readFileSync(new URL('../data/corpus.txt', import.meta.url), 'utf8')));
export const SPEC = {
  // haystack lengths log-uniform from 24 to 512 tokens: long enough that a filler word which writes at all washes the needle out.
  // Round 3: the haystack starts from the state the layer is in after reading 0 to 32,768 filler tokens first (read by the fused
  // kernel with the current weights; the outer gradient starts at the haystack), so the needle is written into, and read back
  // from, fast weights that thousands of filler writes have already filled: the state a 16,384-token haystack leaves.
  needle: { cfg: { V: K.NEEDLE_V, d: 32, h: 32, S: 2 }, draw: (seed) => {
    const r = rng32(seed), seq = K.needle(seed, Math.floor(24 * Math.pow(512 / 24, r())), { pairs: 1 + Math.floor(r() * 3) });
    const P = Math.floor(Math.pow(32769, r())) - 1, f = rng32(seed + 0x9e3779b9);
    if (P > 0) seq.prefix = Array.from({ length: P }, () => Math.floor(f() * K.NEEDLE.NF));
    return seq;
  } },
  rules: { cfg: { V: K.RULES_V, d: 32, h: 32, S: 2 }, draw: (seed) => { const r = rng32(seed); return K.rules(seed, 40, 8 + Math.floor(r() * 25)); } },
  // a window of 64 to 256 characters, read from the state the layer is in after a prefix of 0 to 16,384 characters (the
  // prefix is read by the fused kernel with the current weights; the outer gradient starts at the window). So the outer loop
  // learns at the depth the layer runs at on a long text, where fast weights that drift cost loss.
  text: { cfg: { V: K.TEXT_V, d: 32, h: 64, S: 3 }, draw: (seed) => {
    const ids = textIds(), r = rng32(seed), P = Math.floor(Math.pow(16385, r())) - 1, L = Math.floor(64 * Math.pow(4, r())), cut = Math.floor(ids.length * 0.9);
    const start = P + Math.floor(r() * (cut - P - L - 2)), seq = K.textSeq(ids, start, L);
    seq.prefix = ids.slice(start - P, start);
    return seq;
  } },
};
export const hasCorpus = () => existsSync(new URL('../data/corpus.txt', import.meta.url));
