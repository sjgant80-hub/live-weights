// parity-ref.mjs — the reference the GPU trainer is held to: the gated tape's loss and outer gradient (src/ttt.mjs gradOf,
// double backprop through every inner step) on three needle streams, one of them starting from a prefix state read by the
// fused kernel. scripts/gpu/train_needle.py --parity <this file's output> must agree to 1e-9 (float64) or it does not train.
//   node scripts/gpu/parity-ref.mjs <model.json> <out.json>
import { readFileSync, writeFileSync } from 'node:fs';
import * as M from '../../src/ttt.mjs';
import * as K from '../../src/tasks.mjs';
import { runner } from '../../src/fused.mjs';
import { rng32 } from '../../src/nn.mjs';

const [file, out] = process.argv.slice(2), j = JSON.parse(readFileSync(file, 'utf8')), model = M.fromJSON(j);
const cases = [];
const add = (seq, prefix) => {
  let from = null;
  if (prefix) { const r = runner(model); for (const t of prefix) r.step(t, false); from = r.snapshot(); seq.from = from; }
  const g = M.gradOf(model, [seq]);
  cases.push({ ids: seq.ids, target: seq.targets[0][1], at: seq.targets[0][0], from: from && { M1: [...from.M1], M2: [...from.M2], S1: [...from.S1], S2: [...from.S2], recent: [...from.recent] },
    loss: g.loss, grads: Object.fromEntries(Object.entries(g.grads).map(([k, v]) => [k, [...v]])) });
};
add(K.needle(11, 40, { pairs: 1 }), null);
add(K.needle(12, 60, { pairs: 3 }), null);
const f = rng32(13); add(K.needle(14, 50, { pairs: 2 }), Array.from({ length: 300 }, () => Math.floor(f() * K.NEEDLE.NF)));
writeFileSync(out, JSON.stringify({ model: j, cases }));
console.log('parity reference:', cases.map((c) => c.loss.toFixed(6)).join(' '));
