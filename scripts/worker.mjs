// worker.mjs — one training worker: given the current slow weights and some sequence seeds, it returns the outer gradient.
import { parentPort } from 'node:worker_threads';
import * as M from '../src/ttt.mjs';
import { SPEC } from './tasks-spec.mjs';
import { runner } from '../src/fused.mjs';
let model = null;
parentPort.on('message', ({ task, kind, cfg, params, seeds }) => {
  if (!model || model.kind !== kind) model = M.make(kind, cfg, 1);
  for (const [k, v] of Object.entries(params)) model.P[k].v.set(v);
  const seqs = seeds.map((s) => SPEC[task].draw(s));
  // a prefix is read by the fused kernel with the current weights; the window starts from its state
  for (const q of seqs) if (q.prefix) { const r = runner(model); for (const t of q.prefix) r.step(t, false); q.from = r.snapshot(); delete q.prefix; }
  const g = M.gradOf(model, seqs);
  parentPort.postMessage({ loss: g.loss * seqs.length, right: g.right, n: g.n, count: seqs.length, grads: Object.fromEntries(Object.entries(g.grads).map(([k, v]) => [k, v.map((x) => x * seqs.length)])) });
});
