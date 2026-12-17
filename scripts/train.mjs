// train.mjs — the outer loop: AdamW over the slow weights, the gradient taken THROUGH every inner gradient step, spread over
// worker threads. node scripts/train.mjs <needle|rules|text> <ttt|frozen|attn> [--steps N] [--batch B] [--lr x] [--seed s] [--out file]
import { Worker } from 'node:worker_threads';
import { writeFileSync, appendFileSync } from 'node:fs';
import { cpus } from 'node:os';
import * as M from '../src/ttt.mjs';
import { adamStep, lrAt } from '../src/nn.mjs';
import { SPEC } from './tasks-spec.mjs';

const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i < 0 ? d : a[i + 1]; };
const [task, kind] = a;
const steps = +opt('--steps', 1500), batch = +opt('--batch', 22), lr = +opt('--lr', 3e-3), seed = +opt('--seed', 1), out = opt('--out', `out/${task}-${kind}.json`);
const W = Math.min(+opt('--workers', cpus().length - 1), batch);
import { readFileSync } from 'node:fs';
// --init <file>: continue from a model already trained (its slow weights; the optimiser starts fresh)
const model = opt('--init', null) ? M.fromJSON(JSON.parse(readFileSync(opt('--init'), 'utf8'))) : M.make(kind, SPEC[task].cfg, seed);
const pool = Array.from({ length: W }, () => new Worker(new URL('./worker.mjs', import.meta.url)));
const call = (w, msg) => new Promise((res) => { w.once('message', res); w.postMessage(msg); });
const params = model.opt = Object.keys(model.P).map((k) => ({ k, w: model.P[k].v, g: new Float64Array(model.P[k].v.length), decay: false }));
const log = out.replace(/\.json$/, '.log'); writeFileSync(log, '');
const t0 = Date.now();
let ema = null, emaAcc = null;
for (let step = 1; step <= steps; step++) {
  // training seeds: seed·1e7 + step·batch + i — disjoint from every evaluation seed (those start at 1e9)
  const seeds = Array.from({ length: batch }, (_, i) => seed * 1e7 + step * batch + i);
  const ps = Object.fromEntries(params.map((p) => [p.k, p.w]));
  const rs = await Promise.all(pool.map((w, wi) => { const mine = seeds.filter((_, i) => i % W === wi); return mine.length ? call(w, { task, kind, cfg: model.cfg, params: ps, seeds: mine }) : null; }));
  for (const p of params) p.g.fill(0);
  let loss = 0, right = 0, n = 0;
  for (const r of rs) { if (!r) continue; loss += r.loss; right += r.right; n += r.n; for (const p of params) { const g = r.grads[p.k]; for (let i = 0; i < g.length; i++) p.g[i] += g[i] / batch; } }
  loss /= batch;
  const norm = adamStep(params, step, { lr: lrAt(step, steps, lr, 100), clip: 1 });
  ema = ema == null ? loss : 0.95 * ema + 0.05 * loss; emaAcc = emaAcc == null ? right / n : 0.95 * emaAcc + 0.05 * right / n;
  if (step % 25 === 0 || step === 1) { const line = `step ${step} loss ${ema.toFixed(4)} acc ${emaAcc.toFixed(3)} norm ${norm.toFixed(3)} ${((Date.now() - t0) / 1000).toFixed(0)}s`; console.log(line); appendFileSync(log, line + '\n'); }
}
const json = M.toJSON(model); json.trained = { task, steps, batch, lr, seed, seconds: Math.round((Date.now() - t0) / 1000), finalLoss: ema, finalAcc: emaAcc };
writeFileSync(out, JSON.stringify(json));
console.log('wrote', out);
for (const w of pool) w.terminate();
