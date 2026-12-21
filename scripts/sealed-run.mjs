// sealed-run.mjs — the run the claims are judged on. Every stream is drawn from a seed the training never used (training
// seeds are below 1e9; round 1's sealed run started at 2e9, round 2's at 3e9, round 3's at 4e9, round 4's at 5e9, so no sealed number is drawn twice; the development
// run's at 1.5e9). It records the seal it ran under.
// The sections run side by side on worker threads; each stream is seeded, so the numbers do not depend on the order.
//   node scripts/sealed-run.mjs [--dev] [--out file]
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import * as M from '../src/ttt.mjs';
import * as K from '../src/tasks.mjs';
import { runner, runSeq, stateBytes } from '../src/fused.mjs';
import { textIds } from './tasks-spec.mjs';

const load = (f) => M.fromJSON(JSON.parse(readFileSync(new URL(`../data/models/${f}.json`, import.meta.url), 'utf8')));
const ABLATION = [{ model: 'needle-ttt-r3', label: "round 3's weights" }, { model: 'needle-ttt-control', label: "round 3's training continued for the same steps" }];
const equalWindow = (ttt, attn) => Math.floor(4 * ttt.cfg.d * ttt.cfg.h / (2 * attn.cfg.d));

// ---- the sections, each a pure function of (BASE, N) -------------------------------------------------------------------
const SECTIONS = {
  // T1 · memory against tokens read, measured from the runners' own buffers (Float32, as on the page)
  memory() {
    const ttt = load('needle-ttt'), attn = load('needle-attn'), rows = [], rt = runner(ttt, { f32: true }), ra = runner(attn, { f32: true });
    let n = 0;
    for (const p of [1e3, 1e4, 1e5, 1e6]) { while (n < p) { const tok = (n * 2654435761 >>> 0) % 32; rt.step(tok, false); ra.step(tok, false); n++; } rows.push({ tokens: p, ttt: rt.bytes(), kv: ra.bytes(), kvUsed: stateBytes(attn, p) }); }
    return { rows, budgetFloats: 4 * ttt.cfg.d * ttt.cfg.h + ttt.cfg.S * ttt.cfg.d, kvFloatsPerToken: 2 * attn.cfg.d };
  },
  // T2 · the needle at one length: equal parameters, equal state memory (the KV-cache keeps as many tokens as fit in the
  // TTT state's floats), and the KV-cache with no limit (up to 4,096 tokens)
  needle({ BASE, N, L, i0 = 0, i1 = N.needle, lite = false }) {
    const ttt = load('needle-ttt'), attn = load('needle-attn'), frozen = load('needle-frozen'), kvEq = { ...attn, cfg: { ...attn.cfg, window: equalWindow(ttt, attn) } };
    // lite (the rows beyond the claims): the TTT layer and the equal-memory KV-cache only
    const row = { L, n: 0, ttt: 0, kvEqual: 0, kvFull: L <= 4096 ? 0 : null, frozen: lite ? null : 0 };
    for (let i = i0; i < i1; i++) {
      const seq = K.needle(BASE + L * 1000 + i, L);
      row.n++; row.ttt += runSeq(ttt, seq).right; row.kvEqual += runSeq(kvEq, seq).right; if (!lite) row.frozen += runSeq(frozen, seq).right;
      if (L <= 4096) row.kvFull += runSeq(attn, seq).right;
    }
    return row;
  },
  // the ablation (round 4): two other trainings of the same layer on the SAME streams as T7's 262,144-token row — round 3's
  // weights, and round 3's training continued on the GPU for as many steps as round 4's far training. Sealed in data/models.
  ablation({ BASE, N, L, i0, i1 }) {
    const arms = ABLATION.map((a) => load(a.model)), row = { L, n: 0, right: ABLATION.map(() => 0) };
    for (let i = i0; i < i1; i++) { const seq = K.needle(BASE + L * 1000 + i, L); row.n++; arms.forEach((m, k) => { row.right[k] += runSeq(m, seq).right; }); }
    return row;
  },
  // the needle at five fixed depths of a 1,024-token haystack, and the trace of the write gate on 200-token haystacks
  depths({ BASE, N }) {
    const ttt = load('needle-ttt'), attn = load('needle-attn'), kvEq = { ...attn, cfg: { ...attn.cfg, window: equalWindow(ttt, attn) } }, depths = [];
    for (const depth of [0, 0.25, 0.5, 0.75, 1]) { let a = 0, b = 0; const n = N.needle / 2; for (let i = 0; i < n; i++) { const s = K.needle(BASE + 7e6 + depth * 1e5 + i, 1024, { depth }); a += runSeq(ttt, s).right; b += runSeq(kvEq, s).right; } depths.push({ depth, n, ttt: a, kvEqual: b }); }
    const tr = { n: 50, L: 200, filler: 0, key: 0, value: 0 }; let nf = 0;
    for (let i = 0; i < tr.n; i++) { const s = K.needle(BASE + 8e6 + i, tr.L), r = runner(ttt); s.ids.forEach((tok, t) => { r.step(tok, false); if (t === s.at) tr.key += r.eta; else if (t === s.at + 1) tr.value += r.eta; else if (t < tr.L) { tr.filler += r.eta; nf++; } }); }
    tr.filler /= nf; tr.key /= tr.n; tr.value /= tr.n;
    return { depths, trace: tr };
  },
  // T3 · a rule-set that changes mid-stream: accuracy at every pair, averaged over the streams
  rules({ BASE, N }) {
    const P = 60, SHIFT = 30, models = { ttt: load('rules-ttt'), frozen: load('rules-frozen'), attn: load('rules-attn') };
    const window = equalWindow(models.ttt, models.attn);
    models.kvEqual = { ...models.attn, cfg: { ...models.attn.cfg, window } };
    const curve = Object.fromEntries(Object.keys(models).map((k) => [k, new Array(P).fill(0)]));
    for (let i = 0; i < N.rules; i++) {
      const s = K.rules(BASE + 9e6 + i, P, SHIFT);
      for (const [k, m] of Object.entries(models)) {
        const r = runner(m), want = new Map(s.targets);
        s.ids.forEach((tok, t) => { const lg = r.step(tok, want.has(t)); if (lg) { let b = 0; for (let j = 1; j < lg.length; j++) if (lg[j] > lg[b]) b = j; if (b === want.get(t)) curve[k][t / 2] += 1; } });
      }
    }
    for (const k of Object.keys(curve)) curve[k] = curve[k].map((x) => x / N.rules);
    return { pairs: P, shiftAt: SHIFT, n: N.rules, window, chance: 1 / K.RULES.NA, curve };
  },
  // your data, measured (not a sealed claim): reading held-out text the model never trained on, next-character loss as it reads
  text() {
    const m = load('text-ttt'), fr = { ...m, kind: 'frozen' }, ids = textIds(), start = Math.floor(ids.length * 0.9) + 1000, L = 20000, seq = K.textSeq(ids, start, L);
    const curveOf = (mm) => { const r = runner(mm), out = []; let s = 0, all = 0; for (let t = 0; t < L; t++) { const lg = r.step(seq.ids[t], true), tg = seq.targets[t][1]; let mx = -Infinity; for (const x of lg) mx = Math.max(mx, x); let z = 0; for (const x of lg) z += Math.exp(x - mx); const ce = Math.log(z) + mx - lg[tg]; s += ce; all += ce; if ((t + 1) % 2000 === 0) { out.push(s / 2000 / Math.LN2); s = 0; } } return { bits: all / L / Math.LN2, curve: out }; };
    const a = curveOf(m), b = curveOf(fr);
    return { chars: L, bitsPerChar: { ttt: a.bits, frozen: b.bits }, curve: { ttt: a.curve, frozen: b.curve } };
  },
};

if (!isMainThread) {
  parentPort.postMessage(SECTIONS[workerData.name](workerData.arg));
} else {
  const ROUND = 4, dev = process.argv.includes('--dev'), BASE = dev ? 1.5e9 : 2e9 + (ROUND - 1) * 1e9;
  const out = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : dev ? 'out/dev-run.json' : 'data/run.json';
  const sha = (b) => createHash('sha256').update(b).digest('hex');
  const seal = existsSync('SEAL.json') ? sha(readFileSync('SEAL.json')) : null;
  if (!dev && !seal) { console.error('no seal: the sealed run is made only under SEAL.json'); process.exit(1); }
  const N = { needle: dev ? 100 : 200, rules: dev ? 200 : 400 };
  const t0 = Date.now(), log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s]`, ...a);
  const job = (name, arg) => new Promise((res, rej) => { const w = new Worker(new URL(import.meta.url), { workerData: { name, arg } }); w.once('message', (m) => { log(name, arg && arg.L ? arg.L : '', 'done'); res(m); }); w.once('error', rej); });
  const arg = { BASE, N };
  // the long haystacks are split over four workers each, their counts summed (each stream keeps its own seed)
  const split = (L, name = 'needle', keys = ['n', 'ttt', 'kvEqual', 'frozen'], n = N.needle, extra = {}, parts = 4) => Promise.all(Array.from({ length: parts }, (_, q) => job(name, { ...arg, ...extra, L, i0: Math.round(q * n / parts), i1: Math.round((q + 1) * n / parts) }))).then((rs) => rs.reduce((a, r) => { for (const k of keys) a[k] = Array.isArray(a[k]) ? a[k].map((x, i) => x + r[k][i]) : a[k] + r[k]; return a; }));
  // T7's row (200 streams at 262,144 tokens) and the rows beyond the claims (100 at 524,288, 50 at 1,048,576): the TTT layer and
  // the equal-memory KV-cache, each over eight workers
  const lite = (L, n) => split(L, 'needle', ['n', 'ttt', 'kvEqual'], n, { lite: true }, 8);
  const [memory, n256, n1024, n4096, n16384, n32768, n262144, n524288, n1048576, abl, deep, rules, text] = await Promise.all([
    job('memory'), job('needle', { ...arg, L: 256 }), job('needle', { ...arg, L: 1024 }), job('needle', { ...arg, L: 4096 }), split(16384), split(32768), lite(262144, N.needle), lite(524288, N.needle / 2), lite(1048576, N.needle / 4), split(262144, 'ablation', ['n', 'right'], N.needle, {}, 8),
    job('depths', arg), job('rules', arg), job('text'),
  ]);
  const ttt = load('needle-ttt'), attn = load('needle-attn');
  const run = { v: 'live-weights-run/1', round: ROUND, dev, seal, base: BASE, at: new Date().toISOString(), memory,
    needle: { params: { ttt: M.count('ttt', ttt.cfg), attn: M.count('attn', attn.cfg) }, dModel: attn.cfg.d, window: equalWindow(ttt, attn), chance: 1 / K.NEEDLE.NV, lengths: [n256, n1024, n4096, n16384, n32768, n262144, n524288, n1048576], depths: deep.depths },
    ablation: { L: abl.L, n: abl.n, arms: ABLATION.map((a, k) => ({ label: a.label, right: abl.right[k] })), trained: 'with the far post-needle training' }, trace: deep.trace, rules, text };
  const gate = existsSync('data/deep-gate.json') ? JSON.parse(readFileSync('data/deep-gate.json', 'utf8')) : null;
  run.gate = gate ? { total: gate.total, killed: gate.killed, survived: gate.survived, ignored: gate.ignored, clean: gate.clean, files: Object.fromEntries(Object.entries(gate.files).map(([f, r]) => [f, { total: r.total, killed: r.killed, survived: r.survived, clean: r.clean }])) } : null;
  run.seconds = Math.round((Date.now() - t0) / 1000);
  writeFileSync(out, JSON.stringify(run, null, 1) + '\n');
  log('wrote', out);
  for (const r of run.needle.lengths) log('T2', JSON.stringify(r));
  log('ablation', JSON.stringify(run.ablation));
  log('T3', Object.fromEntries(Object.entries(rules.curve).map(([k, c]) => [k, [c[29], c[30], c[35], c[59]].map((x) => x.toFixed(2))])));
  log('text', JSON.stringify(text.bitsPerChar));
}
