import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as M from '../src/ttt.mjs';
import * as T from '../src/tape.mjs';
import { runSeq } from '../src/fused.mjs';

const cfg = { V: 7, d: 4, h: 3, S: 2 };
const seq = { ids: [1, 4, 2, 6, 0, 3, 4, 5], targets: [[2, 3], [5, 1], [7, 6]] };
// give every gate weight and bias a real value so each path through the inner step carries weight
const lively = (m, seed = 1) => { let x = seed; for (const [k, p] of Object.entries(m.P)) if (/^G_|^g_/.test(k)) for (let i = 0; i < p.v.length; i++) { x = (x * 9301 + 49297) % 233280; p.v[i] = (x / 233280 - 0.5) * 2; } return m; };

test('the parameter shapes, counts, and the attention baseline sized to at least the TTT layer', () => {
  const names = M.shapes('ttt', cfg).map(([n]) => n);
  assert.deepEqual(names, ['E', 'K0', 'V0', 'Q0', 'K1', 'V1', 'Q1', 'G_eta0', 'G_eta1', 'g_eta', 'G_alpha0', 'G_alpha1', 'g_alpha', 'G_beta0', 'G_beta1', 'g_beta', 'W1', 'W2', 'H', 'hb']);
  const d = 4, h = 3, V = 7, S = 2, base = V * d + 3 * S * d * d + d * V + V;
  assert.equal(M.count('ttt', cfg), base + 3 * (S * d + 1) + 2 * d * h);
  assert.equal(M.count('frozen', cfg), M.count('ttt', cfg));
  const ha = M.matchHa(cfg); assert.equal(ha, Math.ceil((3 * (S * d + 1) + 2 * d * h - d) / (2 * d + 1)));
  assert.equal(M.count('attn', { ...cfg, ha }), base + d * ha + ha + ha * d + d + 1);
  assert.ok(M.count('attn', { ...cfg, ha }) >= M.count('ttt', cfg)); assert.ok(M.count('attn', { ...cfg, ha: ha - 1 }) < M.count('ttt', cfg));
  for (const c of [{ V: 65, d: 32, h: 32, S: 2 }, { V: 97, d: 48, h: 64, S: 3 }, { V: 16, d: 8, h: 5, S: 1 }]) { const a = M.matchHa(c); assert.ok(M.count('attn', { ...c, ha: a }) >= M.count('ttt', c) && M.count('attn', { ...c, ha: a - 1 }) < M.count('ttt', c)); }
  assert.deepEqual(M.shapes('attn', { ...cfg, ha: 5 }).filter(([n]) => /^[Ff]/.test(n)), [['F1', 4, 5], ['f1', 1, 5], ['F2', 5, 4], ['f2', 1, 4]]); assert.deepEqual(M.shapes('attn', { ...cfg, ha: 5 }).at(-3), ['alibi', 1, 1]);
  assert.equal(M.make('attn', cfg, 1).cfg.ha, ha); assert.equal(M.make('attn', { ...cfg, ha: 9 }, 1).cfg.ha, 9); assert.equal(M.make('attn', { ...cfg, ha: 1 }, 1).cfg.ha, 1); assert.equal(M.make('attn', { ...cfg, ha: 0.5 }, 1).cfg.ha, ha);
  assert.equal(M.make('rnn', cfg, 1), null);
});

test('initial weights: seeded, scaled, gates start with little forgetting and little momentum', async () => {
  const c = { V: 40, d: 32, h: 24, S: 2 }, m = M.make('ttt', c, 5), a = M.make('attn', c, 5);
  assert.deepEqual(m.P.K0.v, M.make('ttt', c, 5).P.K0.v); assert.notDeepEqual(m.P.K0.v, M.make('ttt', c, 6).P.K0.v);
  // the draw order is fixed: every tensor is filled from one seeded stream, in shape order, element by element
  const tiny = M.make('ttt', { V: 2, d: 1, h: 1, S: 1 }, 3), g = (await import('../src/nn.mjs')), r = g.rng32(3), seqd = Array.from({ length: 6 }, () => g.randn(r));
  assert.deepEqual([tiny.P.E.v[0], tiny.P.E.v[1], tiny.P.K0.v[0], tiny.P.V0.v[0], tiny.P.Q0.v[0], tiny.P.G_eta0.v[0]], [seqd[0], seqd[1], seqd[2], seqd[3], seqd[4], seqd[5] * 0.1]);
  const ms = (v) => v.reduce((s, x) => s + x * x, 0) / v.length;
  const near = (x, want, what) => assert.ok(Math.abs(x / want - 1) < 0.2, `${what}: ${x} vs ${want}`);
  near(ms(m.P.E.v), 1, 'E'); near(ms(m.P.K1.v), 1 / (32 * 2), 'K'); near(ms(m.P.W1.v), 1 / 32, 'W1'); near(ms(m.P.W2.v), 0.25 / 24, 'W2');
  near(ms(m.P.H.v), 1 / 32, 'H');
  const G = Object.entries(m.P).filter(([k]) => k.startsWith('G_')).flatMap(([, p]) => [...p.v]); assert.equal(G.length, 6 * 32); assert.ok(Math.abs(ms(G) / (0.01 / 32) - 1) < 0.35, 'G'); near(ms(a.P.F1.v), 1 / 32, 'F1'); near(ms(a.P.F2.v), 0.25 / a.cfg.ha, 'F2');
  assert.deepEqual([...m.P.g_beta.v], [-2]); assert.deepEqual([...m.P.g_alpha.v], [-4]); assert.ok(m.P.g_eta.v.length === 1 && m.P.g_eta.v[0] === 0);
  assert.ok(m.P.hb.v.every((x) => x === 0) && a.P.f1.v.every((x) => x === 0) && a.P.f2.v.every((x) => x === 0)); assert.deepEqual([...a.P.alibi.v], [Math.log(1 / 256)]);
  assert.equal(m.cfg.etaMax, 1 / 24); assert.equal(m.cfg.alphaMax, 0.2); assert.equal(m.cfg.window, Infinity);
  assert.equal(M.make('ttt', { ...c, etaMax: 0.5, alphaMax: 0.1 }, 1).cfg.etaMax, 0.5);
});

test('the tape forward and the fused live path give the same loss, for every kind', () => {
  for (const kind of ['ttt', 'frozen', 'attn']) for (const window of [Infinity, 3]) {
    const m = lively(M.make(kind, { ...cfg, window }, 3)), a = M.evaluate(m, seq), b = runSeq(m, seq);
    assert.ok(Math.abs(a.loss - b.loss) < 1e-10, `${kind}/${window}: ${a.loss} vs ${b.loss}`); assert.equal(a.right, b.right); assert.equal(a.n, 3);
  }
  const t = lively(M.make('ttt', cfg, 3)), f = lively(M.make('frozen', cfg, 3)); f.P = t.P;
  assert.ok(Math.abs(M.evaluate(t, seq).loss - M.evaluate(f, seq).loss) > 1e-4, 'the inner step changes the answer');
  const w = M.make('attn', { ...cfg, window: 2 }, 3), wi = M.make('attn', cfg, 3);
  assert.ok(Math.abs(M.evaluate(w, seq).loss - M.evaluate(wi, seq).loss) > 1e-6, 'a window forgets');
  assert.equal(M.evaluate(M.make('attn', { ...cfg, window: 8 }, 3), seq).loss, M.evaluate(wi, seq).loss, 'a window as long as the stream forgets nothing');
});

test('the outer gradient, taken THROUGH every inner gradient step, agrees with finite differences on every parameter', () => {
  for (const kind of ['ttt', 'attn', 'frozen']) {
    const m = lively(M.make(kind, { ...cfg, window: kind === 'attn' ? 4 : Infinity }, 2)), g = M.gradOf(m, [seq]);
    assert.ok(Math.abs(g.loss - M.evaluate(m, seq).loss) < 1e-12); assert.equal(g.n, 3);
    for (const [k, p] of Object.entries(m.P)) for (const i of [0, p.v.length - 1]) {
      const o = p.v[i], e = 1e-6; p.v[i] = o + e; const up = M.evaluate(m, seq).loss; p.v[i] = o - e; const dn = M.evaluate(m, seq).loss; p.v[i] = o;
      const num = (up - dn) / (2 * e); assert.ok(Math.abs(num - g.grads[k][i]) < 1e-6 * (1 + Math.abs(num)), `${kind} ${k}[${i}]: ${g.grads[k][i]} vs ${num}`);
    }
    if (kind === 'frozen') assert.ok(g.grads.G_eta0.every((x) => x === 0), 'frozen: the gates do nothing');
    if (kind === 'ttt') assert.ok(g.grads.G_eta0.some((x) => Math.abs(x) > 1e-6) && g.grads.g_beta.some((x) => Math.abs(x) > 1e-8) && g.grads.g_alpha.some((x) => Math.abs(x) > 1e-8));
  }
  // averaging over sequences
  const m = lively(M.make('ttt', cfg, 4)), s2 = { ids: [3, 3, 1, 0], targets: [[1, 2], [3, 5]] };
  const g1 = M.gradOf(m, [seq]), g2 = M.gradOf(m, [s2]), g12 = M.gradOf(m, [seq, s2]);
  assert.ok(Math.abs(g12.grads.K1[2] - (g1.grads.K1[2] + g2.grads.K1[2]) / 2) < 1e-12); assert.ok(Math.abs(g12.loss - (g1.loss + g2.loss) / 2) < 1e-12);
  assert.equal(g12.n, 5);
});

test('training lowers the loss, and counts what it gets right', () => {
  const m = M.make('ttt', cfg, 1), batch = [seq, { ids: [2, 2, 5, 1], targets: [[1, 5], [3, 0]] }];
  const before = M.gradOf(m, batch).loss;
  let r; for (let s = 1; s <= 40; s++) r = M.trainStep(m, batch, s, { lr: 0.03 });
  assert.ok(M.gradOf(m, batch).loss < before * 0.5, `${before} → ${M.gradOf(m, batch).loss}`);
  assert.ok(r.acc >= 0 && r.acc <= 1 && r.norm > 0 && m.opt.length === Object.keys(m.P).length);
  // right: the argmax at each target
  const e = M.evaluate(m, batch[0]), L = M.leaves(m, true), f = M.forward(m, batch[0], L, false);
  assert.equal(f.right, e.right); assert.ok(e.right >= 2, 'it learns this tiny batch');
  const z = M.make('frozen', { V: 3, d: 2, h: 2, S: 1 }, 1); for (const p of Object.values(z.P)) p.v.fill(0); z.P.hb.v.set([0, 5, 0]);
  assert.equal(M.evaluate(z, { ids: [0, 0], targets: [[0, 1], [1, 2]] }).right, 1);
  z.P.hb.v.set([0, 0, 0]); assert.equal(M.evaluate(z, { ids: [0], targets: [[0, 1]] }).right, 0, 'a tie goes to the first token'); assert.equal(M.evaluate(z, { ids: [0], targets: [[0, 0]] }).right, 1);
  z.P.hb.v.set([0, 2, 2]); assert.equal(M.evaluate(z, { ids: [0], targets: [[0, 1]] }).right, 1, 'the first of two largest'); z.P.hb.v.set([3, 2, 2]); assert.equal(M.evaluate(z, { ids: [0], targets: [[0, 0]] }).right, 1);
  z.P.hb.v.set([0, 0, 1]); assert.equal(M.evaluate(z, { ids: [0], targets: [[0, 2]] }).right, 1);
  assert.ok(Math.abs(M.evaluate(z, { ids: [0], targets: [[0, 2]] }).loss - (Math.log(2 + Math.E) - 1)) < 1e-12, 'cross-entropy');
});

test('export: Float32 JSON that reloads to the same model, and refuses anything else', () => {
  for (const kind of ['ttt', 'attn']) {
    const m = lively(M.make(kind, { ...cfg, window: kind === 'attn' ? 5 : Infinity }, 9)), j = JSON.parse(JSON.stringify(M.toJSON(m))), back = M.fromJSON(j);
    assert.equal(j.format, 'live-weights/1'); assert.equal(back.kind, kind); assert.equal(back.cfg.window, kind === 'attn' ? 5 : Infinity);
    for (const [k, p] of Object.entries(m.P)) { assert.equal(back.P[k].v.length, p.v.length); p.v.forEach((x, i) => assert.equal(back.P[k].v[i], Math.fround(x))); }
    assert.ok(Math.abs(M.evaluate(back, seq).loss - M.evaluate(m, seq).loss) < 1e-4);
  }
  const j = M.toJSON(M.make('ttt', cfg, 1)); assert.equal(j.cfg.window, null);
  assert.equal(M.fromJSON({ ...j, format: 'x' }), null);
  const bad = JSON.parse(JSON.stringify(j)); bad.params.K0.r = 5; assert.equal(M.fromJSON(bad), null);
  const bad2 = JSON.parse(JSON.stringify(j)); bad2.params.H.f32 = M.toJSON(M.make('ttt', { ...cfg, V: 8 }, 1)).params.H.f32; assert.equal(M.fromJSON(bad2), null);
  assert.equal(M.sigmoid(0), 0.5); assert.ok(Math.abs(M.sigmoid(2) - 1 / (1 + Math.exp(-2))) < 1e-15);
  assert.deepEqual(M.GATES, ['eta', 'alpha', 'beta']);
});

test('starting from a snapshot: the tape after a prefix read by the fused kernel is the tape over the whole stream', async () => {
  const { runner } = await import('../src/fused.mjs');
  for (const S of [1, 2, 3]) {
    const m = lively(M.make('ttt', { ...cfg, S }, 11)), pre = [3, 1, 6, 0, 2, 5, 4], tail = [1, 2, 6, 3, 0];
    const whole = { ids: [...pre, ...tail], targets: [[7, 2], [9, 3], [11, 6]] }, r = runner(m);
    for (const t of pre) r.step(t, false);
    const part = { ids: tail, targets: [[0, 2], [2, 3], [4, 6]], from: r.snapshot() };
    assert.ok(Math.abs(M.evaluate(m, whole).loss - M.evaluate(m, part).loss) < 1e-10, `S=${S}`);
    // and the outer gradient from there agrees with finite differences (the prefix held fixed)
    const g = M.gradOf(m, [part]);
    for (const k of ['K0', 'G_eta0', 'g_alpha', 'H', 'E']) { const p = m.P[k], i = p.v.length - 1, o = p.v[i], e = 1e-6; p.v[i] = o + e; const up = M.evaluate(m, part).loss; p.v[i] = o - e; const dn = M.evaluate(m, part).loss; p.v[i] = o; assert.ok(Math.abs((up - dn) / (2 * e) - g.grads[k][i]) < 1e-6, `${k} S=${S}`); }
    assert.ok(g.grads.W1.every((x) => x === 0), 'the start of the fast weights gets nothing through a snapshot');
  }
  // a recent token 0 is a token like any other
  const z = lively(M.make('ttt', cfg, 12)), rz = runner(z); for (const t of [5, 0]) rz.step(t, false);
  assert.ok(Math.abs(M.evaluate(z, { ids: [5, 0, 3, 1], targets: [[3, 2]] }).loss - M.evaluate(z, { ids: [3, 1], targets: [[1, 2]], from: rz.snapshot() }).loss) < 1e-10, 'token 0 in the history');
  const short = runner(M.make('ttt', cfg, 2)); short.step(4, false);
  const sn = short.snapshot(); assert.deepEqual([...sn.recent], [4, -1]);
  const m2 = M.make('ttt', cfg, 2); assert.ok(Math.abs(M.evaluate(m2, { ids: [4, 1], targets: [[1, 3]] }).loss - M.evaluate(m2, { ids: [1], targets: [[0, 3]], from: sn }).loss) < 1e-10, 'one token of history');
});

