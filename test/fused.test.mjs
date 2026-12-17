import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as M from '../src/ttt.mjs';
import * as T from '../src/tape.mjs';
import { runner, runSeq, stateBytes, top } from '../src/fused.mjs';

const cfg = { V: 9, d: 5, h: 4, S: 3 };
const lively = (m, seed = 1) => { let x = seed; for (const [k, p] of Object.entries(m.P)) if (/^G_|^g_/.test(k)) for (let i = 0; i < p.v.length; i++) { x = (x * 9301 + 49297) % 233280; p.v[i] = (x / 233280 - 0.5) * 2; } return m; };
const ids = [3, 1, 8, 0, 2, 2, 7, 4, 5, 6, 1, 0, 8, 3];
const seq = { ids, targets: ids.slice(1).map((t, i) => [i, t]) };

test('the live path is the tape\'s arithmetic exactly (Float64), for every kind, window and position', () => {
  for (const kind of ['ttt', 'frozen', 'attn']) for (const window of [Infinity, 1, 4, 20]) {
    const m = lively(M.make(kind, { ...cfg, window }, 7)), a = M.evaluate(m, seq), b = runSeq(m, seq);
    assert.ok(Math.abs(a.loss - b.loss) < 1e-11, `${kind}/${window}: ${a.loss} vs ${b.loss}`); assert.equal(a.right, b.right); assert.equal(b.n, ids.length - 1);
    // and token by token: the logits at every position equal the tape's
    const r = runner(m);
    ids.forEach((tok, t) => {
      const lg = r.step(tok, true), one = { ids: ids.slice(0, t + 1), targets: [[t, 0]] }, L = M.leaves(m, true), f = M.forward(m, one, L, false);
      const want = Math.log(lg.reduce((s, x) => s + Math.exp(x), 0)) - lg[0];
      assert.ok(Math.abs(f.loss.v[0] - want) < 1e-10, `${kind}/${window} @${t}`);
    });
  }
});

test('attention stays exact when its scores are large (the softmax subtracts the largest score)', () => {
  const m = lively(M.make('attn', cfg, 5)); for (const k of ['K0', 'K1', 'K2', 'Q0', 'Q1', 'Q2']) m.P[k].v.forEach((x, i, a) => { a[i] = x * 60; });
  const a = M.evaluate(m, seq), b = runSeq(m, seq); assert.ok(Number.isFinite(b.loss) && Math.abs(a.loss - b.loss) < 1e-8 * (1 + a.loss), `${a.loss} vs ${b.loss}`);
});

test('the ALiBi slope: a steep one makes the cache read its newest token, exactly as the tape does, in every window', () => {
  for (const window of [Infinity, 3, 5]) {
    const m = lively(M.make('attn', { ...cfg, window }, 6)); m.P.alibi.v[0] = 1.5;
    const a = M.evaluate(m, seq), b = runSeq(m, seq); assert.ok(Math.abs(a.loss - b.loss) < 1e-10, `${window}: ${a.loss} vs ${b.loss}`);
    m.P.alibi.v[0] = -20; const c = M.evaluate(m, seq); assert.ok(Math.abs(c.loss - b.loss) > 1e-4, 'the slope changes the answer');
  }
});

test('Float32 state tracks the Float64 kernel', () => {
  const m = lively(M.make('ttt', cfg, 2)), a = runSeq(m, seq), b = runSeq(m, seq, { f32: true });
  assert.ok(Math.abs(a.loss - b.loss) < 1e-4); assert.equal(b.bytes, (4 * 5 * 4 + 3 * 5) * 4); assert.equal(a.bytes, (4 * 5 * 4 + 3 * 5) * 8);
});

test('the gates, the inner loss and the step, as the token sets them', () => {
  const m = M.make('ttt', { ...cfg, S: 1, etaMax: 0.3, alphaMax: 0.1 }, 3);
  for (const g of ['eta', 'alpha', 'beta']) m.P['G_' + g + '0'].v.fill(0);
  m.P.g_eta.v[0] = 0.4; m.P.g_alpha.v[0] = -1; m.P.g_beta.v[0] = 0.7;
  const s = (x) => 1 / (1 + Math.exp(-x)), r = runner(m), M1 = Float64Array.from(m.P.W1.v), M2 = Float64Array.from(m.P.W2.v);
  r.step(4, false);
  assert.ok(Math.abs(r.eta - 0.3 * s(0.4)) < 1e-15 && Math.abs(r.alpha - 0.1 * s(-1)) < 1e-15 && Math.abs(r.beta - s(0.7)) < 1e-15);
  // the inner loss and the new fast weights by the tape: M ← (1−α)M − η∇ (momentum starts at 0)
  const x = T.leaf(m.P.E.v.slice(20, 25), 1, 5), un = (u) => T.div(u, T.sqrt(T.add(T.sum(T.mul(u, u)), T.fill(1e-6, 1, 1))));
  const k = un(T.matmul(x, T.leaf(m.P.K0.v, 5, 5))), v = T.matmul(x, T.leaf(m.P.V0.v, 5, 5)), W1 = T.leaf(M1, 5, 4, true), W2 = T.leaf(M2, 4, 5, true);
  const err = T.sub(T.matmul(T.tanh(T.matmul(k, W1)), W2), v), loss = T.sum(T.mul(err, err)), [g1, g2] = T.grad(loss, [W1, W2]);
  assert.ok(Math.abs(r.loss - loss.v[0]) < 1e-12);
  const f = r.fast(), eta = 0.3 * s(0.4), keep = 1 - 0.1 * s(-1);
  f.M1.forEach((y, i) => assert.ok(Math.abs(y - (keep * M1[i] - eta * g1.v[i])) < 1e-12, 'M1')); f.M2.forEach((y, i) => assert.ok(Math.abs(y - (keep * M2[i] - eta * g2.v[i])) < 1e-12, 'M2'));
  f.S1.forEach((y, i) => assert.ok(Math.abs(y + eta * g1.v[i]) < 1e-12, 'S1')); f.S2.forEach((y, i) => assert.ok(Math.abs(y + eta * g2.v[i]) < 1e-12, 'S2'));
  // (the momentum term over many steps is held by the exact tape-equality test above)
  // frozen: the fast weights never move; nothing is reported
  const z = runner(M.make('frozen', cfg, 3)), w0 = Float64Array.from(z.fast().M1); for (const t of ids) z.step(t, false);
  assert.deepEqual([...z.fast().M1], [...w0]); assert.equal(z.loss, 0); assert.equal(z.eta, 0); assert.equal(z.n, ids.length);
});

test('memory: the TTT state never grows; the KV-cache grows with every token until its window', () => {
  const t = runner(M.make('ttt', cfg, 1), { f32: true }), b0 = t.bytes();
  for (let i = 0; i < 500; i++) t.step(i % 9, false);
  assert.equal(t.bytes(), b0); assert.equal(b0, stateBytes(M.make('ttt', cfg, 1), 1e9)); assert.equal(t.cached(), 0);
  assert.equal(stateBytes(M.make('frozen', cfg, 1), 7), (2 * 5 * 4 + 3 * 5) * 4);
  const a = runner(M.make('attn', cfg, 1), { f32: true }), seen = [];
  for (let i = 1; i <= 70; i++) { a.step(i % 9, false); seen.push(a.bytes()); }
  // capacity doubles from 16: 16 slots for tokens 1-16, 32 for 17-32, 64 for 33-64, 128 after
  assert.equal(seen[15], (2 * 16 * 5 + 15) * 4); assert.equal(seen[16], (2 * 32 * 5 + 15) * 4); assert.equal(seen[63], (2 * 64 * 5 + 15) * 4); assert.equal(seen[64], (2 * 128 * 5 + 15) * 4);
  assert.equal(a.cached(), 70); assert.equal(stateBytes(M.make('attn', cfg, 1), 70), (2 * 5 * 70 + 15) * 4);
  const w = runner(M.make('attn', { ...cfg, window: 24 }, 1), { f32: true });
  for (let i = 1; i <= 100; i++) w.step(i % 9, false);
  assert.equal(w.cached(), 24); assert.equal(w.bytes(), (2 * 24 * 5 + 15) * 4); assert.equal(stateBytes(M.make('attn', { ...cfg, window: 24 }, 1), 100), (2 * 24 * 5 + 15) * 4);
  const w1 = runner(M.make('attn', { ...cfg, window: 1 }, 1)); for (let i = 0; i < 5; i++) w1.step(i, false); assert.equal(w1.cached(), 1);
});

test('the edges: no logits unless asked, a bad token is refused, argmax takes the first of a tie', () => {
  const r = runner(M.make('ttt', cfg, 1));
  assert.equal(r.step(2, false), null); assert.equal(r.step(9, true), null); assert.equal(r.step(-1, true), null); assert.equal(r.n, 1);
  assert.equal(r.step(8, true).length, 9); assert.equal(r.n, 2);
  assert.equal(top([1, 3, 3, 2]), 1); assert.equal(top([5]), 0); assert.equal(top([0, -1, 4]), 2); assert.equal(top([]), 0); assert.equal(top(''), null); assert.equal(top(Float32Array.of(2, 7, 7)), 1);
  assert.equal(runner(null), null); assert.equal(runSeq(M.make('ttt', cfg, 1), null), null);
  const one = runSeq(M.make('frozen', { V: 3, d: 2, h: 2, S: 1 }, 1), { ids: [0, 1], targets: [[0, 1], [1, 1]] }); assert.equal(one.n, 2); assert.ok(one.loss > 0);
});

test('a snapshot of what the layer learned restores it exactly: the export carries the reading', () => {
  const m = lively(M.make('ttt', cfg, 4)), a = runner(m, { f32: true });
  for (const t of ids.slice(0, 9)) a.step(t, false);
  const snap = a.snapshot(), b = runner(m, { f32: true, from: snap });
  assert.equal(snap.filled, 3); assert.equal(snap.hist.length, 15); assert.deepEqual([...snap.recent], [ids[8], ids[7], ids[6]]); assert.deepEqual([...snap.hist.subarray(0, 5)], [...Float32Array.from(m.P.E.v.subarray(ids[8] * 5, ids[8] * 5 + 5))]);
  assert.deepEqual([...snap.hist.subarray(10, 15)], [...Float32Array.from(m.P.E.v.subarray(ids[6] * 5, ids[6] * 5 + 5))]);
  for (const t of ids.slice(9)) assert.deepEqual([...b.step(t, true)], [...a.step(t, true)]);
  assert.notDeepEqual([...snap.M1], [...Float32Array.from(m.P.W1.v)], 'it learned something');
  const c = runner(m, { f32: true }); assert.notDeepEqual([...c.step(ids[9], true)], [...runner(m, { f32: true, from: snap }).step(ids[9], true)], 'and the reading matters');
  const short = runner(m, { f32: true }); short.step(1, false); assert.equal(short.snapshot().filled, 1); assert.deepEqual([...short.snapshot().recent], [1, -1, -1]);
  assert.deepEqual([...runner(m, { f32: true, from: snap }).snapshot().recent], [...snap.recent], 'the recent tokens carry over');
  const old = { ...snap }; delete old.recent; assert.deepEqual([...runner(m, { f32: true, from: old }).snapshot().recent], [-1, -1, -1]);
  assert.equal(runner(M.make('attn', cfg, 1)).snapshot, undefined);
});

