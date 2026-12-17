import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gemm, adamStep, lrAt, rng32, randn } from '../src/nn.mjs';

const naive = (A, B, M, K, N, tA, tB) => { const C = []; for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) { let s = 0; for (let k = 0; k < K; k++) s += (tA ? A[k * M + i] : A[i * K + k]) * (tB ? B[j * K + k] : B[k * N + j]); C.push(s); } return C; };
test('gemm: every transposition case equals the textbook product, and keeps the array type', () => {
  const r = rng32(3), A = Float64Array.from({ length: 12 }, () => r() - 0.5), B = Float64Array.from({ length: 20 }, () => r() - 0.5);
  for (const [tA, tB] of [[false, false], [true, false], [false, true], [true, true]]) {
    const C = gemm(A, B, 3, 4, 5, tA, tB), want = naive(A, B, 3, 4, 5, tA, tB);
    assert.equal(C.length, 15); C.forEach((x, i) => assert.ok(Math.abs(x - want[i]) < 1e-12, `${tA}${tB} ${i}`));
  }
  assert.ok(gemm(Float32Array.from(A), Float32Array.from(B), 3, 4, 5) instanceof Float32Array);
  assert.ok(gemm(A, B, 3, 4, 5) instanceof Float64Array);
  assert.deepEqual([...gemm(Float64Array.from([1, 2, 3, 4]), Float64Array.from([5, 6, 7, 8]), 2, 2, 2)], [19, 22, 43, 50]);
  assert.deepEqual([...gemm(Float64Array.from([0, 2, 0, 4]), Float64Array.from([5, 6, 7, 8]), 2, 2, 2)], [14, 16, 28, 32]);
});

test('AdamW: the textbook update, bias-corrected, with decay and global-norm clipping', () => {
  const p = { w: Float64Array.from([1, -2]), g: Float64Array.from([0.3, -0.4]), decay: true }, q = { w: Float64Array.from([0.5]), g: Float64Array.from([0]), decay: false };
  const o = { lr: 0.1, b1: 0.9, b2: 0.99, eps: 1e-8, wd: 0.5, clip: 0 };
  const n = adamStep([p, q], 1, o);
  assert.ok(Math.abs(n - 0.5) < 1e-12, 'returns the norm');
  // step 1: m̂ = g, v̂ = g², update = lr·g/|g| = ±lr; decay first: w −= lr·wd·w
  assert.ok(Math.abs(p.w[0] - (1 - 0.1 * 0.5 * 1 - 0.1 * 0.3 / (0.3 + 1e-8))) < 1e-9);
  assert.ok(Math.abs(p.w[1] - (-2 + 0.1 * 0.5 * 2 + 0.1 * 0.4 / (0.4 + 1e-8))) < 1e-9);
  assert.equal(q.w[0], 0.5, 'no decay and no gradient: unchanged');
  // step 2 by hand
  p.g = Float64Array.from([0.1, 0.2]); const w0 = p.w[0], m = 0.9 * 0.1 * 0.3 + 0.1 * 0.1, v = 0.99 * 0.01 * 0.09 + 0.01 * 0.01;
  adamStep([p], 2, o);
  const want = w0 - 0.1 * 0.5 * w0 - 0.1 * (m / (1 - 0.81)) / (Math.sqrt(v / (1 - 0.9801)) + 1e-8);
  assert.ok(Math.abs(p.w[0] - want) < 1e-9, `${p.w[0]} vs ${want}`);
  // clipping: a gradient of norm 5 with clip 1 is scaled to norm 1 (seen in the first moment)
  const c = { w: Float64Array.from([0, 0]), g: Float64Array.from([3, 4]), decay: false };
  assert.equal(adamStep([c], 1, { clip: 1, b1: 0.5, lr: 0 }), 5);
  assert.ok(Math.abs(c.m[0] - 0.5 * 0.6) < 1e-12 && Math.abs(c.m[1] - 0.5 * 0.8) < 1e-12);
  const d = { w: Float64Array.from([0]), g: Float64Array.from([0.5]), decay: false };
  adamStep([d], 1, { clip: 1, b1: 0.5, lr: 0 }); assert.equal(d.m[0], 0.25, 'under the clip: untouched');
  const f = { w: Float64Array.from([0, 0]), g: Float64Array.from([3, 4]), decay: false };
  assert.equal(adamStep([f], 1, { clip: 4, b1: 0.5, lr: 0 }), 5); assert.ok(Math.abs(f.m[0] - 0.5 * 3 * 0.8) < 1e-12, 'norm 5 clipped to 4: scaled by 0.8');
  const z0 = { w: Float64Array.from([0]), g: Float64Array.from([0]), decay: false }; adamStep([z0], 1, { clip: 1 }); assert.equal(z0.w[0], 0, 'a zero gradient moves nothing');
  const e = { w: Float64Array.from([1]), g: Float64Array.from([1]), decay: true };
  adamStep([e], 1, { lr: 0.1 }); assert.ok(Math.abs(e.w[0] - 0.9) < 1e-6, 'the default decay is 0');
});

test('lrAt: warm-up, then a cosine down to 5%', () => {
  assert.equal(lrAt(0, 100, 1, 10), 0.1); assert.equal(lrAt(9, 100, 1, 10), 1);
  assert.equal(lrAt(10, 100, 1, 10), 1); assert.ok(Math.abs(lrAt(100, 100, 1, 10) - 0.05) < 1e-12);
  assert.ok(Math.abs(lrAt(55, 100, 2, 10) - 2 * (0.05 + 0.95 * 0.5)) < 1e-12);
  assert.equal(lrAt(5, 0, 1), 0); assert.equal(lrAt(5, 10, 0), 0); assert.equal(lrAt(5, 10, -1), 0); assert.equal(lrAt(5, -1, 1), 0);
  assert.ok(Math.abs(lrAt(60, 50, 1, 10) - 0.05) < 1e-12, 'past the end it stays at the floor');
  assert.equal(lrAt(10, 11, 1, 10), 1); assert.ok(lrAt(11, 11, 1, 10) < 0.06);
});

test('rng32 is the mulberry32 stream; randn is a unit normal', () => {
  const r = rng32(1), first = [r(), r(), r()];
  assert.deepEqual(first.map((x) => Math.round(x * 1e9)), [627073941, 2735721, 527447040]);
  const a = rng32(42), b = rng32(42); for (let i = 0; i < 5; i++) assert.equal(a(), b());
  const g = rng32(9); let s = 0, s2 = 0; const n = 20000; for (let i = 0; i < n; i++) { const x = randn(g); s += x; s2 += x * x; }
  assert.ok(Math.abs(s / n) < 0.03 && Math.abs(s2 / n - 1) < 0.04, `${s / n} ${s2 / n}`);
  let u = 0; const z = () => (u++ < 1 ? 0 : 0.25); assert.ok(Math.abs(randn(z) - Math.sqrt(-2 * Math.log(0.25)) * Math.cos(Math.PI / 2)) < 1e-12, 'a zero draw is skipped');
  for (let i = 0; i < 1000; i++) { const x = rng32(i)(); assert.ok(x >= 0 && x < 1); }
  assert.equal(gemm(null, null, 1, 1, 1), null); assert.equal(adamStep(null, 1, {}), null); assert.equal(rng32(10n), null); assert.equal(randn(null), null);
});
