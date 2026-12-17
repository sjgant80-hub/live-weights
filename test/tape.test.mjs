import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/tape.mjs';
import { rng32 } from '../src/nn.mjs';

const R = rng32(7), rnd = (n, lo = -1, hi = 1) => Array.from({ length: n }, () => lo + (hi - lo) * R());
const L = (r, c, req = true, lo, hi) => T.leaf(rnd(r * c, lo, hi), r, c, req);
const close = (a, b, tol, what) => { assert.ok(Math.abs(a - b) <= tol * (1 + Math.abs(b)), `${what}: ${a} vs ${b}`); };
// numeric gradient of f (→ number) at every element of the leaves
function numeric(f, leaves) { const e = 1e-6; return leaves.map((x) => Array.from(x.v, (_, i) => { const o = x.v[i]; x.v[i] = o + e; const a = f(); x.v[i] = o - e; const b = f(); x.v[i] = o; return (a - b) / (2 * e); })); }
// check first AND second order: y = f(xs) scalar; g = ∇y; h = Σ g² · w (a fixed weight); ∇h by the tape vs by differences
function check(f, xs, tol = 1e-6) {
  const y = f(...xs), gs = T.grad(y, xs, { create: true });
  const num1 = numeric(() => f(...xs).v[0], xs);
  gs.forEach((g, k) => g.v.forEach((x, i) => close(x, num1[k][i], tol, `first order, input ${k}[${i}]`)));
  const w = gs.map((g) => T.leaf(rnd(g.v.length), g.r, g.c));
  const hOf = (gg) => { let s = null; gg.forEach((g, k) => { const t = T.sum(T.mul(T.mul(g, g), w[k])); s = s ? T.add(s, t) : t; }); return s; };
  const h2 = T.grad(hOf(gs), xs);
  const num2 = numeric(() => hOf(T.grad(f(...xs), xs, { create: false })).v[0], xs);
  h2.forEach((g, k) => g.v.forEach((x, i) => close(x, num2[k][i], 1e-4, `second order, input ${k}[${i}]`)));
}

test('every op: the gradient and the gradient of the gradient agree with finite differences', () => {
  const A = L(2, 3), B = L(2, 3), row = L(1, 3), col = L(2, 1), s = L(1, 1), P = L(2, 3, true, 0.5, 2);
  check((a, b) => T.sum(T.mul(T.add(a, b), T.mul(a, b))), [A, B]);
  check((a, r) => T.sum(T.mul(T.sub(a, r), T.sub(a, r))), [A, row]);
  check((r, a) => T.sum(T.mul(T.sub(r, a), T.mul(r, a))), [row, A]);
  check((a, c) => T.sum(T.mul(T.mul(a, c), T.add(a, c))), [A, col]);
  check((a, k) => T.sum(T.mul(T.mul(a, k), T.mul(a, a))), [A, s]);
  check((a, p) => T.sum(T.mul(T.div(a, p), a)), [A, P]);
  check((a, c) => T.sum(T.mul(T.div(c, T.add(T.mul(a, a), T.fill(1, 1, 1))), a)), [A, col]);
  check((a) => T.sum(T.mul(T.tanh(a), a)), [A]);
  check((a) => T.sum(T.mul(T.sigmoid(a), a)), [A]);
  check((a) => T.sum(T.mul(T.exp(a), a)), [A]);
  check((p) => T.sum(T.mul(T.log(p), p)), [P]);
  check((p) => T.sum(T.mul(T.sqrt(p), p)), [P]);
  check((a) => T.sum(T.mul(T.sumTo(T.mul(a, a), 1, 3), T.sumTo(a, 1, 3))), [A]);
  check((a) => T.sum(T.mul(T.sumTo(T.mul(a, a), 2, 1), T.sumTo(a, 2, 1))), [A]);
  check((r) => T.sum(T.mul(T.expand(r, 4, 3), T.expand(T.mul(r, r), 4, 3))), [row]);
  check((c) => T.sum(T.mul(T.expand(c, 2, 5), T.expand(T.mul(c, c), 2, 5))), [col]);
});

test('matmul: all four transposition cases, both orders of derivative', () => {
  const A = L(2, 3), B = L(3, 4), At = L(3, 2), Bt = L(4, 3);
  const sq = (x) => T.sum(T.mul(T.tanh(x), x));
  check((a, b) => sq(T.matmul(a, b)), [A, B]);
  check((a, b) => sq(T.matmul(a, b, true, false)), [At, B]);
  check((a, b) => sq(T.matmul(a, b, false, true)), [A, Bt]);
  check((a, b) => sq(T.matmul(a, b, true, true)), [At, Bt]);
  const C = T.matmul(T.leaf([1, 2, 3, 4, 5, 6], 2, 3), T.leaf([1, 0, 2, 1, 0, 3], 3, 2));
  assert.deepEqual([...C.v], [1 + 4, 2 + 9, 4 + 10, 5 + 18]); assert.equal(C.r, 2); assert.equal(C.c, 2);
});

test('rows, scatter, stack, slice and pad move values exactly, and differentiate twice', () => {
  const E = L(5, 3), G = L(3, 3), X = L(4, 2);
  const r = T.rows(E, [4, 0, 4]);
  assert.deepEqual([...r.v], [...E.v.slice(12, 15), ...E.v.slice(0, 3), ...E.v.slice(12, 15)]);
  check((e) => T.sum(T.mul(T.rows(e, [4, 0, 4]), T.rows(e, [1, 4, 2]))), [E]);
  check((g) => T.sum(T.mul(T.scatter(g, [2, 0, 2], 4), T.scatter(T.mul(g, g), [1, 0, 2], 4))), [G]);
  const sc = T.scatter(T.leaf([1, 2, 3, 4], 2, 2), [1, 1], 3);
  assert.deepEqual([...sc.v], [0, 0, 4, 6, 0, 0]);
  const a = L(1, 2), b = L(2, 2), st = T.stack([a, b]);
  assert.deepEqual([...st.v], [...a.v, ...b.v]); assert.equal(st.r, 3);
  check((p, q) => T.sum(T.mul(T.stack([p, q, p]), T.stack([q, p, p]))), [a, L(1, 2)]);
  check((p, q) => T.sum(T.mul(T.tanh(T.stack([p, q])), T.stack([q, p]))), [L(1, 2), b]);
  assert.deepEqual([...T.sliceRows(X, 1, 2).v], [...X.v.slice(2, 6)]);
  check((x) => T.sum(T.mul(T.sliceRows(x, 1, 2), T.sliceRows(T.mul(x, x), 2, 2))), [X]);
  assert.deepEqual([...T.padRows(T.leaf([7, 8], 1, 2), 2, 3).v], [0, 0, 0, 0, 7, 8]);
  check((g) => T.sum(T.mul(T.padRows(g, 1, 4), T.padRows(T.mul(g, g), 0, 4))), [L(2, 2)]);
  assert.equal(T.sliceRows(X, 3, 2), null); assert.equal(T.sliceRows(X, -1, 1), null); assert.ok(T.sliceRows(X, 3, 1));
  assert.equal(T.rows(E, [5]), null); assert.equal(T.rows(E, [-1]), null); assert.ok(T.rows(E, [0]));
  assert.equal(T.stack([L(1, 2), L(1, 3)]), null);
  // the stack keeps its own list: changing the caller's array afterwards (a KV-cache sliding on) changes nothing
  const list = [a, b], sk = T.stack(list), before = T.grad(T.sum(T.mul(sk, sk)), [a])[0].v.slice(); list.shift(); list.push(L(1, 2));
  assert.deepEqual([...T.grad(T.sum(T.mul(sk, sk)), [a])[0].v], [...before]);
});

test('forward values are exact', () => {
  const a = T.leaf([1, -2, 3, 0.5], 2, 2), b = T.leaf([2, 4, -1, 2], 2, 2), row = T.leaf([10, 20], 1, 2), col = T.leaf([1, 2], 2, 1);
  assert.deepEqual([...T.add(a, b).v], [3, 2, 2, 2.5]); assert.deepEqual([...T.sub(a, b).v], [-1, -6, 4, -1.5]);
  assert.deepEqual([...T.mul(a, b).v], [2, -8, -3, 1]); assert.deepEqual([...T.div(a, b).v], [0.5, -0.5, -3, 0.25]);
  assert.deepEqual([...T.add(a, row).v], [11, 18, 13, 20.5]); assert.deepEqual([...T.sub(row, a).v], [9, 22, 7, 19.5]);
  assert.deepEqual([...T.mul(a, col).v], [1, -2, 6, 1]); assert.deepEqual([...T.div(col, a).v], [1, -0.5, 2 / 3, 4]);
  assert.deepEqual([...T.sumTo(a, 1, 2).v], [4, -1.5]); assert.deepEqual([...T.sumTo(a, 2, 1).v], [-1, 3.5]); assert.deepEqual([...T.sum(a).v], [2.5]);
  assert.deepEqual([...T.expand(col, 2, 3).v], [1, 1, 1, 2, 2, 2]); assert.deepEqual([...T.expand(row, 2, 2).v], [10, 20, 10, 20]);
  assert.equal(T.tanh(a).v[1], Math.tanh(-2)); assert.equal(T.sigmoid(a).v[2], 1 / (1 + Math.exp(-3))); assert.equal(T.exp(a).v[3], Math.exp(0.5));
  assert.equal(T.log(b).v[1], Math.log(4)); assert.equal(T.sqrt(b).v[1], 2); assert.deepEqual([...T.fill(3, 1, 2).v], [3, 3]);
  // shapes that do not broadcast are refused
  assert.equal(T.add(a, T.leaf([1, 2, 3], 1, 3)), null); assert.equal(T.matmul(a, T.leaf([1, 2, 3], 3, 1)), null);
  assert.equal(T.sumTo(a, 3, 1), null); assert.equal(T.expand(T.leaf([1, 2, 3], 1, 3), 2, 2), null);
  assert.equal(T.expand(T.leaf([1, 2, 3, 4, 5, 6], 3, 2), 1, 2), null, 'expand never shrinks'); assert.equal(T.expand(T.leaf([1, 2, 3, 4, 5, 6], 2, 3), 2, 1), null);
  assert.deepEqual([...T.sumTo(T.leaf([1, 2, 3, 4, 5, 6], 3, 2), 1, 2).v], [9, 12]); assert.deepEqual([...T.sumTo(T.leaf([1, 2, 3, 4, 5, 6], 3, 2), 3, 1).v], [3, 7, 11]); assert.equal(T.leaf([1, 2], 1, 3), null);
});

test('grad walks only between y and the inputs, stops at them, and creates a graph only when asked', () => {
  const x = L(1, 3), W = L(3, 3);
  const h = T.tanh(T.matmul(x, W)), W2 = T.add(W, T.mul(h, T.fill(0.1, 1, 1)));   // W2 depends on W and on x
  const y = T.sum(T.mul(T.matmul(x, W2), T.matmul(x, W2)));
  // stopping at W2: the gradient wrt W2 alone, and nothing flows past it into W
  const [g2] = T.grad(y, [W2]), xv = [...x.v], out = T.matmul(x, W2).v;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) close(g2.v[i * 3 + j], 2 * xv[i] * out[j], 1e-12, 'dy/dW2');
  const [gW, gx] = T.grad(y, [W, x]);
  const num = numeric(() => { const hh = T.tanh(T.matmul(x, W)), ww = T.add(W, T.mul(hh, T.fill(0.1, 1, 1))); return T.sum(T.mul(T.matmul(x, ww), T.matmul(x, ww))).v[0]; }, [W, x]);
  gW.v.forEach((v, i) => close(v, num[0][i], 1e-6, 'through both paths, W')); gx.v.forEach((v, i) => close(v, num[1][i], 1e-6, 'through both paths, x'));
  assert.equal(T.grad(y, [W])[0].req, false, 'no create: a constant');
  assert.equal(T.grad(y, [W], { create: true })[0].req, true, 'create: on the tape');
  // an input y does not depend on gets a zero gradient of its own shape
  const z = T.grad(y, [L(2, 2)])[0]; assert.deepEqual([...z.v], [0, 0, 0, 0]);
  assert.equal(T.grad(T.matmul(x, W), [W]), null, 'y must be a scalar');
  assert.equal(T.grad(T.mul(T.leaf([1, 2, 3, 4], 2, 2, true), T.fill(1, 1, 1)), [W]), null, 'a 2×2 is not a scalar');
  // an input reached only THROUGH another input gets nothing: the walk stops at the first
  const [gW2b, gWb] = T.grad(y, [W2, W]); assert.deepEqual([...gW2b.v], [...g2.v]); assert.ok(gWb.v.every((q) => q === 0));
  const [gWc, gW2c] = T.grad(y, [W, W2], { create: true }); assert.ok(gWc.v.every((q) => q === 0)); assert.deepEqual([...gW2c.v], [...g2.v]);
  // and when y also reaches W directly, W gets only the direct path (through W2 is W2's own)
  const y2 = T.add(y, T.sum(T.mul(T.matmul(x, W), T.fill(3, 1, 1)))), [, gWd] = T.grad(y2, [W2, W]), [, gWe] = T.grad(y2, [W2, W], { create: true });
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { close(gWd.v[i * 3 + j], 3 * xv[i], 1e-12, 'direct path only'); close(gWe.v[i * 3 + j], 3 * xv[i], 1e-12, 'direct path only, create'); }
  // with recording off nothing is kept
  const c = T.noGrad(() => T.mul(x, x)); assert.equal(c.req, false); assert.equal(c.p.length, 0);
  assert.equal(T.mul(x, x).req, true); assert.equal(T.mul(x, x).p.length, 2);
  assert.equal(T.noGrad(() => { throw new Error('x'); }), null); assert.equal(T.mul(x, x).req, true, 'recording is restored after a throw');
  assert.equal(T.add(T.leaf([1], 1, 1), T.leaf([2], 1, 1)).req, false, 'constants make constants');
});

test('a gradient step inside a forward pass, differentiated through (the shape of a TTT step)', () => {
  const k = L(1, 3), v = L(1, 3), M = L(3, 3), eta = L(1, 1, true, 0.1, 0.3);
  const f = (k, v, M, eta) => {
    const err = T.sub(T.tanh(T.matmul(k, M)), v), [g] = T.grad(T.sum(T.mul(err, err)), [M], { create: true });
    const M1 = T.sub(M, T.mul(eta, g)), o = T.sub(T.tanh(T.matmul(k, M1)), v);
    return T.sum(T.mul(o, o));
  };
  check(f, [k, v, M, eta], 1e-5);
});
