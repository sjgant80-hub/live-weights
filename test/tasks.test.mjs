import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as K from '../src/tasks.mjs';

const { NF, NK, NV } = K.NEEDLE;
test('needle: filler, the pairs where it says, then "? key", and the one target is that key\'s value', () => {
  assert.equal(K.NEEDLE_V, NF + NK + NV + 1);
  for (let seed = 1; seed <= 60; seed++) {
    const L = 20 + (seed % 40), pairs = 1 + (seed % 3), s = K.needle(seed, L, { pairs });
    assert.equal(s.ids.length, L + 2);
    assert.equal(s.ids[L], NF + NK + NV, 'the query marker'); assert.equal(s.ids[L + 1], NF + s.key);
    assert.deepEqual(s.targets, [[L + 1, NF + NK + s.value]]);
    assert.equal(s.ids[s.at], NF + s.key); assert.equal(s.ids[s.at + 1], NF + NK + s.value);
    assert.ok(s.at >= 0 && s.at + 1 < L);
    const keys = s.ids.slice(0, L).filter((t) => t >= NF && t < NF + NK), vals = s.ids.slice(0, L).filter((t) => t >= NF + NK);
    assert.equal(keys.length, pairs); assert.equal(vals.length, pairs); assert.equal(new Set(keys).size, pairs, 'distinct keys');
    keys.forEach((k) => { const i = s.ids.indexOf(k); assert.ok(s.ids[i + 1] >= NF + NK && s.ids[i + 1] < NF + NK + NV, 'every key is followed by a value'); });
    assert.ok(s.ids.slice(0, L).every((t) => t >= 0 && t < NF + NK + NV));
    assert.ok(s.key >= 0 && s.key < NK && s.value >= 0 && s.value < NV);
  }
  const seen = new Set(); for (let seed = 1; seed < 400; seed++) { const s = K.needle(seed, 12); seen.add(s.at); seen.add(s.ids[0]); }
  assert.ok(seen.has(0) && seen.has(10), 'pairs can sit at either end');
  for (let i = 0; i < NF; i++) assert.ok(seen.has(i), 'every filler word appears');
  const vs = new Set(), ks = new Set(); for (let seed = 1; seed < 400; seed++) { const s = K.needle(seed, 12); vs.add(s.value); ks.add(s.key); }
  assert.equal(vs.size, NV); assert.equal(ks.size, NK);
  const multi = new Set(); for (let seed = 1; seed < 200; seed++) multi.add(K.needle(seed, 40, { pairs: 3 }).key); assert.ok(multi.size > 8, 'any of the pairs is asked');
  assert.deepEqual(K.needle(5, 30), K.needle(5, 30), 'a seed is a stream');
  assert.notDeepEqual(K.needle(5, 30).ids, K.needle(6, 30).ids);
});
test('needle at a depth: the asked pair sits at that fraction of the haystack', () => {
  for (const [L, depth, at] of [[100, 0, 0], [100, 0.5, 49], [100, 1, 98], [1000, 0.25, 249]]) {
    const s = K.needle(3, L, { depth }); assert.equal(s.at, at); assert.equal(s.ids[at], NF + s.key);
  }
  const s = K.needle(4, 50, { depth: 0.5, pairs: 3 }); assert.equal(s.at, 24); assert.equal(K.needle(3, 100, { depth: 1.5 }).at, 98, 'a depth past the end is the end');
  assert.equal(K.needle(1, 5), null); assert.ok(K.needle(1, 6)); assert.equal(K.needle(1, 13, { pairs: 3 }), null); assert.ok(K.needle(1, 14, { pairs: 3 }));
});
test('rules: pairs a, R(a); every answer changes at the shift; targets are the b after each a', () => {
  const n = K.RULES.NA; assert.equal(K.RULES_V, 2 * n);
  for (let seed = 1; seed <= 40; seed++) {
    const s = K.rules(seed, 30, 10);
    assert.equal(s.ids.length, 60); assert.equal(s.targets.length, 30); assert.equal(s.shiftAt, 10);
    assert.deepEqual([...s.r1].sort(), [...Array(n).keys()]); assert.deepEqual([...s.r2].sort(), [...Array(n).keys()]);
    for (let a = 0; a < n; a++) assert.notEqual(s.r1[a], s.r2[a]);
    s.targets.forEach(([pos, tok], i) => { const a = s.ids[pos]; assert.equal(pos, 2 * i); assert.ok(a >= 0 && a < n); assert.equal(tok, s.ids[pos + 1]); assert.equal(tok, n + (i < 10 ? s.r1 : s.r2)[a]); });
  }
  const as = new Set(); K.rules(2, 200, 0).ids.forEach((t, i) => { if (i % 2 === 0) as.add(t); }); assert.equal(as.size, n);
  assert.equal(K.rules(1, 0, 0), null); assert.equal(K.rules(1, 5, 6), null); assert.equal(K.rules(1, 5, -1), null); assert.ok(K.rules(1, 5, 5)); assert.ok(K.rules(1, 1, 0));
  assert.deepEqual(K.rules(1, 4, 4).targets.map(([, t]) => t), K.rules(1, 4, 4).ids.filter((_, i) => i % 2 === 1));
});
test('text: printable ASCII and newline round-trip; anything else is one symbol', () => {
  assert.equal(K.TEXT_V, 97);
  const s = 'Hello, world!\n~ {x}';
  assert.equal(K.decode(K.encode(s)), s);
  assert.deepEqual(K.encode(' ~\n'), [0, 94, 95]); assert.deepEqual(K.encode('é\t'), [96, 96]); assert.equal(K.decode([96, 95, 33]), '·\nA');
  assert.equal(K.decode([97]), '·'); assert.equal(K.decode([-1]), '·');
  const ids = K.encode('abcdefg'), w = K.textSeq(ids, 2, 3);
  assert.deepEqual(w.ids, ids.slice(2, 5)); assert.deepEqual(w.targets, [[0, ids[3]], [1, ids[4]], [2, ids[5]]]);
  assert.ok(K.textSeq(ids, 3, 3)); assert.equal(K.textSeq(ids, 4, 3), null); assert.equal(K.textSeq(ids, -1, 3), null);
});

test('golden streams: a seed draws exactly this stream, so a sealed run can be re-made token for token', () => {
  assert.deepEqual(K.needle(5, 30, { pairs: 2 }), { ids: [22, 24, 7, 19, 2, 18, 23, 14, 28, 7, 24, 45, 52, 0, 14, 9, 28, 9, 24, 23, 8, 0, 25, 6, 8, 3, 15, 31, 37, 54, 64, 45], targets: [[31, 52]], key: 13, value: 4, at: 11 });
  assert.deepEqual(K.needle(9, 20, { depth: 0.5, pairs: 2 }), { ids: [6, 27, 4, 26, 23, 22, 8, 29, 4, 45, 51, 18, 9, 30, 9, 23, 39, 58, 17, 28, 64, 45], targets: [[21, 51]], key: 13, value: 3, at: 9 });
  assert.deepEqual(K.rules(3, 6, 2), { ids: [6, 8, 7, 13, 2, 10, 5, 11, 2, 10, 5, 11], targets: [[0, 8], [2, 13], [4, 10], [6, 11], [8, 10], [10, 11]], shiftAt: 2, r1: [7, 4, 1, 3, 6, 2, 0, 5], r2: [6, 5, 2, 4, 0, 3, 7, 1] });
  // packed haystacks, where where a pair may go is decided by the pairs already placed
  assert.deepEqual(Array.from({ length: 12 }, (_, i) => K.needle(i + 1, 14, { pairs: 3 }).ids.join(',')), ["35,52,16,31,30,34,51,23,13,39,48,15,4,12,64,34", "42,50,9,17,41,62,15,11,25,3,25,6,34,48,64,41", "23,1,14,46,56,15,37,48,44,61,6,2,22,15,64,37", "29,10,7,2,7,16,40,63,19,43,55,11,38,53,64,38", "46,52,7,39,60,18,23,14,28,36,51,23,21,0,64,39", "16,0,44,52,17,2,39,63,31,6,29,12,42,63,64,42", "0,1,31,37,62,12,35,51,17,23,8,4,36,51,64,35", "5,34,60,22,18,43,48,47,60,1,16,2,18,7,64,47", "6,27,42,48,36,58,8,29,4,20,22,43,53,30,64,42", "16,29,46,56,14,36,55,2,1,31,39,59,12,12,64,39", "16,34,60,18,27,42,60,16,19,14,36,53,13,21,64,34", "9,40,52,42,48,0,22,20,17,23,43,54,10,16,64,43"]);
  assert.ok(K.textSeq(K.encode('abcd'), 0, 3), 'a window may start at the first character');
  assert.equal(K.decode([94, 95, 0, 96, 1e9, 2.5]), '~\n ··· '.slice(0, 3) + '···');
});

