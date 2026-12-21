import { test } from 'node:test';
import assert from 'node:assert/strict';
import K from '../src/claims.mjs';

// a run that passes every claim, each number placed so the tests below can push one bar at a time
export function good() {
  const pre = Array(10).fill(1), post = [0.1, 0.4, 0.8, 0.85, 0.9, 1, 1, 1, 1, 1];
  return {
    v: 'live-weights-run/1',
    memory: { rows: [{ tokens: 1e3, ttt: 16640, kv: 262400 }, { tokens: 1e4, ttt: 16640, kv: 2621696 }, { tokens: 1e6, ttt: 16640, kv: 268435712 }] },
    needle: { params: { ttt: 100, attn: 101 }, dModel: 32, window: 64, chance: 1 / 16,
      lengths: [{ L: 256, n: 10, ttt: 10, kvEqual: 5, kvFull: 10, frozen: 1 }, { L: 1024, n: 10, ttt: 9, kvEqual: 1, kvFull: 10, frozen: 0 }, { L: 4096, n: 10, ttt: 6, kvEqual: 2, kvFull: 9, frozen: 1 }, { L: 16384, n: 10, ttt: 5, kvEqual: 0, kvFull: null, frozen: 1 }, { L: 32768, n: 10, ttt: 5, kvEqual: 0, kvFull: null, frozen: 1 }, { L: 262144, n: 10, ttt: 8, kvEqual: 0, kvFull: null, frozen: null }, { L: 524288, n: 10, ttt: 5, kvEqual: 0, kvFull: null, frozen: null }, { L: 1048576, n: 4, ttt: 1, kvEqual: 0, kvFull: null, frozen: null }],
      depths: [{ depth: 0, n: 10, ttt: 9, kvEqual: 0 }, { depth: 1, n: 10, ttt: 10, kvEqual: 10 }] },
    ablation: { L: 262144, n: 10, arms: [{ label: 'round 3\'s weights', right: 5 }, { label: 'round 3\'s training continued', right: 7 }], trained: 'the far training' },
    rules: { pairs: 20, shiftAt: 10, n: 50, chance: 0.125, window: 64, curve: { ttt: [...pre, ...post], frozen: Array(20).fill(0.125), kvEqual: [...pre, ...Array(5).fill(0.2), ...Array(5).fill(0.6)], attn: Array(20).fill(0.7) } },
    text: { chars: 20000, bitsPerChar: { ttt: 2.1, frozen: 2.4 } },
    trace: { n: 50, L: 200, filler: 0.002, key: 0.004, value: 0.03 },
    gate: { total: 30, killed: 30, survived: 0, ignored: 0, clean: true, files: { 'src/tape.mjs': { total: 20, killed: 20, survived: 0, clean: true }, 'src/ttt.mjs': { total: 10, killed: 10, survived: 0, clean: true } } },
  };
}
const v = (run) => K.verdicts(run).map((x) => x.pass);
const one = (run, i) => K.verdicts(run)[i];

test('no run, or not a run: every claim pending, no receipts, nothing thrown', () => {
  for (const bad of [null, undefined, 7, 'x', {}, [], { v: 'other' }, { v: 'live-weights-run/2' }]) {
    assert.deepEqual(v(bad), [null, null, null, null, null, null, null]); assert.deepEqual(K.receipts(bad), []); assert.deepEqual(K.measured(bad), []);
    assert.equal(K.verdicts(bad)[0].result, 'the run has not been made'); assert.match(K.tables(bad), /has not been made/); assert.equal(K.trace(bad), 'The trace is made with the sealed run.');
  }
  assert.deepEqual(K.verdicts(null).map((x) => [x.id, x.name, x.bar]), K.CLAIMS.map((c) => [c.id, c.name, c.bar]));
  const hostile = { v: 'live-weights-run/1', needle: { params: new Proxy({}, { get() { throw new Error('x'); } }) } };
  assert.deepEqual(K.verdicts(hostile)[1], { id: 'T2', name: K.CLAIMS[1].name, bar: K.CLAIMS[1].bar, pass: false, result: 'the run is malformed' });
  assert.equal(v({ v: 'live-weights-run/1' }).filter((x) => x === false).length, 7, 'an empty run fails every claim');
});

test('the good run passes all seven, with the numbers in words', () => {
  assert.deepEqual(v(good()), [true, true, true, true, true, true, true]);
  assert.equal(one(good(), 0).result, 'TTT 16.3 KB at every length; KV-cache 256.3 KB → 256.0 MB (1023×)');
  assert.equal(one(good(), 1).result, '1024 tokens: TTT 90.0% vs KV-cache 10.0% · 4096 tokens: TTT 60.0% vs KV-cache 20.0% · parameters 100 vs 101');
  assert.equal(one(good(), 2).result, 'pre-shift 100.0%; back to 80.0% 2 pairs after the shift; smallest lead over frozen from there: 0.68');
  assert.equal(one(good(), 3).result, '30 of 30 mutants killed, 0 survived');
  assert.equal(one(good(), 4).result, '16384 tokens: TTT 50.0% vs KV-cache 0.0% · parameters 100 vs 101');
  assert.equal(one(good(), 5).result, '32768 tokens: TTT 50.0% vs KV-cache 0.0% · parameters 100 vs 101');
  assert.equal(one(good(), 4).bar.slice(0, 33), 'at haystacks of 16,384 tokens, wi');
});

test('T1: the TTT state must not move, and the KV-cache must grow at least 500×', () => {
  let r = good(); r.memory.rows[1].ttt = 16644; assert.equal(one(r, 0).pass, false);
  r = good(); r.memory.rows[2].kv = 500 * 262400; assert.equal(one(r, 0).pass, true, 'exactly 500× passes');
  r = good(); r.memory.rows[2].kv = 500 * 262400 - 1; assert.equal(one(r, 0).pass, false);
  r = good(); r.memory.rows.pop(); assert.deepEqual([one(r, 0).pass, one(r, 0).result], [false, 'the memory rows at 1,000 and 1,000,000 tokens are missing']);
  r = good(); r.memory.rows.shift(); assert.equal(one(r, 0).pass, false);
  r = good(); r.memory.rows[2].kv = 1024 * 1024 * 3; assert.match(one(r, 0).result, /3\.0 MB/);
});

test('T2: at both lengths, at least 50% and at least 3× the equal-memory KV-cache, with the baseline at least as large', () => {
  let r = good(); r.needle.lengths[2].ttt = 5; r.needle.lengths[2].kvEqual = 0; assert.equal(one(r, 1).pass, true, 'exactly 50% passes');
  r.needle.lengths[2].ttt = 4; assert.equal(one(r, 1).pass, false);
  r = good(); r.needle.lengths[2].kvEqual = 2; r.needle.lengths[2].ttt = 6; assert.equal(one(r, 1).pass, true, 'exactly 3× passes');
  r.needle.lengths[2].kvEqual = 3; r.needle.lengths[2].ttt = 8; assert.equal(one(r, 1).pass, false);
  r = good(); r.needle.lengths[1].ttt = 2; assert.equal(one(r, 1).pass, false, 'the 1,024 row counts too');
  r = good(); r.needle.params.attn = 99; assert.equal(one(r, 1).pass, false);
  r = good(); r.needle.params.attn = 100; assert.equal(one(r, 1).pass, true, 'as many parameters is enough');
  r = good(); delete r.needle.params; assert.equal(one(r, 1).pass, false); assert.doesNotMatch(one(r, 1).result, /parameters/);
  r = good(); r.needle.lengths.splice(1, 1); assert.deepEqual([one(r, 1).pass, one(r, 1).result.startsWith('1024: no row')], [false, true]);
  r = good(); r.needle.lengths[2].n = 0; assert.equal(one(r, 1).pass, false);
  r = good(); r.needle.lengths[2].ttt = 'x'; assert.equal(one(r, 1).pass, false);
  r = good(); r.needle.lengths[2].kvEqual = null; assert.equal(one(r, 1).pass, false);
});

test('T3: back to 80% within 12 pairs, then ahead of frozen by 0.3 at every pair', () => {
  const at = (post) => { const r = good(); r.rules.curve.ttt = [...Array(10).fill(1), ...post]; return r; };
  // 80% of 1.0 is the level; it must hold for 5 pairs running
  assert.equal(one(at([0.1, 0.8, 0.8, 0.8, 0.8, 0.8, 1, 1, 1, 1]), 2).result.includes('back to 80.0% 1 pairs'), true);
  assert.equal(one(at([0.8, 0.8, 0.8, 0.8, 0.1, 0.8, 0.8, 0.8, 0.8, 0.8]), 2).result.includes('5 pairs'), true, 'a dip restarts the run of 5');
  assert.equal(one(at([0.1, 0.1, 0.1, 0.1, 0.1, 0.8, 0.8, 0.8, 0.8, 0.79]), 2).pass, false, 'never 5 running');
  assert.match(one(at(Array(10).fill(0.1)), 2).result, /^never back to 80\.0% after the shift \(pre-shift 100\.0%\)$/);
  const long = (k) => { const r = good(); r.rules.curve.ttt = [...Array(10).fill(1), ...Array(k).fill(0.1), ...Array(8).fill(1)]; r.rules.curve.frozen = Array(r.rules.curve.ttt.length).fill(0.1); return r; };
  assert.equal(one(long(12), 2).pass, true); assert.equal(one(long(13), 2).pass, false);
  const gap = (g) => { const r = good(); r.rules.curve.frozen = Array(20).fill(0.125); r.rules.curve.frozen[19] = g; return r; };
  assert.equal(one(gap(0.7), 2).pass, true); assert.equal(one(gap(0.71), 2).pass, false);
  let r = good(); r.rules.curve.frozen.pop(); assert.deepEqual([one(r, 2).pass, one(r, 2).result], [false, 'the rule curves are missing']);
  const missing = (r) => assert.deepEqual([one(r, 2).pass, one(r, 2).result], [false, 'the rule curves are missing']);
  r = good(); r.rules.shiftAt = 9; missing(r);
  r = good(); delete r.rules.curve.ttt; missing(r);
  r = good(); r.rules.curve.frozen = 'x'; missing(r);
  const exact = good(); exact.rules.curve.ttt[19] = 0.5; exact.rules.curve.frozen[19] = 0.2; assert.equal(one(exact, 2).pass, true, 'a lead of exactly 0.3 passes');
  r = good(); r.rules.shiftAt = 10; assert.equal(one(r, 2).pass, true);
  r = good(); r.rules.curve.ttt = r.rules.curve.ttt.slice(0, 14); r.rules.curve.frozen = r.rules.curve.frozen.slice(0, 14); missing(r);
  r = good(); r.rules.curve.ttt = r.rules.curve.ttt.slice(0, 15); r.rules.curve.frozen = r.rules.curve.frozen.slice(0, 15); r.rules.curve.ttt.splice(10, 5, 0.8, 0.8, 0.8, 0.8, 0.8); assert.equal(one(r, 2).pass, true, 'exactly 5 after is enough');
  r = good(); delete r.rules.curve.frozen; missing(r);
  r = good(); delete r.rules.shiftAt; missing(r);
  r = good(); r.rules.shiftAt = NaN; missing(r);
});

test('T4: no surviving mutant in either kernel file, and both clean', () => {
  let r = good(); r.gate.files['src/ttt.mjs'].survived = 1; assert.deepEqual([one(r, 3).pass, one(r, 3).result], [false, '30 of 30 mutants killed, 1 survived']);
  r = good(); r.gate.files['src/tape.mjs'].clean = false; assert.equal(one(r, 3).pass, false);
  r = good(); delete r.gate.files['src/tape.mjs']; assert.deepEqual([one(r, 3).pass, one(r, 3).result], [false, 'the gate record for the kernel is missing']);
  r = good(); r.gate.files['src/fused.mjs'] = { total: 5, killed: 4, survived: 1, clean: false }; assert.equal(one(r, 3).pass, true, 'T4 is the double-backprop kernel');
});

test('T5: at 16,384 tokens, at least 50% and at least 3× the equal-memory KV-cache, with the baseline at least as large', () => {
  let r = good(); assert.equal(one(r, 4).pass, true, 'exactly 50% passes');
  r.needle.lengths[3].ttt = 4; assert.deepEqual([one(r, 4).pass, one(r, 4).result], [false, '16384 tokens: TTT 40.0% vs KV-cache 0.0% · parameters 100 vs 101']);
  r = good(); r.needle.lengths[3].ttt = 6; r.needle.lengths[3].kvEqual = 2; assert.equal(one(r, 4).pass, true, 'exactly 3× passes');
  r.needle.lengths[3].kvEqual = 3; r.needle.lengths[3].ttt = 8; assert.equal(one(r, 4).pass, false);
  r = good(); r.needle.params.attn = 99; assert.equal(one(r, 4).pass, false);
  r = good(); r.needle.params.attn = 100; assert.equal(one(r, 4).pass, true, 'as many parameters is enough');
  r = good(); delete r.needle.params; assert.deepEqual([one(r, 4).pass, one(r, 4).result], [false, '16384 tokens: TTT 50.0% vs KV-cache 0.0%']);
  r = good(); r.needle.lengths.splice(3, 1); assert.deepEqual([one(r, 4).pass, one(r, 4).result], [false, '16384: no row']);
  r = good(); r.needle.lengths[3].n = 0; assert.equal(one(r, 4).pass, false);
  r = good(); r.needle.lengths[3].kvEqual = null; assert.equal(one(r, 4).pass, false);
  r = good(); r.needle.lengths[4].ttt = 0; assert.deepEqual([one(r, 4).pass, one(r, 5).pass], [true, false], 'the 32,768 row is T6\'s, not T5\'s');
  r = good(); r.needle.lengths[6].ttt = 0; r.needle.lengths[7].ttt = 0; assert.deepEqual([one(r, 5).pass, one(r, 6).pass], [true, true], 'the rows beyond are measured, not claimed');
  r = good(); r.needle.lengths[2].ttt = 0; assert.deepEqual([one(r, 1).pass, one(r, 4).pass], [false, true], 'T5 reads its own row only');
});

test('T6: at 32,768 tokens, at least 50% and at least 3× the equal-memory KV-cache, with the baseline at least as large', () => {
  let r = good(); assert.equal(one(r, 5).pass, true, 'exactly 50% passes');
  r.needle.lengths[4].ttt = 4; assert.deepEqual([one(r, 5).pass, one(r, 5).result], [false, '32768 tokens: TTT 40.0% vs KV-cache 0.0% · parameters 100 vs 101']);
  r = good(); r.needle.lengths[4].ttt = 6; r.needle.lengths[4].kvEqual = 2; assert.equal(one(r, 5).pass, true, 'exactly 3× passes');
  r.needle.lengths[4].kvEqual = 3; r.needle.lengths[4].ttt = 8; assert.equal(one(r, 5).pass, false);
  r = good(); r.needle.params.attn = 99; assert.equal(one(r, 5).pass, false);
  r = good(); delete r.needle.params; assert.deepEqual([one(r, 5).pass, one(r, 5).result], [false, '32768 tokens: TTT 50.0% vs KV-cache 0.0%']);
  r = good(); r.needle.lengths.splice(4, 1); assert.deepEqual([one(r, 5).pass, one(r, 5).result], [false, '32768: no row']);
  r = good(); r.needle.lengths[4].n = 0; assert.equal(one(r, 5).pass, false);
  assert.equal(one(good(), 5).bar, 'at haystacks of 32,768 tokens, with the baseline holding at least as many parameters and the same state memory, the TTT layer is right at least 50.0% of the time, and at least 3× the KV-cache\'s rate');
});

test('T7: at 262,144 tokens, at least 80% (recall must not fade) and at least 3× the equal-memory KV-cache', () => {
  let r = good(); assert.equal(one(r, 6).pass, true, 'exactly 80% passes');
  r.needle.lengths[5].ttt = 7; assert.deepEqual([one(r, 6).pass, one(r, 6).result], [false, '262144 tokens: TTT 70.0% vs KV-cache 0.0% · parameters 100 vs 101']);
  r = good(); r.needle.lengths[5].kvEqual = 3; r.needle.lengths[5].ttt = 9; assert.equal(one(r, 6).pass, true, 'exactly 3× passes');
  r.needle.lengths[5].kvEqual = 4; r.needle.lengths[5].ttt = 10; assert.equal(one(r, 6).pass, false, 'below 3× fails even at 100%');
  r = good(); r.needle.params.attn = 99; assert.equal(one(r, 6).pass, false);
  r = good(); r.needle.lengths.splice(5, 1); assert.deepEqual([one(r, 6).pass, one(r, 6).result], [false, '262144: no row']);
  r = good(); r.needle.lengths[5].ttt = 5; assert.deepEqual([one(r, 5).pass, one(r, 6).pass], [true, false], '50% passes T6\'s bar, not T7\'s');
  assert.equal(one(good(), 6).bar, 'at haystacks of 262,144 tokens, with the baseline holding at least as many parameters and the same state memory, the TTT layer is right at least 80.0% of the time, and at least 3× the KV-cache\'s rate');
});

test('receipts: seven headline numbers, each sourced, red when its claim failed', () => {
  const rc = K.receipts(good());
  assert.deepEqual(rc.map((x) => [x.was, x.now, x.red, x.src]), [['256.0 MB', '16.3 KB', false, 'data/run.json'], ['20.0%', '60.0%', false, 'data/run.json'], ['0.0%', '50.0%', false, 'data/run.json'], ['0.0%', '50.0%', false, 'data/run.json'], ['0.0%', '80.0%', false, 'data/run.json'], ['', '2 pairs', false, 'data/run.json'], ['', '30/30', false, 'data/deep-gate.json']]);
  assert.ok(rc.every((x) => x.href.startsWith('https://github.com/sjgant80-hub/live-weights/blob/main/data/')));
  let r = good(); r.memory.rows[1].ttt = 1; r.needle.lengths[2].ttt = 0; r.needle.lengths[3].ttt = 4; r.needle.lengths[4].ttt = 1; r.needle.lengths[5].ttt = 7; r.rules.curve.ttt = Array(20).fill(1).fill(0.1, 10); r.gate.clean = false;
  assert.deepEqual(K.receipts(r).map((x) => [x.now, x.red]), [['16.3 KB', true], ['0.0%', true], ['40.0%', true], ['10.0%', true], ['70.0%', true], ['never', true], ['30/30', true]]);
  r = good(); r.memory.rows.pop(); r.needle.lengths.splice(2, 4); delete r.rules; r.gate.total = 'x'; assert.deepEqual(K.receipts(r), []);
});

test('measured rows: the full-memory KV-cache, the long haystack, frozen, your-text loss, the equal-memory cache on rules', () => {
  const m = K.measured(good());
  assert.deepEqual(m.map((x) => [x.name, x.result, x.red]), [
    ['The KV-cache with no memory limit, 1,024 tokens', 'right 100.0%, holding 256.0 KB of keys and values', false],
    ['The KV-cache with no memory limit, 4,096 tokens', 'right 90.0%, holding 1.0 MB of keys and values', false],
    ['The needle at 524,288 tokens (beyond the claims)', 'TTT 50.0% · equal-memory KV-cache 0.0% · 10 streams', false],
    ['The needle at 1,048,576 tokens (beyond the claims)', 'TTT 25.0% · equal-memory KV-cache 0.0% · 4 streams', true],
    ['Ablation on the same 262,144-token streams: what this round\'s training adds', 'round 3\'s weights 50.0% · round 3\'s training continued 70.0% · the far training 80.0%', false],
    ['Frozen weights on the needle (the inner step switched off)', 'right 0.0% at 1,024 tokens; chance is 6.3%', false],
    ['Reading text it never trained on (20,000 characters)', 'TTT 2.100 bits per character · the same weights frozen 2.400', false],
    ['The equal-memory KV-cache on the rule change', 'mean accuracy over the last 0 pairs: 0.0%', false],
  ]);
  const r = good(); r.needle.lengths[6].ttt = 4; r.text.bitsPerChar.ttt = 2.4; r.rules.pairs = 40; r.rules.curve.kvEqual = [...Array(25).fill(0), 0.5, 1, ...Array(13).fill(0.25)]; r.rules.shiftAt = 10;
  const m2 = K.measured(r);
  assert.equal(m2[2].red, true); assert.equal(m2[6].red, true); assert.equal(m2[7].result, 'mean accuracy over the last 15 pairs: 31.7%');
  delete r.needle.dModel; assert.match(K.measured(r)[0].result, /256\.0 KB/);
  const g = good(); g.needle.lengths = []; delete g.text; delete g.rules; assert.deepEqual(K.measured(g), []);
  const h = good(); delete h.rules.curve.kvEqual; assert.equal(K.measured(h).length, 7, 'no equal-memory rules curve: no row, nothing thrown');
  const a = good(); a.ablation.arms[1].right = 8; assert.equal(K.measured(a)[4].red, true, 'the trained model must beat every arm, the equal-steps one included');
  a.ablation.arms[1].right = 7; a.ablation.arms[0].right = 9; assert.equal(K.measured(a)[4].red, true);
  a.ablation.arms[0].right = 7; assert.equal(K.measured(a)[4].red, false);
  for (const bad of [null, { L: 262144, n: 0, arms: [], trained: 'x' }, { L: 262144, n: 10, arms: [{ label: 'a', right: 'x' }], trained: 'x' }, { L: 999, n: 10, arms: [], trained: 'x' }, { L: 262144, n: 10, arms: 'x', trained: 'x' }, { L: 262144, n: 10, arms: [null], trained: 'x' }, { L: 262144, n: 10, arms: [] }]) { const b = good(); b.ablation = bad; assert.equal(K.measured(b).length, 7, JSON.stringify(bad)); }
});

test('tables and the trace: the sealed run in full, in words', () => {
  const t = K.tables(good());
  for (const s of ['1,000,000', '16.3 KB', '256.0 MB', 'not run', 'window: 64 tokens', 'Chance 6.3%', '>0%<', '>100%<', '>-1<', '>+0<', '>+2<', '>+5<', '>+9<', 'averaged over 50 streams', 'src/tape.mjs', '20/20', 'clean']) assert.ok(t.includes(s), s);
  assert.equal((t.match(/<tr>/g) || []).length, 3 + 1 + 8 + 1 + 2 + 1 + 5 + 1 + 2 + 1, 'every row, and no row past the end of the curve');
  const r = good(); r.rules.shiftAt = 1; assert.ok(K.tables(r).includes('>-1<'), 'the pair before a shift at 1 is pair 0');
  r.gate.files['src/tape.mjs'].clean = false; assert.ok(K.tables(r).includes('NOT clean'));
  assert.ok(!K.tables(good()).includes('<script')); assert.equal(K.tables(good()).split('not run').length, 9); assert.ok(!K.tables(good()).includes('>n/a<'));
  assert.equal(K.trace(good()), 'On 50 haystacks of 200 tokens the trained write gate opens where it matters: η averages 3.0e-2 on the needle\'s value token, 4.0e-3 on its key and 2.0e-3 on a filler word, 15× wider for the needle.');
  for (const bad of [{ filler: 0, value: 1, key: 1 }, { filler: 1, value: 'x', key: 1 }, { value: 1, key: 1 }, { filler: 1, value: NaN, key: 1 }, { filler: NaN, value: 1, key: 1 }]) { const r2 = good(); r2.trace = bad; assert.equal(K.trace(r2), 'The trace is made with the sealed run.'); }
  const r3 = good(); delete r3.trace; assert.equal(K.trace(r3), 'The trace is made with the sealed run.');
});
