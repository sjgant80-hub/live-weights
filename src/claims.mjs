// claims.mjs — the sealed claims (T1–T4 from round 1, T5 added for round 2, T6 for round 3, T7 for round 4), each a verdict worked out from the recorded run (data/run.json) and nothing else.
// The bars are written here and in CLAIMS.md BEFORE the sealed run, and frozen by the seal. A claim with no run behind it
// is PENDING (pass: null). A claim that fails stays on the page, failed.
//   CLAIMS                the claims: id, name, bar in words, and the test that rules on a run
//   verdicts(run)         → [{ id, name, bar, pass, result }]
//   receipts(run)         → the page's headline numbers: [{ was, now, label, red, href, src }]
//   measured(run)         → the rows that are measured but not claimed (the full-memory KV-cache, depth, your-text loss)
//   tables(run)           → the sealed run in full, as HTML tables
// Pure and total: nothing throws, whatever it is given.
const get = (o, ...ks) => { try { let x = o; for (const k of ks) x = x == null ? undefined : x[k]; return x; } catch { return undefined; } };
const num = (x) => typeof x === 'number' && Number.isFinite(x);
const pc = (x) => (num(x) ? `${(100 * x).toFixed(1)}%` : 'n/a');
const kb = (b) => (b >= 1048576 ? `${(b / 1048576).toFixed(1)} MB` : `${(b / 1024).toFixed(1)} KB`);
const RUN = 'https://github.com/sjgant80-hub/live-weights/blob/main/data/run.json';
const GATE = 'https://github.com/sjgant80-hub/live-weights/blob/main/data/deep-gate.json';

// the bars (CLAIMS.md says the same in words)
export const BARS = { growth: 500, needleLengths: [1024, 4096], needleRate: 0.5, needleTimes: 3, longLength: 16384, longerLength: 32768, farLength: 262144, farRate: 0.8, beyond: [524288, 1048576], recoverWithin: 12, recoverLevel: 0.8, overFrozen: 0.3, kernel: ['src/tape.mjs', 'src/ttt.mjs'] };

const rowAt = (run, L) => (get(run, 'needle', 'lengths') || []).find((r) => get(r, 'L') === L);
const rate = (r, k) => (r && num(r[k]) && r.n > 0 ? r[k] / r.n : null);
// recovery(run) → { pre, at, level } : the TTT layer's pre-shift level (the 10 pairs before the shift) and the first pair
// after the shift from which its accuracy stays at or above recoverLevel × pre for 5 pairs running (null if never)
function recovery(run, key = 'ttt') {
  const c = get(run, 'rules', 'curve', key), s = get(run, 'rules', 'shiftAt');
  if (!Array.isArray(c) || !num(s) || s < 10 || c.length < s + 5) return null;
  const pre = c.slice(s - 10, s).reduce((a, x) => a + x, 0) / 10, level = BARS.recoverLevel * pre;
  for (let p = s; p + 5 <= c.length; p++) if (c.slice(p, p + 5).every((x) => x >= level)) return { pre, at: p - s, level };
  return { pre, at: null, level };
}

// T5 and T6: the needle at one long length, against the equal-memory KV-cache, with the baseline at least as large
const longBar = (L, need = BARS.needleRate) => `at haystacks of ${L.toLocaleString('en-GB')} tokens, with the baseline holding at least as many parameters and the same state memory, the TTT layer is right at least ${pc(need)} of the time, and at least ${BARS.needleTimes}× the KV-cache's rate`;
function longTest(run, L, need = BARS.needleRate) {
  const p = get(run, 'needle', 'params'), r = rowAt(run, L), t = rate(r, 'ttt'), k = rate(r, 'kvEqual');
  if (t === null || k === null) return { pass: false, result: `${L}: no row` };
  return { pass: !!p && p.attn >= p.ttt && t >= need && r.ttt >= BARS.needleTimes * r.kvEqual, result: `${L} tokens: TTT ${pc(t)} vs KV-cache ${pc(k)}${p ? ` · parameters ${p.ttt} vs ${p.attn}` : ''}` };
}

export const CLAIMS = [
  { id: 'T1', name: 'Memory: the TTT layer stays O(1) while the KV-cache grows O(n)', bar: `the TTT state is the same number of bytes at 1,000 and at 1,000,000 tokens; the KV-cache at 1,000,000 tokens is at least ${BARS.growth}× its size at 1,000`,
    test: (run) => {
      const rows = get(run, 'memory', 'rows') || [], a = rows.find((r) => get(r, 'tokens') === 1e3), b = rows.find((r) => get(r, 'tokens') === 1e6);
      if (!a || !b) return { pass: false, result: 'the memory rows at 1,000 and 1,000,000 tokens are missing' };
      const flat = rows.every((r) => get(r, 'ttt') === a.ttt), grow = b.kv / a.kv;
      return { pass: flat && grow >= BARS.growth, result: `TTT ${kb(a.ttt)} at every length; KV-cache ${kb(a.kv)} → ${kb(b.kv)} (${grow.toFixed(0)}×)` };
    } },
  { id: 'T2', name: 'The needle: the TTT layer finds what the equal-memory KV-cache misses, at the same parameter count', bar: `at haystacks of 1,024 and 4,096 tokens, with the baseline holding at least as many parameters and the same state memory, the TTT layer is right at least ${pc(BARS.needleRate)} of the time at each length, and at least ${BARS.needleTimes}× the KV-cache's rate`,
    test: (run) => {
      const p = get(run, 'needle', 'params'), parts = [];
      let ok = !!p && p.attn >= p.ttt;
      for (const L of BARS.needleLengths) { const r = rowAt(run, L), t = rate(r, 'ttt'), k = rate(r, 'kvEqual'); if (t === null || k === null) { ok = false; parts.push(`${L}: no row`); continue; } ok = ok && t >= BARS.needleRate && r.ttt >= BARS.needleTimes * r.kvEqual; parts.push(`${L} tokens: TTT ${pc(t)} vs KV-cache ${pc(k)}`); }
      return { pass: ok, result: `${parts.join(' · ')}${p ? ` · parameters ${p.ttt} vs ${p.attn}` : ''}` };
    } },
  { id: 'T3', name: 'The rule changes: the TTT layer adapts mid-stream; the frozen baseline does not', bar: `after the shift the TTT layer is back to ${pc(BARS.recoverLevel)} of its pre-shift accuracy within ${BARS.recoverWithin} pairs, and from there to the end of the stream it beats the frozen baseline by at least ${BARS.overFrozen} at every pair`,
    test: (run) => {
      const r = recovery(run), t = get(run, 'rules', 'curve', 'ttt'), f = get(run, 'rules', 'curve', 'frozen'), s = get(run, 'rules', 'shiftAt');
      if (!r || !Array.isArray(f) || f.length !== t.length) return { pass: false, result: 'the rule curves are missing' };
      if (r.at === null) return { pass: false, result: `never back to ${pc(r.level)} after the shift (pre-shift ${pc(r.pre)})` };
      const from = s + r.at, gap = Math.min(...t.slice(from).map((x, i) => x - f[from + i]));
      return { pass: r.at <= BARS.recoverWithin && gap >= BARS.overFrozen, result: `pre-shift ${pc(r.pre)}; back to ${pc(r.level)} ${r.at} pairs after the shift; smallest lead over frozen from there: ${gap.toFixed(2)}` };
    } },
  { id: 'T4', name: 'The double-backprop kernel: no mutant survives', bar: 'the arithmetic mutation gate over src/tape.mjs and src/ttt.mjs (the gradient taken through the inner gradient step) leaves 0 surviving mutants, and every exported function survives the hostile-input battery',
    test: (run) => {
      const fs = BARS.kernel.map((k) => get(run, 'gate', 'files', k));
      if (fs.some((f) => !f)) return { pass: false, result: 'the gate record for the kernel is missing' };
      const killed = fs.reduce((a, f) => a + f.killed, 0), total = fs.reduce((a, f) => a + f.total, 0), surv = fs.reduce((a, f) => a + f.survived, 0);
      return { pass: surv === 0 && fs.every((f) => f.clean === true), result: `${killed} of ${total} mutants killed, ${surv} survived` };
    } },
  { id: 'T5', name: 'The long needle: the TTT layer still finds it at 16,384 tokens', bar: longBar(BARS.longLength), test: (run) => longTest(run, BARS.longLength) },
  { id: 'T6', name: 'The longer needle: the TTT layer still finds it at 32,768 tokens', bar: longBar(BARS.longerLength), test: (run) => longTest(run, BARS.longerLength) },
  { id: 'T7', name: 'The far needle: recall does not fade at 262,144 tokens', bar: longBar(BARS.farLength, BARS.farRate), test: (run) => longTest(run, BARS.farLength, BARS.farRate) },
];

const whole = (run) => !!run && typeof run === 'object' && get(run, 'v') === 'live-weights-run/1';
export function verdicts(run) {
  return CLAIMS.map((c) => {
    let r;
    try { r = whole(run) ? c.test(run) : { pass: null, result: 'the run has not been made' }; } catch { r = { pass: false, result: 'the run is malformed' }; }
    return { id: c.id, name: c.name, bar: c.bar, pass: r.pass, result: r.result };
  });
}

export function receipts(run) {
  if (!whole(run)) return [];
  const out = [], v = verdicts(run);
  const b = (get(run, 'memory', 'rows') || []).find((r) => get(r, 'tokens') === 1e6);
  if (b) out.push({ was: kb(b.kv), now: kb(b.ttt), label: '<b>State memory at a million tokens</b>: the KV-cache, then the TTT layer', red: v[0].pass === false, href: RUN, src: 'data/run.json' });
  const r = rowAt(run, 4096);
  if (r) out.push({ was: pc(rate(r, 'kvEqual')), now: pc(rate(r, 'ttt')), label: '<b>Needle found in 4,096 tokens</b>, same parameters, same memory: the KV-cache, then the TTT layer', red: v[1].pass === false, href: RUN, src: 'data/run.json' });
  const lg = rowAt(run, BARS.longLength);
  if (lg) out.push({ was: pc(rate(lg, 'kvEqual')), now: pc(rate(lg, 'ttt')), label: '<b>Needle found in 16,384 tokens</b>, same parameters, same memory: the KV-cache, then the TTT layer', red: v[4].pass === false, href: RUN, src: 'data/run.json' });
  const lr = rowAt(run, BARS.longerLength);
  if (lr) out.push({ was: pc(rate(lr, 'kvEqual')), now: pc(rate(lr, 'ttt')), label: '<b>Needle found in 32,768 tokens</b>, same parameters, same memory: the KV-cache, then the TTT layer', red: v[5].pass === false, href: RUN, src: 'data/run.json' });
  const fr7 = rowAt(run, BARS.farLength);
  if (fr7) out.push({ was: pc(rate(fr7, 'kvEqual')), now: pc(rate(fr7, 'ttt')), label: '<b>Needle found in 262,144 tokens</b>, same parameters, same memory: the KV-cache, then the TTT layer', red: v[6].pass === false, href: RUN, src: 'data/run.json' });
  const rc = recovery(run);
  if (rc) out.push({ was: '', now: rc.at === null ? 'never' : `${rc.at} pairs`, label: `<b>Back on a new rule</b>: pairs until the TTT layer is at ${pc(BARS.recoverLevel)} of its old accuracy. Frozen weights never are`, red: v[2].pass === false, href: RUN, src: 'data/run.json' });
  const g = get(run, 'gate');
  if (g && num(g.total)) out.push({ was: '', now: `${g.killed}/${g.total}`, label: `<b>Planted bugs caught</b> across the five kernels, arithmetic flips included; ${g.survived} survived`, red: g.clean !== true, href: GATE, src: 'data/deep-gate.json' });
  return out;
}

export function measured(run) {
  if (!whole(run)) return [];
  const out = [];
  for (const L of [1024, 4096, 16384]) { const r = rowAt(run, L); if (r && num(r.kvFull)) out.push({ id: 'M', name: `The KV-cache with no memory limit, ${L.toLocaleString('en-GB')} tokens`, result: `right ${pc(rate(r, 'kvFull'))}, holding ${kb(2 * 4 * L * (get(run, 'needle', 'dModel') || 32))} of keys and values`, red: false }); }
  for (const L of BARS.beyond) { const big = rowAt(run, L); if (big) out.push({ id: 'M', name: `The needle at ${L.toLocaleString('en-GB')} tokens (beyond the claims)`, result: `TTT ${pc(rate(big, 'ttt'))} · equal-memory KV-cache ${pc(rate(big, 'kvEqual'))} · ${big.n} streams`, red: rate(big, 'ttt') < BARS.needleRate }); }
  // the ablation: other trainings of the same layer on the SAME streams as one claimed row; red when the sealed model does not beat every one
  const ab = get(run, 'ablation'), abRow = ab && rowAt(run, ab.L), arms = ab && Array.isArray(ab.arms) && ab.arms.every((a) => a && typeof a.label === 'string' && num(a.right)) ? ab.arms : null;
  if (abRow && arms && num(ab.n) && ab.n > 0 && typeof ab.trained === 'string') out.push({ id: 'M', name: `Ablation on the same ${ab.L.toLocaleString('en-GB')}-token streams: what this round's training adds`, result: `${arms.map((a) => `${a.label} ${pc(a.right / ab.n)}`).join(' · ')} · ${ab.trained} ${pc(rate(abRow, 'ttt'))}`, red: arms.some((a) => rate(abRow, 'ttt') <= a.right / ab.n) });
  const fr = rowAt(run, 1024);
  if (fr) out.push({ id: 'M', name: 'Frozen weights on the needle (the inner step switched off)', result: `right ${pc(rate(fr, 'frozen'))} at 1,024 tokens; chance is ${pc(get(run, 'needle', 'chance'))}`, red: false });
  const t = get(run, 'text', 'bitsPerChar');
  if (t) out.push({ id: 'M', name: 'Reading text it never trained on (20,000 characters)', result: `TTT ${t.ttt.toFixed(3)} bits per character · the same weights frozen ${t.frozen.toFixed(3)}`, red: t.ttt >= t.frozen });
  const kq = get(run, 'rules', 'curve', 'kvEqual'), s = get(run, 'rules', 'shiftAt');
  if (Array.isArray(kq) && num(s)) { const after = kq.slice(s + 15); out.push({ id: 'M', name: 'The equal-memory KV-cache on the rule change', result: `mean accuracy over the last ${after.length} pairs: ${pc(after.reduce((a, x) => a + x, 0) / Math.max(1, after.length))}`, red: false }); }
  return out;
}

// trace(run) → one sentence from the sealed run: how wide the trained write gate opens on each kind of token
export function trace(run) {
  const t = get(run, 'trace');
  if (!whole(run) || !t || !num(t.filler) || !num(t.value) || !(t.filler > 0)) return 'The trace is made with the sealed run.';
  return `On ${t.n} haystacks of ${t.L} tokens the trained write gate opens where it matters: η averages ${t.value.toExponential(1)} on the needle's value token, ${t.key.toExponential(1)} on its key and ${t.filler.toExponential(1)} on a filler word, ${(t.value / t.filler).toFixed(0)}× wider for the needle.`;
}

const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const table = (head, rows) => `<div class="tablewrap"><table class="t"><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
export function tables(run) {
  if (!whole(run)) return '<p>The sealed run has not been made: every claim is pending.</p>';
  const mem = (get(run, 'memory', 'rows') || []).map((r) => [r.tokens.toLocaleString('en-GB'), kb(r.ttt), kb(r.kv)]);
  const nd = (get(run, 'needle', 'lengths') || []).map((r) => [r.L.toLocaleString('en-GB'), `${r.n}`, pc(rate(r, 'ttt')), pc(rate(r, 'kvEqual')), r.kvFull === null ? 'not run' : pc(rate(r, 'kvFull')), r.frozen === null ? 'not run' : pc(rate(r, 'frozen'))]);
  const dp = (get(run, 'needle', 'depths') || []).map((r) => [`${100 * r.depth}%`, pc(r.ttt / r.n), pc(r.kvEqual / r.n)]);
  const c = get(run, 'rules', 'curve') || {}, s = get(run, 'rules', 'shiftAt') || 0;
  const rl = [s - 1, s, s + 2, s + 5, s + 10, s + 20, (get(run, 'rules', 'pairs') || 1) - 1].filter((p) => p >= 0 && c.ttt && p < c.ttt.length).map((p) => [`${p - s >= 0 ? '+' : ''}${p - s}`, pc(c.ttt[p]), pc(c.frozen[p]), pc(c.kvEqual[p]), pc(c.attn[p])]);
  const gate = Object.entries(get(run, 'gate', 'files') || {}).map(([f, r]) => [f, `${r.killed}/${r.total}`, `${r.survived}`, r.clean ? 'clean' : 'NOT clean']);
  return `<p><b>Memory (T1)</b>, measured from the runners' own buffers, Float32:</p>${table(['tokens read', 'TTT state', 'KV-cache'], mem)}`
    + `<p><b>The needle (T2)</b>: one key and value hidden at a random place; then the key is asked. Equal-memory KV-cache window: ${get(run, 'needle', 'window')} tokens. Chance ${pc(get(run, 'needle', 'chance'))}.</p>${table(['haystack', 'streams', 'TTT', 'KV equal memory', 'KV no limit', 'frozen'], nd)}`
    + `<p>The needle at a fixed depth of a 1,024-token haystack:</p>${table(['depth', 'TTT', 'KV equal memory'], dp)}`
    + `<p><b>The rule change (T3)</b>, accuracy by pair, relative to the shift, averaged over ${get(run, 'rules', 'n')} streams:</p>${table(['pair', 'TTT', 'frozen', 'KV equal memory', 'KV no limit'], rl)}`
    + `<p><b>The gate (T4)</b>, arithmetic and witness operators:</p>${table(['kernel', 'killed', 'survived', ''], gate)}`;
}

export default { BARS, CLAIMS, verdicts, receipts, measured, tables, trace };
