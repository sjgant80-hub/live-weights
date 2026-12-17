// app.js — the page. The kernels above are this build's gated code, inlined byte for byte (NN, TAPE, TTT, TASKS, FUSED,
// CLAIMS); gpu.js above runs the same TTT step on WebGPU and is held to the gated kernel before it is trusted. Every number
// on the page is worked out here from DATA (the sealed run, the gate records, the trained weights), by the gated code.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const SEALING = '<span class="tag gd">sealing now</span>';
const fmtB = (b) => (b >= 1 << 30 ? (b / (1 << 30)).toFixed(2) + ' GB' : b >= 1 << 20 ? (b / (1 << 20)).toFixed(b >= 100 << 20 ? 0 : 1) + ' MB' : b >= 1024 ? (b / 1024).toFixed(1) + ' KB' : b + ' B');
const fmtN = (n) => Math.round(n).toLocaleString('en-GB');
const pc = (x) => (100 * x).toFixed(0) + '%';
const S = { verdicts: [], crystal: null, models: {}, gpus: {}, live: null };
const OWN = { model: null, snap: null, trained: 0, read: null };
const hasDOM = typeof window !== 'undefined' && typeof requestAnimationFrame === 'function' && typeof document.createElement === 'function' && !!document.body;
const model = (name) => (S.models[name] ??= TTT.fromJSON(DATA.models[name]));
const ceOf = (lg, target) => { let mx = -Infinity; for (const x of lg) mx = Math.max(mx, x); let z = 0; for (const x of lg) z += Math.exp(x - mx); return Math.log(z) + mx - lg[target]; };
const bits = (ce) => ce / Math.LN2;

// ---- the sealed run: receipts and claims ------------------------------------------------------------------------------
function render() {
  S.verdicts = CLAIMS.verdicts(DATA.run);
  const rc = CLAIMS.receipts(DATA.run);
  $('receipts').innerHTML = rc.length ? rc.map((r) => `<div class="stat reveal"><div class="n">${r.was ? `<span class="was">${esc(r.was)}</span><span class="arrow">→</span>` : ''}<span class="${r.red ? 'bad' : 'now'}">${esc(r.now)}</span></div><div class="lab">${r.label}</div><a class="src" href="${esc(r.href)}" rel="noopener">${esc(r.src)} ↗</a></div>`).join('') : `<div class="stat reveal"><div class="n"><span class="wait">—</span></div><div class="lab">The sealed run. ${SEALING}</div></div>`;
  $('claimStack').innerHTML = S.verdicts.map((v) => `<div class="srow ${v.pass === false ? 'red' : v.pass === null ? 'gold' : ''}"><div class="d">${v.id}</div><div class="nm"><b>${esc(v.name)}</b><span>${esc(v.result)}</span><span>bar: ${esc(v.bar)}</span>${v.pass === true ? '<span class="tag cy">pass</span>' : v.pass === false ? '<span class="tag rd">fail · kept</span>' : SEALING}</div></div>`).join('')
    + CLAIMS.measured(DATA.run).map((m) => `<div class="srow ${m.red ? 'red' : ''}"><div class="d">${esc(m.id)}</div><div class="nm"><b>${esc(m.name)}</b><span>${esc(m.result)}</span><span class="tag ${m.red ? 'rd' : 'off'}">${m.red ? 'red · kept' : 'measured'}</span></div></div>`).join('');
  const n = (p) => S.verdicts.filter((v) => v.pass === p).length;
  $('facet').innerHTML = DATA.run ? `${n(true)} sealed claims passed · ${n(false)} failed and kept · point at a face` : 'Sealing now · the gold faces are its claims';
  $('runTables').innerHTML = CLAIMS.tables(DATA.run);
  $('traceEta').innerHTML = esc(CLAIMS.trace(DATA.run));
  if (S.crystal) S.crystal.setFaces(Array.from({ length: 32 }, (_, i) => { const v = S.verdicts[i % S.verdicts.length]; return v ? (v.pass === true ? 1 : v.pass === false ? 3 : 2) : 0; }));
}
function rejudge() {
  const again = CLAIMS.verdicts(DATA.run);
  $('rejudgeOut').innerHTML = DATA.run ? `<span class="pass">Judged again in this tab:</span> ${again.map((v) => `${v.id} ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL' : 'pending'}`).join(' · ')}` : 'No sealed run on file yet: every claim is pending.';
}

// ---- charts ---------------------------------------------------------------------------------------------------------
function chart(cv, series, o = {}) {
  const g = cv && cv.getContext ? cv.getContext('2d') : null; if (!g) return;
  const W = cv.width, H = cv.height, L = 70, R = 12, T = 14, B = 26;
  g.clearRect(0, 0, W, H); g.font = '12px "JetBrains Mono", monospace';
  let xm = 1, ym = o.ymax || 0; for (const s of series) for (const [x, y] of s.pts) { if (x > xm) xm = x; if (!o.ymax && y > ym) ym = y; }
  ym = ym || 1; const X = (x) => L + (W - L - R) * x / xm, Y = (y) => H - B - (H - T - B) * Math.min(1, y / ym);
  g.strokeStyle = 'rgba(255,255,255,.08)'; g.fillStyle = '#6b7a88';
  for (let i = 0; i <= 4; i++) { const y = T + (H - T - B) * i / 4; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText(o.yfmt ? o.yfmt(ym * (1 - i / 4)) : (ym * (1 - i / 4)).toFixed(2), 4, y + 4); }
  g.fillText(o.xlab ? o.xlab(xm) : fmtN(xm), Math.max(L, W - R - 320), H - 6);
  for (const m of o.marks || []) { g.strokeStyle = 'rgba(255,207,106,.35)'; g.beginPath(); g.moveTo(X(m), T); g.lineTo(X(m), H - B); g.stroke(); }
  for (const s of series) {
    if (!s.pts.length) continue;
    g.strokeStyle = s.color; g.lineWidth = s.w || 2.2; g.setLineDash(s.dash || []); g.beginPath();
    s.pts.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)))); g.stroke(); g.setLineDash([]);
    if (s.label) { const [x, y] = s.pts[s.pts.length - 1]; g.fillStyle = s.color; g.fillText(s.label, Math.min(X(x) + 6, W - R - 170), Math.max(T + 10, Y(y) - 6)); }
  }
}
function heat(cv, M) {
  const g = cv && cv.getContext ? cv.getContext('2d') : null; if (!g || !M) return;
  const w = cv.width, h = cv.height, img = g.createImageData(w, h), cols = Math.ceil(M.length / 8);
  let mx = 1e-9; for (const v of M) mx = Math.max(mx, Math.abs(v));
  for (let py = 0; py < h; py++) for (let px = 0; px < w; px++) {
    const i = Math.min(M.length - 1, Math.floor(py * 8 / h) * cols + Math.floor(px * cols / w)), v = M[i] / mx, o = 4 * (py * w + px);
    img.data[o] = v < 0 ? 255 * -v : 10; img.data[o + 1] = v > 0 ? 232 * v : 40 * -v; img.data[o + 2] = v > 0 ? 200 * v : 50; img.data[o + 3] = 255;
  }
  g.putImageData(img, 0, 0);
}

// ---- the engine: WebGPU when it agrees with the gated kernel, else the gated kernel itself ---------------------------
async function engineFor(key, m) {
  if (S.gpuFail) return null;
  if (S.gpus[key]) { S.gpus[key].reset(); return S.gpus[key]; }
  const g = await makeGpuTTT(m, { chunk: 8192 });
  if (!g.ok) { S.gpuFail = g.why; engineBadge(); return null; }
  // the self-test: 600 tokens through the GPU and through the gated kernel; every loss must agree
  const r = FUSED.runner(m, { f32: true }), V = m.cfg.V, toks = Array.from({ length: 600 }, (_, i) => (i * 7919 + 13) % V), nx = toks.slice(1).concat([-1]);
  // in two chunks, so the carry of the last tokens from one chunk into the next is checked too
  const a = (await g.run(toks.slice(0, 300), nx.slice(0, 300))).out.slice(), b = (await g.run(toks.slice(300), nx.slice(300))).out, out = new Float32Array(6 * 600);
  out.set(a, 0); out.set(b, 1800); let worst = 0;
  toks.forEach((t, i) => { const lg = r.step(t, true); if (nx[i] >= 0) worst = Math.max(worst, Math.abs(ceOf(lg, nx[i]) - out[6 * i]) / (1 + Math.abs(out[6 * i])), Math.abs(r.loss - out[6 * i + 2]) / (1 + r.loss)); });
  const snap = await g.readState(), mine = r.snapshot ? r.snapshot() : null;
  if (mine) for (let i = 0; i < mine.M1.length; i += 7) worst = Math.max(worst, Math.abs(mine.M1[i] - snap.M1[i]) / (1e-3 + Math.abs(mine.M1[i])) * 1e-2);
  if (mine && mine.recent.join() !== snap.recent.join()) worst = 1;
  if (!(worst < 2e-3)) { S.gpuFail = `the GPU disagreed with the gated kernel by ${worst.toExponential(1)}`; engineBadge(); return null; }
  g.reset(); g.worst = worst; S.gpus[key] = g; S.gpuWorst = Math.max(S.gpuWorst || 0, worst); engineBadge();
  return g;
}
function engineBadge() {
  const b = $('lvEngine'); if (!b) return;
  if (S.gpuFail) { b.textContent = `engine: the gated kernel on the CPU · ${S.gpuFail}`; b.className = 'badge'; }
  else if (S.gpuWorst !== undefined) { b.textContent = `engine: WebGPU · agrees with the gated kernel to ${S.gpuWorst.toExponential(0)}`; b.className = 'badge on'; }
}

// ---- the split screen -----------------------------------------------------------------------------------------------
function kvWindow(kind, budget) {
  const t = model(kind + '-ttt'), d = model(kind + '-attn').cfg.d;
  if (budget === 'inf') return Infinity;
  if (budget === 'eq') return Math.floor(4 * t.cfg.d * t.cfg.h / (2 * d));
  return Math.floor(8 * (1 << 20) / (2 * d * 4));
}
async function startLive() {
  const prev = S.live; stopLive();
  if (prev && prev.pumping) await prev.pumping.catch(() => {});   // the GPU finishes the chunk it holds before a new stream
  const kind = $('lvStream').value, N = +$('lvLen').value, budget = $('lvBudget').value;
  const tm = model(kind + '-ttt'), am = model(kind + '-attn'), win = kvWindow(kind, budget);
  const live = S.live = { kind, n: 0, t0: performance.now(), on: true, pts: { kv: [], tt: [] }, acc: { tt: [], kv: [], fr: [] }, marks: [], frames: 0, win };
  $('lvGo').textContent = 'Pause'; $('lvOut').textContent = 'Starting: checking the GPU against the gated kernel…';
  live.gpu = await engineFor(kind, tm);
  if (S.live !== live) return;
  live.cpu = live.gpu ? null : FUSED.runner(tm, { f32: true });
  live.kv = FUSED.runner({ ...am, cfg: { ...am.cfg, window: win } }, { f32: true });
  live.ttBytes = live.gpu ? live.gpu.bytes : live.cpu.bytes();
  if (kind === 'needle') { live.seq = TASKS.needle((Math.random() * 1e9) >>> 0, N); live.ids = live.seq.ids; live.N = live.ids.length; }
  else { live.fr = FUSED.runner(model('rules-frozen'), { f32: true }); live.rng = NN.rng32((Math.random() * 1e9) >>> 0); live.rule = null; live.N = N; live.hits = { tt: [], kv: [], fr: [] }; }
  for (const id of ['kvAns', 'ttAns']) $(id).textContent = kind === 'needle' ? 'waiting for the question' : 'answering every pair';
  live.pumping = pump(live); requestAnimationFrame(() => draw(live));
}
function stopLive() { if (S.live) S.live.on = false; $('lvGo').textContent = 'Start the stream'; }
// the rules stream, drawn as it goes: a new rule every 64 pairs, every answer changed
function rulesChunk(live, n) {
  const out = [], A = TASKS.RULES.NA;
  while (out.length < n) {
    const pair = (live.n + out.length) / 2;
    if (pair % 64 === 0) {
      const p = Array.from({ length: A }, (_, j) => j);
      do { for (let j = A - 1; j > 0; j--) { const k = Math.floor(live.rng() * (j + 1)); [p[j], p[k]] = [p[k], p[j]]; } } while (live.rule && p.some((b, a) => b === live.rule[a]));
      live.rule = p.slice(); if (pair > 0) live.marks.push(live.n + out.length);
    }
    const a = Math.floor(live.rng() * A); out.push(a, A + live.rule[a]);
  }
  return out;
}
const roll = (a) => { const s = a.slice(-32); return s.length ? s.filter(Boolean).length / s.length : 0; };
// the pump: reads the stream chunk after chunk, as fast as the GPU and the CPU allow; it never waits for a frame
async function pump(live) {
  while (live.on && S.live === live && !live.done) {
    const c0 = performance.now(), size = 2 * Math.round(Math.min(live.gpu ? live.gpu.maxN : 8192, live.chunk ??= 1024) / 2), chunk = live.kind === 'needle' ? Math.min(live.N - live.n, size) : size;
    const toks = live.kind === 'needle' ? live.ids.slice(live.n, live.n + chunk) : rulesChunk(live, chunk);
    const last = live.kind === 'needle' && live.n + toks.length === live.N, ask = (i) => (live.kind === 'rules' ? i % 2 === 0 : last && i === toks.length - 1);
    // the KV side: every key and value kept, up to its window; attention is computed wherever an answer is asked for
    let kvLogits = null, ttLogits = null;
    toks.forEach((t, i) => { const lg = live.kv.step(t, ask(i)); if (!lg) return; if (live.kind === 'rules') live.hits.kv.push(FUSED.top(lg) === toks[i + 1]); else kvLogits = lg; });
    // the TTT side: the same tokens, one gradient step on its own weights per token
    if (live.gpu) {
      const r = await live.gpu.run(toks, toks.map((_, i) => (i + 1 < toks.length ? toks[i + 1] : -1)));
      if (live.kind === 'rules') for (let i = 0; i < toks.length; i += 2) live.hits.tt.push(r.out[6 * i + 1] === 1);
      if (last) ttLogits = r.logits;
    } else toks.forEach((t, i) => { const lg = live.cpu.step(t, ask(i)); if (!lg) return; if (live.kind === 'rules') live.hits.tt.push(FUSED.top(lg) === toks[i + 1]); else ttLogits = lg; });
    if (live.kind === 'rules') toks.forEach((t, i) => { const lg = live.fr.step(t, i % 2 === 0); if (lg) live.hits.fr.push(FUSED.top(lg) === toks[i + 1]); });
    if (!live.on || S.live !== live) return;
    live.n += toks.length; live.chunks = (live.chunks || 0) + 1;
    // a chunk aims at about 100 ms: a GPU round trip has a fixed cost, and the page keeps drawing while the GPU works
    const spent = performance.now() - c0; live.chunk = Math.max(256, Math.min(8192, spent < 80 ? live.chunk * 1.3 : spent > 160 ? live.chunk * 0.75 : live.chunk));
    const kvB = live.kv.bytes(); live.kvB = kvB;
    const push = (a, p) => { a.push(p); if (a.length > 600) a.splice(0, a.length, ...a.filter((_, i) => i % 2 === 0 || i === a.length - 1)); };
    push(live.pts.kv, [live.n, kvB]); push(live.pts.tt, [live.n, live.ttBytes]);
    if (live.kind === 'rules') for (const k of ['tt', 'kv', 'fr']) { push(live.acc[k], [live.n, roll(live.hits[k])]); if (live.hits[k].length > 4096) live.hits[k].splice(0, 2048); }
    if (live.chunks % 4 === 1) live.fast = live.gpu ? await live.gpu.readState() : live.cpu.fast();
    if (last) { live.answer = { kvLogits, ttLogits }; live.done = true; }
    if (live.kind === 'rules' && live.n >= live.N) live.done = true;
    await new Promise((r) => setTimeout(r, 0));
  }
}
// the drawing: every animation frame, from whatever the pump has read so far
function draw(live) {
  if (S.live !== live) return;
  live.frames++;
  const secs = (performance.now() - live.t0) / 1000, d = model(live.kind + '-attn').cfg.d, cached = live.kv ? live.kv.cached() : 0, kvB = live.kvB || 0;
  $('kvMem').textContent = fmtB(kvB); $('ttMem').textContent = fmtB(live.ttBytes || 0);
  $('kvStat').innerHTML = `${fmtN(live.n)} tokens read · ${fmtN(cached)} keys and values kept${Number.isFinite(live.win) ? ` (room for ${fmtN(live.win)})` : ''}<br>each answer reads ${fmtN(cached * 2 * d)} cached numbers`;
  $('ttStat').innerHTML = `${fmtN(live.n)} tokens read · ${fmtN(live.n)} gradient steps on itself<br>${fmtN(live.n / Math.max(secs, 1e-3))} tokens a second · ${fmtN(live.frames / Math.max(secs, 1e-3))} frames a second · its state never grows`;
  if (live.kind === 'rules') {
    $('kvAns').innerHTML = `right on the last 32 answers: <b>${pc(roll(live.hits.kv))}</b>`;
    $('ttAns').innerHTML = `right on the last 32 answers: <b class="ok">${pc(roll(live.hits.tt))}</b> · the same layer frozen: ${pc(roll(live.hits.fr))}`;
    chart($('lvChart'), [{ pts: live.acc.fr, color: '#6b7a88', dash: [5, 4], label: 'frozen' }, { pts: live.acc.kv, color: '#ffcf6a', label: 'KV-cache' }, { pts: live.acc.tt, color: '#49e8c8', label: 'TTT' }], { ymax: 1, yfmt: pc, marks: live.marks, xlab: (x) => `${fmtN(x)} tokens · gold line: a new rule` });
  } else chart($('lvChart'), [{ pts: live.pts.kv, color: '#ffcf6a', label: 'KV-cache ' + fmtB(kvB) }, { pts: live.pts.tt, color: '#49e8c8', label: 'TTT ' + fmtB(live.ttBytes || 0) }], { yfmt: fmtB, xlab: (x) => `${fmtN(x)} tokens read` });
  if (live.fast && live.fast !== live.drawnFast) { heat($('ttHeat'), live.fast.M1); live.drawnFast = live.fast; }
  if (live.answer) {
    const nd = TASKS.NEEDLE, want = live.seq.targets[0][1], name = (t) => (t >= nd.NF + nd.NK && t < nd.NF + nd.NK + nd.NV ? 'value ' + (t - nd.NF - nd.NK) : 'a token that is not a value');
    const tA = FUSED.top(live.answer.ttLogits), kA = FUSED.top(live.answer.kvLogits), gone = Number.isFinite(live.win) && live.N - live.seq.at > live.win;
    $('ttAns').innerHTML = `asked for key ${live.seq.key}, hidden at token ${fmtN(live.seq.at)} · answered ${name(tA)}: <b class="${tA === want ? 'ok' : 'no'}">${tA === want ? 'right' : 'wrong'}</b>`;
    $('kvAns').innerHTML = `asked for key ${live.seq.key} · answered ${name(kA)}: <b class="${kA === want ? 'ok' : 'no'}">${kA === want ? 'right' : 'wrong'}</b>${gone ? ' · the needle had been evicted from its cache' : ''}`;
    $('lvOut').innerHTML = `${fmtN(live.N)} tokens in ${secs.toFixed(1)} s. The KV-cache ended at <b>${fmtB(kvB)}</b>; the TTT layer stayed at <b>${fmtB(live.ttBytes)}</b>. Press Start for a new haystack.`;
    stopLive(); return;
  }
  if (live.done) { stopLive(); $('lvOut').textContent = `${fmtN(live.n)} tokens read under ${live.marks.length + 1} rules.`; return; }
  if (!live.on) return;
  $('lvOut').textContent = live.kind === 'needle' ? `Reading the haystack: ${pc(live.n / live.N)}. One key and its value are hidden in it; the question comes at the end.` : 'Reading the rule stream. At each gold line the rule changes and every answer with it.';
  requestAnimationFrame(() => draw(live));
}

// ---- the fleet: state memory for many streams, from the sealed models' own shapes ------------------------------------
function fleet() {
  const n = Math.max(1, Math.floor(+$('fleetStreams').value || 0)), t = Math.max(1, Math.floor(+$('fleetTokens').value || 0));
  const kv = n * FUSED.stateBytes(model('needle-attn'), t), tt = n * FUSED.stateBytes(model('needle-ttt'), t);
  $('fleetOut').innerHTML = `${fmtN(n)} streams of ${fmtN(t)} tokens: the KV-cache holds <b>${fmtB(kv)}</b> of keys and values; the TTT layer holds <b>${fmtB(tt)}</b> of fast weights, ${fmtN(kv / tt)}× less. At this width; the ratio grows with every token.`;
}
// ---- your data ------------------------------------------------------------------------------------------------------
const ownModel = () => OWN.model || (OWN.model = model('text-ttt'));
async function ownRead() {
  const text = $('ownText').value;
  if (!text || text.length < 200) { $('ownOut').textContent = 'Give it at least 200 characters of text.'; return; }
  const ids = TASKS.encode(text), m = ownModel(), fr = FUSED.runner({ ...m, kind: 'frozen' }, { f32: true });
  $('ownRead').disabled = true; $('ownOut').textContent = `Reading ${fmtN(ids.length)} characters…`;
  const gpu = await engineFor('own-' + OWN.trained, m);
  if (gpu && OWN.snap) gpu.writeState(OWN.snap);
  const cpu = gpu ? null : FUSED.runner(m, { f32: true, from: OWN.snap || undefined });
  const ceT = [], ceF = [], win = Math.max(100, Math.floor(ids.length / 120)), ptsT = [], ptsF = [], t0 = performance.now();
  let n = 0, k = 0;
  const step = async () => {
    const end = Math.min(ids.length - 1, n + (gpu ? gpu.maxN : 2048)), toks = ids.slice(n, end), nx = ids.slice(n + 1, end + 1);
    if (gpu) { const r = await gpu.run(toks, nx); for (let i = 0; i < toks.length; i++) ceT.push(r.out[6 * i]); }
    else toks.forEach((t, i) => ceT.push(ceOf(cpu.step(t, true), nx[i])));
    toks.forEach((t, i) => ceF.push(ceOf(fr.step(t, true), nx[i])));
    for (; k + win <= ceT.length; k += win) { let a = 0, b = 0; for (let i = k; i < k + win; i++) { a += ceT[i]; b += ceF[i]; } ptsT.push([k + win, bits(a / win)]); ptsF.push([k + win, bits(b / win)]); }
    n = end;
    chart($('ownChart'), [{ pts: ptsF, color: '#6b7a88', dash: [5, 4] }, { pts: ptsT, color: '#49e8c8' }], { xlab: (x) => `${fmtN(x)} characters` });
    $('ownOut').textContent = `Reading: ${fmtN(n)} of ${fmtN(ids.length)} characters.`;
    if (n < ids.length - 1) { requestAnimationFrame(step); return; }
    const tenth = Math.max(1, Math.floor(ceT.length / 10)), mean = (a, i, j) => a.slice(i, j).reduce((s, x) => s + x, 0) / Math.max(1, j - i);
    const first = bits(mean(ceT, 0, tenth)), lastT = bits(mean(ceT, ceT.length - tenth, ceT.length)), lastF = bits(mean(ceF, ceF.length - tenth, ceF.length)), all = bits(mean(ceT, 0, ceT.length)), allF = bits(mean(ceF, 0, ceF.length));
    OWN.snap = gpu ? await gpu.readState() : cpu.snapshot();
    OWN.read = { chars: (OWN.read ? OWN.read.chars : 0) + ids.length, first, last: lastT, frozenLast: lastF, all, allFrozen: allF };
    const secs = (performance.now() - t0) / 1000;
    $('ownStats').innerHTML = `<b>${fmtN(ids.length)}</b> characters read in ${secs.toFixed(1)} s (${fmtN(ids.length / secs)} a second, ${gpu ? 'WebGPU' : 'CPU'})<br>bits per character, first tenth → last tenth: <b>${first.toFixed(2)} → ${lastT.toFixed(2)}</b><br>the same weights frozen, last tenth: ${lastF.toFixed(2)}<br>whole text: TTT <b>${all.toFixed(3)}</b> · frozen ${allF.toFixed(3)} · <b>${(100 * (1 - all / allF)).toFixed(1)}%</b> fewer bits<br>outer steps trained on your text: ${OWN.trained}`;
    $('ownOut').textContent = 'Read. The fast weights now hold what it learned from your text: export them, write from them, or read more.';
    $('ownRead').disabled = false;
  };
  requestAnimationFrame(step);
}
function ownTrain() {
  const text = $('ownText').value;
  if (!text || text.length < 400) { $('ownOut').textContent = 'Give it at least 400 characters to train on.'; return; }
  if (typeof Worker !== 'function') { $('ownOut').textContent = 'This browser has no workers to train in.'; return; }
  const steps = +$('ownSteps').value, src = SOURCES + `
self.onmessage = (e) => { const { model, ids, steps } = e.data, m = TTT.fromJSON(model), rng = NN.rng32(7); let last = 0;
  for (let s = 1; s <= steps; s++) { const seqs = []; for (let b = 0; b < 4; b++) { const L = Math.min(64, ids.length - 2), at = Math.floor(rng() * (ids.length - L - 1)); seqs.push(TASKS.textSeq(ids, at, L)); }
    const r = TTT.trainStep(m, seqs, s, { lr: NN.lrAt(s, steps, 1e-3, 10), clip: 1 }); last = r.loss; self.postMessage({ step: s, loss: r.loss }); }
  self.postMessage({ done: true, model: TTT.toJSON(m), loss: last }); };`;
  const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
  $('ownTrain').disabled = true; const t0 = performance.now(), pts = [];
  w.onmessage = (e) => {
    if (e.data.done) { OWN.model = TTT.fromJSON(e.data.model); OWN.trained += steps; OWN.snap = null; w.terminate(); $('ownTrain').disabled = false; $('ownOut').textContent = `Trained ${steps} outer steps, the gradient taken through every inner step, in ${((performance.now() - t0) / 1000).toFixed(0)} s. Reading it again with the new slow weights…`; ownRead(); return; }
    pts.push([e.data.step, bits(e.data.loss)]); chart($('ownChart'), [{ pts, color: '#ffcf6a', label: 'outer loss' }], { xlab: (x) => `outer step ${x}` });
    $('ownOut').textContent = `Outer step ${e.data.step} of ${steps}: ${bits(e.data.loss).toFixed(3)} bits per character on windows of your text.`;
  };
  w.postMessage({ model: TTT.toJSON(ownModel()), ids: TASKS.encode(text), steps });
}
function b64f(a) { const u = new Uint8Array(Float32Array.from(a).buffer); let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); return btoa(s); }
function unb64f(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < u.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); }
const CREDITS = ['Powered by the Konomi architecture, created by Thomas Frumkin.', 'DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.'];
function exportBundle() {
  const snap = OWN.snap;
  return { format: 'live-weights-export/1', made: new Date().toISOString(), by: 'Live Weights · github.com/sjgant80-hub/live-weights', credits: CREDITS,
    model: TTT.toJSON(ownModel()), fast: snap ? { M1: b64f(snap.M1), M2: b64f(snap.M2), S1: b64f(snap.S1), S2: b64f(snap.S2), hist: b64f(snap.hist), filled: snap.filled, recent: [...snap.recent] } : null,
    read: OWN.read, outerSteps: OWN.trained, vocab: 'printable ASCII 32-126 → 0-94, newline → 95, any other character → 96' };
}
function download(name, text, type) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500); }
function ownExport() {
  download('live-weights-model.json', JSON.stringify(exportBundle()), 'application/json');
  $('ownOut').textContent = `Exported: the slow weights${OWN.trained ? ` (trained ${OWN.trained} outer steps on your text)` : ''} and ${OWN.snap ? 'the fast weights it built reading your text, their momentum and its last tokens' : 'a fresh fast state (read your text first to carry what it learns)'}. Run it offline with the runner.`;
}
function runnerFile() {
  return `#!/usr/bin/env node
// live-weights-runner.mjs — run an exported Live Weights model offline: it reads text (rewriting its fast weights on every
// character as it goes), reports bits per character, writes text from what it holds, and saves the new state. Node 18+.
//   node live-weights-runner.mjs <model.json> [text file] [--write N] [--save out.json]
// ${CREDITS[0]}
// ${CREDITS[1]}
import { readFileSync, writeFileSync } from 'node:fs';
${SOURCES}
const args = process.argv.slice(2), opt = (k) => { const i = args.indexOf(k); return i < 0 ? null : args[i + 1]; };
const unb = (s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const bundle = JSON.parse(readFileSync(args[0], 'utf8')), m = TTT.fromJSON(bundle.model);
const f = bundle.fast, r = FUSED.runner(m, { f32: true, from: f ? { M1: unb(f.M1), M2: unb(f.M2), S1: unb(f.S1), S2: unb(f.S2), hist: unb(f.hist), filled: f.filled, recent: Int32Array.from(f.recent || []) } : undefined });
const ce = (lg, t) => { let mx = -Infinity; for (const x of lg) mx = Math.max(mx, x); let z = 0; for (const x of lg) z += Math.exp(x - mx); return Math.log(z) + mx - lg[t]; };
if (args[1] && !args[1].startsWith('--')) {
  const ids = TASKS.encode(readFileSync(args[1], 'utf8')), tenth = Math.max(1, Math.floor(ids.length / 10)); let s = 0;
  for (let t = 0; t + 1 < ids.length; t++) { s += ce(r.step(ids[t], true), ids[t + 1]); if ((t + 1) % tenth === 0) { console.log('characters', t + 1, 'bits per character', (s / tenth / Math.LN2).toFixed(3)); s = 0; } }
}
const n = +(opt('--write') || 0);
if (n > 0) { const rng = NN.rng32(Date.now() >>> 0), out = []; let tok = 95; for (let i = 0; i < n; i++) { const lg = r.step(tok, true); let mx = -Infinity; for (const x of lg) mx = Math.max(mx, x); const p = Array.from(lg, (x) => Math.exp((x - mx) / 0.8)); let u = rng() * p.reduce((a, b) => a + b, 0); tok = 0; while (u > p[tok] && tok < p.length - 1) { u -= p[tok]; tok++; } out.push(tok); } console.log(TASKS.decode(out)); }
if (opt('--save')) { const sn = r.snapshot(), b = (a) => Buffer.from(new Uint8Array(Float32Array.from(a).buffer)).toString('base64'); bundle.fast = { M1: b(sn.M1), M2: b(sn.M2), S1: b(sn.S1), S2: b(sn.S2), hist: b(sn.hist), filled: sn.filled, recent: [...sn.recent] }; writeFileSync(opt('--save'), JSON.stringify(bundle)); console.log('saved', opt('--save')); }
`;
}
function ownRunner() { download('live-weights-runner.mjs', runnerFile(), 'text/javascript'); $('ownOut').textContent = 'Saved the offline runner: node live-weights-runner.mjs live-weights-model.json more.txt --write 300. No network, no packages.'; }
function ownWrite() {
  const r = FUSED.runner(ownModel(), { f32: true, from: OWN.snap || undefined }), rng = NN.rng32((Math.random() * 1e9) >>> 0), out = [];
  let tok = 95;
  for (let i = 0; i < 300; i++) { const lg = r.step(tok, true); let mx = -Infinity; for (const x of lg) mx = Math.max(mx, x); const p = Array.from(lg, (x) => Math.exp((x - mx) / 0.8)); let u = rng() * p.reduce((a, b) => a + b, 0); tok = 0; while (u > p[tok] && tok < p.length - 1) { u -= p[tok]; tok++; } out.push(tok); }
  $('ownGen').textContent = TASKS.decode(out);
  $('ownOut').textContent = OWN.snap ? 'Written from the fast weights it built reading your text (temperature 0.8).' : 'Written from the starting weights. Read your text first and it writes from what it learned there.';
}
async function ownLoad(file) {
  try {
    const j = JSON.parse(await file.text());
    if (j.format !== 'live-weights-export/1') throw new Error('it is not a Live Weights export');
    const m = TTT.fromJSON(j.model); if (!m) throw new Error('its weights did not load');
    OWN.model = m; OWN.trained = j.outerSteps || 0; OWN.read = j.read || null;
    OWN.snap = j.fast ? { M1: unb64f(j.fast.M1), M2: unb64f(j.fast.M2), S1: unb64f(j.fast.S1), S2: unb64f(j.fast.S2), hist: unb64f(j.fast.hist), filled: j.fast.filled, recent: Int32Array.from(j.fast.recent || []) } : null;
    $('ownOut').textContent = `Loaded ${file.name}: ${OWN.trained} outer steps, ${OWN.read ? fmtN(OWN.read.chars) + ' characters read before' : 'no reading carried'}. Read more, write, or export again.`;
  } catch (e) { $('ownOut').textContent = `That file did not load: ${e.message}.`; }
}

const ready = (async () => {
  render();
  if (!hasDOM) return;
  $('rejudge').addEventListener('click', rejudge);
  $('lvGo').addEventListener('click', () => (S.live && S.live.on ? stopLive() : startLive()));
  $('lvReset').addEventListener('click', () => { stopLive(); S.live = null; for (const id of ['kvAns', 'ttAns']) $(id).textContent = 'waiting for the question'; $('kvMem').textContent = '0 B'; $('ttMem').textContent = '0 B'; chart($('lvChart'), []); $('lvOut').textContent = 'Reset. Press Start for a new stream.'; });
  for (const id of ['lvStream', 'lvLen', 'lvBudget']) $(id).addEventListener('change', () => { if (S.live && S.live.on) startLive(); });
  $('fleetGo').addEventListener('click', fleet);
  $('ownRead').addEventListener('click', ownRead);
  $('ownTrain').addEventListener('click', ownTrain);
  $('ownExport').addEventListener('click', ownExport);
  $('ownRunner').addEventListener('click', ownRunner);
  $('ownGenBtn').addEventListener('click', ownWrite);
  $('ownFile').addEventListener('change', async (e) => { const f = e.target.files[0]; if (f) { $('ownText').value = await f.text(); $('ownOut').textContent = `${f.name}: ${fmtN($('ownText').value.length)} characters loaded. Press Read it live.`; } });
  $('ownLoad').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) ownLoad(f); });
  $('ownText').addEventListener('dragover', (e) => e.preventDefault());
  $('ownText').addEventListener('drop', async (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) $('ownText').value = await f.text(); });
  $('ownText').value = DATA.sample;
  S.crystal = CRYSTAL.mount($('crystal'), { energy: 0.9 });
  if (S.crystal) { render(); S.crystal.onHover((i) => { const v = S.verdicts[i % S.verdicts.length]; if (v) $('facet').innerHTML = `<b>${v.id} ${esc(v.name)}</b> · ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL, kept' : 'sealing now'} · ${esc(v.result)}`; }); HOUSE.bindScroll(S.crystal, 0.9); }
  HOUSE.reveal(document); HOUSE.light(document);
  if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) startLive();
})();
window.__build = { ready, S, OWN, render, rejudge, exportBundle, runnerFile, makeGpuTTT, FUSED, TTT, TASKS, DATA };
