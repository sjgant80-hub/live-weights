// deep-gate.mjs — the arithmetic mutation gate. witness flips comparisons, logic and ±1; a numerical kernel's bugs are mostly
// arithmetic, so this gate flips those too: + ↔ −, × ↔ ÷, += ↔ −=, max ↔ min, and the maths functions, plus every witness
// operator. One mutant at a time, in its own copy of the repository (J copies run side by side), each judged by the file's own
// tests: a mutant the tests do not catch SURVIVES and the gate is not clean. The fuzz half throws a hostile battery at every
// exported function: none may throw. Writes data/deep-gate.json.
//   node scripts/deep-gate.mjs [--only <src file>] [--jobs N]
import { readFileSync, writeFileSync, existsSync, mkdirSync, cpSync, rmSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { tmpdir, cpus } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const DEEP = [
  ['src/tape.mjs', ['test/tape.test.mjs']],
  ['src/ttt.mjs', ['test/ttt.test.mjs']],
  ['src/fused.mjs', ['test/fused.test.mjs']],
  ['src/nn.mjs', ['test/nn.test.mjs']],
  ['src/tasks.mjs', ['test/tasks.test.mjs']],
];
export const OPS = [
  [' + ', ' - '], [' - ', ' + '], [' * ', ' / '], [' / ', ' * '], [' += ', ' -= '], [' -= ', ' += '], [' *= ', ' /= '], [' /= ', ' *= '],
  ['Math.max(', 'Math.min('], ['Math.min(', 'Math.max('], ['Math.exp(', 'Math.expm1('], ['Math.log(', 'Math.log1p('], ['Math.sqrt(', 'Math.cbrt('], ['Math.tanh(', 'Math.sinh('],
  [' >= ', ' > '], [' <= ', ' < '], [' > ', ' >= '], [' < ', ' <= '], [' === ', ' !== '], [' !== ', ' === '], [' == ', ' != '],
  [' && ', ' || '], [' || ', ' && '], ['return true', 'return false'], ['return false', 'return true'], [' + 1', ' - 1'], [' - 1', ' + 1'],
];
// the code part of each line: a mutant never lands in a comment
const codeSpans = (src) => { const spans = []; let at = 0; for (const line of src.split('\n')) { const t = line.trimStart(); const c = t.startsWith('//') ? line.length - t.length : (line.indexOf(' // ') >= 0 ? line.indexOf(' // ') : line.length); spans.push([at, at + c]); at += line.length + 1; } return spans; };
export function mutantsOf(src) {
  const spans = codeSpans(src), inCode = (i) => spans.some(([a, b]) => i >= a && i < b), out = [];
  for (const [from, to] of OPS) { let i = src.indexOf(from); while (i !== -1) { if (inCode(i)) out.push({ line: src.slice(0, i).split('\n').length, mutation: `${from.trim()} → ${to.trim()}`, source: src.slice(0, i) + to + src.slice(i + from.length) }); i = src.indexOf(from, i + from.length); } }
  return out;
}
const hostile = () => { const c = {}; c.self = c; return [null, undefined, NaN, Infinity, '', '   ', [], {}, true, false, 10n, () => {}, 'x'.repeat(200000), new Array(200000).fill(0), c, { get x() { throw new Error('t'); } }, { toString() { throw new Error('t'); } }, -1, 0, { a: { b: null } }]; };
// a test file is run directly (node test/x.test.mjs: node:test runs it in this one process and exits non-zero when a test
// fails), so a timeout can kill the whole tree; a mutant that hangs counts as killed
const run = (cmd, args, cwd, ms) => new Promise((res) => {
  const p = spawn(cmd, args, { cwd, stdio: 'ignore', windowsHide: true });
  const t = setTimeout(() => { if (process.platform === 'win32') spawn('taskkill', ['/pid', String(p.pid), '/T', '/F'], { stdio: 'ignore' }); else p.kill('SIGKILL'); }, ms);
  p.on('exit', (code) => { clearTimeout(t); res(code === null ? 1 : code); });
});
const runTests = async (tests, cwd, ms) => { for (const t of tests) { const code = await run(process.execPath, [t], cwd, ms); if (code !== 0) return code; } return 0; };

if (process.argv[1] && resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname.replace(/^\/(\w:)/, '$1'))) {
  const a = process.argv.slice(2), check = a.includes('--check'), only = a.includes('--only') ? a[a.indexOf('--only') + 1] : null, J = +(a.includes('--jobs') ? a[a.indexOf('--jobs') + 1] : Math.max(1, cpus().length - 1));
  const root = process.cwd(), base = existsSync('deep-gate.baseline.json') ? JSON.parse(readFileSync('deep-gate.baseline.json', 'utf8')) : [];
  const record = existsSync('data/deep-gate.json') ? JSON.parse(readFileSync('data/deep-gate.json', 'utf8')) : { files: {} };
  const copies = Array.from({ length: J }, (_, j) => { const d = join(tmpdir(), `live-weights-gate-${process.pid}-${j}`); rmSync(d, { recursive: true, force: true }); mkdirSync(d); for (const f of ['src', 'test', 'scripts', 'data', 'package.json']) if (existsSync(f)) cpSync(f, join(d, f), { recursive: true }); return d; });
  let dirty = false;
  for (const [file, tests] of DEEP) {
    if (only && only !== file) continue;
    const src = readFileSync(file, 'utf8'), ms = mutantsOf(src), t0 = Date.now();
    const base0 = await runTests(tests, copies[0], 120000);
    if (base0 !== 0) { console.log(`${file}: its tests fail before any mutant; not gated`); dirty = true; continue; }
    const results = new Array(ms.length); let next = 0;
    await Promise.all(copies.map(async (dir) => {
      while (next < ms.length) {
        const i = next++, m = ms[i];
        writeFileSync(join(dir, file), m.source);
        const code = await runTests(tests, dir, 60000);
        results[i] = code !== 0;
        writeFileSync(join(dir, file), src);
      }
    }));
    const survived = [], ignored = [];
    ms.forEach((m, i) => { if (results[i]) return; const snippet = src.split('\n')[m.line - 1].trim().slice(0, 120), b = base.find((e) => e.file === file && e.mutation === m.mutation && e.snippet === snippet); (b ? ignored : survived).push({ line: m.line, mutation: m.mutation, snippet, ...(b ? { reason: b.reason } : {}) }); });
    // fuzz: every exported function, every hostile input
    const mod = await import(pathToFileURL(join(root, file)).href + '?' + Date.now()), throws = [];
    for (const [name, fn] of Object.entries(mod)) { if (typeof fn !== 'function') continue; for (const x of hostile()) { try { await fn(x); } catch (e) { throws.push(`${name}(${typeof x})`); break; } } }
    const fns = Object.values(mod).filter((f) => typeof f === 'function').length;
    const clean = survived.length === 0 && throws.length === 0;
    record.files[file] = { total: ms.length, killed: ms.length - survived.length - ignored.length, survived: survived.length, ignored: ignored.length, fuzzFns: fns, fuzzThrows: throws, clean, seconds: Math.round((Date.now() - t0) / 1000) };
    console.log(`${clean ? 'CLEAN' : 'NOT CLEAN'} ${file}: ${ms.length - survived.length - ignored.length}/${ms.length} killed, ${ignored.length} reviewed-equivalent, fuzz ${fns - new Set(throws.map((t) => t.split('(')[0])).size}/${fns} never throw · ${record.files[file].seconds}s`);
    for (const s of survived) console.log(`  SURVIVED line ${s.line}: ${s.mutation} :: ${s.snippet}`);
    for (const t of throws) console.log(`  THROWS ${t}`);
    if (!clean) dirty = true;
  }
  for (const d of copies) rmSync(d, { recursive: true, force: true });
  const rows = Object.values(record.files);
  Object.assign(record, { v: 'live-weights-deep-gate/1', operators: OPS.map(([f, t]) => `${f.trim()} → ${t.trim()}`), total: rows.reduce((s, r) => s + r.total, 0), killed: rows.reduce((s, r) => s + r.killed, 0), survived: rows.reduce((s, r) => s + r.survived, 0), ignored: rows.reduce((s, r) => s + r.ignored, 0), clean: rows.length === DEEP.length && rows.every((r) => r.clean), at: new Date().toISOString() });
  if (check) {
    // CI: every file gated here must be clean and match the committed counts
    const committed = JSON.parse(readFileSync('data/deep-gate.json', 'utf8')).files;
    for (const [file, r] of Object.entries(record.files)) { if (only && only !== file) continue; const c = committed[file]; if (!c || c.total !== r.total || c.killed !== r.killed || !r.clean) { console.log(`${file}: differs from data/deep-gate.json or not clean`); dirty = true; } }
    process.exit(dirty ? 1 : 0);
  }
  mkdirSync('data', { recursive: true }); writeFileSync('data/deep-gate.json', JSON.stringify(record, null, 1) + '\n');
  process.exit(dirty ? 1 : 0);
}
