import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { page, pageBuild } from '../scripts/make-page.mjs';

const ROOT = fileURLToPath(new URL('..', import.meta.url)).replace(/[\\/]$/, '');
test('the export and the offline runner: read on the page, saved, read on and written from in a plain Node process', async () => {
  await page(ROOT);
  const B = pageBuild(), sample = readFileSync(join(ROOT, 'data/sample.txt'), 'utf8');
  assert.ok(B && typeof B.exportBundle === 'function' && typeof B.runnerFile === 'function');
  // read the sample as the page does (the gated kernel), keep the fast state, export
  const m = B.TTT.fromJSON(B.DATA.models['text-ttt']), r = B.FUSED.runner(m, { f32: true }), ids = B.TASKS.encode(sample.slice(0, 3000));
  for (const t of ids) r.step(t, false);
  B.OWN.snap = r.snapshot(); B.OWN.read = { chars: ids.length };
  const bundle = B.exportBundle();
  assert.equal(bundle.format, 'live-weights-export/1'); assert.equal(bundle.credits.length, 2);
  assert.match(bundle.credits[0], /Konomi architecture, created by Thomas Frumkin/); assert.match(bundle.credits[1], /Gary W\. Floyd/);
  assert.deepEqual(bundle.fast.recent, [...B.OWN.snap.recent]); assert.equal(bundle.fast.filled, 3);
  const dir = mkdtempSync(join(tmpdir(), 'lw-export-'));
  try {
    writeFileSync(join(dir, 'model.json'), JSON.stringify(bundle)); writeFileSync(join(dir, 'runner.mjs'), B.runnerFile()); writeFileSync(join(dir, 'more.txt'), sample.slice(3000));
    const out = spawnSync(process.execPath, [join(dir, 'runner.mjs'), join(dir, 'model.json'), join(dir, 'more.txt'), '--write', '80', '--save', join(dir, 'after.json')], { encoding: 'utf8' });
    assert.equal(out.status, 0, out.stderr);
    const lines = out.stdout.trim().split('\n'), scored = lines.filter((l) => l.startsWith('characters '));
    assert.equal(scored.length, 10, 'bits per character for each tenth');
    for (const l of scored) { const b = Number(l.split(' ').pop()); assert.ok(b > 1 && b < 8, l); }
    assert.ok(lines.some((l) => l.startsWith('saved ')));
    // the runner reads on from the page's state exactly as the gated kernel does
    const r2 = B.FUSED.runner(m, { f32: true, from: B.OWN.snap }), more = B.TASKS.encode(sample.slice(3000)), tenth = Math.floor(more.length / 10);
    let s = 0; for (let t = 0; t < tenth; t++) { const lg = r2.step(more[t], true); let mx = -Infinity; for (const x of lg) mx = Math.max(mx, x); let z = 0; for (const x of lg) z += Math.exp(x - mx); s += Math.log(z) + mx - lg[more[t + 1]]; }
    assert.equal(scored[0], `characters ${tenth} bits per character ${(s / tenth / Math.LN2).toFixed(3)}`);
    const after = JSON.parse(readFileSync(join(dir, 'after.json'), 'utf8'));
    assert.notEqual(after.fast.M1, bundle.fast.M1, 'it kept learning offline'); assert.equal(after.fast.recent.length, 3);
    // and the saved file loads back as a model
    assert.ok(B.TTT.fromJSON(after.model));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
