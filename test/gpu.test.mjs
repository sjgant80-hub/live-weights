// gpu.test.mjs — the WebGPU kernel (page/gpu.js) held to the gated CPU kernel, in the installed Chrome or Edge, headless, on
// this machine's GPU: every token's loss, answer, inner loss, η, α, β, the last logits, the state read back and written,
// reset, the frozen layer, the shared-memory and storage paths, on the needle, rules and text models (test/gpu-harness.html).
// Where no browser or no WebGPU adapter is present (a CI runner) it is skipped, and says so; scripts/wgsl-gate.mjs is the
// mutation gate over the same battery, its record in data/wgsl-gate.json bound to page/gpu.js's bytes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { open, serve, browserPath } from './browser.mjs';

const root = new URL('..', import.meta.url).pathname.replace(/^\/(\w:)/, '$1');
export async function harness() {
  const srv = await serve(root), b = await open();
  const p = await b.page(`${srv.url}/test/gpu-harness.html`);
  const hasGpu = await p.eval('(async () => !!(navigator.gpu && await navigator.gpu.requestAdapter()))()');
  return { p, hasGpu, close: async () => { await b.close(); srv.close(); } };
}

test('the WebGPU kernel agrees with the gated kernel on every number it produces', async (t) => {
  if (!browserPath()) { t.skip('no Chrome or Edge here'); return; }
  const h = await harness();
  try {
    if (!h.hasGpu) { t.skip('no WebGPU adapter here'); return; }
    const r = await h.p.eval(`window.__battery(${JSON.stringify(readFileSync(new URL('../page/gpu.js', import.meta.url), 'utf8'))})`, 120000);
    assert.deepEqual(r.fails, [], `${r.nFails} disagreements`);
    assert.ok(r.ok && r.checks > 20000, `${r.checks} checks`);
    assert.ok(r.worst < 2e-3, `worst gap ${r.worst}`);
  } finally { await h.close(); }
});
