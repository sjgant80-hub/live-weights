// gpu.test.mjs — the WebGPU kernel (page/gpu.js) held to the gated CPU kernel, in the installed Google Chrome, headless, on
// two WebGPU implementations: this machine's GPU (when it has one) and Chrome's software adapter, SwiftShader (which a CI
// runner has too). Every token's loss, answer, inner loss, η, α, β, the last logits, the state read back and written, reset,
// the frozen layer, exact ties, buffer sizes, the shared-memory and storage paths, the 2,048-token chunk, and models wider
// than one SIMD wave (test/gpu-harness.html). scripts/wgsl-gate.mjs is the mutation gate over the same battery.
// LW_GPU_FIRST=1 stops at the first disagreement (a mutation gate's test run needs only one).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { open, serve, browserPath } from './browser.mjs';

const root = new URL('..', import.meta.url).pathname.replace(/^\/(\w:)/, '$1');
const src = readFileSync(new URL('../page/gpu.js', import.meta.url), 'utf8');
export async function harness(args = []) {
  const srv = await serve(root), b = await open({ args });
  const p = await b.page(`${srv.url}/test/gpu-harness.html`);
  const adapter = await p.eval('(async () => { const a = navigator.gpu && await navigator.gpu.requestAdapter(); return a ? `${a.info.vendor} ${a.info.architecture}` : null; })()');
  return { p, adapter, close: async () => { await b.close(); srv.close(); } };
}

for (const [name, args] of [['this machine\'s GPU', []], ['SwiftShader', ['--use-webgpu-adapter=swiftshader']]]) {
  test(`the WebGPU kernel agrees with the gated kernel on every number it produces · ${name}`, async (t) => {
    if (!browserPath()) { t.skip('no Google Chrome here'); return; }
    const h = await harness(args);
    try {
      if (!h.adapter || (args.length === 0 && /swiftshader/.test(h.adapter))) { t.skip(`no ${name} adapter here`); return; }
      const r = await h.p.eval(`window.__battery(${JSON.stringify(src)}, { first: ${!!process.env.LW_GPU_FIRST} })`, 300000);
      assert.deepEqual(r.fails, [], `${r.nFails} disagreements on ${h.adapter}`);
      assert.ok(r.ok && r.checks > 100000, `${r.checks} checks`);
      assert.ok(r.worst < 2e-3, `worst gap ${r.worst}`);
    } finally { await h.close(); }
  });
}
