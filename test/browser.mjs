// browser.mjs — drive the installed Google Chrome headless over the DevTools protocol, with WebGPU on, for the GPU tests.
// Chrome only, never another browser: headless (--headless=new, no window), a throwaway profile deleted on close, the
// repository served on 127.0.0.1 only. Nothing is downloaded. open() → { page(url) → { eval(expr) }, close() }.
import { spawn } from 'node:child_process';
import { createServer, get } from 'node:http';
import { mkdtempSync, readFileSync, existsSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, extname, normalize } from 'node:path';

const CANDIDATES = ['C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'];
export const browserPath = () => CANDIDATES.find((p) => existsSync(p) && /chrome/i.test(p) && !/edge/i.test(p)) || null;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.txt': 'text/plain', '.css': 'text/css' };

// serve(root) → { url, close }: the repository's files, GET only, on 127.0.0.1
export function serve(root, extra = {}) {
  const srv = createServer((req, res) => {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (extra[path] != null) { res.writeHead(200, { 'content-type': TYPES[extname(path)] || 'text/plain', 'cache-control': 'no-store' }); res.end(extra[path]); return; }
    const f = normalize(join(root, path)); if (!f.startsWith(normalize(root)) || !existsSync(f)) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'content-type': TYPES[extname(f)] || 'application/octet-stream', 'cache-control': 'no-store' }); res.end(readFileSync(f));
  });
  return new Promise((ok) => srv.listen(0, '127.0.0.1', () => ok({ url: `http://127.0.0.1:${srv.address().port}`, close: () => { srv.closeAllConnections?.(); srv.close(); }, extra })));
}

// open(opt): up to three tries (a loaded machine can take a while to start a browser)
export async function open(opt = {}) { for (let i = 0; ; i++) { try { return await openOnce(opt); } catch (e) { if (i >= 2) throw e; } } }
async function openOnce(opt = {}) {
  const exe = browserPath(); if (!exe) throw new Error('no Google Chrome on this machine');
  const dir = mkdtempSync(join(tmpdir(), 'lw-browser-'));
  const args = ['--headless=new', `--user-data-dir=${dir}`, '--remote-debugging-port=0', '--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-background-networking', '--disable-sync', '--mute-audio', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', ...(process.env.LW_BROWSER_ARGS ? process.env.LW_BROWSER_ARGS.split(' ') : []), ...(opt.args || []), 'about:blank'];
  const proc = spawn(exe, args, { stdio: 'ignore', windowsHide: true });
  let port = null;
  for (let i = 0; i < 600 && !port; i++) { await new Promise((r) => setTimeout(r, 100)); try { port = readFileSync(join(dir, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {} }
  if (!port) { if (process.platform === 'win32') spawn('taskkill', ['/pid', String(proc.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true }).unref(); else proc.kill('SIGKILL'); throw new Error('the browser did not start'); }
  // node:http, not fetch: fetch's pooled socket would hold the caller open for a minute after the browser is gone
  const ver = await new Promise((ok, no) => get({ host: '127.0.0.1', port: +port, path: '/json/version', agent: false }, (r) => { let d = ''; r.on('data', (c) => (d += c)); r.on('end', () => ok(JSON.parse(d))); }).on('error', no));
  const ws = new WebSocket(ver.webSocketDebuggerUrl); await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
  let id = 0; const wait = new Map();
  ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id && wait.has(m.id)) { const w = wait.get(m.id); wait.delete(m.id); m.error ? w.no(new Error(m.error.message)) : w.ok(m.result); } };
  const send = (method, params = {}, sessionId) => new Promise((ok, no) => { const i = ++id; wait.set(i, { ok, no }); ws.send(JSON.stringify({ id: i, method, params, sessionId })); });
  const page = async (url) => {
    const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
    await send('Runtime.enable', {}, sessionId); await send('Page.enable', {}, sessionId);
    await send('Page.navigate', { url }, sessionId);
    for (let i = 0; i < 300; i++) { const r = await send('Runtime.evaluate', { expression: 'document.readyState === "complete" && !!window.__ready', returnByValue: true }, sessionId); if (r.result.value) break; await new Promise((r2) => setTimeout(r2, 50)); }
    const evaluate = async (expression, ms = 60000) => {
      let timer; const r = await Promise.race([send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId), new Promise((_, no) => { timer = setTimeout(() => no(new Error('timeout')), ms); })]).finally(() => clearTimeout(timer));
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      return r.result.value;
    };
    return { eval: evaluate, close: () => send('Target.closeTarget', { targetId }) };
  };
  proc.unref();
  // close: the whole browser tree, then its throwaway profile; nothing here keeps the caller alive
  // the DevTools socket is closed and its close handshake awaited BEFORE the browser goes (or the socket lingers a minute)
  const close = async () => { try { const done = new Promise((r) => { ws.onclose = r; setTimeout(r, 2000).unref(); }); ws.close(); await done; } catch {} if (process.platform === 'win32') { const k = spawn('taskkill', ['/pid', String(proc.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true }); k.unref(); } else { try { proc.kill('SIGKILL'); } catch {} } const t = setTimeout(() => { try { rmSync(dir, { recursive: true, force: true }); } catch {} }, 1500); t.unref(); };
  return { page, close };
}
