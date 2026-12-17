// make-page.mjs — build index.html in two steps.
//   1 build()   page/template.html with every kernel inlined byte for byte in its own scope (its import lines rewritten
//               to read the scopes before it, its "export " keywords and default-export line dropped), then the page script
//   2 bake()    run that same page script here, over a stand-in for the page, and write what it renders (every number,
//               receipt and row from the recorded run) into the HTML. So the page reads the same with scripts off,
//               and nothing ships as a bare placeholder: a value no run has measured reads "not measured yet".
// In the browser the script renders again from the same data. test/page.test.mjs checks index.html is this build exactly.
//   node scripts/make-page.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

// [namespace, file] in dependency order; each module may import only from the ones above it
export const KERNELS = [
  // the house kit (the crystal and the motion), as vendored, then this repository's own kernels in dependency order
  ['CRYSTAL', 'vendor/house/crystal.js'], ['HOUSE', 'vendor/house/house.js'],
  ['NN', 'src/nn.mjs'], ['TAPE', 'src/tape.mjs'], ['TTT', 'src/ttt.mjs'], ['TASKS', 'src/tasks.mjs'], ['FUSED', 'src/fused.mjs'], ['CLAIMS', 'src/claims.mjs'],
];
// the kernels a worker or the offline runner needs, as source text (the page builds them into a Blob or a file)
export const PORTABLE = ['NN', 'TAPE', 'TTT', 'TASKS', 'FUSED'];
// the trained models the page runs, from data/models/
export const MODELS = ['needle-ttt', 'needle-attn', 'rules-ttt', 'rules-attn', 'rules-frozen', 'text-ttt'];
// what bake() writes into the page: these ids, and every data-bind
export const BAKED = ['facet', 'receipts', 'claimStack', 'runTables', 'traceEta'];
const LF = (s) => s.split('\r\n').join('\n');
const nsOf = (spec, from) => {
  const name = spec.split('/').pop();
  const hit = KERNELS.find(([, f]) => f.split('/').pop() === name);
  if (!hit) throw new Error(`${from}: cannot inline the import of ${spec}`);
  return hit[0];
};
// rewrite(line, from) → the import line as a read of an earlier scope, or null when the line is not an import
export function rewrite(line, from) {
  let m = line.match(/^import\s+\{([^}]*)\}\s+from\s+'([^']+)';\s*$/);
  if (m) return `const { ${m[1].split(',').map((s) => s.trim()).filter(Boolean).map((s) => s.replace(/^(\w+)\s+as\s+(\w+)$/, '$1: $2')).join(', ')} } = ${nsOf(m[2], from)};`;
  m = line.match(/^import\s+(\w+)\s+from\s+'([^']+)';\s*$/);
  // a kernel imported under its own scope name needs no line: the scope above is already in reach under that name
  if (m) return m[1] === nsOf(m[2], from) ? `// ${m[1]}: the scope above, under the same name` : `const ${m[1]} = ${nsOf(m[2], from)};`;
  return null;
}
// body(src, file) → the module as page code, and the names it exports
export function body(src, file) {
  const names = [...LF(src).matchAll(/^export (?:async )?(?:function|const|let|class) (\w+)/gm)].map((m) => m[1]);
  const code = LF(src).split('\n').filter((l) => !l.startsWith('export default ')).map((l) => rewrite(l, file) ?? l).join('\n').replace(/^export /gm, '').trim();
  return { code, names };
}
export function build(root = '.') {
  const read = (p) => LF(readFileSync(`${root}/${p}`, 'utf8'));
  const scoped = KERNELS.map(([ns, file]) => {
    const { code, names } = body(read(file), file);
    if (/<\/script|<!--/i.test(code)) throw new Error(`${file} holds a sequence that would end an inline script`);
    return [ns, `// ${file}, inlined byte for byte (imports read the scopes above; export removed)\nconst ${ns} = (() => {\n${code}\n${'return'} { ${names.join(', ')} };\n})();`];
  });
  const kernels = scoped.map(([, c]) => c).join('\n\n');
  const portable = scoped.filter(([ns]) => PORTABLE.includes(ns)).map(([, c]) => c).join('\n\n');
  const json = (o) => JSON.stringify(o).replace(/</g, '\\u003c').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
  const opt = (p) => { try { return JSON.parse(read(p)); } catch { return null; } };
  const data = { run: opt('data/run.json'), models: Object.fromEntries(MODELS.map((m) => [m, opt(`data/models/${m}.json`)])), corpus: opt('data/corpus.json'), sample: read('data/sample.txt') };
  return read('page/template.html').replace('/*HOUSE_CSS*/', () => read('vendor/house/house.css').trim()).replace('/*PAGE_CSS*/', () => read('page/style.css').trim())
    .replace('/*EXPLAINERS*/', () => read('page/explainers.html').trim()).replace('/*KERNELS*/', () => kernels)
    .replace('/*SOURCES*/', () => `// the portable kernels as text, for the training worker and the offline runner\nconst SOURCES = ${json(portable)};`)
    .replace('/*DATA*/', () => json(data)).replace('/*APP*/', () => read('page/gpu.js').trim() + '\n\n' + read('page/app.js').trim());
}

const escText = (s) => String(s ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
let runs = 0, lastBuild = null;
// the page script's own handles from the last bake (its export and runner builders, the inlined kernels), for the tests
export const pageBuild = () => lastBuild;
// bake(html, root) → the html with what the page script renders written into it
export async function bake(html, root = '.') {
  const made = new Map(), binds = new Map();
  const initial = {};
  for (const m of html.matchAll(/<input[^>]*\sid="([^"]+)"[^>]*>/g)) initial[m[1]] = (m[0].match(/\svalue="([^"]*)"/) || [, ''])[1];
  for (const m of html.matchAll(/<select[^>]*\sid="([^"]+)"[^>]*>\s*<option value="([^"]*)"/g)) initial[m[1]] = m[2];
  for (const m of html.matchAll(/<textarea[^>]*\sid="([^"]+)"[^>]*>([^<]*)<\/textarea>/g)) initial[m[1]] = m[2];
  const stub = (key, into) => {
    if (into.has(key)) return into.get(key);
    const e = { id: key, _html: null, value: initial[key] ?? '', style: {}, dataset: {}, disabled: false, addEventListener() {}, click() {}, querySelector() { return stub(`${key}/child`, new Map()); } };
    Object.defineProperty(e, 'innerHTML', { get() { return e._html ?? ''; }, set(v) { e._html = String(v); } });
    Object.defineProperty(e, 'textContent', { get() { return e._html ?? ''; }, set(v) { e._html = escText(v); } });
    into.set(key, e);
    return e;
  };
  const doc = {
    documentElement: { dataset: {} }, getElementById: (id) => stub(id, made), addEventListener() {}, createElement: () => stub('created', new Map()),
    querySelectorAll: (sel) => { const m = sel.match(/^\[data-bind="([^"]+)"\]$/); return m ? [stub(m[1], binds)] : []; },
  };
  const g = globalThis, keep = { document: g.document, window: g.window, fetch: g.fetch, ls: Object.getOwnPropertyDescriptor(g, 'localStorage') };
  const local = { getItem: () => null, setItem() {}, removeItem() {} };
  g.document = doc; g.window = g;
  try { Object.defineProperty(g, 'localStorage', { value: local, configurable: true, writable: true }); } catch { /* the script guards every use */ }
  g.fetch = async (p) => { try { const text = readFileSync(`${root}/${p}`, 'utf8'); return { ok: true, json: async () => JSON.parse(text), text: async () => text }; } catch { return { ok: false, json: async () => null, text: async () => '' }; } };
  try {
    const code = html.slice(html.indexOf('<script type="module">') + 22, html.lastIndexOf('</script>'));
    await import('data:text/javascript;base64,' + Buffer.from(`${code}\n// bake ${++runs}`).toString('base64'));
    await g.__build.ready;
    lastBuild = g.__build;
  } finally {
    g.document = keep.document; g.window = keep.window; g.fetch = keep.fetch;
    try { if (keep.ls) Object.defineProperty(g, 'localStorage', keep.ls); else delete g.localStorage; } catch { /* leave it */ }
  }
  let out = html;
  const put = (attr, key, value) => {
    const re = new RegExp(`(<([a-z0-9]+)\\b[^>]*\\s${attr}="${key.replace(/[.$]/g, '\\$&')}"[^>]*>)[^<]*(</\\2>)`, 'g');
    let n = 0;
    out = out.replace(re, (m, open, tag, close) => { n++; return open + value + close; });
    if (n === 0) throw new Error(`bake: no plain-text element on the page for ${attr}="${key}"`);
  };
  for (const id of BAKED) { const e = made.get(id); if (!e || e._html === null) throw new Error(`bake: the script rendered nothing into #${id}`); put('id', id, e._html); }
  for (const [key, e] of binds) if (e._html !== null) put('data-bind', key, e._html);
  return out;
}
export async function page(root = '.') { return bake(build(root), root); }

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  writeFileSync('index.html', await page());
  console.log('index.html built and baked');
}
