// make-corpus.mjs — the text the character model is pretrained on: public-domain books (Project Gutenberg texts, the
// licence header and footer cut off), the first 24 of the shelf by number, 64 KB from the middle of each. Records which.
//   node scripts/make-corpus.mjs <folder of pgNNNN.txt>
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
const dir = process.argv[2];
const files = readdirSync(dir).filter((f) => /^pg\d+\.txt$/.test(f)).sort((a, b) => parseInt(a.slice(2)) - parseInt(b.slice(2)));
const out = [], used = [];
for (const f of files) {
  if (used.length === 24) break;
  let t = readFileSync(join(dir, f), 'utf8').split('\r\n').join('\n');
  const s = t.search(/\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n/i), e = t.search(/\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG/i);
  if (s < 0 || e < 0) continue;
  t = t.slice(t.indexOf('\n', s) + 1, e).replace(/\n{3,}/g, '\n\n');
  if (!/^[\x00-\x7f]*$/.test(t.slice(0, 5000)) || t.length < 200000) continue;   // English-ASCII books of some length
  const mid = Math.floor(t.length / 2) - 32768, cut = t.slice(t.indexOf('\n\n', mid) + 2).slice(0, 65536);
  out.push(cut.slice(0, cut.lastIndexOf('\n') + 1)); used.push(f.replace(/\.txt$/, ''));
}
const text = out.join('\n');
writeFileSync(new URL('../data/corpus.txt', import.meta.url), text);
writeFileSync(new URL('../data/corpus.json', import.meta.url), JSON.stringify({ source: 'Project Gutenberg (public domain), header and footer removed', books: used, bytes: text.length, sha256: createHash('sha256').update(text).digest('hex') }, null, 1) + '\n');
console.log(used.length, 'books', text.length, 'bytes');
