// recall.mjs — the weave's grounded recall: the user's own notes, searched, and an answer that is a real passage of them or an honest "I don't
// have that". The retrieve → ground → quote-or-refuse turn of kar-grounded-chat's kernel (grounded.mjs: terms, BM25, coverage, rank, the quote
// and refusal checks), ported here as pure functions with no model: the weave has no text generator, so its answer is EXTRACTIVE: the sentence
// of the best note that covers the question, in quotation marks, with the note named. Whatever it quotes is checked by the same quotesGrounded
// that checks a language model's answer in kar-grounded-chat.
//   index = buildIndex(items)          once over the user's notes
//   recall(index, items, topics, q)    → { refused, answer, quote, source, sources, missing, coverage }
// Pure and total: hostile input (non-strings, getters, non-arrays) never throws.
const STOP = new Set(('a an and are as at be but by do does did for from had has have how i if in into is it its me my of on or our so that the their them then there these they this to us was we were what when where which who why will with you your about can could would should tell said say any all not no yes ok read been being more most some than too very just also like get got let lets one two').split(/\s+/));
const uniq = (a) => [...new Set(a)];
const str = (x) => { try { return typeof x === 'string' ? x : x == null ? '' : String(x); } catch { return ''; } };
const arr = (x) => (Array.isArray(x) ? x : []);
const prop = (o, k) => { try { return o == null ? undefined : o[k]; } catch { return undefined; } };
const norm = (s) => str(s).toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();

export const REFUSAL = "I don't have that in my memory.";
export const MIN_COVERAGE = 0.75;  // fixed on the development books, before the seal

/** terms(text) → the content words of a text, lower-cased, plural s dropped, stop words and one or two letter fragments dropped */
export function terms(text) {
  const out = [];
  for (let w of str(text).toLowerCase().match(/[a-z0-9]+/g) || []) {
    if (w.length > 3 && w.endsWith('s') && !w.endsWith('ss')) w = w.slice(0, -1);
    if (w.length < 3 && !/^\d+$/.test(w)) continue;
    if (STOP.has(w)) continue;
    out.push(w);
  }
  return out;
}

/** buildIndex(docs) → a BM25 index over [{ text }] */
export function buildIndex(docs) {
  const list = arr(docs), post = new Map(), len = new Array(list.length);
  let total = 0;
  list.forEach((d, i) => {
    const t = terms(prop(d, 'text')); len[i] = t.length; total += t.length;
    const tf = new Map(); for (const w of t) tf.set(w, (tf.get(w) || 0) + 1);
    for (const [w, c] of tf) { if (!post.has(w)) post.set(w, []); post.get(w).push([i, c]); }
  });
  return { n: list.length, post, len, avg: total / (list.length || 1) };
}

/** search(index, query, n) → [{ i, score }] the n best documents by BM25 */
export function search(index, query, n = 20, { k1 = 1.2, b = 0.75 } = {}) {
  if (!index || !(index.post instanceof Map)) return [];
  const sc = new Map();
  for (const w of uniq(terms(query))) {
    const p = index.post.get(w); if (!p) continue;
    const idf = Math.log(1 + (index.n - p.length + 0.5) / (p.length + 0.5));
    for (const [i, c] of p) sc.set(i, (sc.get(i) || 0) + (idf * c) / (c + k1 * (1 - b + (b * index.len[i]) / index.avg)));
  }
  return [...sc.entries()].sort((x, y) => y[1] - x[1] || x[0] - y[0]).slice(0, n).map(([i, score]) => ({ i, score }));
}

/** coverage(question, text) → the share of the question's distinct content terms that the text contains, 0..1 */
export function coverage(question, text) {
  const q = uniq(terms(question)); if (!q.length) return 0;
  const have = new Set(terms(text));
  return q.filter((w) => have.has(w)).length / q.length;
}

/** missingTerms(question, chunks) → the question's terms that appear in none of the chunks: what the memory cannot support */
export function missingTerms(question, chunks) {
  const have = new Set(); for (const c of arr(chunks)) for (const w of terms(prop(c, 'text'))) have.add(w);
  return uniq(terms(question)).filter((w) => !have.has(w));
}

/** sentences(text) → the sentences of a text, whitespace collapsed (a sentence ends at . ! ? and the space after it) */
export function sentences(text) {
  return str(text).replace(/\s+/g, ' ').trim().split(/(?<=[.!?])\s+/).filter((s) => s.length > 0);
}

/** bestQuote(text, question, max) → the stretch of the note that answers the question: the sentence (or two together) holding the most of the
 *  question's terms, whole words, verbatim, at most max characters */
export function bestQuote(text, question, max = 320) {
  const q = new Set(terms(question)), ss = sentences(text);
  if (!ss.length) return '';
  const hit = (s) => new Set(terms(s).filter((w) => q.has(w))).size;
  let bi = 0, bh = -1;
  ss.forEach((s, i) => { const h = hit(s); if (h > bh) { bh = h; bi = i; } });
  let out = ss[bi];
  if (out.length < max / 2 && bi + 1 < ss.length && out.length + 1 + ss[bi + 1].length <= max) out = out + ' ' + ss[bi + 1];
  if (out.length > max) {
    const low = out.toLowerCase(); let pos = -1;
    for (const w of q) { const i = low.indexOf(w); if (i !== -1 && (pos === -1 || i < pos)) pos = i; }
    let a = Math.max(0, pos - Math.floor(max / 4));
    if (a > 0) { const sp = out.indexOf(' ', a); if (sp !== -1) a = sp + 1; }
    let z = Math.min(out.length, a + max);
    if (z < out.length) { const sp = out.lastIndexOf(' ', z); if (sp > a) z = sp; }
    out = out.slice(a, z);
  }
  return out.replace(/["“”]/g, "'");
}

/** isRefusal(answer) → whether the answer says it does not have it */
export function isRefusal(answer) { return /\bi (do not|don't|dont) have (that|this|it|anything)\b[^.]*\bmemory\b/i.test(str(answer)); }

/** quotesIn(answer) → the segments the answer puts in quotation marks, three words or longer */
export function quotesIn(answer) {
  const out = [];
  for (const m of str(answer).matchAll(/["“”]([^"“”\n]{1,400}?)["“”]/g)) if (norm(m[1]).split(' ').length >= 3) out.push(m[1]);
  return out;
}

/** quotesGrounded(answer, chunks, question) → { ok, ungrounded }: every quotation in the answer must be verbatim in a chunk (or be the question's own words, or the refusal) */
export function quotesGrounded(answer, chunks, question) {
  const hay = norm(arr(chunks).map((c) => str(prop(c, 'text'))).join(' ')), qn = norm(question), allow = [norm(REFUSAL), norm(REFUSAL.replace("don't", 'do not'))];
  const bad = quotesIn(answer).filter((q) => { const n = norm(q); return !(hay.includes(n) || qn.includes(n) || allow.some((a) => a.includes(n))); });
  return { ok: bad.length === 0, ungrounded: bad };
}

/** citesSource(answer, chunks) → whether the answer names a source: a tag [M1], or a source name of six letters or more */
export function citesSource(answer, chunks) {
  const a = str(answer), an = norm(a);
  if (/\[M\d+\]/.test(a)) return true;
  return arr(chunks).some((c) => str(prop(c, 'source')).split(' · ').some((part) => { const s = norm(part); return s.length >= 6 && an.includes(s); }));
}

/** rank(question, cands, { n, minCoverage }) → the candidates [{ text, source, id, pos }] covering at least minCoverage of the question, most covering first (ties: the retriever's order), at most n, no duplicate text */
export function rank(question, cands, { n = 3, minCoverage = MIN_COVERAGE } = {}) {
  const seen = new Set(), out = [];
  arr(cands).forEach((c, pos) => {
    const text = prop(c, 'text');
    if (typeof text !== 'string' || !text.trim()) return;
    const key = text.replace(/\s+/g, ' ').trim().slice(0, 200);
    if (seen.has(key)) return; seen.add(key);
    const cov = coverage(question, text);
    if (cov >= minCoverage) out.push({ text, source: prop(c, 'source'), id: prop(c, 'id'), topic: prop(c, 'topic'), coverage: cov, pos });
  });
  out.sort((a, b) => b.coverage - a.coverage || a.pos - b.pos);
  return out.slice(0, Math.max(0, Number(n) || 0));
}

/** recall(index, items, topics, question, opts) → the turn: retrieve (BM25 over the notes), rank by how much of the question each note covers, then either
 *  quote the best note and name it, or refuse. items[i] is the note the index's document i was built from. */
export function recall(index, items, topics, question, { n = 3, minCoverage = MIN_COVERAGE, pool = 20 } = {}) {
  const its = arr(items), q = str(question);
  const hits = search(index, q, pool).map(({ i }) => its[i]).filter((it) => it && typeof prop(it, 'text') === 'string');
  const name = (it) => str(arr(topics)[prop(it, 'topic')]) || 'your notes';
  const cands = hits.map((it) => ({ text: it.text, id: it.id, topic: it.topic, source: `${name(it)} · note ${it.id}` }));
  const top = rank(q, cands, { n, minCoverage });
  const missing = missingTerms(q, top);
  if (!top.length) {
    const near = hits[0];
    const nearest = near ? ` The nearest note is ${name(near)} (note ${near.id}), which holds ${Math.round(100 * coverage(q, near.text))}% of the words you used.` : '';
    return { refused: true, answer: REFUSAL + nearest, quote: null, source: null, sources: [], missing: uniq(terms(q)), coverage: near ? coverage(q, near.text) : 0 };
  }
  const b = top[0], quote = bestQuote(b.text, q), also = top.slice(1).map((x) => x.source);
  const answer = `From your notes, ${b.source}: "${quote}"` + (also.length ? ` Also in: ${also.join('; ')}.` : '');
  return { refused: false, answer, quote, source: { id: b.id, topic: b.topic, name: name(b), label: b.source }, sources: top.map((x) => ({ id: x.id, topic: x.topic, coverage: x.coverage })), missing, coverage: b.coverage };
}

/** verdict(res, items, question) → the check on a recall turn: refused, cited, quotesOk, and whether the quote sits verbatim inside the note it names */
export function verdict(res, items, question) {
  const its = arr(items), r = res || {}, chunks = arr(r.sources).map((s) => { const it = its.find((x) => x && x.id === s.id); return { text: it ? it.text : '', source: `${str(r.source && r.source.name)} · note ${s.id}` }; });
  const g = quotesGrounded(r.answer, chunks, question), named = r.source ? its.find((x) => x && x.id === r.source.id) : null;
  return { refused: isRefusal(r.answer), cited: citesSource(r.answer, chunks), quotesOk: g.ok, ungrounded: g.ungrounded, inNamedNote: !!(named && r.quote && norm(named.text).includes(norm(r.quote))) };
}

export default { terms, buildIndex, search, coverage, missingTerms, sentences, bestQuote, isRefusal, quotesIn, quotesGrounded, citesSource, rank, recall, verdict, REFUSAL, MIN_COVERAGE };
