// cite.mjs — the store's GENERAL checker: quote it or refuse it.
//
// Until now this end had exactly one checker, for the chemical elements, so every other claim came back held as an
// unverified proposal (farend.mjs: "this end has no checker for this kind of claim"). A trust rail that can only
// check one special case is not a trust rail. This is the cure: a claim of ANY kind is checked the one way a claim
// can be checked without a model — by reading its words back out of a real source at a real place. The reading
// itself is the-weave's grounded recall (src/recall.mjs: terms, coverage, sentences, bestQuote), which is the same
// cite-or-refuse turn that checks a language model's answer in kar-grounded-chat. No model runs here.
//
//   citeChecker({ sources, minCoverage })  → check(record) for farend.receive, bound to ONE owner's sources
//   readsBack(passage, claimed, question)  → { ok, quote, coverage } the one reading this rests on
//   locate(source, method)                 → the passage a check_method points at, or null
//
// THE RULE: `retained` only when the claimed words read back out of the named source. Anything else is REFUSED —
// not held, not proposed. An unsupported claim that waits in a store as a "proposal" is how a store fills with
// things nobody checked; the honest answer to "I cannot find this in your sources" is no.
//
// ONE STORE PER OWNER: a checker is built from one owner's sources and can see no others. A shared format is not a
// shared bucket — two owners' corpora cannot meet inside one checker, because a checker holds exactly one corpus.
// Pure and total: nothing here throws, whatever it is handed; a hostile record earns a refusal, never an exception.
import { terms, coverage, sentences, MIN_COVERAGE } from './weave-recall.mjs';

export const DOMAIN = Object.freeze({
  id: 'cite/1',
  subjects: 'any claim whose words can be read back out of a source the owner holds',
  method: 'the claimed words are found in the named source at the place the check method gives, read back verbatim or covered to the bar',
});

const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
const str = (x) => { try { return typeof x === 'string' ? x : x == null ? '' : String(x); } catch { return ''; } };
const fold = (s) => str(s).toLowerCase().replace(/\s+/g, ' ').trim();
const squash = (s) => fold(s).replace(/[^a-z0-9 ]+/g, '');

/** locate(source, method) → the passage a check_method points at, or the whole source when it points at no part of it. */
export function locate(source, method) {
  const text = str(source), m = fold(method);
  if (text === '') return null;
  // a page: "page 3" / "p. 3" — pages are separated by a form feed when the source has them
  const page = /\b(?:page|p\.?)\s*(\d{1,5})\b/.exec(m);
  if (page) {
    const pages = text.split('\f');
    if (pages.length > 1) { const i = Number(page[1]) - 1; return i >= 0 && i < pages.length ? pages[i] : null; }
  }
  // a line: "line 12" / "row 26"
  const line = /\b(?:line|row)\s*(\d{1,7})\b/.exec(m);
  if (line) { const rows = text.split('\n'); const i = Number(line[1]) - 1; return i >= 0 && i < rows.length ? rows[i] : null; }
  // a named part: "clause 14.2", "section 3", "article 7" — the passage from that heading to the next like it
  const part = /\b(clause|section|article|paragraph|para|rule|item|step)\s*([0-9]+(?:\.[0-9]+)*)/.exec(m);
  if (part) {
    const re = new RegExp('(^|\\n)\\s*' + part[1] + '\\s*' + part[2].replace(/\./g, '\\.') + '\\b', 'i');
    const at = re.exec(text);
    if (at === null) return null;
    const from = at.index + at[1].length;
    const nextRe = new RegExp('(^|\\n)\\s*' + part[1] + '\\s*[0-9]', 'ig');
    nextRe.lastIndex = from + 1;
    const next = nextRe.exec(text);
    return text.slice(from, next ? next.index : Math.min(text.length, from + 4000));
  }
  return text;   // the method names no part: the whole source is the passage
}

// COVERAGE IS A RETRIEVAL MEASURE, NOT A VERIFICATION ONE (proved here 2026-12-26, before this organ went anywhere).
// The first cut of this checker retained "the LANDLORD shall pay the water charges each quarter" against a clause
// that says "the TENANT shall pay the water charges each quarter": the weave's coverage scored it 86%, because a bag
// of words cannot tell who pays. A rail that keeps a reversed claim is worse than no rail. So coverage only FINDS the
// passage; what RETAINS a claim is reading it back in order: the claim's content words must appear as one
// unbroken run in the source's own content words. Swap one party for another and the run breaks, so it is refused.
// POLARITY (found by this organ's own test, 2026-12-26, before it went anywhere). The in-order run above retained
// "the tenant shall NOT pay the water charges" against a clause that says the tenant SHALL pay: `not` is a stop word,
// so the content-word run matched and the negation was invisible. A word that flips a claim is never a stop word
// here. The claim and the passage it is read back from must carry the same negation, or the claim is refused.
const NEGATORS = new Set(('not no never neither nor none without except unless cannot cant dont doesnt didnt wont shant isnt arent wasnt werent hasnt havent hadnt mustnt shouldnt wouldnt couldnt nothing nobody nowhere fail fails failed refuse refused deny denied exclude excluded excluding') .split(/\s+/));
const negationOf = (t) => {
  const out = [];
  for (const w of squash(t).split(' ')) if (NEGATORS.has(w)) out.push(w);
  return out.sort().join(' ');
};

export const runIn = (hay, need) => {
  if (need.length === 0 || need.length > hay.length) return -1;
  for (let i = 0; i + need.length <= hay.length; i++) {
    let hit = true;
    for (let j = 0; j < need.length; j++) if (hay[i + j] !== need[j]) { hit = false; break; }
    if (hit) return i;
  }
  return -1;
};

// A FIGURE IS NOT A SENTENCE (2026-12-26). A page says "139 — right, of 144 sealed problems it had never seen" and
// its receipt says "Right, of 144 sealed problems it had never seen: 139." The words are the same and the order is
// not, because the figure sits elsewhere in the sentence. Reading prose back in order is the right rule for a quoted
// passage and the wrong one for a figure. So a claim whose object is a FIGURE is checked as a figure: the figure
// itself must appear in the cited source, inside a sentence that also covers what the page says the figure counts.
// Which rule ran is written into the receipt, so nobody has to guess which check a record passed.
const FIGURE = /^[£$€]?\s*-?\d[\d,. ]*\s*(%|percent|x|×|of\s*\d[\d,. ]*)?$/i;
export const isFigure = (x) => FIGURE.test(one(str(x))) && /\d/.test(str(x));
const one = (s) => str(s).replace(/\s+/g, ' ').trim();
const digits = (s) => one(s).replace(/[,\s]/g, '').toLowerCase();

// A MACHINE-READABLE RECEIPT HAS NO SENTENCES (found on the live pages, 2026-12-26). Half this estate's receipts are
// JSON: {"u1":{"bpcCarried":2.74}}. The figure is really there, at a named place, but the file never says in words
// what it counts — so reading a sentence back out of it is impossible, and refusing it would call a true claim false.
// So JSON is read as what it is: one line per leaf, "the key path = the value", with camelCase opened into words.
// A figure found there earns OUTSTANDING, not retained: present at a named place, its WORDING still the page's own
// and nobody else's. That is a real third answer and it is said in its own words — never dressed up as a pass.
const leaves = (v, path, out) => {
  if (v === null || typeof v !== 'object') { out.push(path.join(' ') + ' = ' + String(v)); return out; }
  if (Array.isArray(v)) { v.forEach((x, i) => leaves(x, [...path, String(i)], out)); return out; }
  for (const k of Object.keys(v)) leaves(v[k], [...path, String(k).replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ')], out);
  return out;
};

/** asLines(text) → a JSON source read as "key path = value" lines, or null when it is not JSON. */
export function asLines(text) {
  // the one check that matters: JSON that holds named places starts with a brace or a bracket. Anything that parses
  // from there is an object or an array, so the empty-string and null-result guards this had were dead — the
  // mutation gate named them and they changed no outcome on any input, so they are gone rather than excused.
  const t = str(text).trim();
  if (!t.startsWith('{') && !t.startsWith('[')) return null;
  let j; try { j = JSON.parse(t); } catch { return null; }
  return leaves(j, [], []);
}

/** figureInData(lines, figure, counts) → the figure at a named place in a machine-readable receipt. */
export function figureInData(lines, figure, counts) {
  const f = digits(figure);
  if (f === '') return { ok: false, quote: '', coverage: 0, why: 'there is nothing to read' };
  const hits = lines.filter((l) => digits(l.split(' = ').slice(1).join(' = ')).includes(f) || digits(l).includes(f));
  if (hits.length === 0) return { ok: false, quote: '', coverage: 0, why: `the figure ${one(figure)} is not in the receipt at all` };
  const want = terms(counts);
  let best = hits[0], bestCov = want.length === 0 ? 1 : coverage(counts, hits[0]);
  for (const h of hits) { const c = want.length === 0 ? 1 : coverage(counts, h); if (c > bestCov) { bestCov = c; best = h; } }
  if (bestCov >= MIN_COVERAGE) return { ok: true, held: 'retained', quote: one(best).slice(0, 320), coverage: bestCov, why: `the figure ${one(figure)} is in the receipt at "${one(best).slice(0, 120)}", which names what the page says it counts` };
  return { ok: true, held: 'outstanding', quote: one(best).slice(0, 320), coverage: bestCov, why: `the figure ${one(figure)} is in the receipt at "${one(best).slice(0, 120)}", but the receipt is machine-readable and never says in words what it counts — the wording is the page's own, so a person has to agree the two are the same thing` };
}

/** figureReadsBack(passage, figure, counts) → the figure in the source, in a sentence that covers what it counts. */
export function figureReadsBack(passage, figure, counts) {
  const p = str(passage), f = digits(figure);
  if (p === '' || f === '') return { ok: false, quote: '', coverage: 0, why: 'there is nothing to read' };
  const want = terms(counts);
  let seen = false, best = 0, bestQ = '';
  for (const sn of sentences(p)) {
    if (!digits(sn).includes(f)) continue;
    seen = true;
    const cov = want.length === 0 ? 1 : coverage(counts, sn);
    if (cov > best) { best = cov; bestQ = one(sn).slice(0, 320); }
  }
  if (!seen) return { ok: false, quote: '', coverage: 0, why: `the figure ${one(figure)} is not in the source at all` };
  if (best < MIN_COVERAGE) return { ok: false, quote: bestQ, coverage: best, why: `the figure ${one(figure)} is in the source, but not as what the page says it counts (${Math.round(best * 100)}% of those words, bar ${Math.round(MIN_COVERAGE * 100)}%)` };
  return { ok: true, quote: bestQ, coverage: best, why: `the figure ${one(figure)} reads back from the source, in a sentence that says what the page says it counts (${Math.round(best * 100)}% of its words)` };
}

/** readsBack(passage, claimed) → does the claim's own wording come back out of this passage, in order? */
export function readsBack(passage, claimed) {
  const p = str(passage), c = str(claimed);
  if (p === '' || c === '') return { ok: false, quote: '', coverage: 0, why: 'there is nothing to read' };
  // verbatim: the claimed words, as written, inside the passage
  if (squash(c) !== '' && squash(p).includes(squash(c))) {
    const s = sentences(p).find((x) => squash(x).includes(squash(c)));
    return { ok: true, quote: str(s || c).slice(0, 320), coverage: 1, why: 'the claimed words are in the source, word for word' };
  }
  // in order: the claim's content words as one unbroken run of the source's, inside ONE sentence, same polarity
  const need = terms(c);
  const cov = coverage(c, p);
  const want = negationOf(c);
  let flipped = false;
  for (const s of sentences(p)) {
    if (runIn(terms(s), need) < 0) continue;
    if (negationOf(s) !== want) { flipped = true; continue; }     // same words, opposite sense: not a read-back
    return { ok: true, quote: str(s).slice(0, 320), coverage: cov, why: 'the claim reads back out of the source in its own order, allowing for different joining words' };
  }
  if (flipped) return { ok: false, quote: '', coverage: cov, why: `the source carries these words but not this sense: the claim ${want === '' ? 'drops a negation the source makes' : 'adds a negation (' + want + ') the source does not make'} — refused` };
  const missing = need.filter((t) => !terms(p).includes(t));
  const why = missing.length > 0
    ? `the source does not say this: ${missing.length} of the claim's words are not in it (${missing.slice(0, 6).join(', ')})`
    : `every word of the claim is somewhere in the source but it does not say this: the words do not read back in order — ${Math.round(cov * 100)}% of them are present, which is how a claim can be put the wrong way round and still look supported`;
  return { ok: false, quote: '', coverage: cov, why };
}

/**
 * citeChecker({ sources }) → the `check` farend.receive asks, bound to ONE owner's sources.
 * sources: { [name]: text } — only this owner's. A record naming anything else is refused, never checked elsewhere.
 */
export function citeChecker(options) {
  const o = isObj(options) ? options : {};
  const sources = isObj(o.sources) ? o.sources : {};
  const names = Object.keys(sources);
  const owner = str(o.owner) || 'this owner';

  const refuse = (why) => ({ held_as: 'refused', verdict: 'REFUSED', why, manifest: { stage: 'CITE_REFUSED', database_writes: 0, requests: 1, original_assertions: 1, outstanding_assertions: 0, retained_provisional_assertions: 0 } });

  return function check(record) {
    try {
      if (!isObj(record) || !isObj(record.claim)) return refuse('that is not a record this checker can read');
      const claimed = str(record.claim.o);
      const prov = str(record.provenance), method = str(record.check_method);
      if (claimed === '') return refuse('the claim says nothing to check');
      if (prov === '') return refuse('the claim names no source, so there is nothing to read it back from');

      // the named source, among THIS owner's only
      let key = names.find((n) => fold(n) === fold(prov)) ?? names.find((n) => fold(prov).includes(fold(n)) || fold(n).includes(fold(prov)));
      if (key === undefined) return refuse(`${owner} holds no source called "${prov.slice(0, 120)}" — the claim cannot be read back, so it is refused, not held`);

      const passage = locate(sources[key], method);
      if (passage === null) return refuse(`"${method.slice(0, 80)}" points at no part of ${key} that exists — refused, not held`);

      // a figure is checked as a figure, prose as prose; the receipt says which
      // what the figure COUNTS is the subject alone. The predicate is this contract's own boilerplate ("is shown on
      // this page as") and its words are not in anybody's source, so counting them would dilute every figure below
      // the bar and refuse true claims.
      const counts = str(record.claim.s);
      const figure = isFigure(claimed);
      const lines = figure ? asLines(passage) : null;
      const r = lines !== null ? figureInData(lines, claimed, counts)
        : figure ? figureReadsBack(passage, claimed, counts) : readsBack(passage, claimed);
      if (!r.ok) return refuse(r.why);
      if (r.held === 'outstanding') return {
        held_as: 'outstanding', verdict: 'PENDING', why: r.why, quote: r.quote, source: key, coverage: r.coverage, rule: 'figure-in-data',
        manifest: { stage: 'CITE_OUTSTANDING', database_writes: 0, requests: 1, original_assertions: 1, outstanding_assertions: 1, retained_provisional_assertions: 0 },
      };

      return {
        held_as: 'retained', verdict: 'PASS',
        why: `${r.why} — read back from ${key}${method ? ' at ' + method.slice(0, 80) : ''}: "${r.quote}"`,
        quote: r.quote, source: key, coverage: r.coverage, rule: lines !== null ? 'figure-in-data' : figure ? 'figure' : 'passage',
        manifest: { stage: 'CITE_RETAINED', database_writes: 1, requests: 1, original_assertions: 1, outstanding_assertions: 0, retained_provisional_assertions: 1 },
      };
    } catch { return refuse('the check could not be completed, so the record is refused rather than kept'); }
  };
}

export default { DOMAIN, citeChecker, readsBack, locate };
