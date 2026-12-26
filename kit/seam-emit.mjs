// emit.mjs — the one way an estate page turns what it SHOWS into a seam/1 record.
//
// Every product in the estate was sealing its answers in a shape of its own, so the same answer verified a different
// way depending on which page produced it. This is the join: a page's own claims, read off the page, sealed into the
// one record the contract defines (seam/CONTRACT.md), so the same receipt verifies the same way whoever made it.
//
// It reads the house standard's own markup, which every house page already writes: a `.stat` card carries a number
// (`.n`), what the number means (`.lab`), and the receipt it rests on (`a.src`). That is already a claim and its
// provenance — this only writes it down in the one format.
//
//   claimsOn(root)          → [{ s, p, o, provenance, check_method }] every claim the page makes, in page order
//   recordOf(claim)         → the six-field record, its sha256 still to be sealed
//   seal(record, digest)    → the record with its contract hash
//   envelopeOf(record)      → the exact bytes to POST: {"record":...,"v":"seam/1"}
//   identityText(record)    → what the hash covers, in the contract's own key order
// Pure and total: a hostile or empty page yields an empty list, never a throw. No network, no clock, no model.
export const WIRE = 'seam/1';
export const FIELDS = ['claim', 'provenance', 'check_method', 'status', 'confidence', 'sha256'];
const LIMIT = 2000;

const str = (x) => { try { return typeof x === 'string' ? x : x == null ? '' : String(x); } catch { return ''; } };
const one = (s) => str(s).replace(/\s+/g, ' ').trim();
const fold = (v) => one(v).toLowerCase();
const cut = (s, n = LIMIT) => one(s).slice(0, n);
const txt = (el) => { try { return one(el && el.textContent); } catch { return ''; } };
// the try is the whole guard: a root or a card that cannot be asked yields nothing. A typeof check in front of it
// was dead defensiveness — the mutation gate proved it changed no outcome on any input, so it is gone.
const q = (el, sel) => { try { return el.querySelector(sel) ?? null; } catch { return null; } };
const all = (root, sel) => { try { return Array.from(root.querySelectorAll(sel)); } catch { return []; } };

/** identityText(record) — exactly what the contract's record hash covers, in its key order, nothing else. */
export function identityText(r) {
  const c = (r && r.claim) || {};
  return JSON.stringify({
    s: fold(c.s), p: fold(c.p), o: fold(c.o),
    provenance: one(r && r.provenance), check_method: one(r && r.check_method),
  });
}

/** claimsOn(root) — every claim a house page makes, read off the page itself. */
export function claimsOn(root) {
  const out = [];
  for (const card of all(root, '.stat, .win')) {
    const src = q(card, 'a.src');
    const href = (() => { try { return str(src && (src.getAttribute('href') || src.href)); } catch { return ''; } })();
    const lab = txt(q(card, '.lab')) || txt(q(card, '.wl'));
    // a house card that shows a change writes <span class="was">before</span>→<span class="now">after</span>. The
    // claim the page is making is the figure it stands on NOW, so that is what must read back; taking the whole .n
    // would seal "50.7% → 50.7%", which is no figure at all and could never be checked.
    const n = txt(q(card, '.n .now')) || txt(q(card, '.n')) || txt(q(card, '.wn'));
    if (lab === '' && n === '') continue;
    // a card marked "not a claim" on the page is not a claim here either
    if (/not a claim/i.test(lab)) continue;
    if (href === '' || src === null) continue;                 // a figure with no receipt makes no record
    // THE OBJECT IS WHAT MUST READ BACK. For a figure card that is the figure itself; the meaning is the subject,
    // because that is what the figure counts, and the checker uses it to find the right sentence in the receipt.
    out.push({
      s: cut(lab || n, 200),                                   // what the page says the figure counts
      p: 'is shown on this page as',
      o: cut(n || lab),                                        // the figure itself: the thing to read back
      provenance: cut(txt(src) || href, 400),
      check_method: cut('read it back from ' + href, 400),
    });
  }
  return out;
}

/** recordOf(claim) — the six fields, sha256 not yet sealed. */
export function recordOf(claim) {
  const c = claim || {};
  return {
    claim: { s: cut(c.s, 200) || '-', p: cut(c.p, 200) || 'is shown on this page as', o: cut(c.o) || '-' },
    provenance: cut(c.provenance, 400) || '-', check_method: cut(c.check_method, 400) || '-',
    status: 'provisional', confidence: 0, sha256: '',
  };
}

/** seal(record, digest) — digest(string) → 64 hex. Works with WebCrypto in a page and node's crypto outside one. */
export async function seal(record, digest) {
  const r = recordOf(record && record.claim ? { ...record.claim, provenance: record.provenance, check_method: record.check_method } : record);
  r.sha256 = await digest(identityText(r));
  return r;
}

/** envelopeOf(record) — the exact bytes the contract takes, keys in the contract's order. */
export function envelopeOf(record) {
  return JSON.stringify({ record: { ...record }, v: WIRE }, ['record', 'check_method', 'claim', 's', 'p', 'o', 'confidence', 'provenance', 'sha256', 'status', 'v']);
}

/** sha256Hex(text) — the page's own digest, through WebCrypto when there is one. */
export async function sha256Hex(text) {
  const bytes = new TextEncoder().encode(str(text));
  const d = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, '0')).join('');
}

export default { WIRE, FIELDS, claimsOn, recordOf, seal, envelopeOf, identityText, sha256Hex };
