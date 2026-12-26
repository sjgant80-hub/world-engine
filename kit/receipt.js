// receipt.js — the wire. A proven kernel proves nothing about its wire, so this is the part that puts the checker on
// the page: one control that reads every claim the page makes, reads back the receipt each one cites, and shows the
// verdict with the record's own hash. Drop-in, no build step, no network beyond the page's own address.
//
//   <script type="module" src="kit/receipt.js"></script>   and anywhere on the page:
//   <div id="seam-receipt"></div>                          (or it appends its own section before the footer)
//
// What it does, in the page, on a click:
//   1 reads the claims off the page           seam-emit.mjs  claimsOn(document)
//   2 seals each into one seam/1 record       seam-emit.mjs  seal + envelopeOf  (the contract's own hash)
//   3 reads back every receipt it can reach   fetch, same address only — the page's own lock forbids the rest
//   4 judges each by the general checker      seam-cite.mjs  citeChecker — retained, or REFUSED with the reason
//   5 shows the lot, and offers the records as one file to download and check elsewhere
// A claim whose receipt lives at another address is sealed and shown with its hash, and plainly marked as not read
// back here — because this page may only ask its own address, and saying so is the honest answer, not a pass.
import { claimsOn, seal, envelopeOf, sha256Hex } from './seam-emit.mjs';
import { citeChecker } from './seam-cite.mjs';

const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const here = (href) => { try { return new URL(href, location.href).origin === location.origin; } catch { return false; } };

async function readBack(href) {
  try {
    const r = await fetch(new URL(href, location.href), { cache: 'no-store' });
    if (!r.ok) return { ok: false, why: 'its receipt answered ' + r.status };
    const t = await r.text();
    return { ok: true, text: t.length > 400000 ? t.slice(0, 400000) : t };
  } catch (e) { return { ok: false, why: 'its receipt could not be read from this page (' + String(e && e.message).slice(0, 80) + ')' }; }
}

export async function checkPage(root = document) {
  const claims = claimsOn(root);
  const out = [];
  for (const c of claims) {
    const record = await seal(c, sha256Hex);
    const href = String(c.check_method).replace(/^read it back from\s*/, '');
    if (!here(href)) {
      out.push({ record, held_as: 'not read back here', why: 'its receipt is at another address, which this page may not ask; the record and its hash are below so you can check it yourself', href });
      continue;
    }
    const got = await readBack(href);
    if (!got.ok) { out.push({ record, held_as: 'refused', why: got.why, href }); continue; }
    const verdict = citeChecker({ sources: { [c.provenance]: got.text }, owner: 'this page' })(record);
    out.push({ record, held_as: verdict.held_as, why: verdict.why, rule: verdict.rule, quote: verdict.quote, href });
  }
  return out;
}

function render(box, rows) {
  const kept = rows.filter((r) => r.held_as === 'retained').length;
  const no = rows.filter((r) => r.held_as === 'refused').length;
  const waits = rows.filter((r) => r.held_as === 'outstanding').length;
  const away = rows.filter((r) => r.held_as === 'not read back here').length;
  box.innerHTML =
    `<p class="kline">Checked, here, in your browser</p>` +
    `<h2 class="claim">${kept} of this page's ${rows.length} claims read back from the receipt they cite.` +
    (no ? ` <b>${no} did not.</b>` : '') + (waits ? ` ${waits} are in their receipt at a named place, which does not say in words what the figure counts.` : '') + (away ? ` ${away} cite a receipt at another address.` : '') + `</h2>` +
    `<div class="stack">` + rows.map((r) => {
      const tag = r.held_as === 'retained' ? '<span class="tag cy">read back</span>'
        : r.held_as === 'refused' ? '<span class="tag gd">REFUSED</span>'
        : r.held_as === 'outstanding' ? '<span class="tag">at a named place, waiting on a person</span>'
        : '<span class="tag">not read back here</span>';
      return `<div class="srow"><div class="d">${esc(r.record.claim.o).slice(0, 10)}</div><div class="nm">` +
        `<b>${esc(r.record.claim.s)}</b> ${tag}` +
        `<span>${esc(r.why)}</span>` +
        (r.quote ? `<span class="mono">“${esc(r.quote)}”</span>` : '') +
        `<span class="mono" style="opacity:.6">seam/1 · ${esc(r.record.sha256)}</span>` +
        `</div></div>`;
    }).join('') + `</div>` +
    `<p class="fnote"><a class="plink" id="seam-dl" href="#">Download these records (seam/1)</a> — the same format every product in this estate emits, so any of them verifies these the same way.</p>`;
  const dl = box.querySelector('#seam-dl');
  if (dl) dl.onclick = (e) => {
    e.preventDefault();
    const body = rows.map((r) => envelopeOf(r.record)).join('\n');
    const url = URL.createObjectURL(new Blob([body], { type: 'application/x-ndjson' }));
    const a = document.createElement('a');
    a.href = url; a.download = 'seam-1-records.ndjson'; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };
}

export function mount(root = document) {
  let box = root.querySelector('#seam-receipt');
  if (!box) {
    const s = document.createElement('section');
    s.className = 'pad';
    s.innerHTML = '<div class="box"><div id="seam-receipt"></div></div>';
    const foot = root.querySelector('footer') || root.body;
    foot.parentNode.insertBefore(s, foot);
    box = s.querySelector('#seam-receipt');
  }
  box.innerHTML = '<p class="kline">Checked, here, in your browser</p><h2 class="claim">Check every claim on this page against the receipt it cites.</h2><p class="lede">Nothing is sent. Each figure is read back out of its own receipt, in your browser, and sealed into the one record format every product in this estate emits.</p><p><button class="btn" id="seam-go">Check this page\u2019s claims</button></p>';
  const go = box.querySelector('#seam-go');
  go.onclick = async () => {
    go.disabled = true; go.textContent = 'Reading the receipts\u2026';
    try { render(box, await checkPage(root)); }
    catch (e) { box.innerHTML = '<p class="lede">The check could not run: ' + esc(String(e && e.message)) + '</p>'; }
  };
  return box;
}

if (typeof document !== 'undefined' && document.readyState !== 'loading') mount();
else if (typeof document !== 'undefined') document.addEventListener('DOMContentLoaded', () => mount());
