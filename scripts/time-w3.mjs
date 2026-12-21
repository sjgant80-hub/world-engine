// time-w3.mjs — the W3 timing protocol, driven: open the LIVE page in a FRESH browser profile over the DevTools protocol, pick the
// named world, load its trained model, press the page's own "Time both planners here" control, and save the receipt it makes.
// Nothing here times anything: the page does (one warm-up plan, then the median of 9); this only presses its buttons.
//   node scripts/time-w3.mjs chrome <world> [url] → out/w3/<browser>-<world>.json
import { spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

// Chrome only (the builder's browser), headless, in a throwaway profile that is deleted afterwards.
const EXE = { chrome: 'C:/Program Files/Google/Chrome/Application/chrome.exe' };
const NAME = { chrome: 'Google Chrome' };
const [which, world, url0] = process.argv.slice(2), url = url0 || 'https://sjgant80-hub.github.io/world-engine/';
if (!EXE[which] || !world) { console.error('usage: node scripts/time-w3.mjs chrome <world> [url]'); process.exit(2); }
const port = 9300 + Math.floor(Math.random() * 500), prof = mkdtempSync(join(tmpdir(), 'we-w3-'));
const proc = spawn(EXE[which], ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling', '--window-size=1400,1000', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws, id = 0; const wait = new Map();
async function connect() {
  for (let i = 0; i < 60; i++) { try { const t = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); const p = t.find((x) => x.type === 'page'); if (p) return p.webSocketDebuggerUrl; } catch {} await sleep(500); }
  throw new Error('no DevTools endpoint');
}
const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; wait.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails)); return r.result.value; };
async function until(expr, ms, what) { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (await ev(expr)) return; await sleep(500); } throw new Error(`timed out waiting for ${what}`); }
try {
  ws = new WebSocket(await connect());
  await new Promise((r) => ws.addEventListener('open', r));
  ws.addEventListener('message', (m) => { const d = JSON.parse(m.data); if (d.id && wait.has(d.id)) { const w = wait.get(d.id); wait.delete(d.id); d.error ? w.rej(new Error(d.error.message)) : w.res(d.result); } });
  await send('Page.enable'); await send('Runtime.enable'); await send('Page.bringToFront');
  await send('Page.navigate', { url: `${url}?w3=${Date.now()}` });
  await until(`!!document.getElementById('speedBtn') && !!document.getElementById('worldPick')`, 60000, 'the page');
  await sleep(1500);
  await ev(`(() => { const s = document.getElementById('worldPick'); s.value = ${JSON.stringify(world)}; s.dispatchEvent(new Event('change')); return s.value; })()`);
  await until(`/Loaded\\./.test(document.getElementById('trainOut').textContent)`, 120000, 'the trained model');
  await ev(`document.getElementById('speedBtn').click()`);
  await until(`/faster/.test(document.getElementById('speedOut').textContent)`, 600000, 'the timing');
  const shown = await ev(`document.getElementById('speedOut').textContent`);
  // the receipt the page saves with "Save the timing receipt": capture the download's text instead of writing to the profile
  const receipt = await ev(`new Promise((res) => { const o = URL.createObjectURL; URL.createObjectURL = (b) => { b.text().then(res); URL.createObjectURL = o; return o.call(URL, b); }; document.getElementById('exportSpeed').click(); })`);
  const rec = { browser: NAME[which], ...JSON.parse(receipt), shown, version: await ev('navigator.userAgent') };
  mkdirSync('out/w3', { recursive: true });
  writeFileSync(`out/w3/${which}-${world}.json`, JSON.stringify(rec, null, 1));
  console.log(`${NAME[which]}: ${shown}`);
} finally {
  try { ws && ws.close(); } catch {}
  proc.kill(); await sleep(1500);
  try { rmSync(prof, { recursive: true, force: true }); } catch {}
}
