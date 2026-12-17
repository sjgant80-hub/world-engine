// sw.js — after a visit the page, its records and any trained model it loaded work with no network. Network first;
// the copy for the cache is written in the background, never in the response's path.
const CACHE = 'world-engine-v2';
const CORE = ['./', 'index.html', 'icon.svg', 'manifest.webmanifest'];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(CACHE).then((c) => Promise.all(CORE.map((u) => c.add(u).catch(() => null)))).then(() => self.skipWaiting())); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== self.location.origin) return;
  e.respondWith((async () => {
    try { const r = await fetch(e.request); if (r.ok) e.waitUntil(caches.open(CACHE).then((c) => c.put(e.request, r.clone())).catch(() => null)); return r; }
    catch { const hit = await caches.match(e.request); return hit || Response.error(); }
  })());
});
