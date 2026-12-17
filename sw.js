// sw.js — after the first visit the page, its icon and the trained models work with no network.
const CACHE = 'world-engine-v1';
const CORE = ['./', 'index.html', 'icon.svg', 'manifest.webmanifest', 'data/published.json', 'data/run.json', 'data/speed.json', 'data/models/warehouse.json', 'data/models/rooms.json', 'data/models/garden.json'];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(CACHE).then((c) => Promise.all(CORE.map((u) => c.add(u).catch(() => null)))).then(() => self.skipWaiting())); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== self.location.origin) return;
  e.respondWith(fetch(e.request).then((r) => { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); return r; }).catch(() => caches.match(e.request)));
});
