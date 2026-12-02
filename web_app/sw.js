const CACHE_NAME = "frontfinder-offline-v4c";
const CORE_ASSETS = [
  "./",
  "./index.html",
  "./css/style.css",
  "./js/app.js",
  "./js/grib2_decoder.js",
  "./js/meteo_physics.js",
  "./js/front_vectorizer.js",
  "./js/inference_worker.js",
  "./data/world_geo.json",
  "./models/model_8_lite_runtime_meta.json",
  "./models/model_9_trop_runtime_meta.json",
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE_NAME).then((c) => c.addAll(CORE_ASSETS)).catch(() => {}));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  const url = new URL(e.request.url);
  const isCode = /\.(html|js|mjs|css)$/.test(url.pathname) || url.pathname.endsWith("/");

  if (isCode) {
    // Network-first for code (always picks up updates cleanly), offline cache fallback when disconnected!
    e.respondWith(
      fetch(e.request)
        .then((resp) => {
          if (resp.ok) {
            const clone = resp.clone();
            caches.open(CACHE_NAME).then((c) => c.put(e.request, clone)).catch(() => {});
          }
          return resp;
        })
        .catch(() => caches.open(CACHE_NAME).then((c) => c.match(e.request)))
    );
    return;
  }

  // Cache-first scoped to CACHE_NAME for heavy immutable assets (WASM, ONNX models, coastlines)
  e.respondWith(
    caches.open(CACHE_NAME).then((cache) =>
      cache.match(e.request).then((hit) => hit || fetch(e.request).then((resp) => {
        if (resp.ok && !url.pathname.endsWith(".grib2")) {
          cache.put(e.request, resp.clone()).catch(() => {});
        }
        return resp;
      }))
    )
  );
});
