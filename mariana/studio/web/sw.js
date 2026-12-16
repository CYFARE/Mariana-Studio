"use strict";

/* Mariana Studio is a live local app, so this worker never caches API or asset
   responses: updates must be visible immediately. It keeps the PWA installable
   and activates a new version without leaving an old page in control. */
self.addEventListener("install", event => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener("activate", event => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", event => {
  if (event.request.method !== "GET") return;
  event.respondWith(fetch(event.request));
});
