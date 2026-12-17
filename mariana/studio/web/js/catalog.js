"use strict";

/* Studio.models: the shared model catalog loaded by every workspace. */
(function () {
  const Studio = window.Studio;
  const { api, emit } = Studio;

  let indexSequence = -1;
  let indexList = null;
  let indexMap = new Map();
  let chatSequence = -1;
  let chatList = null;
  let chatLength = -1;
  let chatValue = [];

  function ensureIndex() {
    const models = Studio.models;
    if (indexSequence === models.sequence && indexList === models.list
        && indexMap.size === models.list.length) return indexMap;
    indexSequence = models.sequence;
    indexList = models.list;
    indexMap = new Map();
    for (const entry of models.list) {
      if (entry && entry.id && !indexMap.has(entry.id)) indexMap.set(entry.id, entry);
    }
    return indexMap;
  }

  Studio.models = {
    list: [],
    endpoints: [],
    loaded: false,
    pending: null,
    sequence: 0,
    load(force) {
      if (this.pending && !force) return this.pending;
      const sequence = ++this.sequence;
      const pending = api(`/api/models${force ? "?refresh=1" : ""}`).then(data => {
        if (sequence === this.sequence) {
          this.list = data.models || [];
          this.endpoints = data.endpoints || [];
          this.loaded = true;
          emit("models", this.list);
        }
        return this.list;
      }).finally(() => {
        if (this.pending === pending) this.pending = null;
      });
      this.pending = pending;
      return pending;
    },
    ensure() {
      return this.loaded ? Promise.resolve(this.list) : this.load();
    },
    get(id) {
      return ensureIndex().get(id) || null;
    },
    chat() {
      const models = Studio.models;
      if (chatSequence !== models.sequence || chatList !== models.list
          || chatLength !== models.list.length) {
        chatSequence = models.sequence;
        chatList = models.list;
        chatLength = models.list.length;
        chatValue = models.list.filter(entry => entry.capabilities && entry.capabilities.chat
          && entry.kind !== "mariana-ncm-tokenizer");
      }
      return chatValue;
    },
  };
})();
