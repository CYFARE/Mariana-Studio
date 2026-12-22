"use strict";

/* Studio.voice: microphone dictation and reply narration.

   Dictation prefers a server-side transcription backend (local Whisper, a saved
   transcription endpoint or an audio-capable model) and records with
   MediaRecorder, falling back to a Web Audio PCM/WAV recorder when
   MediaRecorder is missing.  Browser speech recognition is the last fallback
   when no backend is configured.  Speech synthesis is built into the browser. */
(function () {
  const Studio = window.Studio;
  const MAX_RECORDING_MS = 120_000;
  const MAX_TEXT_CHARS = 20_000;
  const WAV_SAMPLE_RATE = 16_000;
  const JobDelay = 400;
  let statusValue = null;
  let statusRequest = null;
  let speechGeneration = 0;

  function browserRecognition() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
  }

  function audioContextClass() {
    return window.AudioContext || window.webkitAudioContext || null;
  }

  function legacyMicrophone() {
    return navigator.getUserMedia || navigator.webkitGetUserMedia
      || navigator.mozGetUserMedia || navigator.msGetUserMedia || null;
  }

  function microphoneAvailable() {
    return Boolean((navigator.mediaDevices
      && typeof navigator.mediaDevices.getUserMedia === "function") || legacyMicrophone());
  }

  function canRecord() {
    return Boolean((window.MediaRecorder || audioContextClass()) && microphoneAvailable());
  }

  function browserSupported() {
    return Boolean(browserRecognition());
  }

  function synthesisSupported() {
    return Boolean(window.speechSynthesis && typeof window.SpeechSynthesisUtterance === "function");
  }

  function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  async function status(refresh = false) {
    if (refresh || !statusRequest) {
      statusRequest = Studio.api("/api/ide/voice").catch(error => ({
        available: false,
        backend: "",
        label: "",
        reason: error.message || "Voice status is unavailable.",
        install: "",
        machine_local: false,
        remote: false,
        remote_kind: "",
        prefer_wav: false,
        requirement_group: "voice",
        default_model: "base",
        formats: ["webm", "ogg", "wav"],
        max_bytes: 8_000_000,
      })).then(value => {
        statusValue = value;
        if (typeof Studio.emit === "function") Studio.emit("voice:status", value);
        return value;
      });
    }
    return statusRequest;
  }

  function fail(message, name = "VoiceError") {
    const error = new Error(message);
    error.name = name;
    return error;
  }

  function microphoneError(error) {
    if (!error) return fail("The microphone could not be started. Try again.");
    if (error.name === "NotAllowedError" || error.name === "SecurityError") {
      return fail("Microphone permission was denied. Allow the microphone for this page and try again.");
    }
    if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
      return fail("No microphone was found. Connect one and try again.");
    }
    if (error.name === "NotReadableError" || error.name === "TrackStartError") {
      return fail("The microphone is busy in another application. Close it and try again.");
    }
    return error;
  }

  async function chooseMode() {
    const local = await status();
    if (local.available && canRecord()) return "local";
    if (browserSupported()) return "browser";
    const install = local.install ? ` ${local.install}` : "";
    throw fail(`${local.reason || "No speech recognition is available."}${install}`);
  }

  function setState(options, state) {
    if (options.onState) options.onState(state);
  }

  function reportError(options, error) {
    const normalized = error instanceof Error ? error : fail(String(error || "Voice input failed."));
    if (options.onError) options.onError(normalized);
    setState(options, "idle");
  }

  /* -- browser recognition ------------------------------------------------ */
  function startBrowser(options) {
    const Recognition = browserRecognition();
    if (!Recognition) throw fail("This browser does not provide speech recognition.");
    const recognition = new Recognition();
    recognition.lang = options.language || document.documentElement.lang
      || navigator.language || "en-US";
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;
    let finished = false;
    let cancelled = false;
    let heard = false;

    recognition.onresult = event => {
      let interim = "";
      for (let index = event.resultIndex; index < event.results.length; index += 1) {
        const result = event.results[index];
        const text = result && result[0] ? result[0].transcript || "" : "";
        if (text.trim()) heard = true;
        if (result && result.isFinal) {
          if (text.trim() && options.onText) options.onText(text.trim(), true);
        } else interim += text;
      }
      if (interim.trim() && options.onInterim) options.onInterim(interim.trim());
    };
    recognition.onerror = event => {
      if (finished) return;
      finished = true;
      const messages = {
        "not-allowed": "Microphone permission was denied. Allow the microphone for this page and try again.",
        "service-not-allowed": "The browser's speech service is unavailable. Install a local or endpoint transcription backend, or type the task.",
        "no-speech": "No speech was heard. Try again closer to the microphone.",
        "audio-capture": "No working microphone was found. Connect one and try again.",
        network: "The browser could not reach its speech service. Install a local or endpoint transcription backend, or type the task.",
      };
      reportError(options, fail(messages[event.error] || `Browser dictation failed (${event.error}).`));
    };
    recognition.onend = () => {
      if (!finished) {
        if (!heard) reportError(options, fail("No speech was heard. Try again closer to the microphone."));
        else setState(options, "idle");
      }
      finished = true;
    };
    try {
      recognition.start();
    } catch (error) {
      throw microphoneError(error);
    }
    setState(options, "listening");
    return {
      mode: "browser",
      stop() { if (!finished) recognition.stop(); },
      cancel() { cancelled = true; finished = true; recognition.abort(); setState(options, "idle"); },
      get cancelled() { return cancelled; },
    };
  }

  /* -- recording helpers -------------------------------------------------- */
  function stopStream(stream) {
    if (!stream || typeof stream.getTracks !== "function") return;
    try {
      stream.getTracks().forEach(track => {
        try { track.stop(); } catch (error) { /* track already ended */ }
      });
    } catch (error) { /* stream already closed */ }
  }

  async function openMicrophone() {
    if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function") {
      try {
        return await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (error) {
        throw microphoneError(error);
      }
    }
    const legacy = legacyMicrophone();
    if (!legacy) {
      throw fail("This browser cannot access the microphone. Update the browser or type the task.");
    }
    return new Promise((resolve, reject) => {
      try {
        legacy.call(navigator, { audio: true }, resolve, error => reject(microphoneError(error)));
      } catch (error) {
        reject(microphoneError(error));
      }
    });
  }

  function mimeChoice() {
    if (!window.MediaRecorder) return { type: "", format: "wav" };
    const choices = [
      ["audio/webm;codecs=opus", "webm"],
      ["audio/webm", "webm"],
      ["audio/ogg;codecs=opus", "ogg"],
      ["audio/ogg", "ogg"],
      ["audio/mp4", "m4a"],
      ["audio/wav", "wav"],
    ];
    for (const [type, format] of choices) {
      try {
        if (!window.MediaRecorder.isTypeSupported || window.MediaRecorder.isTypeSupported(type)) {
          return { type, format };
        }
      } catch (error) { /* try the next mime type */ }
    }
    return { type: "", format: "webm" };
  }

  function encodeWav(samples, sampleRate = 48_000, targetRate = WAV_SAMPLE_RATE) {
    const input = samples instanceof Float32Array ? samples : new Float32Array(samples || []);
    const sourceRate = Math.max(1, Number(sampleRate) || 48_000);
    const outputRate = Math.max(1, Number(targetRate) || WAV_SAMPLE_RATE);
    const ratio = sourceRate / outputRate;
    const length = Math.max(1, Math.floor(input.length / ratio));
    const buffer = new ArrayBuffer(44 + length * 2);
    const view = new DataView(buffer);
    let offset = 0;
    const writeString = text => {
      for (let index = 0; index < text.length; index += 1) {
        view.setUint8(offset, text.charCodeAt(index));
        offset += 1;
      }
    };
    const writeUint32 = value => { view.setUint32(offset, value, true); offset += 4; };
    const writeUint16 = value => { view.setUint16(offset, value, true); offset += 2; };
    writeString("RIFF");
    writeUint32(36 + length * 2);
    writeString("WAVE");
    writeString("fmt ");
    writeUint32(16);
    writeUint16(1);
    writeUint16(1);
    writeUint32(outputRate);
    writeUint32(outputRate * 2);
    writeUint16(2);
    writeUint16(16);
    writeString("data");
    writeUint32(length * 2);
    for (let index = 0; index < length; index += 1) {
      const start = Math.floor(index * ratio);
      const end = Math.min(input.length, Math.max(start + 1, Math.floor((index + 1) * ratio)));
      let sum = 0;
      for (let source = start; source < end; source += 1) sum += input[source] || 0;
      const sample = Math.max(-1, Math.min(1, sum / Math.max(1, end - start)));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
    return new Uint8Array(buffer);
  }

  function startWavRecorder(stream, onBlob, onError) {
    const Context = audioContextClass();
    if (!Context) throw fail("This browser cannot record audio. Update the browser or type the task.");
    let context;
    try {
      context = new Context();
    } catch (error) {
      throw fail("This browser cannot record audio. Update the browser or type the task.");
    }
    let source;
    let processor;
    let sink = null;
    try {
      source = context.createMediaStreamSource(stream);
      processor = context.createScriptProcessor
        ? context.createScriptProcessor(4096, 1, 1)
        : context.createJavaScriptNode ? context.createJavaScriptNode(4096, 1, 1) : null;
    } catch (error) {
      if (context && typeof context.close === "function") context.close().catch(() => {});
      stopStream(stream);
      throw fail("This browser cannot record audio in WAV format. Update the browser or type the task.");
    }
    if (!source || !processor) {
      if (context && typeof context.close === "function") context.close().catch(() => {});
      stopStream(stream);
      throw fail("This browser cannot record audio in WAV format. Update the browser or type the task.");
    }
    const sampleRate = context.sampleRate;
    const chunks = [];
    let total = 0;
    let finished = false;
    let cancelled = false;
    const cleanup = () => {
      try { source.disconnect(); } catch (error) { /* already disconnected */ }
      try { processor.disconnect(); } catch (error) { /* already disconnected */ }
      if (sink) { try { sink.disconnect(); } catch (error) { /* already disconnected */ } }
      try { processor.onaudioprocess = null; } catch (error) { /* read-only in old browsers */ }
      stopStream(stream);
      if (context && typeof context.close === "function") {
        try {
          const closing = context.close();
          if (closing && typeof closing.catch === "function") closing.catch(() => {});
        } catch (error) { /* context already closed */ }
      }
    };
    processor.onaudioprocess = event => {
      if (finished || cancelled) return;
      const buffer = event && event.inputBuffer;
      if (!buffer || typeof buffer.getChannelData !== "function") return;
      const data = buffer.getChannelData(0);
      if (!data || !data.length) return;
      chunks.push(new Float32Array(data));
      total += data.length;
    };
    source.connect(processor);
    try {
      if (typeof context.createGain === "function") {
        sink = context.createGain();
        sink.gain.value = 0;
        processor.connect(sink);
        sink.connect(context.destination);
      } else {
        processor.connect(context.destination);
      }
    } catch (error) {
      cleanup();
      throw fail("This browser cannot record audio in WAV format. Update the browser or type the task.");
    }
    if (context.state === "suspended" && typeof context.resume === "function") {
      try {
        const resuming = context.resume();
        if (resuming && typeof resuming.catch === "function") resuming.catch(() => {});
      } catch (error) { /* context may still start on user gesture */ }
    }
    return {
      kind: "wav",
      stop() {
        if (finished) return;
        finished = true;
        const merged = new Float32Array(total);
        let position = 0;
        for (const chunk of chunks) {
          merged.set(chunk, position);
          position += chunk.length;
        }
        cleanup();
        if (cancelled) return;
        try {
          const bytes = encodeWav(merged, sampleRate, WAV_SAMPLE_RATE);
          onBlob(new Blob([bytes], { type: "audio/wav" }), "wav");
        } catch (error) {
          onError(error);
        }
      },
      cancel() {
        cancelled = true;
        if (finished) return;
        finished = true;
        cleanup();
      },
    };
  }

  function startMediaRecorder(stream, choice, onBlob, onError) {
    let recorder;
    try {
      recorder = choice.type && window.MediaRecorder.isTypeSupported
        ? new window.MediaRecorder(stream, { mimeType: choice.type })
        : new window.MediaRecorder(stream);
    } catch (error) {
      try { recorder = new window.MediaRecorder(stream); }
      catch (fallback) {
        throw fail("This browser cannot record audio. Update the browser or type the task.");
      }
    }
    const chunks = [];
    let finished = false;
    let cancelled = false;
    const cleanup = () => {
      stopStream(stream);
      try {
        recorder.ondataavailable = null;
        recorder.onstop = null;
        recorder.onerror = null;
      } catch (error) { /* handlers are already cleared */ }
    };
    recorder.ondataavailable = event => {
      if (event && event.data && event.data.size) chunks.push(event.data);
    };
    recorder.onerror = event => {
      if (finished || cancelled) return;
      finished = true;
      cleanup();
      onError(event && event.error ? event.error : fail("The recorder failed."));
    };
    recorder.onstop = () => {
      if (finished) return;
      finished = true;
      cleanup();
      if (cancelled) return;
      const type = choice.type || recorder.mimeType || "audio/webm";
      onBlob(new Blob(chunks, { type }), choice.format || "webm");
    };
    try {
      recorder.start();
    } catch (error) {
      cleanup();
      throw microphoneError(error);
    }
    return {
      kind: "media",
      stop() {
        if (finished) return;
        try {
          if (recorder.state !== "inactive") recorder.stop();
          else {
            finished = true;
            cleanup();
          }
        } catch (error) {
          finished = true;
          cleanup();
          onError(error);
        }
      },
      cancel() {
        cancelled = true;
        if (finished) return;
        try {
          if (recorder.state !== "inactive") recorder.stop();
          else {
            finished = true;
            cleanup();
          }
        } catch (error) {
          finished = true;
          cleanup();
        }
      },
    };
  }

  function toBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const chunk = 0x8000;
    for (let offset = 0; offset < bytes.length; offset += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(offset, offset + chunk));
    }
    return window.btoa(binary);
  }

  async function waitForJob(jobId, state, onProgress) {
    const deadline = Date.now() + 240_000;
    let seen = "";
    while (Date.now() < deadline) {
      if (state && state.cancelled) throw fail("Voice transcription was cancelled.");
      const data = await Studio.api(`/api/jobs/${encodeURIComponent(jobId)}?since=1000000000`);
      const job = data.job || {};
      const progress = job.progress || {};
      const marker = `${job.stage || ""}:${Math.round(Number(progress.percent) || 0)}`;
      if (marker !== seen) {
        seen = marker;
        if (onProgress) onProgress(job);
      }
      if (job.status === "completed") return job.result || { text: "" };
      if (job.status === "failed") throw fail(job.error || "The transcriber failed. Read the job log for details.");
      if (job.status === "cancelled") throw fail("Voice transcription was cancelled.");
      await delay(JobDelay);
    }
    throw fail("Voice transcription is taking too long. Open Jobs to cancel it, or try a shorter recording.");
  }

  async function transcribe(blob, format, language, options, state) {
    if (state.cancelled) return null;
    setState(options, "transcribing");
    const audio = toBase64(await blob.arrayBuffer());
    if (state.cancelled) return null;
    const voiceStatus = statusValue || {};
    const payload = await Studio.api("/api/ide/voice/transcribe", {
      body: {
        audio, format, language,
        model: options.model || voiceStatus.default_model || "base",
      },
    });
    state.jobId = payload.job && payload.job.id || "";
    if (state.cancelled) {
      if (state.jobId) {
        Studio.api(`/api/jobs/${encodeURIComponent(state.jobId)}/cancel`, { body: {} }).catch(() => {});
      }
      setState(options, "idle");
      return null;
    }
    const result = await waitForJob(state.jobId, state, options.onProgress);
    if (state.cancelled) return null;
    if (!result.text) throw fail("No speech was recognised. Move closer to the microphone and try again.");
    if (options.onText) options.onText(String(result.text).slice(0, MAX_TEXT_CHARS), true);
    setState(options, "idle");
    return result;
  }

  /* -- server recording and transcription job ----------------------------- */
  async function startLocal(options) {
    let stream = await openMicrophone();
    const serverStatus = statusValue || {};
    const wavAvailable = Boolean(audioContextClass());
    const preferWav = (Boolean(serverStatus.prefer_wav) && wavAvailable) || !window.MediaRecorder;
    const state = { cancelled: false, jobId: "" };
    let active = null;
    let stopped = false;
    let finished = false;
    let timer = null;

    const settle = async (blob, format) => {
      if (finished || state.cancelled) return;
      finished = true;
      clearTimeout(timer);
      if (!blob || !blob.size) {
        reportError(options, fail("The recording was empty; hold the microphone a little longer."));
        return;
      }
      try {
        await transcribe(blob, format, options.language || "", options, state);
      } catch (error) {
        if (!state.cancelled) reportError(options, error);
      }
    };
    const failed = error => {
      if (finished || state.cancelled) return;
      finished = true;
      clearTimeout(timer);
      if (active) {
        try { active.cancel(); } catch (cancelError) { /* already stopped */ }
      }
      reportError(options, error);
    };

    try {
      if (!preferWav) {
        try {
          active = startMediaRecorder(stream, mimeChoice(), settle, failed);
        } catch (error) {
          active = null;
          if (!audioContextClass()) throw error;
          stopStream(stream);
          stream = await openMicrophone();
        }
      }
      if (!active) active = startWavRecorder(stream, settle, failed);
    } catch (error) {
      stopStream(stream);
      throw error;
    }
    timer = setTimeout(() => handle.stop(), MAX_RECORDING_MS);
    setState(options, "recording");
    const handle = {
      mode: "local",
      stop() {
        if (finished || stopped) return;
        stopped = true;
        if (active) active.stop();
      },
      cancel() {
        state.cancelled = true;
        stopped = true;
        clearTimeout(timer);
        if (state.jobId) {
          Studio.api(`/api/jobs/${encodeURIComponent(state.jobId)}/cancel`, { body: {} }).catch(() => {});
        }
        if (active) {
          try { active.cancel(); } catch (error) { /* already stopped */ }
        }
        stopStream(stream);
        setState(options, "idle");
      },
      get cancelled() { return state.cancelled; },
    };
    return handle;
  }

  async function install() {
    const data = await Studio.api("/api/ide/voice/install", { body: {} });
    const job = data && data.job;
    if (job && job.id && job.active !== false) {
      await waitForJob(job.id, { cancelled: false }, null);
    }
    return status(true);
  }

  /* -- narration ---------------------------------------------------------- */
  function wakeCommand(text) {
    const normalized = String(text || "").toLowerCase()
      .replace(/[.,!?;:]+/g, " ").replace(/\s+/g, " ").trim();
    const match = /^(?:hey |ok |okay )?mariana[ ,]+(.+)$/.exec(normalized);
    return match ? match[1].trim() : "";
  }

  function plain(text) {
    return String(text || "")
      .replace(/```[\s\S]*?```/g, " Code block. ")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
      .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/[*_>#|]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function sentences(text, limit = 1600) {
    const chunks = [];
    let rest = plain(text).slice(0, MAX_TEXT_CHARS);
    while (rest.length > limit) {
      let cut = rest.lastIndexOf(". ", limit);
      if (cut < limit / 3) cut = rest.lastIndexOf(" ", limit);
      if (cut < limit / 3) cut = limit;
      chunks.push(rest.slice(0, cut + 1).trim());
      rest = rest.slice(cut + 1).trim();
    }
    if (rest) chunks.push(rest);
    return chunks;
  }

  function emitSpeaking(speaking, text = "") {
    Studio.emit("voice:state", { speaking, text });
  }

  function stopSpeaking() {
    speechGeneration += 1;
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    emitSpeaking(false);
  }

  function speak(text, options = {}) {
    if (!synthesisSupported()) return false;
    const chunks = sentences(text);
    if (!chunks.length) return false;
    stopSpeaking();
    const generation = speechGeneration;
    const synth = window.speechSynthesis;
    let index = 0;
    const language = options.language || document.documentElement.lang || navigator.language || "en-US";
    emitSpeaking(true, plain(text).slice(0, 240));

    function next() {
      if (generation !== speechGeneration) return;
      if (index >= chunks.length) {
        emitSpeaking(false);
        return;
      }
      const utterance = new window.SpeechSynthesisUtterance(chunks[index]);
      index += 1;
      utterance.lang = language;
      utterance.rate = options.rate || 1;
      utterance.pitch = options.pitch || 1;
      utterance.onend = next;
      utterance.onerror = event => {
        if (generation !== speechGeneration) return;
        if (event.error && event.error !== "interrupted" && event.error !== "canceled") {
          options.onError && options.onError(fail(`Speech could not be read aloud (${event.error}).`));
        }
        emitSpeaking(false);
      };
      synth.speak(utterance);
    }
    next();
    return true;
  }

  function speaking() {
    return Boolean(window.speechSynthesis
      && (window.speechSynthesis.speaking || window.speechSynthesis.pending));
  }

  async function dictate(options = {}) {
    await status(true);
    const mode = await chooseMode();
    if (mode === "local") return startLocal(options);
    return startBrowser(options);
  }

  Studio.voice = {
    browserSupported, synthesisSupported, status, dictate, speak, stopSpeaking, speaking,
    plain, wakeCommand, recordingSupported: canRecord, canRecord, chooseMode, encodeWav, install,
  };
})();
