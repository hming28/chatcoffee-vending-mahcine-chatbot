/* ChatCoffee - voice input with a REAL microphone waveform.
 *
 * States: idle -> requesting (permission) -> recording -> processing -> done | error
 * Engines:
 *   browser            Web Speech API (SpeechRecognition) in Chrome/Edge
 *   whisper_multitrack MediaRecorder -> POST /api/transcribe (Whisper large-v3, 4 language tracks)
 *   whisper_auto       MediaRecorder -> POST /api/transcribe (Whisper turbo, auto language)
 * Recognition language is independent of the interface language:
 *   - Whisper engines are sent NO language: the server compares an automatic track with
 *     Malay / English / Chinese tracks using the audio only (best for Rojak).
 *   - The browser engine needs one locale per attempt (en-MY / ms-MY / zh-CN). It cannot detect
 *     code-switching automatically, so the locale is a separate "speech input language" setting.
 * The transcript is passed on exactly as recognised (raw_text); phonetic fixes are internal only.
 * The waveform is drawn from an AnalyserNode connected to the actual microphone stream,
 * so it only moves when sound is captured. All tracks and the AudioContext are closed when
 * recording ends.
 */
(function () {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const SPEECH_LOCALES = ["en-MY", "ms-MY", "zh-CN"];

  class VoiceRecorder {
    constructor(opts) {
      this.opts = opts; // { canvas, onState(state, info), onInterim(text), onFinal(text, meta), getSpeechLocale(), getEngine() }
      this.state = "idle";
      this.stream = null; this.audioCtx = null; this.analyser = null; this.raf = null;
      this.recorder = null; this.chunks = []; this.recognition = null; this.finalText = ""; this.confidences = [];
      this.startedAt = 0; this.silenceSince = 0; this.heardVoice = false; this.maxTimer = null;
      this.cancelled = false;
    }

    static browserSupported() { return !!SR; }
    static get speechLocales() { return SPEECH_LOCALES.slice(); }
    static mediaSupported() {
      return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
    }

    set(state, info) { this.state = state; this.opts.onState(state, info || {}); }
    get busy() { return ["requesting", "recording", "processing"].includes(this.state); }

    async start() {
      if (this.busy) return;
      const engine = this.opts.getEngine();
      this.cancelled = false; this.finalText = ""; this.heardVoice = false; this.confidences = [];
      if (!engine) return this.set("error", { code: "err_no_engine" });
      if (engine === "browser" && !SR) return this.set("error", { code: "err_no_support" });
      if (engine !== "browser" && !VoiceRecorder.mediaSupported()) return this.set("error", { code: "err_no_support" });

      this.set("requesting");
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      } catch (err) {
        this.cleanup();
        const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
        return this.set("error", { code: denied ? "err_mic_denied" : "err_no_support" });
      }
      if (this.cancelled) { this.cleanup(); return this.set("idle"); }
      this.startMeter();
      this.startedAt = Date.now();
      if (engine === "browser") this.startBrowser();
      else this.startRecorder(engine);
      this.maxTimer = setTimeout(() => this.stop(), 15000);
    }

    /* ---------- live waveform from the microphone ---------- */
    startMeter() {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC || !this.stream) return;
      this.audioCtx = new AC();
      const src = this.audioCtx.createMediaStreamSource(this.stream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 1024;
      src.connect(this.analyser);
      const data = new Uint8Array(this.analyser.fftSize);
      const canvas = this.opts.canvas;
      const ctx = canvas.getContext("2d");
      const draw = () => {
        if (!this.analyser) return;
        this.analyser.getByteTimeDomainData(data);
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
        ctx.clearRect(0, 0, w, h);
        const bars = 36, step = Math.floor(data.length / bars), gap = 3 * dpr;
        const barW = Math.max(1, (w - gap * (bars - 1)) / bars);   // never negative on a narrow/hidden canvas
        let rmsSum = 0;
        ctx.fillStyle = getComputedStyle(canvas).color || "#22A55A";
        for (let i = 0; i < bars; i++) {
          let peak = 0;
          for (let j = 0; j < step; j++) peak = Math.max(peak, Math.abs(data[i * step + j] - 128));
          rmsSum += peak;
          const amp = Math.max(2 * dpr, (peak / 128) * h * 1.6);
          const bh = Math.min(h, amp);
          ctx.beginPath();
          ctx.roundRect ? ctx.roundRect(i * (barW + gap), (h - bh) / 2, barW, bh, Math.max(0, Math.min(barW, bh) / 2))
                        : ctx.rect(i * (barW + gap), (h - bh) / 2, barW, bh);
          ctx.fill();
        }
        const level = rmsSum / bars / 128;
        this.trackSilence(level);
        this.opts.onState(this.state, { elapsed: Date.now() - this.startedAt, level });
        this.raf = requestAnimationFrame(draw);
      };
      this.raf = requestAnimationFrame(draw);
    }

    trackSilence(level) {
      if (this.state !== "recording") return;
      const now = Date.now();
      if (level > 0.08) { this.heardVoice = true; this.silenceSince = 0; return; }
      if (!this.heardVoice) return;
      if (!this.silenceSince) this.silenceSince = now;
      // Auto-stop after 1.8 s of silence following speech (Whisper engines only;
      // the browser engine ends by itself).
      if (now - this.silenceSince > 1800 && this.recorder) this.stop();
    }

    /* ---------- Web Speech API ---------- */
    startBrowser() {
      const rec = new SR();
      this.recognition = rec;
      // NOT the interface language: the customer may speak English while the screen is in Malay.
      const locale = this.opts.getSpeechLocale ? this.opts.getSpeechLocale() : "en-MY";
      rec.lang = SPEECH_LOCALES.includes(locale) ? locale : "en-MY";
      rec.interimResults = true; rec.continuous = false; rec.maxAlternatives = 1;
      rec.onstart = () => this.set("recording");
      rec.onresult = (e) => {
        let interim = "";
        for (let i = e.resultIndex; i < e.results.length; i++) {
          if (e.results[i].isFinal) {
            this.finalText += e.results[i][0].transcript;
            // Confidence as reported by the recogniser (0 means "not provided"); never estimated here.
            const c = e.results[i][0].confidence;
            if (typeof c === "number" && c > 0) this.confidences.push(c);
          } else interim += e.results[i][0].transcript;
        }
        this.opts.onInterim((this.finalText + " " + interim).trim());
      };
      rec.onerror = (e) => {
        const code = e.error === "not-allowed" || e.error === "service-not-allowed" ? "err_mic_denied"
          : e.error === "no-speech" ? "err_no_speech" : e.error === "aborted" ? null : "err_transcribe";
        this.recognition = null;
        this.cleanup();
        if (code) this.set("error", { code }); else this.set("idle");
      };
      rec.onend = () => {
        if (this.state === "error" || this.state === "idle") return;
        const text = this.finalText.trim();
        this.recognition = null;
        this.cleanup();
        if (this.cancelled) return this.set("idle");
        if (!text) return this.set("error", { code: "err_no_speech" });
        const confidence = this.confidences.length ? Math.min(...this.confidences) : null;
        this.set("done", { text });
        this.opts.onFinal(text, { engine: "browser", locale: rec.lang, confidence });
      };
      try { rec.start(); } catch (err) { this.cleanup(); this.set("error", { code: "err_transcribe" }); }
    }

    /* ---------- Whisper (server) ---------- */
    startRecorder(engine) {
      let mime = "";
      for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"]) {
        if (window.MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(m)) { mime = m; break; }
      }
      this.chunks = [];
      this.recorder = mime ? new MediaRecorder(this.stream, { mimeType: mime }) : new MediaRecorder(this.stream);
      this.recorder.ondataavailable = (e) => { if (e.data && e.data.size) this.chunks.push(e.data); };
      this.recorder.onstop = () => this.upload(engine);
      this.recorder.start(250);
      this.set("recording");
    }

    async upload(engine) {
      const type = (this.recorder && this.recorder.mimeType) || "audio/webm";
      const blob = new Blob(this.chunks, { type });
      this.recorder = null; this.chunks = [];
      this.cleanup();
      if (this.cancelled) return this.set("idle");
      if (!this.heardVoice || blob.size < 1200) return this.set("error", { code: "err_no_speech" });
      this.set("processing");
      const form = new FormData();
      form.append("file", blob, type.includes("mp4") ? "speech.mp4" : "speech.webm");
      form.append("engine", engine);   // no interface language is sent: recognition must not depend on it
      try {
        const res = await fetch("/api/transcribe", { method: "POST", body: form });
        const data = await res.json().catch(() => ({}));
        const raw = data.raw_text || data.text;
        if (res.ok && data.status === "success" && raw) {
          this.set("done", { text: raw });
          this.opts.onFinal(raw, { engine, nlp_text: data.nlp_text || null, phonetic_fix: !!data.phonetic_fix,
            needs_review: !!data.needs_review, best_track: data.best_track || null });
        } else if (res.ok && data.status === "empty") {
          this.set("error", { code: "err_no_speech" });
        } else {
          this.set("error", { code: "err_transcribe", detail: data.message || data.code });
        }
      } catch (err) {
        this.set("error", { code: "err_network" });
      }
    }

    /** User pressed Stop: finish recording and transcribe what was captured. */
    stop() {
      if (this.state === "requesting") { this.cancelled = true; return; }
      if (this.state !== "recording") return;
      clearTimeout(this.maxTimer);
      if (this.recognition) { try { this.recognition.stop(); } catch (e) { /* already stopped */ } }
      else if (this.recorder && this.recorder.state !== "inactive") { this.recorder.stop(); }
      this.stopTracks();
    }

    /** Abort without sending anything (e.g. page hidden). */
    cancel() {
      this.cancelled = true;
      if (this.recognition) { try { this.recognition.abort(); } catch (e) { /* ignore */ } }
      if (this.recorder && this.recorder.state !== "inactive") this.recorder.stop();
      this.cleanup();
      if (this.state !== "processing") this.set("idle");
    }

    stopTracks() {
      if (this.stream) { this.stream.getTracks().forEach((tr) => tr.stop()); this.stream = null; }
    }

    cleanup() {
      clearTimeout(this.maxTimer);
      if (this.raf) cancelAnimationFrame(this.raf);
      this.raf = null;
      this.stopTracks();
      if (this.audioCtx) { this.audioCtx.close().catch(() => {}); this.audioCtx = null; }
      this.analyser = null;
      this.silenceSince = 0;
    }
  }

  window.VoiceRecorder = VoiceRecorder;
})();
