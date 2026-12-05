/* ChatCoffee – Mochi welcome screen logic (integrated inside #langGate).
 *
 * Scoped to #langGate so it never touches ChatCoffee's main UI elements or IDs.
 * Dispatches:
 *   - "chatcoffee:language-selected"  { lang: "en"|"bm"|"zh", locale, label, source, transcript }
 *   - "chatcoffee:welcome-finished"   { lang: "en"|"bm"|"zh", spoken }
 */
(function () {
  "use strict";
  const root = document.getElementById("langGate");
  if (!root) return;
  const $ = (s) => root.querySelector(s);
  const $$ = (s) => Array.from(root.querySelectorAll(s));
  const now = () => performance.now();
  const isGateVisible = () => !root.hidden;

  // ------------------------------------------------------------------ CONFIG
  const CONFIG = Object.assign({
    customerName: null,
    greetingCooldownMs: 60000,
    absenceResetMs: 45000,
    neutralAfterMs: 1800,
    recognitionLangs: ["en-MY", "ms-MY", "zh-CN"],
    sttProvider: "webspeech",
    transcribeUrl: "/api/transcribe",
    transcribeEngine: "whisper_auto",
    autoListen: true,
    storageKey: "chatcoffee.language",
    transitionMs: 1800,
    preparingNoteMs: 350,
    speechStartTimeoutMs: 3500,
  }, window.MOCHI_CONFIG || {});

  const nameParam = new URLSearchParams(location.search).get("name");
  if (!CONFIG.customerName && nameParam) CONFIG.customerName = nameParam;
  if (CONFIG.customerName) {
    CONFIG.customerName = String(CONFIG.customerName).replace(/[^\p{L}\p{M}\s'.-]/gu, "").trim().slice(0, 30) || null;
  }

  // ------------------------------------------------------------------ I18N
  const LANGS = {
    en: { label: "English", locale: "en-GB", html: "en" },
    bm: { label: "Bahasa Melayu", locale: "ms-MY", html: "ms" },
    zh: { label: "中文", locale: "zh-CN", html: "zh-CN" },
  };
  const I18N = {
    en: {
      eyebrow: "HI, I'M MOCHI",
      title: "Welcome! Choose your language",
      subtitle: "Tap a card below or say your language out loud.",
      selectedEyebrow: "ENGLISH SELECTED",
      selectedSubtitle: "You're all set in English. Tap again to switch.",
      audioOn: "Audio On",
      audioOff: "Audio Off",
      greeting: "Hi there! What are you looking for?",
      greetingName: "Hi, {name}! What are you looking for?",
      head: ["Hehe! Hello!", "Nice to meet you!", "Ready for some coffee?", "I'm here to help!"],
      body: ["Wheee!", "Hehe, that tickles!", "Let's make something yummy!", "Coffee time?"],
      ack: "Great! How can I help you today?",
      mic_prompt: "Speak to choose · Tap mic",
      mic_ready: "Speak to choose · Tap mic",
      mic_requesting: "Allow the microphone to continue…",
      mic_listening: "Listening... say \"English\", \"Bahasa Melayu\", or \"中文\"",
      mic_processing: "Processing…",
      mic_recognised: "Recognised: {lang}",
      mic_denied: "Microphone denied · Tap a card above",
      mic_unavailable: "Voice unavailable · Tap a card above",
      mic_error: "Couldn't hear clearly · Tap mic to retry",
      mic_service: "Speech service unavailable · Tap a card",
      nomatch: "Sorry, I didn't catch that. Please say it again or tap a card.",
      preparing: "Preparing voice…",
      tapToHear: "Tap anywhere so I can talk to you",
      textOnly: "Text only – no voice played",
      noVoice: "No voice for this language on this device – showing text",
      starting: "Opening ChatCoffee in {lang}…",
      ready: "Opening ChatCoffee in {lang}…",
      mute: "Mute Mochi",
      unmute: "Unmute Mochi",
    },
    bm: {
      eyebrow: "HAI, SAYA MOCHI",
      title: "Selamat datang! Pilih bahasa anda",
      subtitle: "Tekan kad di bawah atau sebut bahasa pilihan anda.",
      selectedEyebrow: "BAHASA MELAYU DIPILIH",
      selectedSubtitle: "Bahasa Melayu ditetapkan. Tekan kad lain untuk tukar.",
      audioOn: "Audio Hidup",
      audioOff: "Audio Mati",
      greeting: "Hai! Anda sedang mencari apa?",
      greetingName: "Hai, {name}! Anda sedang mencari apa?",
      head: ["Hehe! Helo!", "Gembira berjumpa anda!", "Sedia untuk minum kopi?", "Saya sedia membantu!"],
      body: ["Yeay!", "Hehe, gelilah!", "Jom buat minuman sedap!", "Masa untuk kopi?"],
      ack: "Hebat! Bagaimana saya boleh bantu hari ini?",
      mic_prompt: "Sebut untuk pilih · Tekan mikrofon",
      mic_ready: "Sebut untuk pilih · Tekan mikrofon",
      mic_requesting: "Benarkan mikrofon untuk teruskan…",
      mic_listening: "Mendengar... sebut \"English\", \"Bahasa Melayu\", atau \"中文\"",
      mic_processing: "Sedang memproses…",
      mic_recognised: "Dikenal pasti: {lang}",
      mic_denied: "Mikrofon ditolak · Tekan kad di atas",
      mic_unavailable: "Suara tidak tersedia · Tekan kad di atas",
      mic_error: "Kurang jelas · Tekan untuk cuba lagi",
      mic_service: "Perkhidmatan suara tergendala · Tekan kad",
      nomatch: "Maaf, saya tak dengar dengan jelas. Cuba lagi atau tekan kad.",
      preparing: "Menyediakan suara…",
      tapToHear: "Tekan di mana-mana supaya saya boleh bercakap",
      textOnly: "Teks sahaja – tiada suara dimainkan",
      noVoice: "Tiada suara untuk bahasa ini pada peranti ini – teks dipaparkan",
      starting: "Membuka ChatCoffee dalam {lang}…",
      ready: "Membuka ChatCoffee dalam {lang}…",
      mute: "Senyapkan Mochi",
      unmute: "Nyahsenyap Mochi",
    },
    zh: {
      eyebrow: "你好，我是 MOCHI",
      title: "欢迎！请选择您的语言",
      subtitle: "点击下方卡片，或直接说出您想使用的语言。",
      selectedEyebrow: "已选择中文",
      selectedSubtitle: "已设置为中文，点击其他卡片可随时切换。",
      audioOn: "语音开启",
      audioOff: "语音静音",
      greeting: "你好！你想找什么呢？",
      greetingName: "你好，{name}！你想找什么呢？",
      head: ["嘿嘿！你好！", "很高兴认识你！", "准备好喝咖啡了吗？", "我随时为你服务！"],
      body: ["哇～！", "嘿嘿，好痒！", "一起做杯好喝的吧！", "咖啡时间到了吗？"],
      ack: "好选择！今天想喝点什么呢？",
      mic_prompt: "语音选择 · 点击麦克风",
      mic_ready: "语音选择 · 点击麦克风",
      mic_requesting: "请允许使用麦克风…",
      mic_listening: "正在聆听... 请说 \"English\"、\"Bahasa Melayu\" 或 \"中文\"",
      mic_processing: "正在处理…",
      mic_recognised: "已识别：{lang}",
      mic_denied: "麦克风权限被拒绝 · 请点击上方卡片",
      mic_unavailable: "暂不支持语音 · 请点击上方卡片",
      mic_error: "没听清楚 · 点击重试",
      mic_service: "语音服务不可用 · 请点击上方卡片",
      nomatch: "抱歉，我没听清楚。请再说一次或点击卡片。",
      preparing: "正在准备语音…",
      tapToHear: "点击任意位置，我就可以开口说话",
      textOnly: "仅文字 – 未播放语音",
      noVoice: "此设备没有该语言的语音 – 仅显示文字",
      starting: "正在以{lang}打开 ChatCoffee…",
      ready: "正在以{lang}打开 ChatCoffee…",
      mute: "静音 Mochi",
      unmute: "取消静音",
    },
  };
  let uiLang = "en";
  const t = (key, params, lang) => {
    let s = (I18N[lang || uiLang] || I18N.en)[key];
    if (s === undefined) s = I18N.en[key];
    if (typeof s === "string" && params) s = s.replace(/\{(\w+)\}/g, (m, k) => (params[k] != null ? params[k] : m));
    return s;
  };

  function applyTexts() {
    if (!selected) {
      $("#mochiEyebrow").textContent = t("eyebrow");
      $("#mochiGateTitle").textContent = t("title");
      $("#mochiSubtitle").textContent = t("subtitle");
    } else {
      $("#mochiEyebrow").textContent = t("selectedEyebrow");
      $("#mochiSubtitle").textContent = t("selectedSubtitle");
    }
    $("#mochiMuteLabel").textContent = t(Voice.muted ? "audioOff" : "audioOn");
    $$("[data-mochi-aria]").forEach((el) => {
      const key = el.id === "mochiMuteBtn" && Voice.muted ? "unmute" : el.dataset.mochiAria;
      el.setAttribute("aria-label", t(key)); el.title = t(key);
    });
    if (isGateVisible()) document.documentElement.lang = LANGS[uiLang].html;
    Listener.render();
  }

  // ------------------------------------------------------------------ character
  const reduceQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const mochi = new window.MochiCharacter($("#mochi"), { reducedMotion: reduceQuery.matches });
  if (!isGateVisible() && mochi.setPaused) mochi.setPaused(true);
  reduceQuery.addEventListener && reduceQuery.addEventListener("change", (e) => mochi.setReducedMotion(e.matches));

  // ------------------------------------------------------------------ Voice (TTS)
  const FEMALE = /female|woman|girl|zira|aria|jenny|ava|samantha|victoria|karen|moira|tessa|fiona|serena|susan|hazel|libby|sonia|natasha|clara|emma|michelle|yasmin|amira|xiaoxiao|xiaoyi|xiaohan|xiaomo|xiaoxuan|xiaoyou|huihui|yaoyao|tingting|ting-ting|meijia|mei-jia|sin-ji|sinji|hiumaan|hsiaochen|hanhan|damayanti|gadis|google us english|google 普通话|google 國語|google bahasa indonesia/i;
  const MALE = /\bmale\b|david|mark|guy|ryan|george|daniel|fred|thomas|osman|yunxi|yunyang|yunjian|kangkang|liang|ardi|aaron|arthur|oliver|rishi|james|eric|andrew|brian|christopher|roger|steffan/i;
  const VOICE_LANGS = { en: ["en-gb", "en-us", "en-au", "en-sg", "en-in", "en"], bm: ["ms-my", "ms", "id-id", "id"], zh: ["zh-cn", "cmn", "zh", "zh-tw", "zh-hk"] };
  const MS_PER_CHAR = { en: 68, bm: 64, zh: 230 };

  const Voice = {
    muted: localStorage.getItem("mochi.muted") === "1",
    speaking: false,
    priority: 0,
    lastResult: null,
    provider: null,
    cache: {},
    seq: 0,
    utterance: null,
    timings: [],

    supported() { return !!this.provider || "speechSynthesis" in window; },
    allowed() {
      if (this.muted || !this.supported() || !isGateVisible()) return false;
      if (navigator.userActivation) return navigator.userActivation.hasBeenActive;
      return userInteracted;
    },
    refreshVoices() { this.cache = {}; if ("speechSynthesis" in window) this.list = speechSynthesis.getVoices(); },
    pickVoice(lang) {
      if (!("speechSynthesis" in window)) return null;
      if (Object.prototype.hasOwnProperty.call(this.cache, lang)) return this.cache[lang];
      const voices = this.list && this.list.length ? this.list : speechSynthesis.getVoices();
      let best = null, bestScore = -1e9;
      const prefs = VOICE_LANGS[lang];
      for (const v of voices) {
        const vl = (v.lang || "").toLowerCase().replace("_", "-");
        const idx = prefs.findIndex((p) => vl === p || vl.startsWith(p + "-") || (p.length === 2 && vl.startsWith(p)));
        if (idx < 0) continue;
        let score = 100 - idx * 10;
        if (FEMALE.test(v.name)) score += 40;
        if (MALE.test(v.name)) score -= 60;
        if (/natural|neural|online|enhanced|premium/i.test(v.name)) score += 12;
        if (v.localService) score += 6;
        if (score > bestScore) { best = v; bestScore = score; }
      }
      if (voices.length) this.cache[lang] = best;
      return best;
    },
    cancel() {
      this.seq += 1;
      if (this.provider && this.provider.cancel) this.provider.cancel();
      if ("speechSynthesis" in window && (speechSynthesis.speaking || speechSynthesis.pending)) speechSynthesis.cancel();
      this.utterance = null;
      this.speaking = false; this.priority = 0;
      mochi.setActivity(Listener.active ? "listening" : "idle");
    },
    speak(text, lang, opts) {
      opts = opts || {};
      const priority = opts.priority || 1;
      const skip = (reason) => ({ willSpeak: false, reason, promise: Promise.resolve({ played: false, reason }) });
      if (!this.allowed()) return skip(this.muted ? "muted" : "blocked");
      if (Listener.active) return skip("listening");
      if (this.speaking && priority <= this.priority) return skip("busy");
      const voice = this.provider ? null : this.pickVoice(lang);
      if (!this.provider && !voice && lang !== "en") return skip("no_voice");
      if (this.speaking || this.utterance) this.cancel();
      const id = ++this.seq;
      const live = () => id === this.seq;
      const t0 = performance.now();
      const timing = { lang, text, voice: voice ? voice.name : null, clickAt: opts.clickAt || null, speakCalledAt: t0, startAt: null, endAt: null };
      this.timings.push(timing); if (this.timings.length > 20) this.timings.shift();
      this.priority = priority;

      let resolveFn;
      const promise = new Promise((r) => { resolveFn = r; });
      let started = false, done = false, preparingTimer = null, startTimer = null, endTimer = null;
      const finish = (res) => {
        if (done) return; done = true;
        clearTimeout(preparingTimer); clearTimeout(startTimer); clearTimeout(endTimer);
        timing.endAt = performance.now();
        if (live()) { this.speaking = false; this.priority = 0; this.utterance = null; if (!Listener.active) mochi.setActivity("idle"); }
        res.startDelayMs = timing.startAt ? Math.round(timing.startAt - (timing.clickAt || t0)) : null;
        resolveFn(res);
      };
      const hooks = {
        start: () => {
          if (!live() || started) return;
          started = true; clearTimeout(preparingTimer); clearTimeout(startTimer);
          timing.startAt = performance.now();
          this.speaking = true;
          mochi.setActivity("speaking");
          if (opts.onStart) opts.onStart();
          const est = text.length * (MS_PER_CHAR[lang] || 70);
          endTimer = setTimeout(() => finish({ played: true, reason: "end_timeout" }), est * 2 + 4000);
        },
        boundary: (charIndex, charLength) => {
          if (!live()) return;
          mochi.pulseMouth(1);
          if (opts.onBoundary) opts.onBoundary(charIndex, charLength);
        },
        end: () => finish({ played: started, reason: started ? null : "not_started" }),
        error: (reason) => finish({ played: false, reason: reason || "error" }),
      };
      preparingTimer = setTimeout(() => { if (!started && live() && opts.onPreparing) opts.onPreparing(); }, CONFIG.preparingNoteMs);
      startTimer = setTimeout(() => {
        if (started || done) return;
        if (live() && "speechSynthesis" in window && (speechSynthesis.speaking || speechSynthesis.pending)) speechSynthesis.cancel();
        finish({ played: false, reason: "timeout" });
      }, CONFIG.speechStartTimeoutMs);

      if (this.provider) {
        this.provider.speak(text, lang, { start: hooks.start, boundary: hooks.boundary, end: hooks.end })
          .then((r) => finish(Object.assign({ played: started }, r || {})))
          .catch(() => hooks.error("provider_error"));
        return { willSpeak: true, reason: null, promise };
      }
      const u = new SpeechSynthesisUtterance(text);
      if (voice) { u.voice = voice; u.lang = voice.lang; } else u.lang = LANGS[lang].locale;
      u.pitch = 1.35; u.rate = lang === "zh" ? 0.95 : 1.02; u.volume = 1;
      u.onstart = hooks.start;
      u.onboundary = (e) => { if (!e.name || e.name === "word") hooks.boundary(e.charIndex, e.charLength); };
      u.onend = hooks.end;
      u.onerror = (e) => hooks.error(e.error);
      this.utterance = u;
      speechSynthesis.speak(u);
      return { willSpeak: true, reason: null, promise };
    },
  };
  if ("speechSynthesis" in window) {
    Voice.refreshVoices();
    if (speechSynthesis.addEventListener) speechSynthesis.addEventListener("voiceschanged", () => Voice.refreshVoices());
    else speechSynthesis.onvoiceschanged = () => Voice.refreshVoices();
  }

  // ------------------------------------------------------------------ synchronized text reveal
  class TextReveal {
    constructor(text, lang, onUpdate) {
      this.text = text; this.lang = lang; this.onUpdate = onUpdate;
      this.pos = 0; this.boundaryPos = 0; this.hasBoundary = false; this.timer = null; this.done = false;
      this.msPerChar = (MS_PER_CHAR[lang] || 70) / (lang === "zh" ? 0.95 : 1.02);
    }
    snap(p) {
      if (p >= this.text.length) return this.text.length;
      if (this.lang === "zh") return Math.ceil(p);
      const next = this.text.slice(Math.floor(p)).search(/\s/);
      return next < 0 ? this.text.length : Math.floor(p) + next;
    }
    start() {
      if (this.done || this.timer) return;
      this.t0 = performance.now();
      this.timer = setInterval(() => this.tick(), 40);
      this.tick();
    }
    tick() {
      const timed = (performance.now() - this.t0) / this.msPerChar;
      const target = this.hasBoundary ? Math.max(this.boundaryPos, timed * 0.6) : Math.max(timed, 1);
      const p = this.snap(Math.min(target, this.text.length));
      if (p > this.pos) { this.pos = p; this.onUpdate(this.text.slice(0, p), false); }
    }
    boundary(charIndex, charLength) {
      this.hasBoundary = true;
      const end = charLength ? charIndex + charLength : this.snap(charIndex + 1);
      this.boundaryPos = Math.max(this.boundaryPos, end);
      if (this.timer) this.tick();
    }
    finish() {
      if (this.done) return;
      this.done = true; clearInterval(this.timer); this.timer = null;
      this.pos = this.text.length; this.onUpdate(this.text, true);
    }
    stop() { this.done = true; clearInterval(this.timer); this.timer = null; }
  }

  // ------------------------------------------------------------------ speech bubble
  let bubbleTimer = null, sayToken = 0;
  function showBubble(text, note, waiting) {
    const b = $("#mochiBubble");
    $("#mochiBubbleText").textContent = text;
    $("#mochiBubbleNote").textContent = note || "";
    b.classList.toggle("is-waiting", !!waiting);
    b.hidden = false;
    b.style.animation = "none"; void b.offsetWidth; b.style.animation = "";
    clearTimeout(bubbleTimer);
    if (!waiting) bubbleTimer = setTimeout(() => { if (!Voice.speaking) b.hidden = true; }, Math.max(4200, text.length * 110));
  }
  function setBubbleNote(note) { $("#mochiBubbleNote").textContent = note || ""; }
  function noteFor(reason) {
    if (reason === "blocked") return t("tapToHear");
    if (reason === "no_voice") return t("noVoice");
    if (reason === "muted" || reason === "busy" || !reason) return "";
    return t("textOnly");
  }

  function say(text, lang, opts) {
    opts = opts || {};
    lang = lang || uiLang;
    const token = ++sayToken;
    const reveal = new TextReveal(text, lang, (shown, done) => {
      if (token === sayToken) { $("#mochiBubbleText").textContent = shown; if (done) $("#mochiBubble").classList.remove("is-waiting"); }
      if (opts.onText) opts.onText(shown, done);
    });
    const job = Voice.speak(text, lang, {
      priority: opts.priority, clickAt: opts.clickAt,
      onPreparing: () => { if (token === sayToken) setBubbleNote(t("preparing")); if (opts.onPreparing) opts.onPreparing(); },
      onStart: () => {
        if (token === sayToken) { setBubbleNote(""); $("#mochiBubble").classList.remove("is-waiting"); }
        reveal.start();
        if (opts.onStart) opts.onStart();
      },
      onBoundary: (ci, cl) => reveal.boundary(ci, cl),
    });
    if (!job.willSpeak) { reveal.finish(); showBubble(text, noteFor(job.reason)); }
    else showBubble("", "", true);
    return job.promise.then((res) => {
      Voice.lastResult = res;
      reveal.finish();
      if (token === sayToken) {
        const b = $("#mochiBubble");
        b.classList.remove("is-waiting");
        if (res.played) { clearTimeout(bubbleTimer); bubbleTimer = setTimeout(() => { b.hidden = true; }, 1800); }
        else if (job.willSpeak) { setBubbleNote(noteFor(res.reason)); clearTimeout(bubbleTimer); bubbleTimer = setTimeout(() => { b.hidden = true; }, Math.max(4200, text.length * 110)); }
      }
      if (opts.onDone) opts.onDone(res);
      return res;
    });
  }

  // ------------------------------------------------------------------ Listener (voice language selection)
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const MATCHERS = [
    ["en", /\b(english|inggeris|bahasa inggeris|eng)\b|英文|英语|英語/i],
    ["bm", /\b(malay|melayu|bahasa melayu|bahasa malaysia|malaysia|bm)\b|马来文|马来语|馬來|巫语/i],
    ["zh", /\b(chinese|mandarin|zhong ?wen|zhongwen|hua ?yu|huayu|cina|bahasa cina|putonghua)\b|中文|华语|華語|普通话|普通話|汉语|漢語|国语|國語/i],
  ];
  function matchLanguage(text) {
    let found = null, pos = -1;
    for (const [code, re] of MATCHERS) {
      const g = new RegExp(re.source, "gi");
      let m;
      while ((m = g.exec(text))) { if (m.index >= pos) { pos = m.index; found = code; } }
    }
    return found;
  }

  const Listener = {
    state: "ready",
    active: false, attempt: 0, permission: "unknown", rec: null, recorder: null,
    stream: null, ctx: null, analyser: null, raf: null, recognisedLang: null,

    available() {
      const media = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
      if (CONFIG.sttProvider === "server") return media && !!window.MediaRecorder;
      return !!SR && media;
    },
    async init() {
      if (!this.available()) { this.set("unavailable"); return; }
      try {
        const p = await navigator.permissions.query({ name: "microphone" });
        this.permission = p.state;
        p.onchange = () => { this.permission = p.state; if (p.state === "denied") this.set("denied"); else if (!this.active) this.set(this.idleState()); };
      } catch (e) { this.permission = "unknown"; }
      this.set(this.permission === "denied" ? "denied" : this.idleState());
    },
    idleState() { return this.permission === "granted" ? "ready" : "prompt"; },
    set(state, extra) {
      this.state = state;
      if (extra && extra.lang) this.recognisedLang = extra.lang;
      this.render();
    },
    render() {
      const btn = $("#mochiMicBtn");
      if (!btn) return;
      btn.dataset.state = this.state;
      const key = { ready: "mic_ready", prompt: "mic_prompt", requesting: "mic_requesting", listening: "mic_listening",
        processing: "mic_processing", recognised: "mic_recognised", denied: "mic_denied", unavailable: "mic_unavailable",
        error: "mic_error", service: "mic_service" }[this.state];
      $("#mochiMicText").textContent = t(key, { lang: this.recognisedLang ? LANGS[this.recognisedLang].label : "" });
      btn.setAttribute("aria-pressed", this.state === "listening" ? "true" : "false");
    },
    toggle() {
      if (!isGateVisible() || this.state === "unavailable") return;
      if (this.active) this.stop(); else this.start();
    },
    async start() {
      if (!isGateVisible() || this.active || selected) return;
      if (!this.available()) { this.set("unavailable"); return; }
      Voice.cancel();
      this.active = true;
      this.set("requesting");
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      } catch (err) {
        this.active = false; this.cleanup();
        const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
        this.permission = denied ? "denied" : this.permission;
        this.set(denied ? "denied" : "unavailable");
        mochi.react("confused", 1600);
        return;
      }
      if (!isGateVisible()) { this.active = false; this.cleanup(); return; }
      this.permission = "granted";
      this.startMeter();
      if (CONFIG.sttProvider === "server") this.startServer(); else this.startWebSpeech();
    },
    startWebSpeech() {
      const rec = new SR();
      this.rec = rec;
      const langs = CONFIG.recognitionLangs.length ? CONFIG.recognitionLangs : ["en-MY"];
      rec.lang = langs[this.attempt % langs.length];
      rec.interimResults = true; rec.maxAlternatives = 5; rec.continuous = false;
      let heard = false, matched = false;
      rec.onstart = () => { this.set("listening"); mochi.setActivity("listening"); };
      rec.onspeechend = () => { if (!matched) { this.set("processing"); mochi.setActivity("processing"); } };
      rec.onresult = (e) => {
        for (let i = e.resultIndex; i < e.results.length; i++) {
          for (let j = 0; j < e.results[i].length; j++) {
            const text = e.results[i][j].transcript;
            if (text && text.trim()) heard = true;
            const lang = matchLanguage(text);
            if (lang && !matched) { matched = true; this.recognised(lang, text); try { rec.abort(); } catch (x) { /* ended */ } return; }
          }
        }
      };
      rec.onerror = (e) => {
        if (e.error === "not-allowed" || e.error === "service-not-allowed") { this.permission = "denied"; this.finish("denied"); }
        else if (e.error === "aborted") { /* stopped by us */ }
        else if (e.error === "no-speech") this.finish("nomatch");
        else if (e.error === "network" || e.error === "language-not-supported" || e.error === "audio-capture") this.finish("service");
        else this.finish("error");
      };
      rec.onend = () => { if (!matched && this.active) this.finish(heard ? "nomatch" : "nomatch"); };
      try { rec.start(); } catch (e) { this.finish("error"); }
    },
    startServer() {
      const chunks = [];
      const rec = new MediaRecorder(this.stream);
      this.recorder = rec;
      rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      rec.onstop = async () => {
        if (!this.active) return;
        this.set("processing"); mochi.setActivity("processing");
        this.stopMeter();
        try {
          const form = new FormData();
          form.append("file", new Blob(chunks, { type: rec.mimeType || "audio/webm" }), "speech.webm");
          form.append("engine", CONFIG.transcribeEngine);
          const res = await fetch(CONFIG.transcribeUrl, { method: "POST", body: form });
          const data = await res.json();
          const lang = data && data.text ? matchLanguage(data.text) : null;
          if (lang) this.recognised(lang, data.text); else this.finish("nomatch");
        } catch (e) { this.finish("error"); }
      };
      rec.start(250);
      this.set("listening"); mochi.setActivity("listening");
      this.serverStarted = now(); this.heardAt = 0;
    },
    recognised(lang, text) {
      this.active = false;
      this.cleanup();
      this.set("recognised", { lang });
      selectLanguage(lang, "voice", text, performance.now());
    },
    finish(outcome) {
      const wasActive = this.active;
      this.active = false;
      this.cleanup();
      this.attempt += 1;
      if (outcome === "denied") { this.set("denied"); mochi.setActivity("idle"); mochi.react("confused", 1600); return; }
      mochi.setActivity("idle");
      if (outcome === "error") { this.set("error"); mochi.react("confused", 1600); return; }
      if (outcome === "service") { this.set("service"); mochi.react("confused", 1600); return; }
      this.set(this.idleState());
      if (wasActive && outcome === "nomatch") { mochi.react("confused", 2000); showBubble(t("nomatch"), ""); }
    },
    stop() {
      if (!this.active) return;
      if (this.rec) { try { this.rec.stop(); } catch (e) { /* ignore */ } }
      else if (this.recorder && this.recorder.state !== "inactive") this.recorder.stop();
      else this.finish("nomatch");
    },
    abort() {
      this.active = false;
      if (this.rec) { try { this.rec.abort(); } catch (e) { /* ignore */ } }
      if (this.recorder && this.recorder.state !== "inactive") { this.recorder.onstop = null; this.recorder.stop(); }
      this.cleanup();
      mochi.setActivity("idle");
    },
    startMeter() {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC || !this.stream) return;
      this.ctx = new AC();
      const src = this.ctx.createMediaStreamSource(this.stream);
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      src.connect(this.analyser);
      const data = new Uint8Array(this.analyser.frequencyBinCount);
      const draw = () => {
        if (!this.analyser) return;
        this.analyser.getByteFrequencyData(data);
        let total = 0;
        for (let i = 0; i < 14; i++) total += data[2 + i * 2] / 255;
        if (this.recorder && this.recorder.state === "recording") {
          const level = total / 14;
          if (level > 0.18) this.heardAt = now();
          if ((this.heardAt && now() - this.heardAt > 1200) || now() - this.serverStarted > 6000) this.recorder.stop();
        }
        this.raf = requestAnimationFrame(draw);
      };
      this.raf = requestAnimationFrame(draw);
    },
    stopMeter() {
      if (this.raf) cancelAnimationFrame(this.raf);
      this.raf = null;
      this.analyser = null;
      if (this.ctx) { this.ctx.close().catch(() => {}); this.ctx = null; }
    },
    cleanup() {
      this.stopMeter();
      if (this.stream) { this.stream.getTracks().forEach((tr) => tr.stop()); this.stream = null; }
      this.rec = null; this.recorder = null;
    },
  };

  // ------------------------------------------------------------------ presence + greeting
  let presence = false, lastPointer = 0, pointerInside = false, greetedAt = -Infinity;
  let pendingVoiceGreeting = false, userInteracted = false, selected = null, presenceTimer = null, hoveredBtn = null;
  const stats = { greetings: 0, spokenGreetings: 0 };

  function greetingText(lang) {
    return CONFIG.customerName ? t("greetingName", { name: CONFIG.customerName }, lang) : t("greeting", null, lang);
  }

  function onPresence() {
    if (!isGateVisible() || presence || selected) return;
    presence = true;
    mochi.react("curious", 750);
    clearTimeout(presenceTimer);
    presenceTimer = setTimeout(() => {
      if (!isGateVisible()) return;
      mochi.react("approve", 900);
      presenceTimer = setTimeout(greet, 450);
    }, 750);
  }

  async function greet() {
    if (!isGateVisible() || selected || Listener.active) return;
    if (now() - greetedAt < CONFIG.greetingCooldownMs) return;
    greetedAt = now();
    stats.greetings += 1;
    mochi.cheer(1200);
    const res = await say(greetingText(), uiLang, { onStart: () => mochi.cheer(1400) });
    if (res.played) { stats.spokenGreetings += 1; pendingVoiceGreeting = false; }
    else if (res.reason === "blocked") pendingVoiceGreeting = true;
    if (res.played || res.reason !== "blocked") maybeAutoListen();
  }

  function maybeAutoListen() {
    if (isGateVisible() && CONFIG.autoListen && Listener.permission === "granted" && !Listener.active && !selected && Listener.attempt === 0
        && ["ready", "prompt"].includes(Listener.state)) {
      setTimeout(() => { if (isGateVisible() && !Voice.speaking && !selected) Listener.start(); }, 400);
    }
  }

  function onFirstActivation(e) {
    if (!isGateVisible()) return;
    const firstTime = !userInteracted;
    userInteracted = true;
    const onControl = e.target.closest && e.target.closest(".mochi-lang-btn, .mochi-mic-pill, .mochi-topbar, .mochi-hit");
    if (pendingVoiceGreeting && !onControl && !Voice.speaking && !Listener.active && !selected) {
      pendingVoiceGreeting = false;
      say(greetingText(), uiLang, { clickAt: e.timeStamp, onStart: () => mochi.cheer(1400) }).then((res) => { if (res.played) stats.spokenGreetings += 1; maybeAutoListen(); });
    }
    if (firstTime && !presence) { lastPointer = now(); onPresence(); }
  }
  root.addEventListener("pointerdown", onFirstActivation, true);
  document.addEventListener("keydown", (e) => {
    if (!isGateVisible()) return;
    if (e.key === "Tab" || e.key === "Enter" || e.key === " ") onFirstActivation(e);
  }, true);

  root.addEventListener("pointermove", (e) => {
    if (!isGateVisible()) return;
    lastPointer = now();
    pointerInside = true;
    if (!mochi.gazeOverride) mochi.lookAt(e.clientX, e.clientY);
    mochi.setBaseMood(hoveredBtn ? "approve" : "tracking");
    if (!presence) onPresence();
  }, { passive: true });
  root.addEventListener("pointerdown", (e) => {
    if (!isGateVisible()) return;
    lastPointer = now(); mochi.lookAt(e.clientX, e.clientY);
  }, { passive: true });
  root.addEventListener("pointerleave", () => {
    pointerInside = false; mochi.lookAt(null); mochi.lookAtElement(null); mochi.setBaseMood("idle");
  });
  window.addEventListener("blur", () => {
    if (!isGateVisible()) return;
    pointerInside = false; mochi.lookAt(null); mochi.setBaseMood("idle");
  });

  setInterval(() => {
    if (!isGateVisible()) return;
    const idleFor = now() - lastPointer;
    if (pointerInside && idleFor > CONFIG.neutralAfterMs && !mochi.gazeOverride) { mochi.lookAt(null); mochi.setBaseMood("idle"); }
    if (presence && idleFor > CONFIG.absenceResetMs && !Voice.speaking && !Listener.active) presence = false;
  }, 250);

  // ------------------------------------------------------------------ click interactions
  const bags = {};
  function nextPhrase(kind) {
    const list = t(kind);
    const key = kind + uiLang;
    if (!bags[key] || !bags[key].length) {
      const last = bags[key + "_last"];
      bags[key] = list.map((_, i) => i).sort(() => Math.random() - 0.5);
      if (bags[key][bags[key].length - 1] === last && bags[key].length > 1) bags[key].reverse();
    }
    const idx = bags[key].pop();
    bags[key + "_last"] = idx;
    return list[idx];
  }

  function spawnFx(kind, count) {
    const layer = $("#mochiFx");
    const c = mochi.faceCenter();
    const base = layer.getBoundingClientRect();
    for (let i = 0; i < count; i++) {
      const el = document.createElement("span");
      el.className = "mochi-fx" + (kind === "sparkle" ? " sparkle" : "");
      el.textContent = kind === "sparkle" ? "✦" : "♥";
      el.style.left = `${c.x - base.left + (Math.random() * 140 - 70)}px`;
      el.style.top = `${c.y - base.top - 70 - Math.random() * 30}px`;
      el.style.animationDelay = `${i * 120}ms`;
      el.addEventListener("animationend", () => el.remove());
      layer.appendChild(el);
    }
  }

  const stage = $("#mochi");
  stage.addEventListener("click", (e) => {
    if (!isGateVisible()) return;
    const part = e.target.closest("[data-part]");
    if (!part) return;
    const busy = Voice.speaking || Listener.active;
    const c = mochi.faceCenter();
    if (part.dataset.part === "head") {
      mochi.blink();
      mochi.react("happy", 1500);
      mochi.tiltImpulse(e.clientX < c.x ? -14 : 14);
      mochi.bounce();
      spawnFx("heart", 2);
      if (!busy) say(nextPhrase("head"), uiLang, { clickAt: e.timeStamp });
    } else {
      mochi.wave();
      mochi.sway(e.clientX < c.x ? -1 : 1);
      mochi.react("excited", 1300);
      spawnFx("sparkle", 3);
      if (!busy) say(nextPhrase("body"), uiLang, { clickAt: e.timeStamp });
    }
  });

  // ------------------------------------------------------------------ language buttons
  $$(".mochi-lang-btn").forEach((btn) => {
    const look = () => { if (selected) return; hoveredBtn = btn; mochi.lookAtElement(btn); mochi.setBaseMood("approve"); };
    const unlook = () => { if (hoveredBtn === btn) hoveredBtn = null; mochi.lookAtElement(null); mochi.setBaseMood("tracking"); };
    btn.addEventListener("pointerenter", look);
    btn.addEventListener("focus", look);
    btn.addEventListener("pointerleave", unlook);
    btn.addEventListener("blur", unlook);
    btn.addEventListener("click", (e) => selectLanguage(btn.dataset.mochiLang, e.detail === 0 ? "keyboard" : "touch", null, e.timeStamp));
  });
  $("#mochiMicBtn").addEventListener("click", () => Listener.toggle());

  let transitionTimer = null, selectionToken = 0, ackPhase = "idle";
  function selectLanguage(code, source, transcript, clickAt) {
    if (!LANGS[code]) return;
    if (selected === code && ackPhase !== "idle") return;
    const token = ++selectionToken;
    const isLive = () => token === selectionToken;
    if (Listener.active) Listener.abort();
    clearTimeout(transitionTimer);
    selected = code;
    uiLang = code;
    ackPhase = "speaking";

    const label = LANGS[code].label;
    const title = $("#mochiGateTitle");
    title.textContent = "";
    title.classList.add("is-waiting");
    $("#mochiProgressWrap").hidden = false;
    const bar = $("#mochiDoneBar");
    bar.style.transition = "none"; bar.style.width = "0";
    const ack = t("ack");
    say(ack, code, {
      priority: 3, clickAt,
      onText: (shown, done) => { if (isLive()) { title.textContent = shown; if (done) title.classList.remove("is-waiting"); } },
      onPreparing: () => { if (isLive()) $("#mochiSubtitle").textContent = t("preparing"); },
      onStart: () => {
        if (!isLive()) return;
        title.classList.remove("is-waiting");
        $("#mochiSubtitle").textContent = t("selectedSubtitle");
        mochi.react("excited", Math.max(1800, ack.length * (MS_PER_CHAR[code] || 70) + 600));
        mochi.cheer(1500);
      },
    }).then((res) => {
      if (!isLive()) return;
      title.textContent = ack;
      title.classList.remove("is-waiting");
      startTransition(token, code, label, res);
    });

    try { localStorage.setItem(CONFIG.storageKey, code); } catch (e) { /* storage blocked */ }
    $$(".mochi-lang-btn").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mochiLang === code ? "true" : "false"));
    $(".mochi-langs").classList.add("has-choice");
    applyTexts();

    hoveredBtn = null;
    mochi.setBaseMood("tracking");
    mochi.lookAtElement(null);
    mochi.lookAt(null);
    mochi.react("happy", 900);
    mochi.bounce();
    mochi.cheer(1300);
    spawnFx("sparkle", 4);

    const detail = { lang: code, locale: LANGS[code].locale, label, source, transcript: transcript || null };
    window.dispatchEvent(new CustomEvent("chatcoffee:language-selected", { detail }));
    listeners.forEach((fn) => { try { fn(detail); } catch (e) { console.error(e); } });
  }

  function startTransition(token, code, label, speechResult) {
    ackPhase = "transition";
    $("#mochiSubtitle").textContent = t("starting", { lang: label });
    const bar = $("#mochiDoneBar");
    void bar.offsetWidth;
    bar.style.transition = `width ${CONFIG.transitionMs}ms ease`; bar.style.width = "100%";
    transitionTimer = setTimeout(() => {
      if (token !== selectionToken) return;
      ackPhase = "done";
      $("#mochiSubtitle").textContent = t("ready", { lang: label });
      const detail = { lang: code, spoken: !!(speechResult && speechResult.played) };
      window.dispatchEvent(new CustomEvent("chatcoffee:welcome-finished", { detail }));
    }, CONFIG.transitionMs);
  }

  function resetSelection() {
    selectionToken += 1;
    sayToken += 1;
    clearTimeout(transitionTimer);
    clearTimeout(bubbleTimer);
    clearTimeout(presenceTimer);
    Voice.cancel();
    ackPhase = "idle";
    selected = null;
    presence = false;
    uiLang = "en";
    const b = $("#mochiBubble");
    if (b) { b.hidden = true; b.classList.remove("is-waiting"); }
    $$(".mochi-lang-btn").forEach((b) => b.setAttribute("aria-pressed", "false"));
    $(".mochi-langs").classList.remove("has-choice");
    $("#mochiGateTitle").classList.remove("is-waiting");
    $("#mochiProgressWrap").hidden = true;
    const bar = $("#mochiDoneBar");
    bar.style.transition = "none"; bar.style.width = "0";
    Listener.set(Listener.permission === "denied" ? "denied" : (Listener.available() ? Listener.idleState() : "unavailable"));
    applyTexts();
  }

  // ------------------------------------------------------------------ controls
  function renderMute() {
    const b = $("#mochiMuteBtn");
    b.setAttribute("aria-pressed", Voice.muted ? "true" : "false");
    b.setAttribute("aria-label", t(Voice.muted ? "unmute" : "mute")); b.title = t(Voice.muted ? "unmute" : "mute");
    $("#mochiMuteLabel").textContent = t(Voice.muted ? "audioOff" : "audioOn");
  }
  $("#mochiMuteBtn").addEventListener("click", () => {
    Voice.muted = !Voice.muted;
    localStorage.setItem("mochi.muted", Voice.muted ? "1" : "0");
    if (Voice.muted) Voice.cancel();
    renderMute();
  });

  function activate() {
    resetSelection();
    if (mochi.setPaused) mochi.setPaused(false);
    applyTexts();
  }
  function deactivate() {
    clearTimeout(presenceTimer);
    clearTimeout(transitionTimer);
    clearTimeout(bubbleTimer);
    if (Listener.active) Listener.abort();
    Voice.cancel();
    if (mochi.setPaused) mochi.setPaused(true);
  }

  // ------------------------------------------------------------------ public integration API
  const listeners = [];
  window.MochiWelcome = {
    onLanguageSelected(fn) { if (typeof fn === "function") listeners.push(fn); },
    selectLanguage(code) { selectLanguage(code, "api"); },
    reset: resetSelection,
    activate,
    deactivate,
    toggleMic() { Listener.toggle(); },
    setCustomerName(name) { CONFIG.customerName = name ? String(name).slice(0, 30) : null; },
    setVoiceProvider(provider) { Voice.provider = provider; },
    say: (text, lang) => say(text, lang || uiLang),
    get language() { return selected; },
    get state() { return { presence, selected, greetedAt, mic: Listener.state, speaking: Voice.speaking, ackPhase, expression: mochi.expression, stats: { ...stats } }; },
    get voiceTimings() { return Voice.timings.map((x) => ({ ...x, clickToSpeakCallMs: x.clickAt ? +(x.speakCalledAt - x.clickAt).toFixed(1) : null, clickToStartMs: x.startAt && x.clickAt ? +(x.startAt - x.clickAt).toFixed(1) : null })); },
    mochi, config: CONFIG,
  };

  // ------------------------------------------------------------------ boot
  renderMute();
  applyTexts();
  Listener.init();
})();
