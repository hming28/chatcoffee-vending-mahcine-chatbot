/* ChatCoffee - coffee preparation animation controller.
 *
 * Why the old progress bar restarted: the previous kiosk restarted its timer from 0 %
 * inside the general "re-render everything" function, which also ran on every theme or
 * language change. Here the progress is NEVER stored in a counter. It is always derived
 * from the order's payment-confirmed start time (prep.started_at, saved in the server
 * state and in localStorage):
 *
 *     progress = (now - started_at) / duration
 *
 * so re-rendering, switching theme/language, changing settings or refreshing the page
 * cannot restart it. mount() is idempotent per order_id, only one interval timer can
 * exist, and once progress reaches 100 % the order stays completed.
 *
 * No coffee machine hardware is connected: this is a SIMULATED preparation animation.
 *
 * Sound effects (PrepSound below) are ORIGINAL sounds synthesised with the Web Audio API – no audio
 * files, no third-party recordings. Each sound is triggered by a PHASE CHANGE, not by the 200 ms
 * timer, and at most once per phase per order (playedByOrder). A phase sound only plays if the
 * phase started less than 1.5 s ago, so re-mounting / re-rendering (theme, language, navigation)
 * never replays an earlier sound. The visualiser is driven by an AnalyserNode on the real audio
 * output and is hidden while sound is muted, blocked by the browser or unavailable.
 */
(function () {
  const PHASES = [
    { key: "cup", end: 0.12 },
    { key: "brew", end: 0.40 },
    { key: "pour", end: 0.70 },
    { key: "extra", end: 0.88 },
    { key: "finish", end: 1.0 },
  ];
  let current = null; // { orderId, startedAt, durationMs, offset, timer, root, completed, order, onComplete, lastPhase }
  const playedByOrder = {}; // orderId -> Set of phase indexes (0-4) and 5 = completion ding
  const FRESH_MS = 1500;    // a phase sound is only played if the phase began this recently

  // ------------------------------------------------------------------ sound (Web Audio)
  const SOUND_KEY = "chatcoffee.sound.v1"; // device preference: { enabled, volume }
  const PrepSound = {
    ctx: null, master: null, analyser: null, noise: null,
    enabled: true, volume: 0.6, failed: false, voices: new Set(), raf: null, level: 0, onUi: null, gen: 0,
    later(fn, ms) { const g = this.gen; setTimeout(() => { if (g === this.gen && this.canPlay()) fn(); }, ms); },

    loadPrefs() {
      try {
        const p = JSON.parse(localStorage.getItem(SOUND_KEY) || "null");
        if (p && typeof p.enabled === "boolean") this.enabled = p.enabled;
        if (p && typeof p.volume === "number") this.volume = Math.max(0, Math.min(1, p.volume));
      } catch (e) { /* storage blocked: defaults */ }
    },
    savePrefs() { try { localStorage.setItem(SOUND_KEY, JSON.stringify({ enabled: this.enabled, volume: this.volume })); } catch (e) { /* ignore */ } },

    ensure() {
      if (this.ctx || this.failed) return this.ctx;
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) { this.failed = true; return null; }
      try {
        this.ctx = new AC();
        this.master = this.ctx.createGain();
        this.analyser = this.ctx.createAnalyser();
        this.analyser.fftSize = 256;
        this.master.connect(this.analyser);
        this.analyser.connect(this.ctx.destination);
        this.applyVolume();
        this.ctx.onstatechange = () => this.ui();
      } catch (e) { this.failed = true; this.ctx = null; }
      return this.ctx;
    },
    /** Call from a user gesture (payment confirmation, sound button) so the browser allows audio. */
    unlock() {
      const ctx = this.ensure();
      let p = Promise.resolve();
      if (ctx && ctx.state === "suspended") p = ctx.resume().then(() => this.ui(), () => this.ui());
      this.ui();
      return p;
    },
    // Quiet by design: full slider = 0.35 of full scale.
    applyVolume() { if (this.master) this.master.gain.value = this.enabled ? this.volume * 0.35 : 0; },
    status() {
      if (this.failed) return "unavailable";
      if (!this.enabled) return "muted";
      if (!this.ctx || this.ctx.state !== "running") return "blocked";
      return "on";
    },
    canPlay() { return this.status() === "on" && this.volume > 0; },

    noiseBuffer() {
      if (this.noise) return this.noise;
      const ctx = this.ctx, len = ctx.sampleRate * 2, buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
      return (this.noise = buf);
    },
    track(node, stopAt) {
      const v = { node, gain: null };
      this.voices.add(v);
      node.onended = () => this.voices.delete(v);
      node.start(this.ctx.currentTime);
      node.stop(stopAt);
      return v;
    },
    /** Envelope gain: attack to `peak`, hold, release – all in seconds from now. */
    envGain(peak, attack, hold, release) {
      const g = this.ctx.createGain(), t = this.ctx.currentTime;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(peak, t + attack);
      g.gain.setValueAtTime(peak, t + attack + hold);
      g.gain.exponentialRampToValueAtTime(0.0001, t + attack + hold + release);
      g.connect(this.master);
      return g;
    },
    noiseVoice(filterType, freq, q, peak, attack, hold, release, freqTo) {
      const ctx = this.ctx, src = ctx.createBufferSource(), f = ctx.createBiquadFilter();
      src.buffer = this.noiseBuffer(); src.loop = true;
      f.type = filterType; f.frequency.value = freq; f.Q.value = q;
      if (freqTo) f.frequency.linearRampToValueAtTime(freqTo, ctx.currentTime + attack + hold + release);
      const g = this.envGain(peak, attack, hold, release);
      src.connect(f); f.connect(g);
      const v = this.track(src, ctx.currentTime + attack + hold + release + 0.05);
      v.gain = g; v.filter = f;
      return v;
    },
    tone(freq, peak, attack, release, type, delay) {
      const ctx = this.ctx, o = ctx.createOscillator(), g = ctx.createGain(), t = ctx.currentTime + (delay || 0);
      o.type = type || "sine"; o.frequency.value = freq;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(peak, t + attack);
      g.gain.exponentialRampToValueAtTime(0.0001, t + attack + release);
      o.connect(g); g.connect(this.master);
      const v = { node: o, gain: g };
      this.voices.add(v);
      o.onended = () => this.voices.delete(v);
      o.start(t); o.stop(t + attack + release + 0.05);
      return v;
    },

    // ---- the five preparation sounds + completion chime (all original, synthesised) ----
    cup() {                       // cup placed on the tray: soft click + low thump
      this.noiseVoice("bandpass", 2400, 3, 0.5, 0.003, 0.01, 0.07);
      this.tone(170, 0.45, 0.004, 0.12, "sine");
    },
    brew(seconds) {               // grinder, then brewing hiss
      const grind = Math.min(2.4, seconds * 0.45);
      const ctx = this.ctx, g = this.noiseVoice("bandpass", 950, 1.6, 0.35, 0.08, grind, 0.25);
      const lfo = ctx.createOscillator(), depth = ctx.createGain();   // motor rattle
      lfo.frequency.value = 28; depth.gain.value = 0.16;
      lfo.connect(depth); depth.connect(g.gain.gain);
      this.track(lfo, ctx.currentTime + grind + 0.35);
      const hum = this.ctx.createOscillator(), hg = this.envGain(0.08, 0.08, grind, 0.25);
      hum.type = "sawtooth"; hum.frequency.value = 96;
      const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 400;
      hum.connect(lp); lp.connect(hg);
      this.track(hum, ctx.currentTime + grind + 0.35);
      const hiss = Math.max(0.6, seconds - grind - 0.6);
      this.later(() => this.noiseVoice("lowpass", 700, 0.8, 0.22, 0.4, Math.max(0.1, hiss - 0.8), 0.4, 500), (grind + 0.2) * 1000);
    },
    pour(seconds, milk) {         // liquid stream; milk is softer and lower
      const len = Math.max(0.8, seconds * 0.85);
      const v = this.noiseVoice("bandpass", milk ? 650 : 1150, milk ? 1.2 : 0.9, milk ? 0.2 : 0.3, 0.25, len - 0.6, 0.35, milk ? 520 : 820);
      const ctx = this.ctx, lfo = ctx.createOscillator(), depth = ctx.createGain();   // gentle bubbling
      lfo.frequency.value = 7; depth.gain.value = milk ? 90 : 180;
      lfo.connect(depth); depth.connect(v.filter.frequency);
      this.track(lfo, ctx.currentTime + len + 0.1);
    },
    ice() {                       // three ice cubes dropping into the cup
      [0, 0.28, 0.5].forEach((d, i) => {
        [2350, 3720, 5150].forEach((f, k) => this.tone(f * (1 - i * 0.04), 0.12 / (k + 1), 0.002, 0.18 + 0.05 * k, "sine", d));
        this.later(() => this.noiseVoice("highpass", 3000, 0.7, 0.12, 0.002, 0.005, 0.05), d * 1000);
      });
    },
    stir(taps) {                  // spoon stirring sugar in
      for (let i = 0; i < taps; i++) [1850, 2900].forEach((f, k) => this.tone(f, 0.08 / (k + 1), 0.002, 0.12, "sine", 0.1 + i * 0.32));
    },
    steam(seconds) {              // finishing: short soft steam
      this.noiseVoice("highpass", 2600, 0.6, 0.07, 0.3, Math.max(0.2, Math.min(1.2, seconds - 0.9)), 0.5);
    },
    ding() {                      // order ready: two-note chime
      [[880, 0], [1318.5, 0.16]].forEach(([f, d]) => {
        this.tone(f, 0.35, 0.005, 1.3, "sine", d);
        this.tone(f * 2, 0.06, 0.005, 0.6, "sine", d);
      });
    },

    /** Play the sound for phase `idx` (0..4) or 5 = completion. Returns true if audio was started. */
    play(idx, order, phaseSeconds) {
      if (!this.canPlay()) return false;
      try {
        if (idx !== 5) this.fadeOutAll(0.12);     // never stack two phase sounds
        const extra = extraPhaseKey(order);
        if (idx === 0) this.cup();
        else if (idx === 1) this.brew(phaseSeconds);
        else if (idx === 2) this.pour(phaseSeconds, false);
        else if (idx === 3) {
          if (extra === "phase_milk") this.pour(phaseSeconds, true);
          else if (extra === "phase_ice") this.ice();
          else if (extra === "phase_sugar") this.stir(3);
          else this.stir(1);
        } else if (idx === 4) this.steam(phaseSeconds);
        else if (idx === 5) this.ding();
        this.startMeter();
        return true;
      } catch (e) { return false; }   // silent fallback: the animation continues
    },
    fadeOutAll(sec) {
      this.gen += 1;   // cancels delayed parts of the previous sound
      if (!this.ctx) return;
      const t = this.ctx.currentTime;
      this.voices.forEach((v) => {
        try {
          if (v.gain) { v.gain.gain.cancelScheduledValues(t); v.gain.gain.setValueAtTime(Math.max(0.0001, v.gain.gain.value), t); v.gain.gain.exponentialRampToValueAtTime(0.0001, t + sec); }
          v.node.stop(t + sec + 0.02);
        } catch (e) { /* already stopped */ }
      });
      this.voices.clear();
    },
    stopAll() { this.fadeOutAll(0.08); this.stopMeter(); },

    // ---- visualiser: reads the real output level ----
    startMeter() {
      if (this.raf || !this.analyser) return;
      const data = new Uint8Array(this.analyser.frequencyBinCount);
      const loop = () => {
        this.analyser.getByteFrequencyData(data);
        let sum = 0; for (let i = 0; i < data.length; i++) sum += data[i];
        this.level = this.status() === "on" ? Math.min(1, (sum / data.length) / 60) : 0;
        if (this.onLevel) this.onLevel(this.level, data);
        if (!this.voices.size && this.level < 0.01) { this.raf = null; if (this.onLevel) this.onLevel(0, null); return; }
        this.raf = requestAnimationFrame(loop);
      };
      this.raf = requestAnimationFrame(loop);
    },
    stopMeter() { if (this.raf) cancelAnimationFrame(this.raf); this.raf = null; this.level = 0; if (this.onLevel) this.onLevel(0, null); },
    ui() { if (this.onUi) this.onUi(); },
  };
  PrepSound.loadPrefs();

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const ease = (x) => 1 - Math.pow(1 - x, 3);

  function lighten(hex, amount) {
    const n = parseInt(hex.replace("#", ""), 16);
    const r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
    const mix = (c, target) => Math.round(c + (target - c) * amount);
    return `rgb(${mix(r, 236)}, ${mix(g, 214)}, ${mix(b, 178)})`;
  }

  function extraPhaseKey(order) {
    if (order.milk_type && order.milk_type !== "None") return "phase_milk";
    if (order.temperature === "Iced") return "phase_ice";
    if (order.sweetness_level === "Zero Sugar") return "phase_plain";
    return "phase_sugar";
  }

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function build(root, state) {
    const order = state.order;
    const iced = order.temperature === "Iced";
    const steps = ["phase_cup", "phase_brew", "phase_pour", extraPhaseKey(order), "phase_finish"];
    root.innerHTML = `
      <div class="prep__stage">
        <svg class="machine" viewBox="0 0 320 300" role="img" aria-hidden="true">
          <defs>
            <clipPath id="cupClip"><path d="M112 172 L208 172 L199 258 Q198 266 190 266 L130 266 Q122 266 121 258 Z"/></clipPath>
            <linearGradient id="bodyGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" class="m-grad-a"/><stop offset="1" class="m-grad-b"/>
            </linearGradient>
          </defs>
          <rect x="38" y="16" width="244" height="276" rx="24" class="m-body" fill="url(#bodyGrad)"/>
          <rect x="62" y="32" width="196" height="44" rx="10" class="m-panel"/>
          <text x="80" y="59" class="m-display">CHAT COFFEE</text>
          <g class="m-hopper">
            <rect x="206" y="38" width="42" height="32" rx="7" class="m-hopper-win"/>
            <g class="beans">
              <ellipse cx="216" cy="60" rx="4" ry="5.5" transform="rotate(25 216 60)"/>
              <ellipse cx="227" cy="62" rx="4" ry="5.5" transform="rotate(-20 227 62)"/>
              <ellipse cx="238" cy="59" rx="4" ry="5.5" transform="rotate(40 238 59)"/>
              <ellipse cx="221" cy="50" rx="4" ry="5.5" transform="rotate(-35 221 50)"/>
              <ellipse cx="233" cy="49" rx="4" ry="5.5" transform="rotate(15 233 49)"/>
            </g>
          </g>
          <rect x="66" y="92" width="188" height="188" rx="16" class="m-bay"/>
          <rect x="146" y="92" width="28" height="20" rx="4" class="m-nozzle"/>
          <rect x="152" y="110" width="16" height="7" rx="3" class="m-nozzle"/>
          <rect class="stream" id="prepStream" x="156" y="117" width="8" height="0" rx="4"/>
          <g class="steam-brew"><path d="M150 100 q-6 -8 0 -16"/><path d="M170 100 q6 -8 0 -16"/></g>
          <rect x="84" y="266" width="152" height="10" rx="5" class="m-tray"/>
          <g id="prepCup" class="cup">
            <g clip-path="url(#cupClip)">
              <rect id="prepLiquid" x="100" y="266" width="120" height="0"/>
              <g class="ice ${iced ? "ice--on" : ""}" id="prepIce">
                <rect x="132" y="200" width="20" height="20" rx="4" transform="rotate(-10 142 210)"/>
                <rect x="160" y="206" width="20" height="20" rx="4" transform="rotate(12 170 216)"/>
                <rect x="146" y="224" width="18" height="18" rx="4" transform="rotate(6 155 233)"/>
              </g>
            </g>
            <path d="M112 172 L208 172 L199 258 Q198 266 190 266 L130 266 Q122 266 121 258 Z" class="cup-outline"/>
            <ellipse cx="160" cy="172" rx="48" ry="5" class="cup-rim"/>
            <path d="M206 190 h8 a12 12 0 0 1 0 30 h-11" class="cup-handle ${iced ? "is-hidden" : ""}"/>
            <g class="steam-cup ${iced ? "is-hidden" : ""}"><path d="M144 160 q-7 -10 0 -20"/><path d="M160 156 q-7 -10 0 -20"/><path d="M176 160 q-7 -10 0 -20"/></g>
          </g>
          <g class="done-badge" id="prepDone"><circle cx="248" cy="132" r="18"/><path d="M239 132 l6 6 l12 -13"/></g>
          <g class="m-waves" aria-hidden="true"><path d="M290 44 q8 10 0 20"/><path d="M298 38 q13 16 0 32"/><path d="M30 44 q-8 10 0 20"/><path d="M22 38 q-13 16 0 32"/></g>
        </svg>
      </div>
      <div class="prep__info">
        <div class="prep__order">
          <span class="prep__name">${esc(order.name)}</span>
          <span class="prep__qty" data-qty="${order.quantity}"></span>
        </div>
        <div class="prep-sound" id="prepSound" data-status="blocked">
          <button type="button" class="prep-sound__toggle" id="prepSoundToggle" aria-pressed="false">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path class="spk" d="M4 9.5h3.5L12 6v12l-4.5-3.5H4z"/><path class="spk-on" d="M15.5 9a4 4 0 0 1 0 6M18 6.5a7.5 7.5 0 0 1 0 11"/><path class="spk-off" d="M16 9.5l5 5M21 9.5l-5 5"/></svg>
          </button>
          <span class="prep-sound__bars" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
          <span class="prep-sound__label" id="prepSoundLabel"></span>
          <input type="range" class="prep-sound__vol" id="prepSoundVol" min="0" max="100" step="5" />
        </div>
        <ol class="prep-steps" id="prepSteps">
          ${steps.map((k, i) => `<li data-step="${i}"><span class="step-dot"></span><span data-i18n="${k}"></span></li>`).join("")}
        </ol>
        <div class="progress" id="prepProgressWrap"><div class="progress__bar" id="prepBar"></div></div>
        <p class="prep__remaining" id="prepRemaining"></p>
        <div class="prep-ready" id="prepReady" hidden>
          <h2 data-i18n="prep_ready_title"></h2>
          <p data-i18n="prep_ready_text"></p>
          <p class="prep__orderno"><span data-i18n="order_no"></span> <strong>${esc(state.order_id || "")}</strong></p>
          <button type="button" class="btn btn--primary" id="prepNewOrder" data-i18n="new_order"></button>
        </div>
      </div>`;
    root.querySelector("#prepNewOrder").addEventListener("click", () => current && current.onNewOrder && current.onNewOrder());
    bindSound(root);
    relabel();
  }

  // ------------------------------------------------------------------ sound controls & visualiser
  function bindSound(root) {
    const toggle = root.querySelector("#prepSoundToggle"), vol = root.querySelector("#prepSoundVol");
    vol.value = String(Math.round(PrepSound.volume * 100));
    toggle.addEventListener("click", () => {
      const status = PrepSound.status();
      if (status === "blocked") { PrepSound.enabled = true; PrepSound.unlock(); }   // this click allows audio
      else { PrepSound.enabled = !PrepSound.enabled; if (PrepSound.enabled) PrepSound.unlock(); else PrepSound.stopAll(); }
      PrepSound.applyVolume(); PrepSound.savePrefs(); updateSoundUi();
    });
    vol.addEventListener("input", () => {
      PrepSound.volume = Number(vol.value) / 100;
      PrepSound.applyVolume(); PrepSound.savePrefs(); updateSoundUi();
    });
    const bars = Array.from(root.querySelectorAll(".prep-sound__bars i"));
    PrepSound.onLevel = (level, data) => {
      if (!current || current.root !== root) return;
      root.style.setProperty("--snd", level.toFixed(3));
      root.classList.toggle("is-sounding", level > 0.03);
      bars.forEach((b, i) => {
        const v = data ? data[2 + i * 4] / 255 : 0;
        b.style.transform = `scaleY(${Math.max(0.12, v).toFixed(2)})`;
      });
    };
    PrepSound.onUi = updateSoundUi;
    updateSoundUi();
  }

  function updateSoundUi() {
    if (!current || !current.root) return;
    const root = current.root, box = root.querySelector("#prepSound");
    if (!box) return;
    const status = PrepSound.status();
    box.dataset.status = status;
    const toggle = root.querySelector("#prepSoundToggle"), vol = root.querySelector("#prepSoundVol");
    toggle.setAttribute("aria-pressed", status === "on" ? "true" : "false");
    const label = { on: "sound_on", muted: "sound_off", blocked: "sound_blocked", unavailable: "sound_unavailable" }[status];
    root.querySelector("#prepSoundLabel").textContent = window.t(label);
    toggle.setAttribute("aria-label", window.t(status === "on" ? "sound_mute" : "sound_unmute"));
    toggle.title = toggle.getAttribute("aria-label");
    toggle.disabled = status === "unavailable";
    vol.setAttribute("aria-label", window.t("sound_volume"));
    vol.hidden = status !== "on";
    if (status !== "on") { root.classList.remove("is-sounding"); root.style.setProperty("--snd", "0"); }
  }

  /** Called on every tick; plays a sound only when a phase starts (once per phase per order). */
  function onPhase(phaseIdx, now) {
    const c = current;
    if (!c || phaseIdx === c.lastPhase) return;
    c.lastPhase = phaseIdx;
    const played = playedByOrder[c.orderId] || (playedByOrder[c.orderId] = new Set());
    const startFrac = phaseIdx === 0 ? 0 : phaseIdx === 5 ? 1 : PHASES[phaseIdx - 1].end;
    const phaseStart = c.startedAt + startFrac * c.durationMs;
    const fresh = now - phaseStart < FRESH_MS;
    // Earlier phases that were never heard (e.g. screen opened mid-preparation) stay silent.
    for (let i = 0; i < phaseIdx; i++) played.add(i);
    if (played.has(phaseIdx)) return;
    played.add(phaseIdx);
    if (!fresh) return;
    const seconds = phaseIdx < 5 ? (PHASES[phaseIdx].end - startFrac) * c.durationMs / 1000 - (now - phaseStart) / 1000 : 0;
    const ok = PrepSound.play(phaseIdx, c.order, Math.max(0.5, seconds));
    (c.soundLog || (c.soundLog = [])).push({ phase: phaseIdx, at: Math.round(now - c.startedAt), played: ok });
  }

  function render(progress) {
    const c = current;
    if (!c) return;
    const root = c.root;
    const phaseIdx = progress >= 1 ? 5 : PHASES.findIndex((ph) => progress < ph.end);
    root.dataset.phase = String(phaseIdx);
    const prevEnd = phaseIdx > 0 && phaseIdx < 5 ? PHASES[phaseIdx - 1].end : 0;
    const local = phaseIdx < 5 ? (progress - prevEnd) / (PHASES[phaseIdx].end - prevEnd) : 1;

    // Cup slides in during phase 0.
    const cupX = phaseIdx === 0 ? -170 * (1 - ease(local)) : 0;
    root.querySelector("#prepCup").setAttribute("transform", `translate(${cupX.toFixed(1)} 0)`);

    // Liquid level: 0 -> 72 % while pouring, -> 92 % while adding milk/sugar.
    let fill = 0;
    if (phaseIdx === 2) fill = 0.72 * local;
    else if (phaseIdx === 3) fill = 0.72 + 0.2 * local;
    else if (phaseIdx >= 4) fill = 0.92;
    const height = 94 * fill;
    const liquid = root.querySelector("#prepLiquid");
    liquid.setAttribute("y", (266 - height).toFixed(1));
    liquid.setAttribute("height", (height + 1).toFixed(1));
    const base = c.order.colour || "#4A2C1D";
    const hasMilk = c.order.milk_type && c.order.milk_type !== "None";
    const milkMix = hasMilk ? (phaseIdx === 3 ? 0.45 * local : phaseIdx > 3 ? 0.45 : 0) : 0;
    liquid.setAttribute("fill", milkMix > 0 ? lighten(base, milkMix) : base);

    // Pouring stream (coffee in phase 2, milk in phase 3).
    const stream = root.querySelector("#prepStream");
    const pouring = phaseIdx === 2 || (phaseIdx === 3 && hasMilk);
    stream.setAttribute("height", pouring ? Math.max(0, 266 - height - 117).toFixed(1) : "0");
    stream.classList.toggle("stream--milk", phaseIdx === 3);

    root.querySelector("#prepIce").classList.toggle("ice--in", phaseIdx >= 3);

    // Step list + progress bar.
    root.querySelectorAll("#prepSteps li").forEach((li) => {
      const i = Number(li.dataset.step);
      li.classList.toggle("is-done", i < phaseIdx);
      li.classList.toggle("is-active", i === phaseIdx);
    });
    root.querySelector("#prepBar").style.width = `${(progress * 100).toFixed(1)}%`;
    const remaining = Math.max(0, Math.ceil(((1 - progress) * c.durationMs) / 1000));
    const remEl = root.querySelector("#prepRemaining");
    remEl.textContent = progress < 1 ? window.t("prep_remaining", { s: remaining }) : "";
    remEl.dataset.remaining = String(remaining);

    const done = progress >= 1;
    root.classList.toggle("is-complete", done);
    root.querySelector("#prepReady").hidden = !done;
    root.querySelector("#prepProgressWrap").hidden = done;
    onPhase(phaseIdx, Date.now() + c.offset);
  }

  function tick() {
    if (!current) return;
    const now = Date.now() + current.offset;
    const progress = clamp((now - current.startedAt) / current.durationMs, 0, 1);
    render(progress);
    if (progress >= 1 && !current.completed) {
      current.completed = true;
      if (current.timer) { clearInterval(current.timer); current.timer = null; }
      if (typeof current.onComplete === "function") current.onComplete(current.orderId);
    }
  }

  function relabel() {
    if (!current || !current.root) return;
    window.i18n.applyI18n(current.root);
    const q = current.root.querySelector(".prep__qty");
    if (q) q.textContent = window.t("prep_cups", { q: q.dataset.qty });
    updateSoundUi();
    tick();
  }

  /** Start (or resume) the animation for a paid order. Safe to call any number of times. */
  function mount(root, state, offsetMs, handlers) {
    if (!state || !state.order_id || !state.prep || !state.prep.started_at) return;
    if (current && current.orderId === state.order_id && current.root === root) {
      current.offset = offsetMs || 0;
      tick();
      return;
    }
    stop();
    current = {
      orderId: state.order_id, startedAt: state.prep.started_at,
      durationMs: (state.prep.duration_s || 20) * 1000, offset: offsetMs || 0,
      timer: null, root, completed: false, order: state.order, lastPhase: null, soundLog: [],
      onComplete: handlers && handlers.onComplete, onNewOrder: handlers && handlers.onNewOrder,
    };
    build(root, state);
    tick();
    if (!current.completed) current.timer = setInterval(tick, 200);
    // Payment may have been confirmed by chat or voice instead of the Confirm payment button. The
    // customer has already interacted with the page, so try to start audio now; if the browser allows it,
    // the phase that has just started still gets its sound (once).
    if (PrepSound.enabled && PrepSound.status() !== "on") {
      const id = current.orderId;
      PrepSound.unlock().then(() => { if (current && current.orderId === id) retryFreshPhase(); });
    }
  }

  /** Play the current phase's sound if it was skipped only because audio was not running yet. */
  function retryFreshPhase() {
    const c = current;
    if (!c || !PrepSound.canPlay() || c.lastPhase == null) return;
    const entry = (c.soundLog || []).filter((e) => e.phase === c.lastPhase).pop();
    if (!entry || entry.played) return;
    const idx = c.lastPhase, now = Date.now() + c.offset;
    const startFrac = idx === 0 ? 0 : idx === 5 ? 1 : PHASES[idx - 1].end;
    const phaseStart = c.startedAt + startFrac * c.durationMs;
    if (now - phaseStart >= FRESH_MS) return;
    const seconds = idx < 5 ? (PHASES[idx].end - startFrac) * c.durationMs / 1000 - (now - phaseStart) / 1000 : 0;
    entry.played = PrepSound.play(idx, c.order, Math.max(0.5, seconds));
  }

  function stop() {
    if (current && current.timer) clearInterval(current.timer);
    PrepSound.stopAll();   // order reset / new order: no sound keeps playing
    PrepSound.onLevel = null; PrepSound.onUi = null;
    current = null;
  }

  function activeOrderId() { return current ? current.orderId : null; }
  function isRunning() { return !!(current && current.timer); }
  function unlockAudio() { if (PrepSound.enabled) PrepSound.unlock(); }
  function soundInfo() {
    return { status: PrepSound.status(), enabled: PrepSound.enabled, volume: PrepSound.volume,
      log: current ? (current.soundLog || []).slice() : [], played: current ? Array.from(playedByOrder[current.orderId] || []) : [] };
  }

  window.Prep = { mount, stop, relabel, activeOrderId, isRunning, unlockAudio, soundInfo };
})();
