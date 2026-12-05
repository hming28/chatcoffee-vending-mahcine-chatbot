/* Mochi – layered SVG coffee robot + animation controller.
 *
 * The character is drawn as separate SVG layers (body, scarf, arms, head, ears, visor,
 * eyes, pupils, eyelid/"happy eye" arcs, brows, mouth, blush) so every part can be moved
 * independently from JavaScript. One requestAnimationFrame loop interpolates all facial
 * parameters towards the target expression, so animations never fight each other.
 *
 * Recreated from the reference image (not traced): proportions, colours and features
 * (cream head, brown cap, coffee bean, black visor, big glowing eyes, small smile,
 * headphone ears, brown scarf with cup emblem, round arms with cyan glow) are matched
 * by hand in vector form.
 */
(function () {
  "use strict";

  const SVG = `
<svg class="mochi-svg" viewBox="0 0 600 560" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="mochiTitle">
  <title id="mochiTitle">Mochi, the ChatCoffee coffee robot</title>
  <defs>
    <radialGradient id="mShell" cx="0.38" cy="0.28" r="0.85">
      <stop offset="0" stop-color="#ffffff"/><stop offset="0.55" stop-color="#f4eee7"/><stop offset="1" stop-color="#d8cdc1"/>
    </radialGradient>
    <radialGradient id="mShellArm" cx="0.35" cy="0.25" r="0.9">
      <stop offset="0" stop-color="#ffffff"/><stop offset="0.6" stop-color="#eee8e1"/><stop offset="1" stop-color="#c9beb3"/>
    </radialGradient>
    <linearGradient id="mCap" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#b07a52"/><stop offset="1" stop-color="#76472a"/>
    </linearGradient>
    <linearGradient id="mEar" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#9a6744"/><stop offset="1" stop-color="#5f3a22"/>
    </linearGradient>
    <radialGradient id="mVisor" cx="0.45" cy="0.3" r="0.85">
      <stop offset="0" stop-color="#2e2826"/><stop offset="0.7" stop-color="#141110"/><stop offset="1" stop-color="#070606"/>
    </radialGradient>
    <radialGradient id="mIris" cx="0.45" cy="0.4" r="0.6">
      <stop offset="0" stop-color="#4a372c"/><stop offset="0.65" stop-color="#1a1310"/><stop offset="1" stop-color="#050404"/>
    </radialGradient>
    <linearGradient id="mRim" x1="0.2" y1="0" x2="0.8" y2="1">
      <stop offset="0" stop-color="#fff7ea" stop-opacity="0.35"/><stop offset="0.55" stop-color="#ffe0b8"/><stop offset="1" stop-color="#ffb26b"/>
    </linearGradient>
    <linearGradient id="mScarf" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#9d6743"/><stop offset="1" stop-color="#6b4026"/>
    </linearGradient>
    <linearGradient id="mBody" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#d9cfc5"/><stop offset="0.45" stop-color="#fbf8f4"/><stop offset="1" stop-color="#d4c9be"/>
    </linearGradient>
    <linearGradient id="mCounter" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#f4f8fd"/><stop offset="1" stop-color="#e2eaf4"/>
    </linearGradient>
    <filter id="mGlow" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <filter id="mGlowBig" x="-60%" y="-60%" width="220%" height="220%">
      <feGaussianBlur stdDeviation="7" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <filter id="mShadow" x="-20%" y="-20%" width="140%" height="160%">
      <feDropShadow dx="0" dy="8" stdDeviation="9" flood-color="#6b7f99" flood-opacity="0.28"/>
    </filter>
    <clipPath id="mVisorClip"><rect x="168" y="146" width="264" height="178" rx="88" ry="80"/></clipPath>
    <clipPath id="mHelmetClip"><ellipse cx="300" cy="215" rx="172" ry="160"/></clipPath>
    <clipPath id="mMouthClip"><path id="mMouthClipPath" d="M-17 0 Q0 2 17 0 Q0 10 -17 0Z"/></clipPath>
  </defs>

  <g id="mochi-root">
    <!-- BODY (click target "body") -->
    <g id="mochi-body" class="mochi-hit" data-part="body" filter="url(#mShadow)">
      <path d="M212 352 C198 410 204 450 214 474 Q300 492 386 474 C396 450 402 410 388 352 Z" fill="url(#mBody)"/>
      <circle cx="218" cy="404" r="22" fill="#57504b"/>
      <circle cx="382" cy="404" r="22" fill="#57504b"/>
      <path d="M223 346 Q300 374 377 346 L371 372 Q300 396 229 372 Z" fill="url(#mScarf)"/>
      <path d="M232 366 Q300 390 368 366 L307 452 Q300 460 293 452 Z" fill="url(#mScarf)"/>
      <path d="M366 342 q26 -12 44 2 q-6 15 -28 20 z" fill="#8a5636"/>
      <path d="M372 360 q32 6 40 30 q-24 3 -38 -15 z" fill="#7a4a2d"/>
      <path d="M248 372 Q300 392 352 372" fill="none" stroke="#c8936a" stroke-width="2" opacity="0.6"/>
      <g transform="translate(300 405)" fill="none" stroke="#f7ecdd" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
        <path d="M-12 -3 h21 v7 a10.5 10.5 0 0 1 -21 0 z"/>
        <path d="M9 0 h3 a4 4 0 0 1 0 8 h-3"/>
        <path d="M-16 15 h29"/>
        <path d="M-5 -9 q-3 -4 0 -8 M2 -9 q-3 -4 0 -8"/>
      </g>
    </g>

    <!-- COUNTER edge the robot rests on -->
    <path id="mochi-counter" d="M150 478 Q300 492 450 478" fill="none" stroke="#e6dccb" stroke-width="3" opacity="0.85"/>

    <!-- ARMS (part of body hit area) -->
    <g id="mochi-arm-left" class="mochi-hit" data-part="body">
      <ellipse cx="190" cy="456" rx="62" ry="40" fill="url(#mShellArm)" filter="url(#mShadow)"/>
      <ellipse cx="176" cy="470" rx="30" ry="14" fill="#5b5450" opacity="0.85"/>
      <path class="mochi-cyan" d="M150 470 q26 16 56 2" fill="none" stroke="#86efac" stroke-width="5" stroke-linecap="round" filter="url(#mGlow)"/>
    </g>
    <g id="mochi-arm-right" class="mochi-hit" data-part="body">
      <ellipse cx="410" cy="456" rx="62" ry="40" fill="url(#mShellArm)" filter="url(#mShadow)"/>
      <ellipse cx="424" cy="470" rx="30" ry="14" fill="#5b5450" opacity="0.85"/>
      <path class="mochi-cyan" d="M394 472 q30 14 56 -2" fill="none" stroke="#86efac" stroke-width="5" stroke-linecap="round" filter="url(#mGlow)"/>
    </g>

    <!-- HEAD (click target "head") -->
    <g id="mochi-head" class="mochi-hit" data-part="head">
      <g id="mochi-ear-left">
        <ellipse cx="130" cy="236" rx="40" ry="64" fill="url(#mEar)"/>
        <ellipse cx="137" cy="236" rx="27" ry="51" fill="url(#mShell)"/>
        <path class="mochi-warm" d="M121 198 q-15 38 0 76" fill="none" stroke="#ffcf98" stroke-width="4" stroke-linecap="round" filter="url(#mGlow)"/>
      </g>
      <g id="mochi-ear-right">
        <ellipse cx="470" cy="236" rx="40" ry="64" fill="url(#mEar)"/>
        <ellipse cx="463" cy="236" rx="27" ry="51" fill="url(#mShell)"/>
        <path class="mochi-warm" d="M479 198 q15 38 0 76" fill="none" stroke="#ffcf98" stroke-width="4" stroke-linecap="round" filter="url(#mGlow)"/>
      </g>
      <ellipse cx="300" cy="215" rx="172" ry="160" fill="url(#mShell)" stroke="#e2d6c9" stroke-width="2" filter="url(#mShadow)"/>
      <g clip-path="url(#mHelmetClip)">
        <path d="M110 150 Q300 52 490 150 L490 -10 L110 -10 Z" fill="url(#mCap)"/>
        <path d="M120 156 Q300 60 480 156" fill="none" stroke="#fffaf3" stroke-width="7" opacity="0.55"/>
        <ellipse cx="250" cy="72" rx="56" ry="15" fill="#fff" opacity="0.22"/>
      </g>
      <g transform="translate(300 108) rotate(-18)">
        <ellipse rx="20" ry="27" fill="#6b3d22" stroke="#4b2915" stroke-width="2"/>
        <path d="M0 -24 C-9 -8 9 8 0 24" fill="none" stroke="#c99c74" stroke-width="3" stroke-linecap="round"/>
        <ellipse cx="-7" cy="-10" rx="5" ry="8" fill="#fff" opacity="0.18"/>
      </g>
      <rect x="161" y="139" width="278" height="192" rx="95" ry="88" fill="#fffaf4" opacity="0.9"/>
      <rect x="168" y="146" width="264" height="178" rx="88" ry="80" fill="url(#mVisor)" stroke="#2c2522" stroke-width="3"/>

      <!-- FACE: everything on the visor, moves slightly with gaze for a 3-D feel -->
      <g clip-path="url(#mVisorClip)">
        <g id="mochi-face">
          <ellipse id="mochi-blush-l" cx="212" cy="286" rx="22" ry="10" fill="#ff9c9c" opacity="0.15"/>
          <ellipse id="mochi-blush-r" cx="388" cy="286" rx="22" ry="10" fill="#ff9c9c" opacity="0.15"/>

          <g id="mochi-eye-l" data-cx="242" data-cy="236">
            <g class="mochi-eye-open">
              <circle cx="242" cy="236" r="41" fill="none" stroke="url(#mRim)" stroke-width="5" filter="url(#mGlow)"/>
              <circle cx="242" cy="236" r="37" fill="url(#mIris)"/>
              <g class="mochi-pupil">
                <circle cx="242" cy="236" r="23" fill="#030202" opacity="0.6"/>
                <g class="mochi-shine">
                  <circle cx="255" cy="223" r="10" fill="#ffffff"/>
                  <circle cx="230" cy="249" r="4.5" fill="#ffffff" opacity="0.9"/>
                </g>
              </g>
            </g>
            <path class="mochi-eye-happy" d="M214 244 Q242 212 270 244" fill="none" stroke="#ffe1bb" stroke-width="7" stroke-linecap="round" filter="url(#mGlow)" opacity="0"/>
          </g>
          <g id="mochi-eye-r" data-cx="358" data-cy="236">
            <g class="mochi-eye-open">
              <circle cx="358" cy="236" r="41" fill="none" stroke="url(#mRim)" stroke-width="5" filter="url(#mGlow)"/>
              <circle cx="358" cy="236" r="37" fill="url(#mIris)"/>
              <g class="mochi-pupil">
                <circle cx="358" cy="236" r="23" fill="#030202" opacity="0.6"/>
                <g class="mochi-shine">
                  <circle cx="371" cy="223" r="10" fill="#ffffff"/>
                  <circle cx="346" cy="249" r="4.5" fill="#ffffff" opacity="0.9"/>
                </g>
              </g>
            </g>
            <path class="mochi-eye-happy" d="M330 244 Q358 212 386 244" fill="none" stroke="#ffe1bb" stroke-width="7" stroke-linecap="round" filter="url(#mGlow)" opacity="0"/>
          </g>

          <path id="mochi-brow-l" d="M200 184 Q213 170 234 167" fill="none" stroke="#ffe9cf" stroke-width="5" stroke-linecap="round" filter="url(#mGlow)"/>
          <path id="mochi-brow-r" d="M400 184 Q387 170 366 167" fill="none" stroke="#ffe9cf" stroke-width="5" stroke-linecap="round" filter="url(#mGlow)"/>

          <g id="mochi-mouth" transform="translate(300 290)">
            <path id="mochi-mouth-shape" d="M-17 0 Q0 2 17 0 Q0 10 -17 0Z" fill="#ffdcc0" stroke="#ffdcc0" stroke-width="2" stroke-linejoin="round" filter="url(#mGlow)"/>
            <g clip-path="url(#mMouthClip)"><ellipse id="mochi-tongue" cx="0" cy="16" rx="11" ry="7" fill="#ee9a86" opacity="0"/></g>
          </g>
        </g>
      </g>
      <path d="M196 182 Q226 154 286 152" fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" opacity="0.16"/>
      <ellipse cx="400" cy="300" rx="16" ry="6" fill="#fff" opacity="0.08" transform="rotate(-35 400 300)"/>
    </g>
  </g>
</svg>`;

  // Facial expression presets (all parameters are interpolated every frame).
  const PRESETS = {
    idle:      { eyeOpen: 1.0,  happy: 0,   browY: 0,  browTilt: 0,  mouthW: 34, smile: 0.65, open: 0.28, blush: 0.15, tilt: 0 },
    tracking:  { eyeOpen: 1.05, happy: 0,   browY: -1, browTilt: 0,  mouthW: 34, smile: 0.7,  open: 0.3,  blush: 0.18, tilt: 0 },
    curious:   { eyeOpen: 1.14, happy: 0,   browY: -7, browTilt: 2,  mouthW: 24, smile: 0.25, open: 0.32, blush: 0.12, tilt: 5 },
    approve:   { eyeOpen: 0.95, happy: 0.2, browY: -2, browTilt: 0,  mouthW: 36, smile: 0.95, open: 0.35, blush: 0.3,  tilt: 3 },
    happy:     { eyeOpen: 1.0,  happy: 1,   browY: -4, browTilt: 0,  mouthW: 40, smile: 1.0,  open: 0.6,  blush: 0.55, tilt: -6 },
    speaking:  { eyeOpen: 1.04, happy: 0,   browY: -3, browTilt: 0,  mouthW: 32, smile: 0.75, open: 0.3,  blush: 0.25, tilt: 0 },
    listening: { eyeOpen: 1.12, happy: 0,   browY: -5, browTilt: 0,  mouthW: 24, smile: 0.35, open: 0.12, blush: 0.15, tilt: 6 },
    thinking:  { eyeOpen: 0.92, happy: 0,   browY: -3, browTilt: 5,  mouthW: 20, smile: 0.1,  open: 0.06, blush: 0.1,  tilt: 8 },
    excited:   { eyeOpen: 1.16, happy: 0.55,browY: -8, browTilt: 0,  mouthW: 42, smile: 1.0,  open: 0.95, blush: 0.7,  tilt: -4 },
    confused:  { eyeOpen: 0.9,  happy: 0,   browY: -2, browTilt: -7, mouthW: 22, smile: -0.35,open: 0.08, blush: 0.08, tilt: -8 },
  };
  const FACE_KEYS = Object.keys(PRESETS.idle);

  /*
   * Developer-side animation strengths (1 = default). Override before welcome.js runs:
   *   window.MOCHI_ANIMATION = { idleHead: 1.2, breathing: 0.8, headFollow: 1, armWave: 1, bounce: 1 };
   * or at runtime: MochiWelcome.mochi.setStrength({ headFollow: 1.3 }).
   */
  const DEFAULT_STRENGTH = {
    idleHead: 1,     // slow side-to-side head sway, bob and idle tilts
    breathing: 1,    // body float / chest rise, idle arm sway
    headFollow: 1,   // how far the head turns toward the cursor (eyes always follow)
    armWave: 1,      // waving and cheering arm amplitude
    bounce: 1,       // happy/excited bounce height
  };
  // Movement limits at strength 1 (SVG units / degrees). Chosen to read clearly on a 1920x1080 kiosk.
  const LIMITS = {
    headTurnDeg: 11, headShiftX: 16, headShiftY: 11,  // head follows cursor (bounded)
    faceShiftX: 14, faceShiftY: 9,                   // face slides across the visor = head "turns"
    pupilX: 13, pupilY: 10,
    idleSwayDeg: 4.5, idleSwayX: 7, idleBob: 4,       // idle head motion
    breath: 5, chest: 2.2, armIdleDeg: 3,             // body + arms at rest
    bodyLeanDeg: 2.2,                                 // body leans slightly toward the cursor
    waveDeg: 82, waveSwing: 18, cheerDeg: 11, bounce: 22,
  };

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const rand = (a, b) => a + Math.random() * (b - a);

  /** Damped spring: natural follow-through with a tiny overshoot (no mechanical linear motion). */
  class Spring {
    constructor(stiffness, damping) { this.k = stiffness; this.d = damping; this.x = 0; this.v = 0; }
    step(target, dt) {
      if (!Number.isFinite(target)) target = 0;
      const a = this.k * (target - this.x) - this.d * this.v;
      this.v += a * dt; this.x += this.v * dt;
      if (!Number.isFinite(this.x) || !Number.isFinite(this.v)) { this.x = 0; this.v = 0; }   // never get stuck on a bad value
      return this.x;
    }
    kick(velocity) { this.v += velocity; }
  }

  class MochiCharacter {
    constructor(container, options) {
      options = options || {};
      const prefix = options.idPrefix || "";
      this.headOnly = !!options.headOnly;
      let markup = SVG;
      if (prefix) {
        markup = markup
          .replace(/\bid="([^"]+)"/g, (_, id) => `id="${prefix}${id}"`)
          .replace(/url\(#([^)]+)\)/g, (_, id) => `url(#${prefix}${id})`);
      }
      container.innerHTML = markup;
      this.svg = container.querySelector("svg");
      if (this.headOnly) {
        this.svg.setAttribute("viewBox", "80 38 440 356");
        ["mochi-body", "mochi-counter", "mochi-arm-left", "mochi-arm-right"].forEach((id) => {
          const node = this.svg.querySelector("#" + prefix + id);
          if (node) node.remove();
        });
      }
      const $ = (id) => this.svg.querySelector("#" + prefix + id);
      this.el = {
        root: $("mochi-root"), head: $("mochi-head"), face: $("mochi-face"), body: $("mochi-body"),
        armR: $("mochi-arm-right"), armL: $("mochi-arm-left"),
        eyes: ["mochi-eye-l", "mochi-eye-r"].map((id) => {
          const g = $(id);
          return { g, cx: +g.dataset.cx, cy: +g.dataset.cy, open: g.querySelector(".mochi-eye-open"),
                   pupil: g.querySelector(".mochi-pupil"), shine: g.querySelector(".mochi-shine"),
                   happy: g.querySelector(".mochi-eye-happy") };
        }),
        browL: $("mochi-brow-l"), browR: $("mochi-brow-r"),
        mouth: $("mochi-mouth-shape"), mouthClip: $("mMouthClipPath"), tongue: $("mochi-tongue"),
        blushL: $("mochi-blush-l"), blushR: $("mochi-blush-r"),
      };
      this.reduced = !!options.reducedMotion;
      this.strength = Object.assign({}, DEFAULT_STRENGTH, window.MOCHI_ANIMATION || {}, options.strength || {});
      this.face = Object.assign({}, PRESETS.idle);
      this.gaze = { x: 0, y: 0 };        // eyes: fast
      this.headGaze = { x: 0, y: 0 };    // head: follows the eyes with a short, natural delay
      this.gazeTarget = null;            // {x,y} client coords or null (neutral)
      this.gazeOverride = null;          // e.g. hovered language button
      this.idleSaccade = { x: 0, y: 0, next: 0 };
      this.mood = null; this.moodUntil = 0;
      this.activity = "idle";            // idle | speaking | listening | processing
      this.baseMood = "idle";
      this.lastInteraction = performance.now();
      this.nextIdleExpression = performance.now() + rand(9000, 15000);
      this.blinkAt = performance.now() + rand(1500, 4000); this.blinkStart = -1; this.doubleBlink = false;
      this.idleTilt = 0; this.idleTiltTarget = 0; this.nextIdleTilt = performance.now() + rand(4000, 7000);
      this.talkLevel = 0; this.talkPulse = 0;
      this.waveStart = -1; this.bounceStart = -1; this.cheerUntil = 0; this.cheerStart = 0;
      // Springs own the transforms that several behaviours contribute to.
      this.sp = {
        headRot: new Spring(70, 11), headX: new Spring(60, 11), headY: new Spring(60, 11),
        bodyLean: new Spring(30, 8), armL: new Spring(80, 10), armR: new Spring(90, 10),
      };
      this.debug = {};
      this.last = performance.now();
      this.lastMouth = "";
      this.paused = false;
      this.running = true;
      this.frame = this.frame.bind(this);
      requestAnimationFrame(this.frame);
      document.addEventListener("visibilitychange", () => {
        if (!document.hidden && !this.paused && !this.running) { this.running = true; this.last = performance.now(); requestAnimationFrame(this.frame); }
        else if (document.hidden) this.running = false;
      });
    }

    /* ---------- public control API ---------- */
    setPaused(paused) {
      this.paused = !!paused;
      if (this.paused) {
        this.running = false;
      } else if (!document.hidden && !this.running) {
        this.running = true;
        this.last = performance.now();
        requestAnimationFrame(this.frame);
      }
    }
    setReducedMotion(on) { this.reduced = !!on; }
    setStrength(values) { Object.assign(this.strength, values || {}); }
    lookAt(x, y) { this.gazeTarget = (x == null) ? null : { x, y }; if (x != null) this.lastInteraction = performance.now(); }
    lookAtElement(el) {
      if (!el) { this.gazeOverride = null; return; }
      const r = el.getBoundingClientRect();
      this.gazeOverride = { x: r.left + r.width / 2, y: r.top + r.height / 2 };
      this.lastInteraction = performance.now();
    }
    setBaseMood(name) { if (PRESETS[name]) this.baseMood = name; }
    /** Short expression, e.g. react("happy", 1200). Activity expressions (speaking/listening) have priority. */
    react(name, holdMs) {
      if (!PRESETS[name]) return;
      this.mood = name; this.moodUntil = performance.now() + (holdMs || 1200);
      this.lastInteraction = performance.now();
    }
    setActivity(a) { this.activity = a; if (a !== "speaking") this.talkLevel = 0; }
    pulseMouth(strength) { this.talkPulse = Math.max(this.talkPulse, strength == null ? 1 : strength); }
    blink(double) { this.blinkStart = performance.now(); this.doubleBlink = !!double; }
    wave() { this.waveStart = performance.now(); this.lastInteraction = performance.now(); }
    bounce() { this.bounceStart = performance.now(); }
    /** Both arms move gently and enthusiastically (greetings / language chosen). */
    cheer(ms) { this.cheerStart = performance.now(); this.cheerUntil = this.cheerStart + (ms || 1600); }
    /** Noticeable head tilt that springs back (head click). Positive = tilt right. */
    tiltImpulse(deg) {
      const d = (deg == null ? 14 : deg) * (this.reduced ? 0.3 : 1) * this.strength.idleHead;
      this.clickTilt = { deg: d, at: performance.now() };
      this.sp.headRot.kick(d * 6);
    }
    /** Body sways a little (body click). */
    sway(dir) { this.sp.bodyLean.kick((dir || (Math.random() < 0.5 ? -1 : 1)) * 40 * (this.reduced ? 0.3 : 1)); }
    get expression() { return this.currentMoodName(performance.now()); }

    /** Face centre in client coordinates (used to aim the gaze). */
    faceCenter() {
      const r = this.svg.getBoundingClientRect();
      const vb = this.headOnly ? { x: 80, y: 38, w: 440, h: 356 } : { x: 0, y: 0, w: 600, h: 560 };
      const s = Math.min(r.width / vb.w, r.height / vb.h);
      const ox = r.left + (r.width - vb.w * s) / 2, oy = r.top + (r.height - vb.h * s) / 2;
      return { x: ox + (300 - vb.x) * s, y: oy + (236 - vb.y) * s };
    }

    /* ---------- internals ---------- */
    currentMoodName(now) {
      // Activities own the face while they run, so speaking and listening never overlap.
      if (this.activity === "speaking") return (this.mood && ["excited", "happy"].includes(this.mood) && now < this.moodUntil) ? this.mood : "speaking";
      if (this.activity === "listening") return "listening";
      if (this.activity === "processing") return "thinking";
      if (this.mood && now < this.moodUntil) return this.mood;
      return this.baseMood;
    }

    frame(now) {
      if (!this.running) return;
      const dt = Math.min(0.05, (now - this.last) / 1000);
      this.last = now;
      const t = now / 1000;
      const S = this.strength;
      const rm = this.reduced;
      const moodName = this.currentMoodName(now);
      const target = PRESETS[moodName];

      // 1. Facial expression interpolation.
      const kFace = 1 - Math.exp(-dt * 9);
      for (const k of FACE_KEYS) this.face[k] += (target[k] - this.face[k]) * kFace;

      // 2. Gaze. Eyes react fast; the head follows the eyes with a lag (second smoothing stage).
      let gx = 0, gy = 0, kGaze;
      const point = this.gazeOverride || this.gazeTarget;
      if (point) {
        const c = this.faceCenter();
        gx = Math.tanh((point.x - c.x) / (window.innerWidth * 0.32));
        gy = Math.tanh((point.y - c.y) / (window.innerHeight * 0.38));
        kGaze = 1 - Math.exp(-dt * 11);
      } else {
        if (moodName === "thinking") { gx = -0.45; gy = -0.55; }
        else if (now > this.idleSaccade.next) {
          const look = Math.random() < 0.4;
          this.idleSaccade = { x: look ? rand(-0.45, 0.45) : 0, y: look ? rand(-0.25, 0.3) : 0, next: now + rand(1600, 3800) };
        }
        if (moodName !== "thinking") { gx = this.idleSaccade.x; gy = this.idleSaccade.y; }
        kGaze = 1 - Math.exp(-dt * 3);   // gentle return to neutral
      }
      this.gaze.x += (gx - this.gaze.x) * kGaze;
      this.gaze.y += (gy - this.gaze.y) * kGaze;
      const kHead = 1 - Math.exp(-dt * (point ? 3.6 : 2.2));   // ~250-400 ms behind the eyes
      this.headGaze.x += (this.gaze.x - this.headGaze.x) * kHead;
      this.headGaze.y += (this.gaze.y - this.headGaze.y) * kHead;

      // 3. Blink (natural random interval, sometimes double).
      let blink = 1;
      if (this.blinkStart < 0 && now > this.blinkAt) this.blink(Math.random() < 0.2);
      if (this.blinkStart >= 0) {
        const tau = (now - this.blinkStart) / 150;
        if (tau >= 1) {
          if (this.doubleBlink) { this.doubleBlink = false; this.blinkStart = now + 90; }
          else { this.blinkStart = -1; this.blinkAt = now + rand(2200, 5500); }
        } else if (tau > 0) blink = 1 - Math.sin(Math.PI * tau) * 0.93;
      }

      // 4. Idle life. Idle head motion is reduced while the customer is being tracked.
      const tracking = !!point;
      const idleAmt = (rm ? 0 : S.idleHead) * (tracking ? 0.35 : 1);
      const breathAmt = rm ? 0 : S.breathing;
      if (now > this.nextIdleTilt) {
        this.idleTiltTarget = this.idleTiltTarget ? 0 : (Math.random() < 0.5 ? -1 : 1) * rand(4, 7);
        this.nextIdleTilt = now + (this.idleTiltTarget ? 1600 : rand(4500, 8500));
      }
      this.idleTilt += (this.idleTiltTarget - this.idleTilt) * (1 - Math.exp(-dt * 2.5));
      // Occasionally a small curious or happy look on its own when nobody interacts.
      if (now > this.nextIdleExpression) {
        if (this.activity === "idle" && !(this.mood && now < this.moodUntil) && now - this.lastInteraction > 6000 && !rm) {
          this.mood = Math.random() < 0.5 ? "curious" : "approve"; this.moodUntil = now + 1400;
        }
        this.nextIdleExpression = now + rand(9000, 16000);
      }
      const swayPhase = t * 0.55;
      // While Mochi is clearly looking at something, the idle sway calms down so the turn reads clearly.
      const focus = 1 - 0.6 * Math.min(1, Math.abs(this.headGaze.x) * 1.5);
      const idleSwayDeg = Math.sin(swayPhase) * LIMITS.idleSwayDeg * idleAmt * focus;
      const idleSwayX = Math.sin(swayPhase + 0.4) * LIMITS.idleSwayX * idleAmt * focus;
      const idleBob = Math.sin(t * 1.7 + 0.8) * LIMITS.idleBob * idleAmt;
      const breath = Math.sin(t * 1.7) * LIMITS.breath * breathAmt;
      const chest = Math.sin(t * 1.7 - 0.5) * LIMITS.chest * breathAmt;

      // 5. Speaking adds small expressive nods.
      let talkNod = 0, talkTurn = 0;
      if (this.activity === "speaking" && !rm) {
        talkNod = Math.sin(t * 4.2) * 2.2 + Math.sin(t * 2.3) * 1.2;
        talkTurn = Math.sin(t * 1.9) * 2.5;
      }

      // 6. Head transform: springs combine follow + idle + expression tilt.
      const follow = (rm ? 0.3 : 1) * S.headFollow;
      const tiltScale = rm ? 0.3 : 1.5;
      // Expression tilts lean toward whatever Mochi is looking at (never away from it).
      const tiltSide = Math.abs(this.headGaze.x) > 0.15 ? Math.sign(this.headGaze.x) * Math.sign(this.face.tilt || 1) : 1;
      const rotTarget = this.headGaze.x * LIMITS.headTurnDeg * follow + idleSwayDeg + talkTurn
        + (this.face.tilt * tiltSide + this.idleTilt * (idleAmt ? focus : 0)) * tiltScale;
      // Click tilt: a short held tilt (ease in/out over ~0.8 s) on top of everything else.
      let clickTilt = 0;
      if (this.clickTilt) {
        const p = Math.max(0, (now - this.clickTilt.at) / 800);   // rAF time can be slightly older than the click time
        if (p >= 1) this.clickTilt = null;
        else clickTilt = this.clickTilt.deg * Math.max(0, Math.sin(Math.PI * Math.min(0.5, p * 0.8))) ** 0.6 * (p < 0.625 ? 1 : 1 - (p - 0.625) / 0.375);
      }
      const headRot = clamp(this.sp.headRot.step(clamp(rotTarget, -16, 16) + clickTilt, dt), -24, 24);
      const headX = this.sp.headX.step(this.headGaze.x * LIMITS.headShiftX * follow + idleSwayX, dt);
      const headY = this.sp.headY.step(this.headGaze.y * LIMITS.headShiftY * follow + idleBob + talkNod, dt);

      // 7. Body: breathing float, slight lean toward the cursor, sway impulses.
      const bodyLean = this.sp.bodyLean.step(this.headGaze.x * LIMITS.bodyLeanDeg * follow + Math.sin(swayPhase - 0.6) * 0.8 * idleAmt, dt);

      // 8. Bounce.
      let bounce = 0;
      if (this.bounceStart >= 0) {
        const tau = (now - this.bounceStart) / 1000;
        if (tau > 1.3) this.bounceStart = -1;
        else bounce = -LIMITS.bounce * S.bounce * Math.exp(-4 * tau) * Math.abs(Math.sin(tau * 8.5)) * (rm ? 0.2 : 1);
      }

      // 9. Arms: idle sway, wave (right arm) and cheer (both arms).
      const armAmt = rm ? 0.35 : S.armWave;
      let armR = Math.sin(t * 1.7 + 0.3) * LIMITS.armIdleDeg * breathAmt;
      let armL = -Math.sin(t * 1.7 + 0.9) * LIMITS.armIdleDeg * breathAmt;
      if (now < this.cheerUntil) {
        const ct = (now - this.cheerStart) / 1000;
        const env = Math.min(1, ct / 0.2) * Math.min(1, (this.cheerUntil - now) / 300);
        armL += Math.sin(ct * 11) * LIMITS.cheerDeg * armAmt * env + 6 * armAmt * env;
        armR += -Math.sin(ct * 11 + Math.PI) * LIMITS.cheerDeg * armAmt * env - 6 * armAmt * env;
      }
      if (this.waveStart >= 0) {
        const tau = (now - this.waveStart) / 1000;
        if (tau > 1.8) this.waveStart = -1;
        else {
          const lift = Math.min(1, tau / 0.28) * (tau < 1.5 ? 1 : Math.max(0, (1.8 - tau) / 0.3));
          armR = -lift * LIMITS.waveDeg * armAmt + Math.sin(tau * 14) * LIMITS.waveSwing * lift * armAmt + armR * (1 - lift);
        }
      }
      const armRv = this.sp.armR.step(armR, dt);
      const armLv = this.sp.armL.step(armL, dt);

      // 10. Speaking mouth movement (speech boundary events + gentle procedural motion).
      let talk = 0;
      if (this.activity === "speaking") {
        this.talkPulse *= Math.exp(-dt * 7);
        const syllable = Math.abs(Math.sin(t * 13.5)) * (0.55 + 0.45 * Math.sin(t * 3.1));
        talk = clamp(0.25 + 0.45 * syllable + 0.4 * this.talkPulse, 0, 1);
      }
      this.talkLevel += (talk - this.talkLevel) * (1 - Math.exp(-dt * 18));

      this.apply({ blink, rootY: breath + bounce, chest, headRot, headX, headY, bodyLean, armR: armRv, armL: armLv });
      requestAnimationFrame(this.frame);
    }

    /** The ONLY place that writes SVG transforms, so behaviours never fight over an attribute. */
    apply(m) {
      const f = this.face, g = this.gaze, e = this.el;
      if (this.headOnly) {
        e.root.setAttribute("transform", `translate(0 ${(m.rootY * 0.45).toFixed(2)})`);
        e.head.setAttribute("transform",
          `translate(${(m.headX * 0.65).toFixed(2)} ${(m.headY * 0.65).toFixed(2)}) rotate(${m.headRot.toFixed(2)} 300 236)`);
      } else {
        const lean = m.bodyLean;
        // Body pivots at the counter; head and arms are carried along with the lean.
        const rad = lean * Math.PI / 180;
        const neckDX = 139 * Math.sin(rad), neckDY = 139 * (1 - Math.cos(rad));
        e.root.setAttribute("transform", `translate(0 ${m.rootY.toFixed(2)})`);
        e.body.setAttribute("transform", `rotate(${lean.toFixed(2)} 300 474) translate(0 ${m.chest.toFixed(2)})`);
        e.head.setAttribute("transform",
          `translate(${(m.headX + neckDX).toFixed(2)} ${(m.headY + neckDY + m.chest * 0.6).toFixed(2)}) rotate(${m.headRot.toFixed(2)} 300 335)`);
        e.armL.setAttribute("transform", `rotate(${lean.toFixed(2)} 300 474) rotate(${m.armL.toFixed(2)} 214 420)`);
        e.armR.setAttribute("transform", `rotate(${lean.toFixed(2)} 300 474) rotate(${m.armR.toFixed(2)} 386 420)`);
      }
      e.face.setAttribute("transform", `translate(${(this.headGaze.x * LIMITS.faceShiftX).toFixed(2)} ${(this.headGaze.y * LIMITS.faceShiftY).toFixed(2)})`);

      const sy = clamp(f.eyeOpen * m.blink, 0.05, 1.25), sx = 1 + (f.eyeOpen - 1) * 0.6;
      const px = (g.x - this.headGaze.x * 0.35) * LIMITS.pupilX, py = (g.y - this.headGaze.y * 0.35) * LIMITS.pupilY;
      for (const eye of e.eyes) {
        eye.open.setAttribute("transform",
          `translate(${eye.cx} ${eye.cy}) scale(${sx.toFixed(3)} ${sy.toFixed(3)}) translate(${-eye.cx} ${-eye.cy})`);
        eye.open.setAttribute("opacity", (1 - f.happy * 0.95).toFixed(3));
        eye.happy.setAttribute("opacity", f.happy.toFixed(3));
        eye.pupil.setAttribute("transform", `translate(${(px + g.x * 4).toFixed(2)} ${(py + g.y * 3).toFixed(2)})`);
        const sh = Math.sin(this.last / 650) * 0.6;
        eye.shine.setAttribute("transform", `translate(${(-g.x * 4 + sh).toFixed(2)} ${(-g.y * 3).toFixed(2)})`);
      }
      e.browL.setAttribute("transform", `translate(0 ${f.browY.toFixed(2)}) rotate(${(-f.browTilt).toFixed(2)} 217 176)`);
      e.browR.setAttribute("transform", `translate(0 ${f.browY.toFixed(2)}) rotate(${(f.browTilt).toFixed(2)} 383 176)`);
      e.blushL.setAttribute("opacity", f.blush.toFixed(3));
      e.blushR.setAttribute("opacity", f.blush.toFixed(3));

      const open = clamp(f.open + this.talkLevel * 0.85, 0, 1.2);
      const d = mouthPath(f.mouthW + this.talkLevel * -6, f.smile, open);
      if (d !== this.lastMouth) {
        e.mouth.setAttribute("d", d);
        e.mouthClip.setAttribute("d", d);
        this.lastMouth = d;
      }
      e.tongue.setAttribute("opacity", clamp((open - 0.45) * 2, 0, 1).toFixed(3));
      this.debug = { headRot: m.headRot, headX: m.headX, headY: m.headY, bodyLean: this.headOnly ? 0 : m.bodyLean, armL: m.armL, armR: m.armR,
                     rootY: m.rootY, talk: this.talkLevel, eyeX: g.x, headGazeX: this.headGaze.x };
    }
  }

  /** Mouth outline: two quadratic curves. smile raises the corners, open deepens the lower lip. */
  function mouthPath(width, smile, open) {
    const hw = width / 2;
    const cy = -smile * 4;
    const topMid = cy + 1 + Math.max(0, smile) * 2;
    const depth = 2.5 + open * 20 + Math.max(0, smile) * 3;
    const botMid = topMid + depth;
    const topC = 2 * topMid - cy, botC = 2 * botMid - cy;
    return `M${(-hw).toFixed(1)} ${cy.toFixed(1)} Q0 ${topC.toFixed(1)} ${hw.toFixed(1)} ${cy.toFixed(1)} ` +
           `Q0 ${botC.toFixed(1)} ${(-hw).toFixed(1)} ${cy.toFixed(1)}Z`;
  }

  window.MochiCharacter = MochiCharacter;
  window.MOCHI_SVG = SVG;
  window.MOCHI_HEAD_SVG = `
<svg class="mochi-head-svg" viewBox="80 38 440 356" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <radialGradient id="mhShell" cx="0.38" cy="0.28" r="0.85">
      <stop offset="0" stop-color="#ffffff"/><stop offset="0.55" stop-color="#f4eee7"/><stop offset="1" stop-color="#d8cdc1"/>
    </radialGradient>
    <linearGradient id="mhCap" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#b07a52"/><stop offset="1" stop-color="#76472a"/>
    </linearGradient>
    <linearGradient id="mhEar" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#9a6744"/><stop offset="1" stop-color="#5f3a22"/>
    </linearGradient>
    <radialGradient id="mhVisor" cx="0.45" cy="0.3" r="0.85">
      <stop offset="0" stop-color="#2e2826"/><stop offset="0.7" stop-color="#141110"/><stop offset="1" stop-color="#070606"/>
    </radialGradient>
    <radialGradient id="mhIris" cx="0.45" cy="0.4" r="0.6">
      <stop offset="0" stop-color="#4a372c"/><stop offset="0.65" stop-color="#1a1310"/><stop offset="1" stop-color="#050404"/>
    </radialGradient>
    <linearGradient id="mhRim" x1="0.2" y1="0" x2="0.8" y2="1">
      <stop offset="0" stop-color="#fff7ea" stop-opacity="0.35"/><stop offset="0.55" stop-color="#ffe0b8"/><stop offset="1" stop-color="#ffb26b"/>
    </linearGradient>
    <clipPath id="mhVisorClip"><rect x="168" y="146" width="264" height="178" rx="88" ry="80"/></clipPath>
    <clipPath id="mhHelmetClip"><ellipse cx="300" cy="215" rx="172" ry="160"/></clipPath>
  </defs>
  <g>
    <ellipse cx="130" cy="236" rx="40" ry="64" fill="url(#mhEar)"/>
    <ellipse cx="137" cy="236" rx="27" ry="51" fill="url(#mhShell)"/>
    <path d="M121 198 q-15 38 0 76" fill="none" stroke="#ffcf98" stroke-width="4" stroke-linecap="round"/>
    <ellipse cx="470" cy="236" rx="40" ry="64" fill="url(#mhEar)"/>
    <ellipse cx="463" cy="236" rx="27" ry="51" fill="url(#mhShell)"/>
    <path d="M479 198 q15 38 0 76" fill="none" stroke="#ffcf98" stroke-width="4" stroke-linecap="round"/>
    <ellipse cx="300" cy="215" rx="172" ry="160" fill="url(#mhShell)" stroke="#e2d6c9" stroke-width="2"/>
    <g clip-path="url(#mhHelmetClip)">
      <path d="M110 150 Q300 52 490 150 L490 -10 L110 -10 Z" fill="url(#mhCap)"/>
      <path d="M120 156 Q300 60 480 156" fill="none" stroke="#fffaf3" stroke-width="7" opacity="0.55"/>
      <ellipse cx="250" cy="72" rx="56" ry="15" fill="#fff" opacity="0.22"/>
    </g>
    <g transform="translate(300 108) rotate(-18)">
      <ellipse rx="20" ry="27" fill="#6b3d22" stroke="#4b2915" stroke-width="2"/>
      <path d="M0 -24 C-9 -8 9 8 0 24" fill="none" stroke="#c99c74" stroke-width="3" stroke-linecap="round"/>
      <ellipse cx="-7" cy="-10" rx="5" ry="8" fill="#fff" opacity="0.18"/>
    </g>
    <rect x="161" y="139" width="278" height="192" rx="95" ry="88" fill="#fffaf4" opacity="0.9"/>
    <rect x="168" y="146" width="264" height="178" rx="88" ry="80" fill="url(#mhVisor)" stroke="#2c2522" stroke-width="3"/>
    <g clip-path="url(#mhVisorClip)">
      <ellipse cx="212" cy="286" rx="22" ry="10" fill="#ff9c9c" opacity="0.15"/>
      <ellipse cx="388" cy="286" rx="22" ry="10" fill="#ff9c9c" opacity="0.15"/>
      <circle cx="242" cy="236" r="41" fill="none" stroke="url(#mhRim)" stroke-width="5"/>
      <circle cx="242" cy="236" r="37" fill="url(#mhIris)"/>
      <circle cx="242" cy="236" r="23" fill="#030202" opacity="0.6"/>
      <circle cx="255" cy="223" r="10" fill="#ffffff"/>
      <circle cx="230" cy="249" r="4.5" fill="#ffffff" opacity="0.9"/>
      <circle cx="358" cy="236" r="41" fill="none" stroke="url(#mhRim)" stroke-width="5"/>
      <circle cx="358" cy="236" r="37" fill="url(#mhIris)"/>
      <circle cx="358" cy="236" r="23" fill="#030202" opacity="0.6"/>
      <circle cx="371" cy="223" r="10" fill="#ffffff"/>
      <circle cx="346" cy="249" r="4.5" fill="#ffffff" opacity="0.9"/>
      <path d="M200 184 Q213 170 234 167" fill="none" stroke="#ffe9cf" stroke-width="5" stroke-linecap="round"/>
      <path d="M400 184 Q387 170 366 167" fill="none" stroke="#ffe9cf" stroke-width="5" stroke-linecap="round"/>
      <path d="M283 290 Q300 306 317 290 Q300 300 283 290 Z" fill="#ffdcc0" stroke="#ffdcc0" stroke-width="2" stroke-linejoin="round"/>
    </g>
    <path d="M196 182 Q226 154 286 152" fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" opacity="0.16"/>
    <ellipse cx="400" cy="300" rx="16" ry="6" fill="#fff" opacity="0.08" transform="rotate(-35 400 300)"/>
  </g>
</svg>`;
  window.MOCHI_EXPRESSIONS = Object.keys(PRESETS);
  window.MOCHI_DEFAULT_STRENGTH = DEFAULT_STRENGTH;
})();
