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
 */
(function () {
  const PHASES = [
    { key: "cup", end: 0.12 },
    { key: "brew", end: 0.40 },
    { key: "pour", end: 0.70 },
    { key: "extra", end: 0.88 },
    { key: "finish", end: 1.0 },
  ];
  let current = null; // { orderId, startedAt, durationMs, offset, timer, root, completed, order, onComplete }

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
        </svg>
      </div>
      <div class="prep__info">
        <div class="prep__order">
          <span class="prep__name">${esc(order.name)}</span>
          <span class="prep__qty" data-qty="${order.quantity}"></span>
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
        <p class="prep__note" data-i18n="prep_simulated"></p>
      </div>`;
    root.querySelector("#prepNewOrder").addEventListener("click", () => current && current.onNewOrder && current.onNewOrder());
    relabel();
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
      timer: null, root, completed: false, order: state.order,
      onComplete: handlers && handlers.onComplete, onNewOrder: handlers && handlers.onNewOrder,
    };
    build(root, state);
    tick();
    if (!current.completed) current.timer = setInterval(tick, 200);
  }

  function stop() {
    if (current && current.timer) clearInterval(current.timer);
    current = null;
  }

  function activeOrderId() { return current ? current.orderId : null; }
  function isRunning() { return !!(current && current.timer); }

  window.Prep = { mount, stop, relabel, activeOrderId, isRunning };
})();
