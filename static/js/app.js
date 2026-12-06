/* ChatCoffee kiosk - main application script.
 *
 * Responsibilities
 *  - one store for the whole UI (preferences, kiosk screen, server dialogue state, chat history)
 *  - talks to the FastAPI backend (/api/chat, /api/order, /api/menu, /api/recommend, ...)
 *  - renders the kiosk screens and the WhatsApp-style Coffee Assistant
 *
 * Theme, language and settings changes only re-render text/colours. They never touch the
 * order, the chat history or the preparation timer (see prep.js).
 *
 * Customer sessions: every full page load (F5 / Ctrl+R) and the ChatCoffee home button start a
 * brand-new customer session at the Mochi language-selection screen. Chat, order, payment,
 * preparation and recommendations are never restored; the previous server-side session is deleted.
 * Only device preferences (theme, algorithm, speech engine/language, voice and sound settings) persist.
 *
 * Customer input is shown exactly as typed or as recognised. Normalisation and phonetic fixes happen
 * only inside the NLP pipeline on the server and never replace the chat bubble text.
 */
(function () {
  "use strict";
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const rm = (v) => Number(v || 0).toFixed(2);

  const LS_PREFS = "chatcoffee.prefs.v2";
  const LS_SESSION = "chatcoffee.session.v2";
  const MENU_PAGE_SIZE = 12;
  const RECO_PAGE_SIZE = 3; // vending display: maximum three products per page
  const SCREENS = ["home", "menu", "reco", "detail", "summary", "payment", "prep"];

  // ------------------------------------------------------------------ store
  const store = {
    prefs: { lang: null, theme: "light", algorithm: null, stt: null, speechInput: "auto", voiceReplies: false, autoListen: false, inspectorOpen: false },
    sessionId: null,
    state: null,          // dialogue/order state returned by the server
    messages: [],         // {id, role, text|{en,ms,zh}, ts, meta}
    screen: "home",
    menu: { group: "all", temperature: "", page: 0, items: [] },
    reco: { filter: null, items: [], page: 0 },
    pay: { method: null },
    config: null,
    lastDebug: null,
    serverOffset: 0,
    busy: false,
  };

  function loadJSON(key) { try { return JSON.parse(localStorage.getItem(key) || "null"); } catch (e) { return null; } }
  function saveJSON(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* storage full / blocked */ } }
  function savePrefs() { saveJSON(LS_PREFS, store.prefs); }
  // Only the session id is kept, so the next page load can delete this session on the server.
  // Conversation, order and payment data are never written to the browser for restoring.
  function saveSession() { saveJSON(LS_SESSION, { sessionId: store.sessionId }); }

  /** Ask the server to forget a customer session (fire-and-forget; also works while the page unloads). */
  function resetServerSession(id) {
    if (!id) return;
    try {
      fetch("/api/session/reset", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: id }), keepalive: true }).catch(() => {});
    } catch (e) { /* offline: the old id is never used again anyway */ }
  }
  function newId() { return (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now()).replace(/-/g, "").slice(0, 20); }

  // ------------------------------------------------------------------ API
  async function api(path, opts) {
    const res = await fetch(path, Object.assign({ headers: { "Content-Type": "application/json" } }, opts || {}));
    const data = await res.json().catch(() => ({}));
    if (!res.ok) { const err = new Error(data.message || data.code || res.statusText); err.data = data; err.status = res.status; throw err; }
    return data;
  }
  const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });

  function absorbState(data) {
    if (data.state) store.state = data.state;
    if (data.server_time) store.serverOffset = data.server_time - Date.now();
    saveSession();
  }

  async function orderAction(action, payload) {
    try {
      const data = await post("/api/order", { session_id: store.sessionId, state: store.state, action, payload: payload || {} });
      absorbState(data);
      (data.notices || []).forEach((n) => addMessage("bot", n));
      afterStateChange();
      return data;
    } catch (err) { toast(t("err_network")); return null; }
  }

  // ------------------------------------------------------------------ helpers
  function cupSvg(colour, iced, size) {
    const c = colour || "#4A2C1D";
    return `<svg class="cup-ill ${size || ""}" viewBox="0 0 64 64" aria-hidden="true">
      ${iced ? "" : `<path class="cup-ill__steam" d="M26 12q-3-4 0-8M33 12q-3-4 0-8M40 12q-3-4 0-8"/>`}
      <path d="M14 18h36l-4 36a5 5 0 0 1-5 4H23a5 5 0 0 1-5-4z" class="cup-ill__body"/>
      <path d="M16 26h32l-3 27a4 4 0 0 1-4 3.5H23a4 4 0 0 1-4-3.5z" fill="${esc(c)}"/>
      ${iced ? `<rect x="22" y="30" width="8" height="8" rx="2" class="cup-ill__ice"/><rect x="33" y="34" width="8" height="8" rx="2" class="cup-ill__ice"/>` : ""}
      ${iced ? "" : `<path d="M50 24h3a6 6 0 0 1 0 12h-4" class="cup-ill__handle"/>`}
      <rect x="12" y="15" width="40" height="5" rx="2.5" class="cup-ill__rim"/></svg>`;
  }
  const SLOT_I18N = {
    Hot: "hot", Iced: "iced", Warm: "temp_warm", "Normal Ice": "ice_normal", "Less Ice": "ice_less", "No Ice": "ice_none",
    "Zero Sugar": "sweet_zero", "Less Sugar": "sweet_less", Normal: "sweet_normal", "Extra Sugar": "sweet_extra",
    "Condensed Milk": "milk_condensed", "Evaporated Milk": "milk_evaporated", None: "milk_none",
  };
  const slotLabel = (v) => (SLOT_I18N[v] ? t(SLOT_I18N[v]) : v || "");
  const desc = (item) => (item.description && (item.description[i18n.lang] || item.description.en)) || "";

  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg; el.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => { el.hidden = true; }, 3200);
  }

  // ------------------------------------------------------------------ language & theme
  function setLang(lang) {
    store.prefs.lang = lang;
    i18n.lang = lang;
    speechHint = null;
    savePrefs();
    i18n.applyI18n();
    renderSettings();
    renderScreen(store.screen);      // text only; prep screen is relabelled, never rebuilt
    renderMessages();
    renderSuggestions();
    renderCartChip();
    Prep.relabel();
  }

  function setTheme(theme) {
    // Changes colours only: no re-render, no state change, no timer change.
    store.prefs.theme = theme === "dark" ? "dark" : "light";
    document.documentElement.dataset.theme = store.prefs.theme;
    savePrefs();
    $$("#setTheme button").forEach((b) => b.classList.toggle("is-on", b.dataset.themeChoice === store.prefs.theme));
    const isDark = store.prefs.theme === "dark";
    const iconSvg = isDark
      ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'
      : '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>';
    const labelText = t(isDark ? "theme_light" : "theme_dark");
    const toggleText = $("#themeToggleText");
    const toggleIcon = $("#themeToggleIcon");
    if (toggleText) toggleText.textContent = labelText;
    if (toggleIcon) toggleIcon.innerHTML = iconSvg;
    const mochiThemeText = $("#mochiThemeText");
    const mochiThemeIcon = $("#mochiThemeIcon");
    if (mochiThemeText) mochiThemeText.textContent = labelText;
    if (mochiThemeIcon) mochiThemeIcon.innerHTML = iconSvg;
  }

  // ------------------------------------------------------------------ screens
  function showScreen(name) {
    if (name === "payment") name = "summary";
    if (!SCREENS.includes(name)) name = "home";
    store.screen = name;
    SCREENS.forEach((s) => { $(`#screen-${s}`).hidden = s !== name; });
    const backBtn = $("#kioskBackBtn");
    if (backBtn) backBtn.hidden = (name === "home" || name === "prep");
    const metaEl = $("#kioskMeta");
    if (metaEl) metaEl.hidden = name !== "home";
    const nutEl = $("#nutritionSummary");
    if (nutEl) nutEl.hidden = name !== "detail";
    const payBadge = $("#payProtoBadge");
    if (payBadge) payBadge.hidden = name !== "summary";
    renderScreen(name);
    saveSession();
  }

  function renderScreen(name) {
    const titleEl = $("#kioskTitle");
    titleEl.textContent = t(`title_${name}`);
    titleEl.classList.toggle("kiosk__title--center", name === "home");
    ({ home: renderHome, menu: renderMenu, reco: renderReco, detail: renderDetail, summary: renderSummary,
       payment: renderPayment, prep: renderPrep }[name] || renderHome)();
  }

  function renderHome() {
    const minFor = (list) => (list && list.length ? Math.min(...list.map((i) => i.from_price)) : null);
    const hot = minFor(store.menu.hotItems), iced = minFor(store.menu.icedItems);
    $("#heroHotPrice").textContent = hot ? t("from_price", { p: rm(hot) }) : "";
    $("#heroIcedPrice").textContent = iced ? t("from_price", { p: rm(iced) }) : "";
  }

  async function loadMenu() {
    const q = new URLSearchParams();
    if (store.menu.group && store.menu.group !== "all") q.set("group", store.menu.group);
    if (store.menu.temperature) q.set("temperature", store.menu.temperature);
    try {
      const data = await api(`/api/menu?${q}`);
      store.menu.items = data.items;
    } catch (e) { toast(t("err_network")); store.menu.items = []; }
  }

  function menuCupSvg(colour, iced) {
    const c = colour || "#6B4226";
    return `<svg class="pcard__cup-svg" viewBox="0 0 64 64" aria-hidden="true">
      ${iced
        ? `<path d="M36 8l-3 12" fill="none" stroke="#1F9D55" stroke-width="2.6" stroke-linecap="round"/><path d="M20 20h24l-3 34a3 3 0 0 1-3 3H26a3 3 0 0 1-3-3z" fill="#E2E8F0" fill-opacity="0.35" stroke="#94A3B8" stroke-width="2"/><path d="M21.2 28h21.6l-2.4 25a2 2 0 0 1-2 2H25.6a2 2 0 0 1-2-2z" fill="${esc(c)}"/><rect x="24" y="29" width="7" height="7" rx="1.5" fill="#F8FAFC" fill-opacity="0.85" transform="rotate(-10 27.5 32.5)"/><rect x="33" y="31" width="6.5" height="6.5" rx="1.5" fill="#F8FAFC" fill-opacity="0.8" transform="rotate(12 36.2 34.2)"/><rect x="28" y="39" width="6" height="6" rx="1.5" fill="#F8FAFC" fill-opacity="0.6" transform="rotate(-6 31 42)"/>`
        : `<path d="M16 26h26v13a13 13 0 0 1-26 0z" fill="${esc(c)}"/><path d="M42 29h4a4.5 4.5 0 0 1 0 9h-4" fill="none" stroke="#D69F7D" stroke-width="3" stroke-linecap="round"/><path d="M24 19c0-2.5 2.5-2.5 2.5-5M33 19c0-2.5 2.5-2.5 2.5-5" fill="none" stroke="#C8873B" stroke-width="2.4" stroke-linecap="round"/>`}
    </svg>`;
  }

  function productCard(item, opts) {
    const iced = (opts && opts.forceTemp ? opts.forceTemp === "Iced" : item.temperature === "Iced");
    const priceVal = opts && opts.fromPrice ? item.from_price : item.price_rm;
    const price = `RM ${rm(priceVal)}`;
    const title = opts && opts.family ? item.family_name : item.name;
    if (opts && opts.cupButton) {
      return `<button type="button" class="pcard pcard--cup" data-select-item="${esc(item.id)}" data-family="${esc(item.family)}">
        ${menuCupSvg(item.colour, iced)}
        <span class="pcard__name">${esc(title)}</span>
        <span class="pcard__desc">${esc(desc(item))}</span>
        <span class="pcard__price">${esc(price)}</span>
      </button>`;
    }
    return `<article class="pcard">
      <div class="pcard__img">${cupSvg(item.colour, iced)}</div>
      <h3 class="pcard__name">${esc(title)}</h3>
      <p class="pcard__price">${esc(opts && opts.fromPrice ? t("from_price", { p: rm(item.from_price) }) : `RM ${rm(item.price_rm)}`)}</p>
      <p class="pcard__desc">${esc(desc(item))}</p>
      <button type="button" class="btn btn--primary btn--sm" data-select-item="${esc(item.id)}" data-family="${esc(item.family)}">${esc(t("select"))}</button>
    </article>`;
  }

  function renderPager(prefix, page, pages) {
    $(`#${prefix}Prev`).disabled = page <= 0;
    $(`#${prefix}Next`).disabled = page >= pages - 1;
    $(`#${prefix}Prev`).classList.toggle("is-hidden", pages <= 1);
    $(`#${prefix}Next`).classList.toggle("is-hidden", pages <= 1);
    $(`#${prefix}PageLabel`).textContent = pages > 1 ? t("page_of", { a: page + 1, b: pages }) : "";
  }

  function renderMenu() {
    $$("#menuGroups button").forEach((b) => b.classList.toggle("is-on", b.dataset.group === store.menu.group));
    const temp = store.menu.temperature || "";
    $$("#menuTemps button").forEach((b) => {
      const on = b.dataset.temp === temp;
      b.classList.toggle("is-on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    const items = store.menu.items || [];
    const countEl = $("#menuCountLabel");
    if (countEl) {
      const key = temp === "Iced" ? "iced_drinks_count" : temp === "Hot" ? "hot_drinks_count" : "all_drinks_count";
      countEl.textContent = t(key, { n: items.length });
    }
    const useFamilyTitle = !temp;
    $("#menuGrid").innerHTML = items.map((it) => productCard(it, { fromPrice: true, family: useFamilyTitle, cupButton: true, forceTemp: temp })).join("");
  }

  function filterText(f) {
    if (!f) return t("f_all_drinks");
    if (f.family) {
      const item = (store.reco.items || [])[0];
      return item ? item.family_name : "";
    }
    const parts = [f.group && f.group !== "all" ? t(`grp_${f.group}`) : t("f_all_drinks")];
    if (f.temperature) parts.push(t(f.temperature === "Iced" ? "f_iced" : "f_hot"));
    if (f.max_price != null) parts.push(t(f.max_inclusive ? "f_within" : "f_below", { v: rm(f.max_price) }));
    if (f.min_price != null) parts.push(t("f_above", { v: rm(f.min_price) }));
    if (f.lactose_free) parts.push(t("f_lactose_free"));
    if (f.low_sugar) parts.push(t("f_low_sugar"));
    if (f.low_calorie) parts.push(t("f_low_calorie"));
    if (f.low_caffeine) parts.push(t("f_low_caffeine"));
    if (f.gluten_free) parts.push(t("f_gluten_free"));
    if (f.reco_mode && !["low_sugar", "low_calorie", "low_caffeine"].includes(f.reco_mode)) {
      const modeKey = `f_mode_${f.reco_mode}`;
      const modeLbl = t(modeKey);
      if (modeLbl !== modeKey) parts.push(modeLbl);
    }
    return parts.join(" · ");
  }

  function renderReco() {
    const { items, filter } = store.reco;
    $("#recoFilterChip").textContent = filterText(filter);
    $$("[data-reco-budget]").forEach((b) => {
      const v = b.dataset.recoBudget;
      const on = filter && !filter.family && ((v === "" && filter.max_price == null) || (v !== "" && filter.max_price === Number(v) && !filter.max_inclusive));
      b.classList.toggle("is-on", !!on);
    });
    $("#recoGrid").innerHTML = items.map((it) => productCard(it, { cupButton: true })).join("");
    $("#recoEmpty").hidden = items.length > 0;
    $("#recoGrid").hidden = items.length === 0;
    $("#recoEmptyText").textContent = t("reco_empty_text", { f: filterText(filter) });
  }

  async function applyBudget(value) {
    const f = Object.assign({ group: "all", temperature: null }, store.reco.filter || {});
    delete f.family;
    f.max_price = value === "" ? null : Number(value);
    f.max_inclusive = false;
    const q = new URLSearchParams();
    if (f.max_price != null) q.set("max_price", f.max_price);
    if (f.min_price != null) { q.set("min_price", f.min_price); q.set("min_inclusive", !!f.min_inclusive); }
    if (f.group && f.group !== "all") q.set("group", f.group);
    if (f.temperature) q.set("temperature", f.temperature);
    if (f.lactose_free) q.set("lactose_free", "true");
    if (f.low_sugar) q.set("low_sugar", "true");
    if (f.low_calorie) q.set("low_calorie", "true");
    if (f.low_caffeine) q.set("low_caffeine", "true");
    if (f.gluten_free) q.set("gluten_free", "true");
    if (f.reco_mode) q.set("reco_mode", f.reco_mode);
    try {
      const data = await api(`/api/recommend?${q}`);
      store.reco = { filter: data.filter, items: data.items, page: 0 }; // new filter -> back to page one
      showScreen("reco");
    } catch (e) { toast(t("err_network")); }
  }

  const SUGAR_STOPS = {
    "Extra Sugar": { path: "M22 76 Q55 56 88 76 L83 128 Q82 131 76 131 L34 131 Q28 131 27 128 Z" },
    Normal:        { path: "M24 94 Q55 76 86 94 L83 128 Q82 131 76 131 L34 131 Q28 131 27 128 Z" },
    "Less Sugar":  { path: "M27 112 Q55 96 83 112 L81 128 Q80 131 76 131 L34 131 Q30 131 29 128 Z" },
    "Zero Sugar":  { path: "M30 130 Q55 130 80 130 L80 131 L30 131 Z" },
  };

  function renderDetail() {
    const o = store.state && store.state.order;
    if (!o || !o.family) { showScreen("menu"); return; }
    const iced = o.temperature === "Iced";
    const qty = o.quantity || 1;
    $("#detailCup").innerHTML = cupSvg(o.colour, iced);
    $("#detailName").textContent = `${qty} × ${o.name || o.family_name}`;
    const item = currentItemCard();
    $("#detailDesc").textContent = item ? desc(item) : "";
    $("#detailPrice").textContent = o.unit_price != null ? `RM ${rm(o.total_price)}` : t("choose_temp_first");

    const nutParts = [];
    if (o.calories != null) nutParts.push(t("kcal", { v: Math.round(o.calories) }));
    if (o.sugars_g != null) nutParts.push(t("sugar_g", { v: o.sugars_g }));
    const nutHeaderText = nutParts.join(" · ");
    const nutPill = $("#nutritionSummary");
    if (nutPill) { nutPill.textContent = nutHeaderText; nutPill.hidden = !nutHeaderText; }

    const summaryFacts = [...nutParts];
    if (o.caffeine_mg != null) summaryFacts.push(t("caffeine_mg", { v: Math.round(o.caffeine_mg) }));
    $("#detailFacts").textContent = summaryFacts.join(" · ") || "—";

    const opts = o.options || { temperature: [], milk_type: [], sweetness_level: [] };
    let anyDisabled = false;
    $$("#screen-detail [data-slot]").forEach((group) => {
      const slot = group.dataset.slot;
      const when = group.dataset.when;
      if (when && group.closest(".slider-block")) group.closest(".slider-block").hidden = o.temperature !== when;
      $$("button", group).forEach((b) => {
        const v = b.dataset.value;
        const available = opts[slot] ? opts[slot].includes(v) : true;
        if (!available) anyDisabled = true;
        b.setAttribute("aria-disabled", available ? "false" : "true");
        b.title = available ? "" : t("opt_unavailable");
        b.classList.toggle("is-on", o[slot] === v);
      });
    });

    // Sugar visual glass
    const sugarInfo = SUGAR_STOPS[o.sweetness_level] || SUGAR_STOPS.Normal;
    $("#sugarValueBadge").textContent = slotLabel(o.sweetness_level) || "—";
    $("#sugarFillPath").setAttribute("d", sugarInfo.path);

    // Ice / Warmth & Milk visual glass
    $("#iceMilkTitle").textContent = iced ? t("opt_ice_milk") : t("opt_warmth_milk");
    $("#svgHotSteam").setAttribute("opacity", iced ? "0" : "1");
    if (iced) {
      const iceCount = o.ice_level === "Normal Ice" ? 3 : o.ice_level === "Less Ice" ? 1 : 0;
      $("#svgIceCube1").setAttribute("opacity", iceCount >= 1 ? "1" : "0");
      $("#svgIceCube2").setAttribute("opacity", iceCount >= 2 ? "1" : "0");
      $("#svgIceCube3").setAttribute("opacity", iceCount >= 3 ? "1" : "0");
    } else {
      $("#svgIceCube1").setAttribute("opacity", "0");
      $("#svgIceCube2").setAttribute("opacity", "0");
      $("#svgIceCube3").setAttribute("opacity", "0");
    }

    const milkLayer = $("#svgMilkLayer");
    if (o.milk_type === "None") {
      milkLayer.setAttribute("opacity", "0");
    } else if (o.milk_type === "Condensed Milk") {
      milkLayer.setAttribute("opacity", "0.95");
      milkLayer.setAttribute("fill", "var(--milk-cond)");
    } else {
      milkLayer.setAttribute("opacity", "0.95");
      milkLayer.setAttribute("fill", "var(--milk-evap)");
    }

    const firstBadge = iced ? slotLabel(o.ice_level || "Normal Ice") : slotLabel(o.temp_detail || "Hot");
    const secondBadge = slotLabel(o.milk_type);
    $("#iceMilkBadge").textContent = [firstBadge, secondBadge].filter(Boolean).join(" · ");

    // Bottom drink summary rows
    $("#summaryTempVal").textContent = slotLabel(o.temperature) || "—";
    $("#summarySugarVal").textContent = slotLabel(o.sweetness_level) || "—";
    $("#summaryIceLbl").textContent = iced ? t("ice_lbl") : t("serving_lbl");
    $("#summaryIceVal").textContent = iced ? (slotLabel(o.ice_level || "Normal Ice")) : (slotLabel(o.temp_detail || "Hot"));
    $("#summaryMilkVal").textContent = slotLabel(o.milk_type) || "—";

    const optNote = $("#optNote");
    optNote.textContent = anyDisabled ? t("opt_unavailable") : "";
    optNote.hidden = !anyDisabled;
    $("#qtyValue").textContent = qty;
    $("#qtyMinus").disabled = qty <= 1;
    $("#qtyPlus").disabled = qty >= ((store.config && store.config.max_cups) || 3);
    $("#detailReview").disabled = !o.item_id;
    const revLbl = $("#detailReviewLabel");
    if (revLbl) revLbl.textContent = o.unit_price != null ? `${t("review_order")} · RM ${rm(o.total_price)}` : t("review_order");
  }

  function currentItemCard() {
    const o = store.state && store.state.order;
    if (!o) return null;
    const pools = [store.reco.items || [], store.menu.items || [], store.menu.allItems || []];
    for (const pool of pools) { const hit = pool.find((i) => i.id === o.item_id); if (hit) return hit; }
    return store.itemCache && store.itemCache[o.item_id];
  }

  function orderOptionsList(o) {
    const list = [];
    if (o.temperature === "Hot") list.push(slotLabel(o.temp_detail === "Warm" ? "Warm" : "Hot"));
    if (o.temperature === "Iced") { list.push(slotLabel("Iced")); if (o.ice_level) list.push(slotLabel(o.ice_level)); }
    list.push(slotLabel(o.sweetness_level), slotLabel(o.milk_type));
    return list.filter(Boolean);
  }

  function renderSummary() {
    const st = store.state;
    const o = st && st.order;
    if (!o || !o.item_id) { showScreen(o && o.family ? "detail" : "home"); return; }
    if (st.payment && st.payment.status === "paid") { showScreen("prep"); return; }
    const iced = o.temperature === "Iced";
    const qty = o.quantity || 1;
    $("#summaryCup").innerHTML = cupSvg(o.colour, iced);
    $("#summaryName").textContent = `${qty} × ${o.name}`;
    $("#summaryTemp").textContent = slotLabel(o.temperature) || "—";
    $("#summarySugar").textContent = slotLabel(o.sweetness_level) || "—";
    $("#summaryIceKey").textContent = iced ? t("ice_lbl") : t("serving_lbl");
    $("#summaryIce").textContent = iced ? slotLabel(o.ice_level || "Normal Ice") : slotLabel(o.temp_detail || "Hot");
    $("#summaryMilk").textContent = slotLabel(o.milk_type) || "—";
    const nutParts = [];
    if (o.calories != null) nutParts.push(t("kcal", { v: Math.round(o.calories) }));
    if (o.sugars_g != null) nutParts.push(t("sugar_g", { v: o.sugars_g }));
    $("#summaryNutrition").textContent = nutParts.join(" · ") || "—";
    $("#summaryTotal").textContent = `RM ${rm(o.total_price)}`;

    if (!store.pay.method) store.pay.method = "duitnow_qr";
    renderPayment();
  }

  function renderPayment() {
    const st = store.state;
    if (!st || !st.order.item_id) { showScreen("home"); return; }
    if (st.payment.status === "paid") { showScreen("prep"); return; }
    if (!store.pay.method) store.pay.method = "duitnow_qr";
    const amtEl = $("#payAmount");
    if (amtEl) amtEl.textContent = `RM ${rm(st.order.total_price)}`;
    $$(".pay-method").forEach((b) => {
      const on = b.dataset.method === store.pay.method;
      b.classList.toggle("is-on", on);
      b.setAttribute("aria-checked", on ? "true" : "false");
    });
    const panel = $("#payPanel");
    if (panel) panel.hidden = !store.pay.method;
    $("#payConfirm").disabled = !store.pay.method;
    const readyTitle = $("#payReadyTitle");
    if (readyTitle) readyTitle.textContent = t("ready_to_pay", { p: rm(st.order.total_price) });
    if (store.pay.method) {
      const isCard = store.pay.method === "card";
      $("#payQr").innerHTML = isCard
        ? cardSvg()
        : `<img src="/static/img/payment_qr.jpg" alt="Payment QR code" class="pay-qr__img" />`;
      $("#payInstruction").textContent = t(isCard ? "pay_instr_card" : "pay_instr_qr");
    } else {
      $("#payInstruction").textContent = t("pay_choose");
    }
  }

  function qrSvg(seed) {
    // Decorative demo code (not a real payment QR).
    let h = 2166136261;
    for (const ch of String(seed)) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); }
    const n = 21, cells = [];
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const finder = (x < 7 && y < 7) || (x > 13 && y < 7) || (x < 7 && y > 13);
      if (finder) {
        const lx = x > 13 ? x - 14 : x, ly = y > 13 ? y - 14 : y;
        if (lx === 0 || ly === 0 || lx === 6 || ly === 6 || (lx > 1 && lx < 5 && ly > 1 && ly < 5)) cells.push([x, y]);
        continue;
      }
      h ^= (x * 73856093) ^ (y * 19349663); h = Math.imul(h, 16777619);
      if ((h >>> 0) % 100 < 46) cells.push([x, y]);
    }
    return `<svg viewBox="-1 -1 ${n + 2} ${n + 2}"><rect x="-1" y="-1" width="${n + 2}" height="${n + 2}" fill="#fff"/>${cells.map(([x, y]) => `<rect x="${x}" y="${y}" width="1" height="1" fill="#1b1410"/>`).join("")}</svg>`;
  }
  function cardSvg() {
    return `<svg viewBox="0 0 120 80"><rect x="4" y="8" width="112" height="66" rx="10" class="card-ill"/><rect x="16" y="26" width="20" height="15" rx="3" class="card-chip"/><path d="M84 30a14 14 0 0 1 0 22M92 24a22 22 0 0 1 0 34M100 18a30 30 0 0 1 0 46" class="card-wave"/></svg>`;
  }

  function renderPrep() {
    const st = store.state;
    if (!st || st.payment.status !== "paid") { showScreen(st && st.order.item_id ? "summary" : "home"); return; }
    Prep.mount($("#prepRoot"), st, store.serverOffset, {
      onComplete: () => {
        // Completion is derived from time, so it can never be undone; mirror it locally.
        if (store.state && store.state.payment.status === "paid") { store.state.status = "COMPLETED"; saveSession(); }
        renderCartChip();
      },
      onNewOrder: startNewOrder,
    });
  }

  /** Clean customer session. `welcome: false` when the language gate opens next (the welcome
   *  message is then added only after the customer has chosen a language). */
  async function startNewOrder(opts) {
    const withWelcome = !(opts && opts.welcome === false);
    stopSpeaking();
    if (voice && voice.busy) voice.cancel();
    Prep.stop();                       // also stops any preparation sound
    resetServerSession(store.sessionId);
    store.sessionId = newId();
    store.state = null;
    store.pay.method = null;
    store.lastDebug = null;
    store.menu.group = "all";
    store.menu.temperature = "";
    store.menu.page = 0;
    store.reco = { filter: null, items: [], page: 0 };
    store.messages = [];
    voiceDraft = null;
    speechHint = null;
    const input = $("#chatInput");
    if (input) input.value = "";
    if ($("#correctionSheet") && !$("#correctionSheet").hidden) closeCorrection();
    await orderAction("new_order", {});
    renderMessages();
    if (withWelcome) addMessage("bot", null, { i18nKey: "welcome" });
    renderSuggestions();
    renderCartChip();
    renderInspector();
    showScreen("home");
  }

  function renderCartChip() {
    const st = store.state;
    const chip = $("#cartChip");
    if (!st || !st.order || !st.order.family) { chip.hidden = true; return; }
    chip.hidden = false;
    const o = st.order;
    if (st.payment.status === "paid") {
      chip.querySelector("#cartChipText").textContent = `${st.order_id} · ${st.status === "COMPLETED" ? t("prep_ready_title") : t("title_prep")}`;
    } else if (o.item_id) {
      chip.querySelector("#cartChipText").textContent = t("cart_chip", { q: o.quantity, name: o.name, t: rm(o.total_price) });
    } else {
      chip.querySelector("#cartChipText").textContent = o.family_name;
    }
  }

  // ------------------------------------------------------------------ NLP & DST inspector
  function renderInspector() {
    const panel = $("#inspectorPanel");
    if (!panel) return;
    const dbg = store.lastDebug;
    const st = store.state;
    const o = (st && st.order) || {};

    const activeAlg = activeAlgorithm();
    const algInfo = ((store.config && store.config.algorithms) || []).find((a) => a.id === activeAlg);
    $("#inspModelBadge").textContent = (dbg && dbg.ml && dbg.ml.algorithm) || (algInfo ? algInfo.name : activeAlg || "—");

    if (dbg && dbg.ml) {
      $("#inspIntentBadge").textContent = dbg.ml.intent || "idle";
      $("#inspConfBadge").textContent = dbg.ml.confidence != null ? `${(dbg.ml.confidence * 100).toFixed(1)}%` : "—";
      $("#inspCleanText").textContent = dbg.normalised_text || "—";
      const probs = dbg.ml.probabilities || {};
      const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]).slice(0, 8);
      if (entries.length) {
        $("#inspProbsContainer").hidden = false;
        $("#inspProbsList").innerHTML = entries
          .map(([k, v]) => `<span>${esc(k)}: <strong>${(v * 100).toFixed(0)}%</strong></span>`)
          .join("");
      } else {
        $("#inspProbsContainer").hidden = true;
      }
    } else {
      $("#inspIntentBadge").textContent = "idle";
      $("#inspConfBadge").textContent = "—";
      $("#inspCleanText").textContent = "—";
      $("#inspProbsContainer").hidden = true;
    }

    $("#inspDstStatus").textContent = (st && st.status) || "IDLE";
    $("#inspPendingSlot").textContent = (st && st.pending_slot) || "None";

    const qty = o.quantity || 1;
    $("#inspDrinkTitle").textContent = o.name ? `${qty} × ${o.name}` : (o.family_name || "Cart Empty");
    $("#inspTotalRm").textContent = `RM ${rm(o.total_price || 0)}`;
    if (o.calories != null || o.sugars_g != null || o.caffeine_mg != null) {
      $("#inspNutrition").textContent = `Calories: ${o.calories != null ? Math.round(o.calories) + " kcal" : "—"} | Sugar: ${o.sugars_g != null ? o.sugars_g + "g" : "—"} | Caffeine: ${o.caffeine_mg != null ? Math.round(o.caffeine_mg) + "mg" : "—"}`;
    } else {
      $("#inspNutrition").textContent = "Calories: — | Sugar: — | Caffeine: —";
    }

    $("#tblBase").textContent = o.family_name || o.family || "—";
    $("#tblTemp").textContent = o.temperature || "—";
    $("#tblSweet").textContent = o.sweetness_level || "—";
    $("#tblMilk").textContent = o.milk_type || "—";
    $("#tblModifier").textContent = o.temperature === "Iced" ? (o.ice_level || "Normal Ice") : (o.temp_detail || "Standard");
  }

  function setInspectorOpen(open) {
    store.prefs.inspectorOpen = !!open;
    savePrefs();
    const panel = $("#inspectorPanel");
    const btn = $("#inspectorToggle");
    const appEl = $(".app");
    if (panel) panel.hidden = !store.prefs.inspectorOpen;
    if (appEl) appEl.classList.toggle("has-inspector", store.prefs.inspectorOpen);
    if (btn) btn.setAttribute("aria-expanded", store.prefs.inspectorOpen ? "true" : "false");
    if (store.prefs.inspectorOpen) renderInspector();
  }

  // Called after every state update from the server.
  function afterStateChange() {
    const st = store.state;
    renderCartChip();
    renderInspector();
    if (!st) return;
    if (store.screen === "payment" && st.status !== "AWAITING_PAYMENT" && st.payment.status !== "paid") showScreen(st.order.item_id ? "summary" : "home");
    else if (["detail", "summary", "payment", "prep"].includes(store.screen)) renderScreen(store.screen);
  }

  // ------------------------------------------------------------------ UI actions from the chatbot
  async function applyUiAction(action) {
    if (!action) { afterStateChange(); return; }
    switch (action.type) {
      case "show_menu":
        store.menu.group = action.group || "all";
        store.menu.temperature = action.temperature || "";
        store.menu.page = 0;
        await loadMenu();
        showScreen("menu");
        break;
      case "show_recommendations":
        store.reco = { filter: action.filter || null, items: action.items || [], page: 0 };
        (action.items || []).forEach((it) => { store.itemCache[it.id] = it; });
        showScreen("reco");
        break;
      case "show_detail": showScreen("detail"); break;
      case "show_summary": showScreen("summary"); break;
      case "show_payment":
        if (action.method) store.pay.method = action.method;
        else if (!store.pay.method) store.pay.method = null;
        showScreen("payment");
        break;
      case "show_preparation":
        if (assistantMochi) { assistantMochi.react("excited", 1600); assistantMochi.bounce(); }
        showScreen("prep");
        break;
      case "show_home": showScreen("home"); break;
      default: afterStateChange();
    }
    renderCartChip();
  }

  // ------------------------------------------------------------------ chat
  function addMessage(role, text, meta) {
    const msg = { id: newId(), role, text, ts: Date.now(), meta: meta || null };
    store.messages.push(msg);
    if (store.messages.length > 120) store.messages.splice(0, store.messages.length - 120);
    appendMessageEl(msg);
    saveSession();
    return msg;
  }

  function messageText(msg) {
    if (msg.text && typeof msg.text === "object") return msg.text[i18n.lang] || msg.text.en || "";
    if (msg.meta && msg.meta.i18nKey) return t(msg.meta.i18nKey);
    return msg.text || "";
  }

  function messageEl(msg) {
    const el = document.createElement("div");
    el.className = `msg msg--${msg.role}`;
    el.dataset.id = msg.id;
    const time = new Date(msg.ts).toLocaleTimeString(i18n.lang === "zh" ? "zh-CN" : i18n.lang === "ms" ? "ms-MY" : "en-MY", { hour: "2-digit", minute: "2-digit" });
    const correct = msg.role === "bot" && msg.meta && msg.meta.correctable
      ? `<button type="button" class="msg__correct" data-correct="${esc(msg.id)}">${esc(t("correct_me"))}</button>` : "";
    el.innerHTML = `<div class="bubble"><p>${esc(messageText(msg))}</p><div class="msg__meta">${correct}<time>${esc(time)}</time></div></div>`;
    return el;
  }

  function appendMessageEl(msg) {
    const stream = $("#chatStream");
    stream.appendChild(messageEl(msg));
    stream.scrollTop = stream.scrollHeight;
  }

  function renderMessages() {
    const stream = $("#chatStream");
    stream.innerHTML = "";
    store.messages.forEach((m) => stream.appendChild(messageEl(m)));
    stream.scrollTop = stream.scrollHeight;
  }

  function showTyping(on) {
    let el = $("#typing");
    if (on && !el) {
      el = document.createElement("div");
      el.id = "typing"; el.className = "msg msg--bot";
      el.innerHTML = `<div class="bubble bubble--typing"><span></span><span></span><span></span></div>`;
      $("#chatStream").appendChild(el);
      $("#chatStream").scrollTop = $("#chatStream").scrollHeight;
    } else if (!on && el) el.remove();
  }

  async function sendMessage(text, origin) {
    const message = (text || "").trim();
    if (!message || store.busy) return;
    store.busy = true;
    $("#sendBtn").disabled = true;
    const userMsg = addMessage("user", message, { origin: origin || "typed" });
    showTyping(true);
    if (assistantMochi) assistantMochi.setActivity("processing");
    try {
      // `message` is the customer's raw input and is what the chat bubble shows. ui_lang only selects the
      // reply language; input_mode lets the server apply speech phonetic fixes to an internal NLP copy.
      const data = await post("/api/chat?debug=true", {
        message, session_id: store.sessionId, state: store.state, ui_lang: i18n.lang, algorithm: store.prefs.algorithm,
        input_mode: origin === "voice" ? "voice" : "typed",
      });
      showTyping(false);
      absorbState(data);
      store.lastDebug = data.debug || null;
      // Remember which language the customer actually typed (unmixed), for "Auto" speech input.
      // Never update from suggestion chips, voice transcripts, or mixed Rojak messages.
      const detected = data.input && data.input.detected_language;
      const spoken = detected && detected.primary;
      if ((origin || "typed") === "typed" && detected && !detected.mixed && ["en", "ms", "zh"].includes(spoken)) {
        speechHint = spoken;
      }
      const correctable = !["learn_alias"].includes(data.intent);
      addMessage("bot", data.reply, { intent: data.intent, utterance: message, userMsgId: userMsg.id, correctable, algorithm: data.algorithm });
      if (assistantMochi) { assistantMochi.setActivity("idle"); assistantMochi.react("approve", 900); }
      await applyUiAction(data.ui_action);
      renderInspector();
      speak(data.reply);
    } catch (err) {
      showTyping(false);
      if (assistantMochi) { assistantMochi.setActivity("idle"); assistantMochi.react("confused", 1300); }
      addMessage("bot", null, { i18nKey: "err_network" });
    } finally {
      store.busy = false;
      $("#sendBtn").disabled = false;
    }
  }

  function renderSuggestions() {
    $("#chatSuggest").innerHTML = ["sug_1", "sug_2", "sug_3", "sug_4"]
      .map((k) => `<button type="button" class="chip chip--sug" data-suggest="${k}">${esc(t(k))}</button>`).join("");
  }

  // ------------------------------------------------------------------ text-to-speech
  let ttsAudio = null;
  function stopSpeaking() {
    if (ttsAudio) { ttsAudio.pause(); ttsAudio = null; }
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    if (assistantMochi && (!voice || !voice.busy)) assistantMochi.setActivity("idle");
  }
  async function speak(reply) {
    const after = () => {
      if (assistantMochi && (!voice || !voice.busy)) assistantMochi.setActivity("idle");
      if (store.prefs.autoListen && voice && !voice.busy) setTimeout(() => voice.start(), 350);
    };
    if (!store.prefs.voiceReplies) { after(); return; }
    const text = reply && (reply[i18n.lang] || reply.en);
    if (!text) { after(); return; }
    stopSpeaking();
    try {
      const res = await fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, lang: i18n.lang }) });
      if (res.ok) {
        const url = URL.createObjectURL(await res.blob());
        ttsAudio = new Audio(url);
        ttsAudio.onplay = () => { if (assistantMochi) assistantMochi.setActivity("speaking"); };
        ttsAudio.onended = () => { URL.revokeObjectURL(url); ttsAudio = null; after(); };
        ttsAudio.onerror = () => { URL.revokeObjectURL(url); ttsAudio = null; after(); };
        await ttsAudio.play();
        return;
      }
    } catch (e) { /* fall back to the browser voice */ }
    if (window.speechSynthesis) {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = { en: "en-GB", ms: "ms-MY", zh: "zh-CN" }[i18n.lang];
      u.onstart = () => { if (assistantMochi) assistantMochi.setActivity("speaking"); };
      u.onboundary = () => { if (assistantMochi) assistantMochi.pulseMouth(1); };
      u.onend = after;
      u.onerror = after;
      window.speechSynthesis.speak(u);
    } else after();
  }

  // ------------------------------------------------------------------ voice input
  let voice = null;
  let voiceDraft = null;   // a transcript placed in the input box for the customer to check before sending
  let speechHint = null;   // main language ("en" | "ms" | "zh") of the customer's latest message, from the NLP
  const LOCALE_FOR = { en: "en-MY", ms: "ms-MY", zh: "zh-CN" };
  /** Browser-engine locale. "auto": the language the customer last used, otherwise the screen language. */
  function speechLocale() {
    const choice = store.prefs.speechInput || "auto";
    if (choice !== "auto") return choice;
    return LOCALE_FOR[speechHint] || LOCALE_FOR[i18n.lang] || "en-MY";
  }
  let assistantMochi = null;
  let assistantLastPointer = 0;
  let assistantPointerInside = false;
  function availableSttEngines() {
    const server = (store.config && store.config.stt_engines) || [];
    const list = [];
    if (window.VoiceRecorder.browserSupported()) list.push("browser");
    server.filter((e) => e.server && e.available).forEach((e) => { if (window.VoiceRecorder.mediaSupported()) list.push(e.id); });
    return list;
  }
  function currentEngine() {
    const list = availableSttEngines();
    if (store.prefs.stt && list.includes(store.prefs.stt)) return store.prefs.stt;
    return list.includes("whisper_multitrack") ? "whisper_multitrack" : list[0] || null;
  }

  function onVoiceState(state, info) {
    const bar = $("#recBar"), row = $("#composerRow"), status = $("#recStatus"), mic = $("#micBtn");
    const active = state === "requesting" || state === "recording" || state === "processing";
    bar.hidden = !active;
    row.classList.toggle("is-recording", active);
    mic.classList.toggle("is-live", state === "recording");
    bar.dataset.state = state;
    if (state === "requesting") status.textContent = t("rec_requesting");
    if (state === "recording") {
      status.textContent = currentEngine() === "browser"
        ? t("rec_listening_in", { l: t(`speech_locale_${speechLocale().replace("-", "_")}`) })
        : t("rec_listening");
    }
    if (state === "processing") status.textContent = t("rec_processing");
    $("#recStop").disabled = state === "processing";
    if (info && info.elapsed != null) {
      const s = Math.floor(info.elapsed / 1000);
      $("#recTimer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    }
    if (state === "error") {
      const code = info && info.code ? info.code : "err_transcribe";
      toast(t(code));
      if (code !== "err_no_speech") addMessage("bot", null, { i18nKey: code });
    }
    if (state === "requesting") { $("#recTimer").textContent = "0:00"; stopSpeaking(); }
    if (assistantMochi) {
      if (state === "requesting" || state === "recording") assistantMochi.setActivity("listening");
      else if (state === "processing") assistantMochi.setActivity("processing");
      else if (state === "done") { assistantMochi.setActivity("idle"); assistantMochi.react("happy", 900); }
      else if (state === "error") { assistantMochi.setActivity("idle"); assistantMochi.react("confused", 1300); }
      else assistantMochi.setActivity("idle");
    }
  }

  // ------------------------------------------------------------------ settings drawer
  function syncDrawerHead() {
    const drawer = $("#settingsDrawer");
    if (!drawer || !drawer.classList.contains("is-open")) return;
    const head = drawer.querySelector(".drawer__head");
    if (!head) return;
    const gateOpen = $("#langGate") && !$("#langGate").hidden;
    const activeBtn = (gateOpen && $("#mochiSettingsBtn")) ? $("#mochiSettingsBtn") : $("#settingsBtn");
    const btnRight = activeBtn ? activeBtn.getBoundingClientRect().right : 0;
    if (btnRight < 210) {
      drawer.style.zIndex = "";
      head.style.paddingLeft = `${Math.max(96, Math.ceil(btnRight + 16))}px`;
    } else {
      drawer.style.zIndex = gateOpen ? "65" : "46";
      head.style.paddingLeft = "22px";
    }
  }

  function openDrawer(open) {
    const drawer = $("#settingsDrawer");
    drawer.classList.toggle("is-open", open);
    drawer.setAttribute("aria-hidden", open ? "false" : "true");
    $("#drawerBackdrop").hidden = !open;
    $("#settingsBtn").setAttribute("aria-expanded", open ? "true" : "false");
    if ($("#mochiSettingsBtn")) $("#mochiSettingsBtn").setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      syncDrawerHead();
      renderSettings();
    }
  }

  function renderSettings() {
    $$("#setLang button").forEach((b) => b.classList.toggle("is-on", b.dataset.lang === i18n.lang));
    $$("#setTheme button").forEach((b) => b.classList.toggle("is-on", b.dataset.themeChoice === store.prefs.theme));
    $("#setVoiceReplies").checked = !!store.prefs.voiceReplies;
    $("#setAutoListen").checked = !!store.prefs.autoListen;

    // Speech engines: only those that actually work here.
    const engines = availableSttEngines();
    const eng = currentEngine();
    $("#setStt").innerHTML = engines.map((id) => `
      <label class="radio"><input type="radio" name="stt" value="${id}" ${id === eng ? "checked" : ""} />
        <span><strong>${esc(t(`stt_${id}`))}</strong><small>${esc(t(`stt_${id}_desc`))}</small></span></label>`).join("");
    const notes = [];
    const server = (store.config && store.config.stt_engines) || [];
    if (!server.some((e) => e.server && e.available)) notes.push(t("stt_none_server"));
    if (!window.VoiceRecorder.browserSupported()) notes.push(t("stt_none_browser"));
    if (!engines.length) notes.push(t("err_no_engine"));
    $("#sttNote").textContent = notes.join(" ");
    $("#micBtn").disabled = !engines.length;

    // Speech input language (browser engine only; Whisper detects the spoken language itself).
    const localeBox = $("#speechLocaleSetting");
    if (localeBox) {
      localeBox.hidden = eng !== "browser";
      $$("#setSpeechLocale button").forEach((b) => b.classList.toggle("is-on", b.dataset.locale === (store.prefs.speechInput || "auto")));
    }

    // Algorithms: only models that loaded on the server.
    const algos = ((store.config && store.config.algorithms) || []).filter((a) => a.available);
    const active = activeAlgorithm();
    $("#setAlgo").innerHTML = algos.length ? algos.map((a) => `
      <label class="radio"><input type="radio" name="algo" value="${a.id}" ${a.id === active ? "checked" : ""} />
        <span><strong>${esc(a.name)}${a.id === store.config.default_algorithm ? ` <em>(${esc(t("algo_default"))})</em>` : ""}</strong>
        <small>${esc(t(`algo_${a.id}_desc`))}${a.provenance_status === "verified" && a.test_macro_f1 != null ? ` · test macro-F1 ${a.test_macro_f1.toFixed(3)}` : ""}</small></span></label>`).join("")
      : `<p class="setting__note">${esc(t("algo_none"))}</p>`;
    const activeInfo = algos.find((a) => a.id === active);
    $("#activeAlgoName").textContent = activeInfo ? activeInfo.name : "—";
    const unverified = algos.some((a) => a.provenance_status !== "verified");
    $("#algoProvenance").hidden = !unverified;
    $("#algoProvenance").textContent = unverified ? t("algo_dev_model") : "";
  }

  function activeAlgorithm() {
    const algos = ((store.config && store.config.algorithms) || []).filter((a) => a.available).map((a) => a.id);
    if (store.prefs.algorithm && algos.includes(store.prefs.algorithm)) return store.prefs.algorithm;
    return (store.config && store.config.default_algorithm) || algos[0] || null;
  }

  // ------------------------------------------------------------------ correction sheet
  const CORRECTION_INTENTS = ["order_drink", "modify_order", "price_query", "recommend", "health_query", "navigate_menu",
    "review_order", "navigate_payment", "payment_query", "order_confirm", "cancel_order", "navigate_home", "greet", "thanks",
    "out_of_scope", "other"];
  let correcting = null;

  function openCorrection(botMsgId) {
    const msg = store.messages.find((m) => m.id === botMsgId);
    if (!msg || !msg.meta) return;
    correcting = msg;
    $("#corrUtterance").textContent = msg.meta.utterance;
    $("#corrIntent").innerHTML = CORRECTION_INTENTS.map((k) => `<option value="${k}" ${k === msg.meta.intent ? "selected" : ""}>${esc(t(`int_${k}`))}</option>`).join("");
    const fams = (store.menu.allItems || []).map((i) => [i.family, i.family_name]);
    $("#corrDrink").innerHTML = `<option value="">${esc(t("none_option"))}</option>` + fams.map(([k, n]) => `<option value="${esc(k)}">${esc(n)}</option>`).join("");
    $("#corrConsent").checked = false;
    $("#corrSubmit").disabled = true;
    $("#correctionSheet").hidden = false; $("#sheetBackdrop").hidden = false;
  }
  function closeCorrection() { $("#correctionSheet").hidden = true; $("#sheetBackdrop").hidden = true; correcting = null; }

  async function submitCorrection() {
    if (!correcting || !$("#corrConsent").checked) return;
    const drink = $("#corrDrink").value;
    try {
      await post("/api/corrections", {
        utterance: correcting.meta.utterance, predicted_intent: correcting.meta.intent,
        corrected_intent: $("#corrIntent").value, corrected_slots: drink ? { family: drink } : {},
        algorithm: correcting.meta.algorithm, ui_lang: i18n.lang, consent: true,
      });
      toast(t("corr_thanks"));
    } catch (e) { toast(t("corr_failed")); }
    closeCorrection();
  }

  // ------------------------------------------------------------------ events
  function bindEvents() {
    // Language gate (Mochi welcome + head-to-assistant flight + fallback)
    const mapMochiLang = (code) => (code === "bm" ? "ms" : code);
    let flightToken = 0;
    let activeFlyEl = null;

    function cancelWelcomeFlight() {
      flightToken += 1;
      if (activeFlyEl) { activeFlyEl.remove(); activeFlyEl = null; }
      const headEl = $("#mochi-head");
      if (headEl) headEl.style.opacity = "";
      const targetEl = $("#assistantAvatar");
      if (targetEl) { targetEl.style.opacity = ""; targetEl.classList.remove("is-landing-pop"); }
      const gate = $("#langGate");
      if (gate) gate.classList.remove("is-leaving");
    }

    function openLanguageGate() {
      cancelWelcomeFlight();
      store.prefs.lang = null;
      store.prefs.speechInput = "auto";
      savePrefs();
      if (assistantMochi && assistantMochi.setPaused) assistantMochi.setPaused(true);
      const gate = $("#langGate");
      if (!gate) return;
      gate.hidden = false;
      if (window.MochiWelcome && window.MochiWelcome.activate) window.MochiWelcome.activate();
    }

    function completeWelcomeGate() {
      const gate = $("#langGate");
      if (gate) { gate.hidden = true; gate.classList.remove("is-leaving"); }
      if (window.MochiWelcome && window.MochiWelcome.deactivate) window.MochiWelcome.deactivate();
      if (assistantMochi) {
        if (assistantMochi.setPaused) assistantMochi.setPaused(false);
        assistantMochi.react("happy", 1000);
        assistantMochi.bounce();
      }
      if (!store.messages.length) addMessage("bot", null, { i18nKey: "welcome" });
      $("#chatInput").focus();
    }

    function flyMochiHeadToAssistant() {
      const gate = $("#langGate");
      if (!gate || gate.hidden) return;
      const headEl = $("#mochi-head");
      const targetEl = $("#assistantAvatar");
      const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const headRect = headEl ? headEl.getBoundingClientRect() : null;
      const targetRect = targetEl ? targetEl.getBoundingClientRect() : null;

      if (reduced || !headRect || !targetRect || headRect.width < 10 || targetRect.width < 10 || !window.MOCHI_HEAD_SVG) {
        completeWelcomeGate();
        return;
      }

      const token = ++flightToken;
      const startSize = Math.max(headRect.width, headRect.height);
      const startCx = headRect.left + headRect.width / 2;
      const startCy = headRect.top + headRect.height / 2;
      const targetCx = targetRect.left + targetRect.width / 2;
      const targetCy = targetRect.top + targetRect.height / 2;
      const dx = targetCx - startCx;
      const dy = targetCy - startCy;
      const scale = Math.max(0.12, (targetRect.width - 6) / startSize);

      headEl.style.opacity = "0";
      targetEl.style.opacity = "0";

      const fly = document.createElement("div");
      fly.className = "mochi-fly-head";
      fly.style.left = `${startCx - startSize / 2}px`;
      fly.style.top = `${startCy - startSize / 2}px`;
      fly.style.width = `${startSize}px`;
      fly.style.height = `${startSize}px`;
      fly.innerHTML = window.MOCHI_HEAD_SVG;
      document.body.appendChild(fly);
      activeFlyEl = fly;

      requestAnimationFrame(() => {
        if (token !== flightToken) return;
        gate.classList.add("is-leaving");
        fly.classList.add("is-landing");
        fly.style.transform = `translate3d(${dx}px, ${dy}px, 0) scale(${scale})`;
      });

      setTimeout(() => {
        if (token !== flightToken) return;
        if (activeFlyEl) { activeFlyEl.remove(); activeFlyEl = null; }
        headEl.style.opacity = "";
        targetEl.style.opacity = "";
        targetEl.classList.remove("is-landing-pop");
        void targetEl.offsetWidth;
        targetEl.classList.add("is-landing-pop");
        completeWelcomeGate();
      }, 680);
    }

    window.addEventListener("chatcoffee:language-selected", (e) => {
      const lang = mapMochiLang(e.detail && e.detail.lang);
      if (lang) setLang(lang);
    });
    window.addEventListener("chatcoffee:welcome-finished", () => {
      flyMochiHeadToAssistant();
    });
    $$("[data-pick-lang]").forEach((b) => b.addEventListener("click", () => {
      setLang(b.dataset.pickLang);
      $("#langGate").hidden = true;
      if (!store.messages.length) addMessage("bot", null, { i18nKey: "welcome" });
      $("#chatInput").focus();
    }));

    // Settings drawer: icon toggles, close button, backdrop, Escape
    $("#settingsBtn").addEventListener("click", () => openDrawer(!$("#settingsDrawer").classList.contains("is-open")));
    if ($("#mochiSettingsBtn")) $("#mochiSettingsBtn").addEventListener("click", () => openDrawer(!$("#settingsDrawer").classList.contains("is-open")));
    if ($("#mochiThemeBtn")) $("#mochiThemeBtn").addEventListener("click", () => setTheme(store.prefs.theme === "dark" ? "light" : "dark"));
    $("#settingsClose").addEventListener("click", () => openDrawer(false));
    $("#drawerBackdrop").addEventListener("click", () => openDrawer(false));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { openDrawer(false); closeCorrection(); return; }
      if (e.code !== "Backquote" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      const active = document.activeElement;
      if (active && active.id !== "chatInput" && (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.tagName === "SELECT" || active.isContentEditable)) return;
      if ($("#settingsDrawer").classList.contains("is-open") || !$("#correctionSheet").hidden) return;
      e.preventDefault();
      if (!$("#langGate").hidden) {
        if (window.MochiWelcome && window.MochiWelcome.toggleMic) window.MochiWelcome.toggleMic();
      } else if (voice) {
        if (voice.busy) voice.stop();
        else voice.start();
      }
    });
    $$("#setLang button").forEach((b) => b.addEventListener("click", () => setLang(b.dataset.lang)));
    $$("#setTheme button").forEach((b) => b.addEventListener("click", () => setTheme(b.dataset.themeChoice)));
    $("#themeToggle").addEventListener("click", () => setTheme(store.prefs.theme === "dark" ? "light" : "dark"));
    $("#inspectorToggle").addEventListener("click", () => setInspectorOpen(!store.prefs.inspectorOpen));
    $("#inspectorResetBtn").addEventListener("click", async () => {
      store.lastDebug = null;
      await startNewOrder();
      renderInspector();
    });
    $("#kioskBackBtn").addEventListener("click", async () => {
      if (store.screen === "menu" || store.screen === "reco") showScreen("home");
      else if (store.screen === "detail") { await loadMenu(); showScreen("menu"); }
      else if (store.screen === "summary" || store.screen === "payment") {
        if (store.state && store.state.status === "AWAITING_PAYMENT") await orderAction("back_to_order", {});
        showScreen("detail");
      }
    });
    $("#setStt").addEventListener("change", (e) => {
      if (e.target.name === "stt") { if (voice && voice.busy) voice.cancel(); store.prefs.stt = e.target.value; savePrefs(); renderSettings(); }
    });
    $$("#setSpeechLocale button").forEach((b) => b.addEventListener("click", () => {
      if (voice && voice.busy) voice.cancel();
      store.prefs.speechInput = b.dataset.locale; savePrefs(); renderSettings();
    }));
    $("#setAlgo").addEventListener("change", (e) => {
      if (e.target.name !== "algo") return;
      store.prefs.algorithm = e.target.value; savePrefs(); renderSettings();
      const info = store.config.algorithms.find((a) => a.id === e.target.value);
      toast(t("algo_switched", { name: info ? info.name : e.target.value }));
    });
    $("#setVoiceReplies").addEventListener("change", (e) => { store.prefs.voiceReplies = e.target.checked; savePrefs(); if (!e.target.checked) stopSpeaking(); });
    $("#setAutoListen").addEventListener("change", (e) => { store.prefs.autoListen = e.target.checked; savePrefs(); });

    // Navigation
    $("#brandHome").addEventListener("click", async () => {
      store.prefs.speechInput = "auto";
      savePrefs();
      openLanguageGate();                  // gate first, so no chat welcome appears before a language is chosen
      await startNewOrder({ welcome: false });
    });
    $("#cartChip").addEventListener("click", () => {
      const st = store.state;
      if (st.payment.status === "paid") showScreen("prep");
      else if (st.status === "AWAITING_PAYMENT") showScreen("payment");
      else showScreen(st.order.item_id ? "summary" : "detail");
    });
    $$("[data-open-menu]").forEach((b) => b.addEventListener("click", async () => {
      store.menu.temperature = b.dataset.openMenu; store.menu.group = "all"; store.menu.page = 0;
      await loadMenu(); showScreen("menu");
    }));
    $$("[data-budget]").forEach((b) => b.addEventListener("click", () => { store.reco.filter = { group: "all" }; applyBudget(b.dataset.budget); }));
    $("#tileAsk").addEventListener("click", () => $("#chatInput").focus());

    $$("#menuGroups button").forEach((b) => b.addEventListener("click", async () => {
      store.menu.group = b.dataset.group; store.menu.page = 0; await loadMenu(); renderMenu(); saveSession();
    }));
    $$("#menuTemps button").forEach((b) => b.addEventListener("click", async () => {
      store.menu.temperature = store.menu.temperature === b.dataset.temp ? "" : b.dataset.temp;
      store.menu.page = 0; await loadMenu(); renderMenu(); saveSession();
    }));
    $("#menuPrev").addEventListener("click", () => { store.menu.page = Math.max(0, store.menu.page - 1); renderMenu(); saveSession(); });
    $("#menuNext").addEventListener("click", () => { store.menu.page += 1; renderMenu(); saveSession(); });
    $("#recoPrev").addEventListener("click", () => { store.reco.page = Math.max(0, store.reco.page - 1); renderReco(); saveSession(); });
    $("#recoNext").addEventListener("click", () => { store.reco.page += 1; renderReco(); saveSession(); });
    $$("[data-reco-budget]").forEach((b) => b.addEventListener("click", () => applyBudget(b.dataset.recoBudget)));

    // Select a product (menu card = family, recommendation card = exact item)
    document.addEventListener("click", async (e) => {
      const sel = e.target.closest("[data-select-item]");
      if (sel) {
        if (store.state && store.state.payment.status === "paid" && store.state.status !== "COMPLETED") { showScreen("prep"); return; }
        if (store.state && store.state.status === "COMPLETED") await orderAction("new_order", {});
        const inMenu = !!sel.closest("#menuGrid");
        if (inMenu) await orderAction("select_family", { family: sel.dataset.family, temperature: store.menu.temperature || null });
        else await orderAction("select_item", { item_id: sel.dataset.selectItem });
        showScreen("detail");
        return;
      }
      const corr = e.target.closest("[data-correct]");
      if (corr) { openCorrection(corr.dataset.correct); return; }
      const sug = e.target.closest("[data-suggest]");
      if (sug) { Prep.unlockAudio(); sendMessage(t(sug.dataset.suggest), "suggestion"); }
    });

    // Customisation
    $$("#screen-detail [data-slot] button").forEach((b) => b.addEventListener("click", () => {
      if (b.getAttribute("aria-disabled") === "true") {
        toast(t("opt_unavailable"));
        return;
      }
      orderAction("set", { slot: b.closest("[data-slot]").dataset.slot, value: b.dataset.value });
    }));
    $("#qtyMinus").addEventListener("click", () => orderAction("set_quantity", { quantity: store.state.order.quantity - 1 }));
    $("#qtyPlus").addEventListener("click", () => orderAction("set_quantity", { quantity: store.state.order.quantity + 1 }));
    $("#detailBack").addEventListener("click", async () => { await loadMenu(); showScreen("menu"); });
    $("#detailReview").addEventListener("click", () => showScreen("summary"));
    $("#summaryEdit").addEventListener("click", async () => {
      if (store.state && store.state.status === "AWAITING_PAYMENT") await orderAction("back_to_order", {});
      showScreen("detail");
    });
    $("#summaryCancel").addEventListener("click", async () => { await orderAction("clear", {}); toast(t("confirm_cancel_toast")); showScreen("home"); });
    $("#summaryPay").addEventListener("click", async () => { await orderAction("checkout", {}); showScreen("summary"); });

    // Payment (simulated confirmation event starts the preparation)
    $$(".pay-method").forEach((b) => b.addEventListener("click", () => { store.pay.method = b.dataset.method; renderPayment(); }));
    $("#payBack").addEventListener("click", async () => {
      if (store.state && store.state.status === "AWAITING_PAYMENT") await orderAction("back_to_order", {});
      showScreen("detail");
    });
    $("#payConfirm").addEventListener("click", async () => {
      if (!store.pay.method) return;
      Prep.unlockAudio();   // this click is the user gesture that allows the preparation sounds
      $("#payConfirm").disabled = true;
      if (store.state && store.state.status !== "AWAITING_PAYMENT") {
        await orderAction("checkout", {});
      }
      await orderAction("pay", { method: store.pay.method });
      if (store.state && store.state.payment && store.state.payment.status === "paid") {
        if (assistantMochi) { assistantMochi.react("excited", 1600); assistantMochi.bounce(); }
        showScreen("prep");
      }
      else $("#payConfirm").disabled = false;
    });

    // Chat composer
    $("#composer").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("#chatInput");
      const value = input.value;
      input.value = "";
      Prep.unlockAudio();   // user gesture: lets preparation sounds play if payment is confirmed in the chat
      // An unedited speech transcript is still speech; an edited one is the customer's own typing.
      const origin = voiceDraft && value.trim() === voiceDraft ? "voice" : "typed";
      voiceDraft = null;
      sendMessage(value, origin);
    });
    $("#micBtn").addEventListener("click", () => {
      Prep.unlockAudio();   // user gesture: lets preparation sounds play if payment is confirmed by voice
      if (voice.busy) voice.stop(); else voice.start();
    });
    $("#recStop").addEventListener("click", () => voice.stop());

    // Correction sheet
    $("#corrConsent").addEventListener("change", (e) => { $("#corrSubmit").disabled = !e.target.checked; });
    $("#corrCancel").addEventListener("click", closeCorrection);
    $("#sheetBackdrop").addEventListener("click", closeCorrection);
    $("#corrSubmit").addEventListener("click", submitCorrection);

    document.addEventListener("visibilitychange", () => { if (document.hidden && voice && voice.busy) voice.cancel(); });
    window.addEventListener("resize", syncDrawerHead);

    // Assistant Mochi pointer tracking & idle return
    window.addEventListener("pointermove", (e) => {
      if (!assistantMochi || ($("#langGate") && !$("#langGate").hidden)) return;
      assistantLastPointer = performance.now();
      assistantPointerInside = true;
      if (!assistantMochi.gazeOverride) assistantMochi.lookAt(e.clientX, e.clientY);
      assistantMochi.setBaseMood("tracking");
    }, { passive: true });
    window.addEventListener("pointerdown", (e) => {
      if (!assistantMochi || ($("#langGate") && !$("#langGate").hidden)) return;
      assistantLastPointer = performance.now();
      assistantMochi.lookAt(e.clientX, e.clientY);
    }, { passive: true });
    document.addEventListener("mouseout", (e) => {
      if (!assistantMochi || e.relatedTarget || e.toElement) return;
      assistantPointerInside = false;
      assistantMochi.lookAt(null);
      assistantMochi.setBaseMood("idle");
    });
    window.addEventListener("blur", () => {
      if (!assistantMochi) return;
      assistantPointerInside = false;
      assistantMochi.lookAt(null);
      assistantMochi.setBaseMood("idle");
    });
    setInterval(() => {
      if (!assistantMochi || ($("#langGate") && !$("#langGate").hidden)) return;
      if (assistantPointerInside && performance.now() - assistantLastPointer > 1800 && !assistantMochi.gazeOverride) {
        assistantMochi.lookAt(null);
        assistantMochi.setBaseMood("idle");
      }
    }, 250);
  }

  // ------------------------------------------------------------------ boot
  async function init() {
    const prefs = loadJSON(LS_PREFS);
    if (prefs) Object.assign(store.prefs, prefs);
    // A full page load is a NEW customer: forget the previous customer's language choice, chat,
    // order, payment, preparation and recommendations, and delete their server-side session.
    store.prefs.lang = null;
    store.prefs.speechInput = "auto";
    savePrefs();
    const previous = loadJSON(LS_SESSION);
    if (previous && previous.sessionId) resetServerSession(previous.sessionId);
    try { localStorage.removeItem(LS_SESSION); } catch (e) { /* storage blocked */ }
    store.sessionId = newId();
    store.state = null;
    store.messages = [];
    store.itemCache = {};
    saveSession();

    setTheme(store.prefs.theme);
    i18n.lang = store.prefs.lang || "en";
    i18n.applyI18n();
    setTheme(store.prefs.theme);
    setInspectorOpen(store.prefs.inspectorOpen);

    voice = new window.VoiceRecorder({
      canvas: $("#recWave"), getEngine: currentEngine,
      getSpeechLocale: speechLocale,   // chosen locale, or "auto" (customer's last language, else screen language)
      onState: onVoiceState,
      onInterim: (text) => { $("#chatInput").value = text; },
      onFinal: (text, meta) => {
        // Uncertain only when the engine itself says so: Whisper tracks disagreed with almost equal
        // scores, or the browser recogniser reported a low confidence. Then the customer checks first.
        const uncertain = !!(meta && (meta.needs_review || (meta.confidence != null && meta.confidence < 0.5)));
        if (uncertain) {
          voiceDraft = text.trim();
          $("#chatInput").value = text;
          $("#chatInput").focus();
          toast(t("voice_review"));
          return;
        }
        voiceDraft = null;
        $("#chatInput").value = "";
        sendMessage(text, "voice");
      },
    });

    const avatarEl = $("#assistantAvatar");
    if (avatarEl && window.MochiCharacter) {
      const reduceQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
      assistantMochi = new window.MochiCharacter(avatarEl, {
        headOnly: true,
        idPrefix: "ca-",
        reducedMotion: reduceQuery ? reduceQuery.matches : false,
        strength: { idleHead: 0.9, breathing: 0.7, headFollow: 1.15, bounce: 0.8 },
      });
      if (reduceQuery && reduceQuery.addEventListener) {
        reduceQuery.addEventListener("change", (e) => assistantMochi && assistantMochi.setReducedMotion(e.matches));
      }
      avatarEl.addEventListener("click", (e) => {
        if (!assistantMochi) return;
        const c = assistantMochi.faceCenter();
        assistantMochi.blink();
        assistantMochi.react("happy", 1500);
        assistantMochi.tiltImpulse(e.clientX < c.x ? -14 : 14);
        assistantMochi.bounce();
      });
    }

    bindEvents();
    renderSuggestions();

    try {
      store.config = await api("/api/config");
      const all = await api("/api/menu");
      store.menu.allItems = all.items;
      store.menu.hotItems = (await api("/api/menu?temperature=Hot")).items;
      store.menu.icedItems = (await api("/api/menu?temperature=Iced")).items;
      all.items.forEach((it) => { store.itemCache[it.id] = it; });
      await loadMenu();
      // Fresh dialogue state for the NEW session id (no previous id or state is sent).
      const fresh = await post("/api/order", { session_id: store.sessionId, state: null, action: "new_order", payload: {} });
      absorbState(fresh);
    } catch (e) { toast(t("err_network")); }

    renderSettings();
    renderMessages();
    renderCartChip();
    renderInspector();
    showScreen("home");

    // Every new customer starts at the Mochi language-selection screen. The chat welcome message is
    // added only after a language has been chosen (completeWelcomeGate).
    $("#langGate").hidden = false;
    if (assistantMochi && assistantMochi.setPaused) assistantMochi.setPaused(true);
    if (window.MochiWelcome && window.MochiWelcome.activate) window.MochiWelcome.activate();
  }

  document.addEventListener("DOMContentLoaded", init);
  window.ChatCoffee = { store, showScreen, setLang, setTheme, sendMessage, get voice() { return voice; }, get assistantMochi() { return assistantMochi; } }; // handy for testing in the console
})();
