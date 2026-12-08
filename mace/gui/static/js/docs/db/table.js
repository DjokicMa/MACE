/* The Database explorer's Materials view (DB_UX_AUDIT §3.1; spec §1.2, §8.4.7; plan B6): materials.db read
 * through read-only connections (Update from Folder… writes it through the CLI, PLAN_analysis C10),
 * paged on the server, a virtual table here. The table is one grid (one Tab
 * stop, a roving active row tracked by material_id, aria-rowcount/rowindex);
 * the KPI strip and the filters sit above it; the selected material's detail
 * is in the inspector. At most ~80 row nodes are in the page, whatever the
 * size of the database; every request is one page (≤200 rows, ≤30 KB). */
import * as profile from "../../profile.js";
const PAGE = 200, OVERSCAN = 10, MAX_PAGES = 24, DEBOUNCE = 60;
const ALL_COLS = [
  // w: the share of spare width (fr) above min px; a column the user resized keeps its px. min: a floor; a column
  // takes what its widest drawn cell and its header need (measure(), the browser's own font), so no cell is clipped.
  // drop: the default columns that give way, in this order, when the table is narrower than their widths and the
  // widest classic scrollbar (17 px): at 1280 px (explorer and inspector open) Finished, Codes and Dimensionality,
  // then Symmetry if the font needs it (the Material page and the Inspector show them; Settings › Database columns
  // names any set, shown whole). sort: the server's key
  { key: "material_id", label: "Material", w: 3, min: 80, sort: "material_id" },
  { key: "formula", label: "Formula", w: 2, min: 88, sort: "formula" },
  { key: "dimensionality", label: "Dimensionality", w: 1.4, min: 100, sort: "dimensionality", drop: 3 },
  { key: "space_group", label: "Symmetry", w: 1.6, min: 124, sort: "space_group", drop: 4 },
  { key: "codes", label: "Codes", w: 1.2, min: 132, drop: 2 },
  { key: "n_completed", label: "Runs", w: 1.4, min: 72, sort: "n_completed" },
  { key: "band_gap", label: "Band gap (eV)", w: 1.4, min: 96, num: true },
  { key: "finished_at", label: "Finished", w: 1.6, min: 116, drop: 1 },
  // optional (Settings › Database columns)
  { key: "n_calcs", label: "Calcs", w: 1, min: 50, num: true, sort: "n_calcs", optional: true },
  { key: "status", label: "Record", w: 1.4, min: 72, sort: "status", optional: true },
  { key: "updated_at", label: "Updated", w: 2, min: 124, sort: "updated_at", optional: true },
];
const OLD_DEFAULT = "material_id,formula,space_group,dimensionality,n_calcs,n_completed,status,updated_at";
const DIMS = ["CRYSTAL", "SLAB", "POLYMER", "MOLECULE"];
// the UX contract's dimensionality words (R7), the CRYSTAL keyword in the tooltip
const DIM_WORDS = { CRYSTAL: "3D (bulk)", SLAB: "2D (slab)", POLYMER: "1D (polymer)", MOLECULE: "0D (molecule)" };
const UNITS = { angstrom: "Å", "angstrom^2": "Å²", "angstrom^3": "Å³", degree: "°", degrees: "°", hartree: "Ha", ev: "eV",
  "ev/atom": "eV/atom", "1/angstrom": "Å⁻¹", gpa: "GPa" };
/** The columns a narrow window hides, said in the table's order ("3 columns hidden at this width: Dimensionality,
 * Codes, Finished"); "" when none is hidden. The Calculations view says its own the same way. */
/** A grayed control's reason as its tooltip and its accessible description, in one sentence (words rule 9): with a
 * `reason` the control's title and a hidden line after it that its aria-describedby names (a disabled control's
 * tooltip alone reaches no screen reader); with none, the line goes and `title` (its own tooltip) comes back. Each
 * line has an id of its own, so the Database view and the Inspector can show the same button at once. */
let WHY = 0;
export function grayReason(b, reason, title = "") {
  if (!b) return;
  const at = b.nextElementSibling;
  let line = b.dataset.why && at && at.id === b.dataset.why ? at : null;
  if (reason) {
    if (!line) { line = document.createElement("span"); line.id = b.dataset.why = `dbv-why-${++WHY}`; line.hidden = true; b.after(line); }
    line.textContent = reason;
    b.title = reason;
    b.setAttribute("aria-describedby", line.id);
    return;
  }
  if (line) line.remove();
  delete b.dataset.why;
  b.removeAttribute("aria-describedby");
  if (title) b.title = title; else b.removeAttribute("title");
}
/** Every grayed button under `root` whose reason is only its tooltip gets it as its description too. */
export function grayedWhy(root) {
  for (const b of root.querySelectorAll("button[disabled][title]:not([aria-describedby])")) grayReason(b, b.title);
}
export const hiddenSentence = (names) => (names.length
  ? `${names.length} column${names.length === 1 ? "" : "s"} hidden at this width: ${names.join(", ")}` : "");
const FINISHED = [["", "Finished any time"], ["7", "Finished in the last 7 days"], ["30", "Finished in the last 30 days"],
  ["365", "Finished in the last year"]];

export function createTable(host, detailHost, H) {
  const { api, q, esc, icon, toast } = H;
  // Settings' Database columns (a folder's mace-folder.toml [database] may set them), in that order
  // ``room``: the table's width (0 before it is drawn): the default columns that do not fit give way (``drop``)
  const pickCols = (room = 0) => {
    let want = H.setting ? H.setting("database.columns") : null;
    // the setting's shipped value (before the explorer's columns): the explorer's own default columns
    if (Array.isArray(want) && want.join(",") === OLD_DEFAULT) want = null;
    const picked = Array.isArray(want) ? want.map((k) => ALL_COLS.find((c) => c.key === k)).filter(Boolean) : [];
    if (picked.length) return picked;                  // a set the user names is shown whole (it may scroll sideways)
    let shown = ALL_COLS.filter((c) => !c.optional);
    for (const c of shown.filter((x) => x.drop).sort((a, b) => a.drop - b.drop)) {
      if (!room || shown.reduce((t, x) => t + colW(x), 0) + SCROLLBAR <= room) break;
      shown = shown.filter((x) => x !== c);
    }
    return shown;
  };
  const SCROLLBAR = 17;                                // the widest classic scrollbar (Windows)
  const uid = Math.random().toString(36).slice(2, 8);  // this view's own element ids
  let COLS = pickCols();
  const widths = { ...(profile.ui("dbWidths", {}) || {}) };     // column widths, in the profile
  let db = null;                     // {path, stats, props, total, sort, dir, filters, pages: Map, active (row index), selected (id)}
  let frame = 0, filterTimer = 0, gen = 0;
  const stats = { requests: 0, maxRows: 0, firstPageMs: null };

  host.innerHTML = `<div class="dbv">
    <div class="dbv-bar">
      <span class="dbv-live muted small" role="status" aria-live="polite"></span>
      <span class="dbv-bar-acts">
        <button class="tb-btn-text dbv-refresh" data-act="refresh" title="Read the database again">${icon("refresh-cw")}<span>Refresh</span></button>
        <button class="tb-btn-text dbv-build" data-act="build" title="Read a folder's outputs into this database (a backup is made first)">${icon("database")}<span>Update from Folder…</span></button>
      </span>
    </div>
    <div class="dbv-kpi" aria-label="Summary"></div>
    <div class="dbv-filters" role="search">
      <input class="dbv-q" type="search" placeholder="Filter by material or formula" aria-label="Filter by material or formula">
      <div class="dbv-dims" role="group" aria-label="Dimensionality">${DIMS.map((d) => `<button aria-pressed="false" data-dim="${d}" title="${esc(`${DIM_WORDS[d]}: ${d}`)}">${DIM_WORDS[d].replace(/ (\(.*\))$/, '<span class="dbv-dimw"> $1</span>')}</button>`).join("")}</div>
      <select class="dbv-code" aria-label="Has a calculation of code"><option value="">Any code</option></select>
      <select class="dbv-status" aria-label="Has a calculation with status"><option value="">Any status</option></select>
      <select class="dbv-type dbv-extra" aria-label="Has a calculation of type"><option value="">Any calculation</option></select>
      <select class="dbv-method dbv-extra" aria-label="Has a calculation of method"><option value="">Any method</option></select>
      <select class="dbv-finished dbv-extra" aria-label="Finished">${FINISHED.map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select>
      <select class="dbv-record dbv-extra" aria-label="Record"><option value="">Any record</option></select>
      <select class="dbv-license dbv-extra" aria-label="License" title="Commercial-safe: no run of an academic-only model; Academic: one at least"><option value="">License: Any</option><option value="commercial">Commercial-safe</option><option value="academic">Academic</option></select>
      <span class="dbv-sg dbv-extra"><span class="dbv-sgl" title="Space group (3D), layer group (2D), rod group (1D) or point group (0D)">Group</span><input type="number" min="1" max="230" placeholder="1" aria-label="Group number from"><span>–</span><input type="number" min="1" max="230" placeholder="230" aria-label="Group number to"></span>
      <select class="dbv-prop dbv-extra" aria-label="Has property"><option value="">Any property</option></select>
      <button class="tb-btn-text dbv-addexpr dbv-extra" type="button" title="A property filter in the grammar of mace database --action query --filter, e.g. gap > 3 (the Band gap column) or band_gap > 3 (the stored key)">+ Property Filter</button>
      <button class="tb-btn-text dbv-more" type="button" aria-expanded="false">More Filters ▾</button>
      <button class="tb-btn-text dbv-clear" hidden>Clear Filters</button>
    </div>
    <div class="dbv-exprs" hidden></div>
    <div class="dbv-note" hidden></div>
    <div class="dbv-table" role="grid" aria-label="Materials" tabindex="0">
      <div class="dbv-headwrap"><div class="dbv-head" role="row" aria-rowindex="1"></div></div>
      <div class="dbv-scroll"><div class="dbv-space"></div><div class="dbv-rows" role="rowgroup"></div></div>
      <div class="dbv-empty" hidden></div>
    </div></div>`;
  const $ = (s) => host.querySelector(s);
  // the status line and the view's actions stand in the explorer's top row, beside the breadcrumb (one row)
  const liveEl = $(".dbv-live"), acts = $(".dbv-bar-acts"), slot = H.topActs && H.topActs();
  if (slot) { slot.append(liveEl, acts); $(".dbv-bar").remove(); }
  const grid = $(".dbv-table"), head = $(".dbv-head"), scroller = $(".dbv-scroll"), space = $(".dbv-space"), rowsEl = $(".dbv-rows");
  const rowH = () => (document.documentElement.dataset.density === "compact" ? 24 : 28);

  /* The columns share the table's width (so 1280 px needs no sideways scroll); below the
   * sum of their minimums, or after a resize, the table scrolls sideways. */
  const need = {};          // px each column's widest drawn cell and its header need (measure); per database
  const seen = { cols: "", ids: new Set() };       // the rows measured with these columns (a scroll measures new rows)
  const minW = (c) => Math.max(c.min, need[c.key] || 0);
  function colW(c) { return widths[c.key] || minW(c); }
  function template() { return COLS.map((c) => (widths[c.key] ? `${widths[c.key]}px` : `minmax(${minW(c)}px, ${c.w}fr)`)).join(" ") + " minmax(0, 0.01fr)"; }
  /** The drawn rows' and the header's content widths per column (a Range over each cell's content, its padding
   * added, in the table's own px): a column that needs more than it had takes it (``need``, never less); true when
   * one grew, so the header and the rows are drawn again and the default columns that no longer fit give way. */
  function measure() {
    const z = window.maceZoom ? window.maceZoom.of(rowsEl) : 1, range = document.createRange();
    const sig = COLS.map((c) => c.key).join();
    if (seen.cols !== sig) { seen.cols = sig; seen.ids.clear(); }
    const drawn = [...rowsEl.querySelectorAll(".dbv-tr[data-id]")].filter((r) => !seen.ids.has(r.dataset.id));
    if (!drawn.length) return false;
    drawn.forEach((r) => seen.ids.add(r.dataset.id));
    const heads = [...head.children];
    let grew = false;
    const width = (el) => {
      if (!el) return 0;
      range.selectNodeContents(el);
      const cs = getComputedStyle(el);
      return range.getBoundingClientRect().width / z + parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
    };
    COLS.forEach((c, i) => {
      if (widths[c.key]) return;
      let w = width(heads[i] && heads[i].querySelector("button"));
      for (const r of drawn) w = Math.max(w, width(r.children[i]));
      w = Math.ceil(w) + 1;
      if (w > minW(c)) { need[c.key] = w; grew = true; }
    });
    return grew;
  }
  const tableW = () => COLS.reduce((t, c) => t + colW(c), 0);

  function renderHead() {
    COLS = pickCols(scroller.clientWidth);
    const away = ALL_COLS.filter((c) => !c.optional && c.drop && !COLS.includes(c)).map((c) => c.label);
    head.style.gridTemplateColumns = template();
    head.style.width = `max(100%, ${tableW()}px)`;
    rowsEl.style.width = `max(100%, ${tableW()}px)`;
    head.innerHTML = COLS.map((c, k) => {
      const sorted = db && db.sort === c.key;
      return `<div class="dbv-th${c.num ? " num" : ""}" role="columnheader" aria-sort="${sorted ? (db.dir === "asc" ? "ascending" : "descending") : "none"}" aria-colindex="${k + 1}">` +
        (c.sort ? `<button data-sort="${c.key}" tabindex="-1" title="${esc(c.label)}"><span class="dbv-lab">${esc(c.label)}</span>${sorted ? icon(db.dir === "asc" ? "chevron-up" : "chevron-down", "i so") : ""}</button>`
          : `<button tabindex="-1" disabled title="${esc(c.label)}: not sortable"><span class="dbv-lab">${esc(c.label)}</span></button>`) +
        `<span class="dbv-grip" data-grip="${c.key}" aria-hidden="true"></span></div>`;
    }).join("") + `<div class="dbv-th" role="presentation"></div>`;
    grayedWhy(head);
    // the default columns that gave way, named in the table's order on the count line (plain text, not a Tab stop)
    awayText = hiddenSentence(away);
    drawAway();
  }
  let awayText = "";
  function drawAway() {
    const mark = $(".dbv-away");
    if (!mark) return;
    mark.hidden = !awayText;
    mark.textContent = awayText;
    // the line keeps one row: a sentence too long for it is cut with an ellipsis, said whole in its title
    if (awayText) mark.title = `${awayText}. Settings › Database columns shows any columns you name.`; else mark.removeAttribute("title");
  }

  /** "1,234 things" with a real plural. */
  const many = (n, one, more = `${one}s`) => `${Number(n || 0).toLocaleString("en-US")} ${n === 1 ? one : more}`;
  function renderKpi() {
    const s = db.stats, nCalc = Object.values(s.calc_status || {}).reduce((t, v) => t + v, 0);
    // one line (DB-11's counts): materials, calculations by status, the property values (large JSON values too) and
    // the arrays; the per-type counts behind "By Type"; the pre-screens the totals leave out, when there are any
    const st = Object.entries(s.calc_status || {}).sort((a, b) => b[1] - a[1]);
    const status = !nCalc ? "" : st.length === 1 && st[0][0] === "completed" ? " (all completed)"
      : ` (${st.map(([k, v]) => `${v.toLocaleString("en-US")} ${k || "no status"}`).join(", ")})`;
    const types = Object.entries(s.calc_types || {});
    const open = !!$(".dbv-bytype") && $(".dbv-bytype").getAttribute("aria-expanded") === "true";     // never "null"
    $(".dbv-kpi").innerHTML = `<span class="dbv-sum">${esc([many(s.n_materials, "material"), many(nCalc, "calculation") + status,
      many(s.n_values ?? s.n_properties ?? 0, "value"), many(s.n_arrays || 0, "array")].join(" · "))}</span>` +
      (types.length ? `<button type="button" class="tb-btn-text dbv-bytype" aria-expanded="${open}" aria-controls="dbv-types-${uid}">By Type ▾</button>` : "") +
      (s.screen_runs ? `<span class="dbv-k screen" title="Not counted in the calculations"><span class="k">MLIP pre-screens</span> <span class="v">${s.screen_runs.toLocaleString("en-US")}</span></span>` : "") +
      `<span class="dbv-shown muted" hidden>Matching: <span class="dbv-count" aria-live="polite"></span></span>` +
      `<span class="dbv-away muted" hidden></span>` +
      `<div class="dbv-types" id="dbv-types-${uid}"${open ? "" : " hidden"}>${types.map(([k, v]) =>
        `<span class="dbv-type-n"><span class="k">${esc(k)}</span> ${v.toLocaleString("en-US")}</span>`).join("")}</div>`;
    drawCount();
    drawAway();
    const fill = (sel, keys) => { const el = $(sel); const first = el.options[0].outerHTML, cur = el.value;
      el.innerHTML = first + keys.map((k) => (Array.isArray(k) ? `<option value="${esc(k[0])}">${esc(k[1])}</option>` : `<option>${esc(k)}</option>`)).join("");
      el.value = cur; };
    fill(".dbv-type", Object.keys(s.calc_types || {}));
    fill(".dbv-status", Object.keys(s.calc_status || {}));
    fill(".dbv-code", (s.codes || []).map((c) => [c.name, c.label]));
    // the method by its name, once: its tagged and untagged runs (the License filter tells them apart)
    fill(".dbv-method", s.methods || []);
    fill(".dbv-record", s.records || []);
    const note = $(".dbv-note");
    note.hidden = !s.readonly_snapshot;
    note.innerHTML = s.readonly_snapshot ? `${icon("info")}<span>Read-only snapshot: this folder is not writable, so MACE reads the database file as it is. ` +
      `Results recorded by running jobs appear after Refresh.</span>` : "";
  }

  /* ------------------------------------------------ busy answers and live refresh (PLAN_analysis C17)
   * A 503 {busy: true} is not an error: the page keeps what it shows, says so in the status line and
   * retries after 2, 4, 8 s and then every 30 s. While the view is visible the file is polled (stat
   * only) every database.refreshSeconds; on a change the KPI strip and the rows in view reload with
   * the sort, filters, scroll and selection kept. */
  const BUSY = { busy: "Database busy (a job is recording its result) - retrying",
    interrupted: "A job was interrupted while writing the database; the next MACE command that writes it repairs it - retrying",
    building: "Updating… (build in progress)" };
  const live = { timer: 0, stamp: null, updatedAt: 0, delta: 0, busy: null, tick: 0 };
  const isBusy = (e) => e && e.status === 503 && e.data && e.data.busy;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  function liveText() {
    const el = liveEl;
    if (!el) return;
    if (live.busy) { el.textContent = BUSY[live.busy] || BUSY.busy; el.classList.add("busy"); return; }
    el.classList.remove("busy");
    if (!live.updatedAt) { el.textContent = ""; return; }
    const s = Math.max(0, Math.round((Date.now() - live.updatedAt) / 1000));
    const ago = s < 5 ? "just now" : s < 90 ? `${s} s ago` : `${Math.round(s / 60)} min ago`;
    el.textContent = `Updated ${ago}` + (live.delta > 0 ? ` · ${live.delta} new calculation${live.delta === 1 ? "" : "s"}` : "");
  }
  /** fn() until it is not answered "busy"; the status line says so meanwhile. */
  async function untilFree(fn, my) {
    const waits = [2000, 4000, 8000];
    for (let k = 0; ; k++) {
      try {
        const r = await fn();
        if (live.busy) { live.busy = null; liveText(); }
        return r;
      } catch (e) {
        if (!isBusy(e)) throw e;
        live.busy = e.data.reason || "busy";
        liveText();
        await sleep(k < waits.length ? waits[k] : 30000);
        if (my !== undefined && my !== gen) throw Object.assign(new Error("superseded"), { superseded: true });
      }
    }
  }
  const visible = () => db && host.offsetParent !== null && !document.hidden;
  function schedule(ms = null) {
    clearTimeout(live.timer);
    const sec = Number(H.setting ? H.setting("database.refreshSeconds") : 30);
    if (!db || (!sec && ms === null)) return;
    live.timer = setTimeout(checkStamp, ms ?? sec * 1000);
  }
  /* A GUI build of this database (PLAN_analysis C10.4): the view says "Updating…", reads nothing of
   * the file meanwhile (the server answers busy "building"), and reloads once the build ends. */
  const BUILD_POLL_MS = 3000;
  async function checkStamp() {
    if (!db) return;
    if (!visible()) { schedule(); return; }
    try {
      const r = await api("db/stamp?" + q({ path: db.path }));
      if (r.building) {
        if (live.busy !== "building") { live.busy = "building"; liveText(); }
        schedule(BUILD_POLL_MS);
        return;
      }
      if (live.busy === "building") { live.busy = null; live.stamp = r.stamp; await refreshData(); }
      else if (live.stamp !== null && r.stamp !== live.stamp) await refreshData();
      live.stamp = r.stamp;
    } catch (e) { /* the file went away: the next poll says so */ }
    schedule();
  }
  /** Reload the KPIs and the rows in view; sort, filters, scroll and selection stay. */
  async function refreshData() {
    if (!db) return;
    const before = db.stats ? (db.stats.n_calculations ?? Object.values(db.stats.calc_status || {}).reduce((t, v) => t + v, 0)) : 0;
    const my = ++gen;
    let s;
    try { s = await untilFree(() => api("db/stats?" + q({ path: db.path })), my); } catch (e) { if (!e.superseded) toast(e.message, "error"); return; }
    if (my !== gen) return;
    db.stats = s;
    const after = s.n_calculations ?? Object.values(s.calc_status || {}).reduce((t, v) => t + v, 0);
    live.delta = Math.max(0, after - before);
    live.updatedAt = Date.now();
    renderKpi();
    db.pages = new Map();
    const top = scroller.scrollTop;
    await untilFree(() => pageOf(0, true).loading, my).catch(() => {});
    scroller.scrollTop = top;
    paint(); count(); size();
    liveText();
    try { live.stamp = (await api("db/stamp?" + q({ path: db.path }))).stamp; } catch (e) { /* next poll */ }
  }
  setInterval(() => { if (db && live.updatedAt && visible()) liveText(); }, 5000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden && db) checkStamp(); });
  acts.addEventListener("click", (e) => {
    if (e.target.closest("[data-act=refresh]")) refreshData();
    if (e.target.closest("[data-act=build]") && db && H.dbBuild) {
      H.dbBuild({ db: db.path });
    }
  });

  function filterQuery() {
    const f = db.filters, o = { path: db.path, sort: db.sort, dir: db.dir };
    if (f.q) o.q = f.q;
    if (f.dims.length) o.dim = f.dims.join(",");
    for (const k of ["calc_type", "calc_status", "sg_min", "sg_max", "prop", "code", "method", "finished_since", "record", "license"]) if (f[k] !== "" && f[k] !== null && f[k] !== undefined) o[k] = f[k];
    if (f.exprs && f.exprs.length) o.expr = f.exprs.join("\n");
    return o;
  }
  const active = () => db && (db.filters.q || db.filters.dims.length || db.filters.calc_type || db.filters.calc_status || db.filters.sg_min || db.filters.sg_max || db.filters.prop
    || db.filters.code || db.filters.method || db.filters.finished_since || db.filters.record || db.filters.license || (db.filters.exprs || []).length);

  /* pages: rows [k*PAGE, (k+1)*PAGE), fetched by the previous page's cursor when it is here, else by index.
   * While the table scrolls fast nothing is fetched; the pages in view load 80 ms after it settles. */
  let lastScroll = 0, settleTimer = 0;
  function peek(k) { const p = db.pages.get(k); return p && p.rows ? p : null; }
  function want(ks) {
    const now = performance.now();
    if (now - lastScroll < 80) { clearTimeout(settleTimer); settleTimer = setTimeout(() => want(ks), 90); return; }
    for (const k of ks) pageOf(k);
  }
  function pageOf(k, strict = false) {
    let p = db.pages.get(k);
    if (p) { db.pages.delete(k); db.pages.set(k, p); return p; }
    p = { rows: null, loading: null, next: null };
    db.pages.set(k, p);
    while (db.pages.size > MAX_PAGES) db.pages.delete(db.pages.keys().next().value);
    const prev = db.pages.get(k - 1);
    const o = filterQuery();
    if (k > 0 && prev && prev.rows && prev.next) o.after = prev.next; else if (k > 0) o.index = k * PAGE;
    const my = gen;
    const t0 = performance.now();
    stats.requests++;
    p.loading = api("db/page?" + q(o)).then((r) => {
      if (my !== gen) return;
      p.rows = r.rows; p.next = r.next;
      if (db.total !== r.total) { db.total = r.total; size(); count(); }
      if (k === 0 && stats.firstPageMs === null) stats.firstPageMs = performance.now() - t0;
      if (k === 0) performance.mark("db:rows:rendered");
    }).catch((e) => {
      if (isBusy(e)) {
        // busy: keep nothing for this page (it is asked for again) and say so, no error toast
        db.pages.delete(k);
        live.busy = e.data.reason || "busy"; liveText();
        if (strict) throw e;
        setTimeout(() => { if (my === gen && db) { live.busy = null; paint(); } }, 2000);
        return;
      }
      p.rows = []; toast(e.message, "error");
    }).finally(() => { p.loading = null; if (my === gen) paint(); });
    return p;
  }
  function rowAt(i) {
    const p = peek(Math.floor(i / PAGE));
    return p ? p.rows[i % PAGE] || null : null;
  }
  function size() { space.style.height = `${Math.max(1, db.total || 0) * rowH()}px`; grid.setAttribute("aria-rowcount", String((db.total || 0) + 1)); }
  /** The number of materials the filters match, on the count line while a filter is in use. */
  function drawCount() {
    const el = $(".dbv-count");
    if (!el || !db) return;
    el.textContent = db.total === null ? "" : `${db.total.toLocaleString("en-US")} material${db.total === 1 ? "" : "s"}`;
    el.parentElement.hidden = !active();
  }
  function count() {
    drawCount();
    $(".dbv-clear").hidden = !active();
    // a filter in use stays in view when "More Filters" is closed
    host.querySelectorAll(".dbv-extra").forEach((x) => {
      const on = x.matches(".dbv-sg") ? [...x.querySelectorAll("input")].some((i) => i.value !== "")
        : x.matches(".dbv-addexpr") ? false : !!x.value;
      x.classList.toggle("inuse", on);
    });
    const empty = $(".dbv-empty");
    if (db.total === 0) {
      empty.hidden = false;
      empty.innerHTML = active() ? `<p>No materials match${db.filters.q ? ` “${esc(db.filters.q)}”` : " these filters"}.</p><button class="tb-btn-text" data-act="clear">Clear Filters</button>`
        : `<p>This database has no materials yet. Open the example database to see what MACE stores.</p>` +
          `<button class="tb-btn-text" data-act="example">Open Example Database</button>`;
    } else empty.hidden = true;
  }

  function fmtFormula(m) {
    if (m.formula_note) return `<span class="muted" title="${esc(m.formula_note)}">—</span>`;      // DB-18
    return m.reduced_formula ? `${esc(m.reduced_formula)}${m.z > 1 ? ` <span class="muted small">Z = ${m.z}</span>` : ""}` : esc(m.formula || "");
  }
  const day = (t) => esc(String(t || "").replace("T", " ").slice(0, 16));
  /** "8 of 8 finished", the failed and running ones colored (DB-16). */
  function runsText(m) {
    const r = m.runs || { total: m.n_calcs || 0, finished: m.n_completed || 0, failed: 0, running: 0 };
    if (!r.total) return `<span class="muted">none</span>`;
    return `${r.finished} of ${r.total} finished` + (r.failed ? ` <span class="bad">${r.failed} failed</span>` : "") +
      (r.running ? ` <span class="warn">${r.running} running</span>` : "");
  }
  function cell(c, m) {
    if (!m) return `<div class="dbv-td${c.num ? " num" : ""}" role="gridcell"><span class="dbv-wait"></span></div>`;
    let v = m[c.key], title = String(v ?? "");
    let html;
    if (c.key === "formula") { html = fmtFormula(m); title = m.formula_note || `cell formula ${m.formula}`; }
    else if (c.key === "updated_at" || c.key === "finished_at") html = v ? day(v) : "—";
    else if (c.key === "status") html = `<span class="status ${esc(v || "")}">${esc(v || "")}</span>`;
    else if (c.key === "dimensionality") { html = esc(m.dim_label || DIM_WORDS[v] || v || "—"); title = String(v || ""); }
    else if (c.key === "space_group") { html = esc(m.symmetry || (v ?? "—")); title = m.symmetry_title || title; }
    // the first code's badge (the default code first) and "+N more" for the others, named in the title (the Material
    // page and the Inspector show each): a material run with three codes keeps the column's width (RF456-R1-6)
    else if (c.key === "codes") { const cs = m.codes || []; html = cs.length ? `<span class="badge">${esc(cs[0])}</span>` + (cs.length > 1 ? ` <span class="muted">+${cs.length - 1} more</span>` : "") : "—"; title = cs.join(", "); }
    else if (c.key === "n_completed") { html = runsText(m); title = `${m.n_completed || 0} of ${m.n_calcs || 0} calculations finished`; }
    // a crystal's band gap or a molecule's HOMO–LUMO gap (the Key results rule), marked "(SCF mesh)" when no band
    // path gives it; the title names the run it is from and the filter name that reads it
    else if (c.key === "band_gap") {
      const g = m.band_gap;
      html = g ? esc(g.display) + (g.note ? ` <span class="muted small dbv-gapn">(${esc(g.note)})</span>` : "") : "—";
      title = g ? `${g.label || g.key || ""} of ${g.type_label} ${g.calc_id}${g.note ? ` (${g.note})` : ""} (filter: ${g.family || "gap"})` : "no gap stored";
    }
    else html = esc(v ?? "—");
    return `<div class="dbv-td${c.num ? " num" : ""}" role="gridcell" title="${esc(title)}">${html}</div>`;
  }
  function paint() {
    frame = 0;
    if (!db) return;
    const h = rowH(), top = scroller.scrollTop, vis = Math.ceil(scroller.clientHeight / h);
    const first = Math.max(0, Math.floor(top / h) - OVERSCAN), last = Math.min(db.total || 0, first + vis + OVERSCAN * 2);
    let html = "";
    for (let i = first; i < last; i++) {
      const m = rowAt(i);
      const act = i === db.active, sel = m && m.material_id === db.selected;
      html += `<div class="dbv-tr${act ? " active" : ""}${sel ? " sel" : ""}" role="row" aria-rowindex="${i + 2}" aria-selected="${!!sel}" tabindex="${act ? 0 : -1}"` +
        ` data-i="${i}"${m ? ` data-id="${esc(m.material_id)}"` : ""} style="top:${i * h}px;height:${h}px;grid-template-columns:${template()}">` +
        COLS.map((c) => cell(c, m)).join("") + "</div>";
    }
    const need = [];
    for (let k = Math.floor(first / PAGE); k <= Math.floor(Math.max(first, last - 1) / PAGE); k++) if (!peek(k)) need.push(k);
    if (need.length) want(need);
    const hadFocus = grid.contains(document.activeElement) && document.activeElement.classList.contains("dbv-tr");
    rowsEl.innerHTML = html;
    // a cell needs more room: the columns again (the focused row keeps the focus in its new element)
    if (measure()) { renderHead(); paint(); if (hadFocus) focusActive(); return; }
    stats.maxRows = Math.max(stats.maxRows, rowsEl.childElementCount);
    if (hadFocus) focusActive();
  }
  scroller.addEventListener("scroll", () => {
    head.style.transform = `translateX(${-scroller.scrollLeft}px)`;      // the header follows a sideways scroll
    lastScroll = performance.now(); if (!frame) frame = requestAnimationFrame(paint);
  }, { passive: true });
  new ResizeObserver(() => requestAnimationFrame(() => {
    // a width where other default columns fit (or give way): the header and the rows again (after the layout
    // settles: the count line's sentence of the hidden columns changes with it)
    if (db && pickCols(scroller.clientWidth).map((c) => c.key).join() !== COLS.map((c) => c.key).join()) {
      // the rows are drawn again: a row that had the focus gives it to the active row's new element
      const had = grid.contains(document.activeElement);
      renderHead();
      if (had) { paint(); focusActive(); }
    }
    if (!frame) frame = requestAnimationFrame(paint);
  })).observe(scroller);

  function focusActive() {
    const r = rowsEl.querySelector(`.dbv-tr[data-i="${db.active}"]`);
    if (r) r.focus({ preventScroll: true }); else grid.focus({ preventScroll: true });
  }
  function moveTo(i, focus = true) {
    if (!db || !db.total) return;
    db.active = Math.max(0, Math.min(db.total - 1, i));
    const h = rowH(), top = db.active * h;
    if (top < scroller.scrollTop) scroller.scrollTop = top;
    else if (top + h > scroller.scrollTop + scroller.clientHeight) scroller.scrollTop = top + h - scroller.clientHeight;
    paint();
    if (focus) focusActive();
    const m = rowAt(db.active);
    db.activeId = m ? m.material_id : null;
  }
  grid.addEventListener("keydown", (e) => {
    if (!db) return;
    const inHead = e.target.closest && e.target.closest(".dbv-head");
    if (inHead) {
      const btns = [...head.querySelectorAll("[data-sort]")], k = btns.indexOf(e.target);
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); const n = btns[Math.max(0, Math.min(btns.length - 1, k + (e.key === "ArrowRight" ? 1 : -1)))]; n.focus(); }
      else if (e.key === "ArrowDown") { e.preventDefault(); moveTo(db.active || 0); }
      return;
    }
    const page = Math.max(1, Math.floor(scroller.clientHeight / rowH()) - 1);
    const to = { ArrowDown: db.active + 1, ArrowUp: db.active - 1, PageDown: db.active + page, PageUp: db.active - page,
      Home: 0, End: (db.total || 1) - 1 }[e.key];
    if (to !== undefined) { e.preventDefault(); if (e.key === "ArrowUp" && db.active === 0) { head.querySelector("[data-sort]").focus(); return; } moveTo(to); return; }
    // Space selects the focused row (its summary in the Inspector); Enter opens its Material page
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      const act = (mm) => (e.key === "Enter" && H.openMaterial ? H.openMaterial(mm.material_id) : select(mm.material_id));
      const m = rowAt(db.active);
      if (m) act(m);
      else { const p = pageOf(Math.floor(db.active / PAGE)); (p.loading || Promise.resolve()).then(() => { const mm = rowAt(db.active); if (mm) act(mm); }); }
    }
  });
  grid.addEventListener("focus", (e) => { if (e.target === grid && db && db.total) moveTo(db.active || 0); });
  rowsEl.addEventListener("click", (e) => {
    const r = e.target.closest(".dbv-tr");
    if (!r) return;
    db.active = Number(r.dataset.i);
    if (r.dataset.id) select(r.dataset.id);
    paint(); focusActive();
  });
  // double-click: the Material page (DB_UX_AUDIT §3.1); Enter on the selected row too
  rowsEl.addEventListener("dblclick", (e) => { const r = e.target.closest(".dbv-tr"); if (r && r.dataset.id && H.openMaterial) H.openMaterial(r.dataset.id); });

  head.addEventListener("click", (e) => {
    const b = e.target.closest("[data-sort]");
    if (!b || e.target.closest("[data-grip]")) return;
    const k = b.dataset.sort;
    if (db.sort === k) db.dir = db.dir === "asc" ? "desc" : "asc"; else { db.sort = k; db.dir = "asc"; }
    reload();
    renderHead();
    const nb = head.querySelector(`[data-sort="${k}"]`);
    if (nb) nb.focus();
  });
  head.addEventListener("pointerdown", (e) => {
    const g = e.target.closest("[data-grip]");
    if (!g) return;
    e.preventDefault();
    // the column widths are the table's own px; the pointer's travel is screen px (the UI scale zooms the table)
    const z = window.maceZoom.of(g), c = COLS.find((x) => x.key === g.dataset.grip), x0 = e.clientX;
    const w0 = g.parentElement.getBoundingClientRect().width / z;
    g.setPointerCapture(e.pointerId);
    const move = (ev) => { widths[c.key] = Math.max(48, Math.min(600, w0 + (ev.clientX - x0) / z)); renderHead(); paint(); };
    const up = () => { g.removeEventListener("pointermove", move); profile.setUi("dbWidths", { ...widths }); };
    g.addEventListener("pointermove", move);
    g.addEventListener("pointerup", up, { once: true });
  });

  /* filters */
  function readFilters() {
    const f = db.filters, sg = host.querySelectorAll(".dbv-sg input");
    f.q = $(".dbv-q").value.trim();
    f.dims = [...host.querySelectorAll(".dbv-dims [aria-pressed=true]")].map((b) => b.dataset.dim);
    f.calc_type = $(".dbv-type").value; f.calc_status = $(".dbv-status").value; f.prop = $(".dbv-prop").value;
    f.sg_min = sg[0].value; f.sg_max = sg[1].value;
    f.code = $(".dbv-code").value; f.method = $(".dbv-method").value; f.record = $(".dbv-record").value; f.license = $(".dbv-license").value;
    const days = Number($(".dbv-finished").value || 0);
    f.finished_since = days ? new Date(Date.now() - days * 86400000).toISOString().slice(0, 10) : "";
    f.exprs = [...host.querySelectorAll(".dbv-expr input:not([data-bad])")].map((x) => x.value.trim()).filter(Boolean);
  }
  /* "+ Property Filter": a row in the CLI's --filter grammar ("band_gap > 3"); the command it is shows below */
  function addExpr(text = "") {
    const box = $(".dbv-exprs");
    box.hidden = false;
    const row = document.createElement("div");
    row.className = "dbv-expr";
    row.innerHTML = `<input type="text" class="field" value="${esc(text)}" placeholder="gap > 3" aria-label="Property filter (mace database --filter)" list="dbv-props-list">` +
      `<button type="button" class="tb-btn-text" data-act="rmexpr" aria-label="Remove this filter">${icon("x")}</button>`;
    box.insertBefore(row, box.querySelector(".dbv-cmd"));
    row.querySelector("input").addEventListener("change", (e) => { checkExpr(e.target).then(() => { onFilter(); showCmd(); }); });
    row.querySelector("input").focus();
  }
  /** A property filter the server cannot read (or whose name no row stores) says why under its box and filters
   * nothing: it is left out of the request until it is changed. */
  async function checkExpr(input) {
    const row = input.closest(".dbv-expr");
    let why = "";
    if (input.value.trim() && db) {
      try { await api("db/count?" + q({ path: db.path, expr: input.value.trim() })); }
      catch (e) { if (e.status === 400) why = e.message; else throw e; }
    }
    let note = row.querySelector(".dbv-expr-err");
    if (why && !note) {
      note = document.createElement("p");
      note.className = "dbv-expr-err";
      note.id = `dbv-err-${uid}-${++errN}`;
      row.appendChild(note);
    }
    if (note) note.textContent = why;
    if (why) { input.dataset.bad = "1"; input.setAttribute("aria-invalid", "true"); input.setAttribute("aria-describedby", note.id); }
    else { delete input.dataset.bad; input.removeAttribute("aria-invalid"); input.removeAttribute("aria-describedby"); if (note) note.remove(); }
  }
  let errN = 0;
  function showCmd() {
    const box = $(".dbv-exprs");
    let cmd = box.querySelector(".dbv-cmd");
    if (!cmd) { cmd = document.createElement("code"); cmd.className = "dbv-cmd anr-cli"; box.appendChild(cmd); }
    const ex = [...host.querySelectorAll(".dbv-expr input:not([data-bad])")].map((x) => x.value.trim()).filter(Boolean);
    cmd.textContent = ex.length ? "mace database --action query " + ex.map((e) => `--filter "${e.replace(/"/g, '\\"')}"`).join(" ") : "";
    box.hidden = !host.querySelector(".dbv-expr");
  }
  $(".dbv-addexpr").addEventListener("click", () => addExpr());
  // "More Filters": the filters past the first four; one in use stays in view when it is closed
  $(".dbv-more").addEventListener("click", (e) => {
    const on = e.currentTarget.getAttribute("aria-expanded") !== "true";
    e.currentTarget.setAttribute("aria-expanded", String(on));
    $(".dbv-filters").classList.toggle("more", on);
  });
  host.addEventListener("click", (e) => {
    const b = e.target.closest(".dbv-bytype");
    if (!b) return;
    const on = b.getAttribute("aria-expanded") !== "true";
    b.setAttribute("aria-expanded", String(on));
    $(".dbv-types").hidden = !on;
  });
  host.addEventListener("click", (e) => {
    const b = e.target.closest("[data-act=rmexpr]");
    if (b) { b.closest(".dbv-expr").remove(); showCmd(); onFilter(); }
  });
  function onFilter() { clearTimeout(filterTimer); filterTimer = setTimeout(() => { readFilters(); performance.mark("db:filter:start"); reload(); }, DEBOUNCE); }
  $(".dbv-q").addEventListener("input", onFilter);
  host.querySelectorAll(".dbv-sg input, .dbv-type, .dbv-status, .dbv-prop, .dbv-code, .dbv-method, .dbv-finished, .dbv-record, .dbv-license").forEach((el) => el.addEventListener("change", onFilter));
  $(".dbv-dims").addEventListener("click", (e) => { const b = e.target.closest("[data-dim]"); if (b) { b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true")); onFilter(); } });
  host.addEventListener("click", (e) => { if (e.target.closest(".dbv-clear, [data-act=clear]")) clearFilters(); });
  function clearFilters() {
    $(".dbv-q").value = ""; host.querySelectorAll(".dbv-sg input").forEach((x) => { x.value = ""; });
    host.querySelectorAll(".dbv-dims button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    for (const s of [".dbv-type", ".dbv-status", ".dbv-prop", ".dbv-code", ".dbv-method", ".dbv-finished", ".dbv-record", ".dbv-license"]) $(s).value = "";
    host.querySelectorAll(".dbv-expr").forEach((x) => x.remove()); showCmd();
    readFilters(); reload();
  }

  function reload() {
    gen++;
    db.pages = new Map();
    db.total = db.total ?? null;
    db.active = 0;
    scroller.scrollTop = 0;
    const my = gen;
    pageOf(0).loading.then(() => { if (my === gen) { performance.mark("db:filter:end"); count(); } });
    paint();
  }

  /* the selected material, in the inspector */
  async function select(id) {
    db.selected = id;
    paint();
    detailHost.innerHTML = `<p class="insp-hint"><span class="spinner"></span> Reading ${esc(id)}…</p>`;
    try {
      // the Inspector's summary (DB-5: header, Key results, calculations by type) beside the material's files
      const [r, s] = await Promise.all([api("db/material?" + q({ path: db.path, id })),
        api("db/x/summary?" + q({ path: db.path, id })).catch(() => null)]);
      r.summary = s;
      db.detail = r;
      renderDetail(r);
      H.selected && H.selected(r);
    } catch (e) { detailHost.innerHTML = `<p class="insp-hint">${esc(e.message)}</p>`; }
  }
  /* Open Structure: the newest completed run's files in this folder, else the newest run's
   * (a failed or unfinished OPT still holds the structure, as its Open Output link shows) */
  function structureCalc(calcs) {
    const has = (c) => c.output_rel || c.input_rel;
    const done = calcs.filter((c) => c.status === "completed" && has(c));
    return done.length ? done[done.length - 1] : [...calcs].reverse().find(has) || null;
  }
  /* The file a Builder-saved material was written to, as a served path: source_file relative to the database's
   * folder (an absolute one, outside it, is not served here) */
  function savedFile(m) {
    const f = String(m.source_file || "");
    if (!f || /^([A-Za-z]:)?[\\/]/.test(f) || f.split("/").includes("..")) return null;
    const dir = db && db.path && db.path.includes("/") ? db.path.slice(0, db.path.lastIndexOf("/") + 1) : "";
    return dir + f.replace(/^\.\//, "");
  }
  /* A long JSON value (a band structure, a DOS, a mode list) is shown cut, with Copy JSON:
   * a property never puts kilobytes of text into the inspector (PLAN_analysis C11.3). */
  const LONG = 2000, CUT = 160;
  let longValues = [];
  /* what a property's name cannot say, shown on hover */
  const ZT_E = "ZTₑ (electrons only, no lattice κ; an upper bound that grows without limit as T·σ·S² approaches κ₀)";
  const AVG = "of the tensors averaged over their diagonal (transport_tensor_average): an average, not the value along any axis";
  const NOTES = { transport_zt_electronic_max_avg: `${ZT_E}, ${AVG}`,
    transport_power_factor_max_avg: `the peak power factor S²σ, ${AVG}`,
    transport_kappa0_at_zt_max: "κ₀, the zero-field K coefficient of KAPPA.dat, at the averaged ZTₑ peak",
    transport_kappa_electronic_at_zt_max: "κₑ = κ₀ − T·σ·S² at the averaged ZTₑ peak (no lattice κ)",
    transport_zt_total_max_avg: `the total ZT = S²σT/(κₑ + κ_L) with the κ_L given to mace analyze --kappa-lattice, at transport_zt_total_tau_fs, ${AVG}`,
    transport_zt_total_lattice_source: "where κ_L came from: one value, or a T,kappa_L table (its path and sha256)",
    transport_zt_total_tau_fs: "the relaxation time τ the total ZT is at (σ and κ₀ scale with τ; κ_L does not)" };
  NOTES.transport_tensor_average = "how the *_avg values average each tensor's diagonal: (xx+yy+zz)/3, or in plane (xx+yy)/2 for a slab";
  /* one axis's value: that diagonal element alone (S_aa, σ_aa, κ₀,aa), not an average */
  const AXIS_NOTES = [
    [/^transport_power_factor_max_(xx|yy|zz)$/, (a) => `the peak power factor S²σ along ${a} (S_${a}, σ_${a})`],
    [/^transport_zt_electronic_max_(xx|yy|zz)$/, (a) => `${ZT_E}, along ${a} (S_${a}, σ_${a}, κ₀,${a})`],
    [/^transport_zt_total_max_(xx|yy|zz)$/, (a) => `the total ZT along ${a}, with the κ_L given to mace analyze --kappa-lattice`],
    [/^transport_(power_factor|zt_electronic|zt_total)_best_axis$/, () => "the axis of the highest value (in plane for a slab)"]];
  const axisNote = (n) => { for (const [re, f] of AXIS_NOTES) { const m = re.exec(n); if (m) return f(m[1]); } return null; };
  const propTitle = (n) => { const t = NOTES[n] || axisNote(n); return t ? `${n}: ${t}` : n; };
  function textCell(p) {
    const t = String(p.property_value_text || "");
    if (t.length <= LONG) return esc(t);
    longValues.push(t);
    return `<span class="dbd-long" title="${t.length.toLocaleString("en-US")} characters">${esc(t.slice(0, CUT))}… <span class="muted">(${t.length.toLocaleString("en-US")} characters)</span></span>` +
      ` <button class="link-btn" type="button" data-copy-json="${longValues.length - 1}">Copy JSON</button>`;
  }
  function renderDetail(r) {
    longValues = [];
    const m = r.material;
    const done = r.calculations.filter((c) => c.status === "completed");
    const newest = done[done.length - 1];
    const shown = structureCalc(r.calculations);
    // FIX-W20 cB1 (UX-BLD1 carry): a material the Builder saved has no run: its saved file (source_file, beside
    // the database or under its folder, builder/store.py) opens instead
    const saved = !shown && m.source_type === "builder" ? savedFile(m) : null;
    const fileBtn = (rel, label) => (rel ? `<button class="link-btn" data-open="${esc(rel)}" title="${esc(rel)}">${esc(label)}</button>` : "");
    const files = (c) => (c.output_rel || c.input_rel ? `${fileBtn(c.output_rel, "Open Output")} ${fileBtn(c.input_rel, "Open Input")}`
      : `<span class="muted small" title="${esc([c.output_file, c.input_file].filter(Boolean).join(", "))}">Files not in this folder</span>`);
    const cats = new Map();
    for (const p of r.properties) { const c = p.property_category || "other"; if (!cats.has(c)) cats.set(c, []); cats.get(c).push(p); }
    // a material with several calculations has one row per calculation for the same
    // property (an OPT's and an SP's CPU time): such rows name their calculation
    const typeOf = new Map(r.calculations.map((c) => [c.calc_id, c.calc_type]));
    const seen = new Map();
    for (const p of r.properties) seen.set(p.property_name, (seen.get(p.property_name) || 0) + 1);
    const from = (p) => (seen.get(p.property_name) > 1 && typeOf.get(p.calc_id) ? ` <span class="muted small dbd-from">(${esc(typeOf.get(p.calc_id))})</span>` : "");
    const fmt = (x) => (x === null || x === undefined ? "—" : Math.abs(x) >= 1e5 || (Math.abs(x) < 1e-3 && x !== 0) ? Number(x).toExponential(4) : Number(x).toFixed(5).replace(/\.?0+$/, ""));
    const sm = r.summary && r.summary.material ? r.summary.material : null;
    const keys = r.summary ? r.summary.key_results : [];
    const kv = (k) => `<tr><td>${String(k.label).replace(/&/g, "&amp;").replace(/<(?!\/?su[bp]>)/g, "&lt;")}</td><td class="num">${esc(k.display)}${k.unit_text ? ` <span class="muted">${esc(k.unit_text)}</span>` : ""}</td>` +
      `<td class="muted small" title="${esc(k.calc_id)}">${esc(k.type_label)}</td></tr>`;
    detailHost.innerHTML = `<div class="dbd">
      ${![m.formula, m.reduced_formula].includes(m.material_id) ? `<div class="dbd-title">${esc(m.material_id)}</div>` : ""}
      <div class="formula" title="${esc(sm && sm.formula_note ? sm.formula_note : `cell formula ${m.formula}`)}">${fmtFormula(sm || m)}</div>
      <div class="badges"><span class="badge accent" title="${esc(m.dimensionality || "")}">${esc(sm ? sm.dim_label : DIM_WORDS[m.dimensionality] || m.dimensionality || "")}</span>` +
      `<span class="badge" title="${esc(sm ? sm.symmetry_title : "")}">${esc(sm ? sm.symmetry : `SG ${m.space_group ?? "—"}`)}</span>` +
      `${(sm ? sm.codes : []).map((c) => `<span class="badge">${esc(c)}</span>`).join("")}${m.source_type ? `<span class="badge" title="${esc(m.source_type)}">${esc((sm && sm.source_label) || m.source_label || m.source_type)}</span>` : ""}</div>
      <div class="dbd-acts">
        <button class="tb-btn-text" data-act="material" title="Its Key results and calculations (Enter)">${icon("layers")}<span>Open Material Page</span></button>
        <button class="tb-btn-text" data-act="structure"${shown ? ` title="${esc(shown.output_rel || shown.input_rel)}"` : saved ? ` data-open="${esc(saved)}" title="${esc(saved)}"`
          : " disabled title=\"No output or input of this material is in this folder\""}>${icon("atom")}<span>Open Structure</span></button>
        <button class="tb-btn-text" data-act="next"${newest && newest.output_rel ? "" : " disabled title=\"Needs a completed calculation's output in this folder\""}>${icon("flask-conical")}<span>Set Up Next Calculation…</span></button>
      </div>
      ${keys && keys.length ? `<h4>Key results <span class="muted">${esc(r.summary.material.primary_method || "")}</span></h4>
        <table class="kv dbd-keys">${keys.map(kv).join("")}</table>` : ""}
      ${r.summary ? `<p class="muted small dbd-bytype">${Object.entries(r.summary.by_type).map(([t, n]) => `${esc(t)} ${n}`).join(" · ")}</p>` : ""}
      <h4>Calculations <span class="muted">${r.calculations.length}</span></h4>
      <div class="dbd-calcs">${r.calculations.map((c) => `<div class="dbd-calc">
        <div class="dbd-c1"><b>${esc(c.type_label || c.calc_type)}</b><span class="status ${esc(c.status)}">${esc(c.status)}</span><span class="muted small">${esc((c.completed_at || "").replace("T", " ").slice(0, 16))}</span></div>
        <div class="dbd-c2">${files(c)}${c.error_type || c.error_text ? `<span class="bad small" title="${esc(c.error_type || "")}">Failed: ${esc(c.error_text || c.error_type)}</span>` : ""}</div></div>`).join("") || '<p class="muted small">None</p>'}</div>
      <details class="dbd-stored" open><summary><h4>Stored rows <span class="muted">${r.properties.length}</span></h4></summary>
      <p class="muted small">As stored; the Material page shows each calculation's values with their labels and units.</p>
      ${[...cats.entries()].map(([c, ps]) => `<details open class="dbd-cat"><summary>${esc(c)}</summary><table class="kv">${ps.map((p) =>
        `<tr><td title="${esc(propTitle(p.property_name))}">${esc(p.property_name)}${from(p)}</td><td class="num">${p.property_value !== null && p.property_value !== undefined ? fmt(p.property_value) : textCell(p)}` +
        ` <span class="muted">${esc(UNITS[String(p.property_unit || "").toLowerCase()] || p.property_unit || "")}</span></td></tr>`).join("")}</table></details>`).join("") || '<p class="muted small">None</p>'}</details></div>`;
    grayedWhy(detailHost);
  }
  detailHost.addEventListener("click", (e) => {
    const cj = e.target.closest("[data-copy-json]");
    if (cj) {
      document.dispatchEvent(new CustomEvent("mace-copy", { detail: { text: longValues[Number(cj.dataset.copyJson)] || "", done: "Copied the JSON" } }));
      return;
    }
    const o = e.target.closest("[data-open]");
    if (o) { H.openPath(o.dataset.open); return; }
    const a = e.target.closest("[data-act]");
    if (!a || !db || !db.detail) return;
    const done = db.detail.calculations.filter((c) => c.status === "completed"), newest = done[done.length - 1];
    const shown = structureCalc(db.detail.calculations);
    if (a.dataset.act === "structure" && shown) H.openPath(shown.output_rel || shown.input_rel);
    if (a.dataset.act === "material" && H.openMaterial) H.openMaterial(db.detail.material.material_id);
    if (a.dataset.act === "next" && newest && newest.output_rel) H.setupFor(newest.output_rel);
  });
  function openStructure(id) { select(id).then(() => { const b = detailHost.querySelector("[data-act=structure]"); if (b && !b.disabled) b.click(); }); }

  return {
    async open(path, focusId = null) {
      gen++;
      const t0 = performance.now();
      performance.mark("db:open:start");
      if (!db || db.path !== path) {
        for (const k of Object.keys(need)) delete need[k];
        seen.cols = ""; seen.ids.clear();
        db = { path, stats: null, props: [], total: null, sort: "material_id", dir: "asc", pages: new Map(), active: 0, selected: null,
          filters: { q: "", dims: [], calc_type: "", calc_status: "", sg_min: "", sg_max: "", prop: "", code: "", method: "",
            finished_since: "", record: "", license: "", exprs: [] } };
        $(".dbv-q").value = "";
        host.querySelectorAll(".dbv-expr").forEach((x) => x.remove()); showCmd();
        host.querySelectorAll(".dbv-sg input").forEach((x) => { x.value = ""; });
        host.querySelectorAll(".dbv-dims button").forEach((b) => b.setAttribute("aria-pressed", "false"));
        for (const sel of [".dbv-type", ".dbv-status", ".dbv-prop", ".dbv-code", ".dbv-method", ".dbv-finished", ".dbv-record", ".dbv-license"]) $(sel).value = "";
        scroller.scrollTop = 0;
        detailHost.innerHTML = "";
      }
      renderHead();
      live.stamp = null; live.updatedAt = 0; live.delta = 0; live.busy = null; liveText();
      const my = gen;
      try {
        const s = await untilFree(() => api("db/stats?" + q({ path })), my);
        await untilFree(() => pageOf(0, true).loading, my);
        db.stats = s;
        renderKpi();
        count();
        size();
        paint();
        api("db/props?" + q({ path })).then((r) => {
          db.props = r.names;
          const el = $(".dbv-prop"), cur = el.value;
          el.innerHTML = el.options[0].outerHTML + r.names.map((n) => `<option>${esc(n)}</option>`).join("");
          el.value = cur;
        }).catch(() => {});
      } catch (e) {
        if (e.superseded) return;
        host.querySelector(".dbv").hidden = true;
        throw e;
      }
      api("db/stamp?" + q({ path })).then((r) => { live.stamp = r.stamp; }).catch(() => {});
      schedule();
      stats.openMs = performance.now() - t0;
      if (focusId) {
        const r = await api("db/page?" + q({ ...filterQuery(), limit: 1, q: focusId })).catch(() => null);
        if (r && r.rows.length) select(focusId);
      }
      if (!db.selected) detailHost.innerHTML = `<p class="insp-hint">Select a material: its summary shows here. Double-click a material to see its calculations; select two calculations to compare them.</p>`;
    },
    /** The document closed: its filters, sort and selection go with it. */
    forget(path) { if (db && db.path === path) { gen++; db = null; clearTimeout(live.timer); } },
    refresh: () => refreshData(),
    /** Look at the file now (a build just started: "Updating…" at once, not at the next poll). */
    poll: () => checkStamp(),
    live: () => ({ ...live, text: liveEl.textContent || "" }),
    detail: () => detailHost,
    focus: () => grid.focus(),
    exportUrl: (fmt) => "api/db/export?" + q({ ...filterQuery(), format: fmt }),
    exportName: (fmt) => `${db.path.split("/").pop().replace(/\.db$/, "")}_export.${fmt === "excel" ? "xlsx" : fmt}`,
    state: () => db && { path: db.path, total: db.total, sort: db.sort, dir: db.dir, active: db.active, selected: db.selected, filters: { ...db.filters } },
    stats: () => ({ ...stats, domRows: rowsEl.childElementCount }),
    resetStats: () => { stats.maxRows = 0; stats.requests = 0; stats.firstPageMs = null; },
    moveTo, select,
    /** bench: a scripted scroll through the table for ms; frame times and the most row nodes seen. */
    benchScroll(ms = 3000) {
      return new Promise((resolve) => {
        const times = [], t0 = performance.now(), total = (db.total || 1) * rowH();
        let last = t0, maxRows = 0;
        const mo = new MutationObserver(() => { maxRows = Math.max(maxRows, rowsEl.childElementCount); });
        mo.observe(rowsEl, { childList: true });
        const step = (now) => {
          times.push(now - last); last = now;
          const f = (now - t0) / ms;
          scroller.scrollTop = Math.min(total, f * total * 0.98);
          if (now - t0 < ms) requestAnimationFrame(step);
          else {
            mo.disconnect();
            const s = times.slice(2).sort((a, b) => a - b);
            resolve({ frames: s.length, p95: s[Math.floor(s.length * 0.95)] || 0, max: s[s.length - 1] || 0, maxRows, requests: stats.requests });
          }
        };
        requestAnimationFrame(step);
      });
    },
  };
}
