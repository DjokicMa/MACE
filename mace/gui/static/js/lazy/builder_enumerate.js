/* The Enumerate panel (BUILDER BK109, the DEFAULT_PANELS row "enumerates"; §8 BK59-BK64; BUILDER_UX_AUDIT.md
 * §3.5, §3.8): every enumerating kind (Enumerate Functional Groups…, Enumerate Frameworks…, the Generate kinds)
 * opens the generic dialog (builder_dialog.js: the kind's form, the preview pane) with:
 *  - the preview as the estimate: "Estimate: N candidates, about D on disk, about T" (jobs.describe, the CLI's
 *    words), the first candidate in 3D and up to 12 thumbnails ("1 of N"; a click shows that one);
 *  - a Job section after the form: the Job folder (prefilled, adjustable), Maximum candidates and the estimate;
 *  - Create All (N) (the job route with the job folder and the preview's seed, so the job's first candidates are
 *    the preview's); above the large-run thresholds it asks first, with the estimate (BK64); progress on the
 *    button and the task bar; Cancel stops it (canceled), Resume continues it (BK61, also for a folder that
 *    holds this job); a folder that holds another job says so under the field;
 *  - when the job is done, the results gallery (builder_gallery.js).
 * Create (one candidate as a document) is not offered: the candidates are files of the job folder, and the
 * gallery opens any of them. */
import { open as openDialog, dialogTitle } from "./builder_dialog.js";
import { fmtN } from "./builder_util.js";
import * as J from "./builder_job.js";
import { confirm } from "../fileops.js";

export const PANEL = "builder_enumerate";
const SHOWN = 12;                    // thumbnails in the strip (the estimate's candidates)
const REFUSAL_WAIT_S = 5;            // how long Create All (N) waits for the job's own refusals (a folder, a large run)
// §1.6: a list field of an enumerating kind gets a picker over the choices another kind's form lists: the RCSR names
// PORMAKE ships (framework.build's topology, the setup's pin file through topology_choices; never EPINET names)
const PICKERS = { "framework.topologies": ["framework.build", "framework.topology"] };
const PICK_SHOWN = 300;

/** Open `kind` (a manifest entry with enumerates = true) in this panel. */
export async function open(H, kind) {
  const S = H.shell(), title = dialogTitle(kind), route = `builder/run/${kind.id}`;
  const st = { r: null, x: { label: "Create", disabled: true }, sel: 0, task: null, live: null, fr: null, dlg: null, job: null,
    resume: false, closed: false };
  const fresh = () => !!st.live && st.live.el.querySelector(".bp-view").dataset.state === "fresh";
  const count = () => (st.r && fresh() ? st.r.count : null);
  const regate = () => { if (st.fr) { if (!st.fr.closed) st.fr.changed(); } else if (st.dlg && st.dlg.__builder) st.dlg.__builder.gate(); };
  const opts = {
    results: [],                       // no Result and no Name: the job folder holds the candidates
    // the pane's state as Create All (N)'s: its label, and disabled without a job folder or while the job runs
    gate(x) {
      st.x = x;
      return {
        get label() { return st.task ? "Creating…" : x.label === "Updating preview…" ? x.label : count() !== null ? `Create All (${fmtN(count())})` : "Create All"; },
        get disabled() { return x.disabled || !!st.task || !st.job || !st.job.folder.value(); },
      };
    },
    drawPreview(p, r, api) { st.fr = api.frame; answered(r); return p; },
    answered: (r) => answered(r),
    params(api, live) { st.live = live; st.fr = api.frame; return {}; },
    go: () => runAll(false),
  };
  const r0 = await openDialog(H, kind, opts);
  if (!r0) return null;
  const fr = r0.dlg ? r0 : null, dlg = fr ? fr.dlg : r0;
  st.fr = fr;
  st.dlg = dlg;
  if (fr) fr.spec.go = () => runAll(false);
  else { st.live = dlg.__builder.live; for (const x of dlg.querySelectorAll(".bld-name, .bp-new")) x.hidden = true; }
  dlg.classList.add("bld-enum");
  dlg.dataset.panel = PANEL;
  await J.css;
  const resumeBtn = J.footButton(dlg, "Resume", "resume");
  // a new folder name: its own question (a folder that holds this job offers Resume again when Create All (N) says so)
  st.job = J.jobSection(H, kind, dlg, { changed: () => { st.job.folder.why(""); st.resume = false; resumeBtn.hidden = true; whyEmpty(); regate(); } });
  resumeBtn.addEventListener("click", () => runAll(true));
  const strip = document.createElement("div");
  strip.className = "bld-thumbs";
  strip.innerHTML = `<div class="bld-thumbs-row" role="listbox" aria-label="Candidates"></div><p class="bld-note bld-thumbs-n" role="status"></p>`;
  (dlg.querySelector(".bp-pane") || dlg.querySelector(".bld-body")).appendChild(strip);
  strip.addEventListener("click", (e) => { const b = e.target.closest("[data-i]"); if (b) pick(Number(b.dataset.i)); });
  // Cancel while the job runs cancels the job (the frame's own Cancel does so through its busy state)
  dlg.querySelector('[data-act="cancel"]').addEventListener("click", (e) => {
    if (st.task && st.task.id && !fr) { e.stopImmediatePropagation(); S.cancelTask(st.task.id); }
  }, true);
  dlg.addEventListener("close", () => { st.closed = true; }, { once: true });
  pickers(H, kind, dlg);
  function whyEmpty() { if (!st.job.folder.value()) st.job.folder.why(J.say(J.NO_OUT, kind)); }
  whyEmpty();
  if (st.r) answered(st.r);
  regate();

  /** An estimate answer: its line, the strip, and Create All (N)'s count. */
  async function answered(r) {
    st.r = r;
    st.sel = 0;
    if (!st.job) return;
    st.job.line(r && r.estimate ? `Estimate: ${r.estimate}${r.large ? " · large: asks before it starts" : ""}` : "", !!(r && r.large));
    await drawStrip(r);
    regate();
  }
  async function drawStrip(r) {
    const row = strip.querySelector(".bld-thumbs-row"), cs = (r && r.candidates) || [];
    const core = await import("../geom/core.js");
    row.innerHTML = cs.slice(0, SHOWN).map((c, i) => `<button type="button" class="bld-thumb" role="option" data-i="${i}" aria-selected="${i === st.sel}"
      title="${H.esc(`${c.label} · ${c.formula}`)}">${J.thumbSvg(H, core.decodePacked(c.preview), c.label)}<span>${H.esc(c.label)}</span></button>`).join("");
    caption();
  }
  function caption() {
    const n = st.r ? st.r.count : 0;
    strip.querySelector(".bld-thumbs-n").textContent = n ? `${fmtN(st.sel + 1)} of ${st.r.count_is_bound ? "at most " : ""}${fmtN(n)}` : "";
  }
  /** Show candidate `i` in the pane (3D), as the preview showed the first. */
  function pick(i) {
    const c = st.r && st.r.candidates[i];
    if (!c || !st.live) return;
    st.sel = i;
    strip.querySelectorAll("[data-i]").forEach((b) => b.setAttribute("aria-selected", String(Number(b.dataset.i) === i)));
    caption();
    st.live.draw({ ...st.r, preview: c.preview, n: c.n, readout: { ...(st.r.readout || {}), formula: c.formula, notes: [c.label] } });
  }

  /** Create All (N) (or Resume): the job route with the job folder, the preview's values and its seed. */
  async function runAll(resume) {
    if (st.task || st.closed || (!resume && !fr && dlg.querySelector(".bld-go").disabled)) return;
    const out = st.job.folder.value();
    if (!out) { whyEmpty(); return; }
    const r = fresh() ? st.r : null;
    let ok = resume || !(r && r.large);
    if (!ok) ok = await ask(r.ask, r.estimate, r.count);
    if (!ok) return;
    return start(out, resume, !resume && !!(r && r.large));
  }
  const ask = (why, estimate, n) => confirm({ id: "bld-enum-large", title: n ? `Create All ${fmtN(n)} Candidates?` : "Create All Candidates?",
    body: `<p>${H.esc(why || "This run is large.")}</p>${estimate ? `<p>${H.esc(`Estimate: ${estimate}`)}</p>` : ""}`,
    yes: n ? `Create All (${fmtN(n)})` : "Create All" });
  async function start(out, resume, confirmed) {
    st.job.folder.why("");
    resumeBtn.hidden = true;
    const err = (m) => { if (fr) fr.setError(m); else { const e = dlg.querySelector(".bld-error"); e.hidden = !m; e.textContent = m || ""; } };
    err("");
    const params = fr ? fr.current().params : dlg.__builder.params();
    // the route waits a moment: a folder or a large run it refuses before writing answers with its refusals
    const body = { params, out, confirm: confirmed, resume, doc: fr ? fr.d.title : "", wait: REFUSAL_WAIT_S };
    if (fr) body.source = await S.sourceOf(fr.d);
    let res = null;
    st.task = { id: null };                         // starting: Create All (N) waits (disabled, "Creating…")
    regate();
    try {
      const a = await H.api(route, { body, withStatus: true });
      if (a.status === 202 && a.data && a.data.task) {
        st.task = a.data.task;
        busy(true);
        res = await S.awaitTask(st.task, (t) => progress(t));
      } else res = a.data;
    } catch (e) {
      st.task = null;
      busy(false);
      if (st.closed) { if (e.state !== "canceled") H.toast(`${title} failed: ${e.message}`, "error"); return null; }
      if (e.state === "canceled" || e.message === "Canceled") {
        st.job.line(`Canceled${st.said ? ` at ${st.said}` : ""}; Resume continues it`);
        st.said = "";
        st.resume = true;
        resumeBtn.hidden = false;
        regate();
        return null;
      }
      const rs = (e.data && e.data.refusals) || [];
      regate();                                    // (the frame's own state first: it clears the error line)
      if (!rs.length) { err(e.message); return null; }
      const large = rs.find((x) => x.axis === "confirm_large");
      if (large && !resume) {
        if (await ask(large.reason, "", count())) return start(out, false, true);
        return null;
      }
      const mine = rs.filter((x) => x.axis === "out");
      if (mine.length) {
        st.job.folder.why(mine.map((x) => x.reason).join(" "));
        if (mine.some((x) => x.fix === "resume")) { st.resume = true; resumeBtn.hidden = false; }
      }
      const rest = rs.filter((x) => x.axis !== "out");
      if (rest.length) err(rest.map((x) => x.reason).join(" "));
      return null;
    }
    st.task = null;
    st.said = "";
    busy(false);
    const job = { ...res, kind: kind.id, title };
    if (st.closed) {
      H.toast(`${title}: ${fmtN(res.count)} candidates ready`, "success", { label: "Show", run: () => gallery(job) });
      return job;
    }
    if (fr) fr.close(); else dlg.close();
    gallery(job);
    return job;
  }
  const gallery = (job) => import("./builder_gallery.js").then((G) => G.open(H, job));
  function busy(on) {
    if (fr) {
      fr.busy = on ? { task: st.task, pct: 0 } : null;
      fr.lock(on);
      if (on) fr.progress(0);
    } else {
      dlg.querySelector(".bld-params").disabled = on;
      dlg.querySelector('[data-act="cancel"]').textContent = on ? "Cancel Build" : "Cancel";
      const go = dlg.querySelector(".bld-go");
      if (!on) { go.removeAttribute("aria-busy"); go.querySelector(".bld-fill").style.width = "0"; }
    }
    st.job.folder.input.disabled = on;
    st.job.cap.disabled = on;
  }
  function progress(t) {
    const f = t.progress || 0;
    // "n of N candidates" (jobs.py's progress line); the task's own last word (canceled) is not kept
    if (/ candidates$/.test(t.message || "")) { st.said = t.message; st.job.line(t.message); }
    if (fr) { fr.progress(f); return; }
    const go = dlg.querySelector(".bld-go");
    go.setAttribute("aria-busy", "true");
    go.querySelector(".bld-go-label").textContent = `Building… ${Math.round(f * 100)}%`;
    go.querySelector(".bld-fill").style.width = `${Math.round(f * 100)}%`;
  }
  dlg.__enumerate = { state: st, runAll, pick };
  return dlg;
}

/** §1.6: "Choose…" beside each PICKERS field: a list to tick (a filter narrows it), written back as the field's
 * comma-separated text; a choice the form grays stays listed, grayed, with its reason (BK89). */
async function pickers(H, kind, dlg) {
  const keys = Object.keys(PICKERS).filter((k) => ((kind.form || {}).fields || []).some((f) => f.key === k));
  for (const key of keys) {
    const [src, field] = PICKERS[key];
    let choices = [];
    try {
      const form = await H.api(`builder/form/${src}`, { body: { values: {}, show_academic: false } });
      choices = ((form.fields || []).find((f) => f.key === field) || {}).choices || [];
    } catch (e) { choices = []; }
    if (!choices.length) continue;
    const add = () => {
      const row = dlg.querySelector(`.bld-form .sf-field[data-key="${CSS.escape(key)}"]`);
      if (!row || row.querySelector(".bld-pick-btn")) return;
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tb-btn-text bld-pick-btn";
      b.textContent = "Choose…";
      b.addEventListener("click", () => openPick(H, row, choices));
      row.querySelector(".sf-ctl").appendChild(b);
    };
    add();
    new MutationObserver(add).observe(dlg.querySelector(".bld-form"), { childList: true, subtree: true });
  }
}

function openPick(H, row, choices) {
  const old = row.querySelector(".bld-pick");
  if (old) { old.remove(); return; }
  const input = row.querySelector(".sf-ctl input, .sf-ctl textarea");
  const list = (v) => String(v || "").split(",").map((x) => x.trim()).filter(Boolean);
  const box = document.createElement("div");
  box.className = "bld-pick";
  box.innerHTML = `<input type="search" spellcheck="false" placeholder="Filter" aria-label="Filter the choices">
    <div class="bld-pick-list" role="group" aria-label="${H.esc((row.querySelector("label") || {}).textContent || "Choices")}"></div><p class="bld-note"></p>`;
  row.appendChild(box);
  const [q, host, note] = [box.querySelector("input"), box.querySelector(".bld-pick-list"), box.querySelector(".bld-note")];
  const draw = () => {
    const have = new Set(list(input.value)), t = q.value.trim().toLowerCase();
    const hits = choices.filter((c) => !t || String(c.label || c.value).toLowerCase().includes(t));
    host.innerHTML = hits.slice(0, PICK_SHOWN).map((c) => `<label class="bld-pick-row${c.offered === false ? " sf-grayed" : ""}"
      ${c.offered === false ? `title="${H.esc(c.reason || "")}"` : ""}><input type="checkbox" value="${H.esc(c.value)}"${have.has(String(c.value)) ? " checked" : ""}
      ${c.offered === false ? " disabled" : ""}><span>${H.esc(c.label || c.value)}</span>${c.offered === false ? `<span class="bld-note">${H.esc(c.reason || "")}</span>` : ""}</label>`).join("");
    note.textContent = hits.length > PICK_SHOWN ? `${hits.length - PICK_SHOWN} more: type to narrow` : `${have.size} chosen`;
  };
  host.addEventListener("change", (e) => {
    const v = e.target.value, now = list(input.value).filter((x) => x !== v);
    if (e.target.checked) now.push(v);
    input.value = now.join(", ");
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    note.textContent = `${now.length} chosen`;
  });
  q.addEventListener("input", draw);
  draw();
  q.focus();
}
