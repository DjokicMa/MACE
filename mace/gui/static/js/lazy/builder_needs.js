/* The Needs Setup dialog of a Builder entry shown as "(needs setup)" (builder_manifest.js): the kind's title, then one
 * row per refusal of its manifest entry, in plain words with its component's license, and one action per row from
 * ACTIONS[route] (the route the manifest carries, mace/builder/deps.py how):
 *  - setup: Set Up <tool>… asks the setup for its plan first (what it installs, its size and files against the free
 *    space and the quota, the GPU, the license, where: POST builder/setup/<tool> {plan: true}, which runs nothing) and
 *    starts only on the user's Start; a setup that gives no plan is not offered here: its command is shown instead;
 *  - acknowledge: the license and its statement first, recorded only on the user's own click (POST
 *    builder/acknowledge/<component>); where the same tool also has a setup (EPINET), one action does both,
 *    Acknowledge and Download…, sending the academic acknowledgment with the setup only after that click;
 *  - pip, program, julia: the command to run on the computer that runs MACE, with Copy (each line a runnable one);
 *    a program with no single install line here has no Copy field: its steps in words and its upstream page;
 *  - key: where to set the key.
 * Recheck asks for the manifest again (a missing component is probed again on every ask) and closes the dialog with a
 * notice once the kind is offered. When the open document does not fit the kind, the dialog says so in the menu's own
 * words (docRule). Opening the dialog sends nothing. A Settings page can take over one route by replacing its entry
 * of ACTIONS. */
import { dialog } from "../ui.js";
import { disabledReason } from "../commands.js";
import { loadCss } from "./lazy_util.js";
import { docRule, reload } from "./builder_manifest.js";

loadCss(import.meta.url, "../../css/builder_needs.css");

const ID = "builder-needs";

/** The action of each route: its control's markup for row x (null: the row only explains), and what its click does. */
export const ACTIONS = {
  setup: { html: (x, esc) => `<button type="button" class="tb-btn-text" data-act>Set Up ${esc(x.tool)}…</button>`,
    run: (H, x, ui) => setUp(H, x, false, ui) },
  acksetup: { html: () => '<button type="button" class="tb-btn-text" data-act>Acknowledge and Download…</button>',
    run: (H, x, ui) => setUp(H, x, true, ui) },
  acknowledge: { html: () => '<button type="button" class="tb-btn-text" data-act>Acknowledge…</button>', run: (H, x, ui) => acknowledge(H, x, ui) },
  pip: { html: (x, esc) => command(x, esc), run: null },
  program: { html: (x, esc) => command(x, esc), run: null },
  julia: { html: (x, esc) => command(x, esc), run: null },
  key: { html: (x, esc) => `<p class="bns-where">${esc(x.how.where)}</p>`, run: null },
  covered: { html: (x, esc) => `<p class="bns-where">${esc(x.text)}</p>`, run: null },
};

export function command(x, esc) {
  const c = x.how.command || "";
  return (c ? `<div class="bns-cmd"><pre><code>${esc(c)}</code></pre><button type="button" class="tb-btn-text" data-copy>Copy</button></div>` : "")
    + (x.how.where ? `<p class="bns-where">${esc(x.how.where)}</p>` : "")
    + (!c && x.how.link ? `<p class="bns-where"><a href="${esc(x.how.link)}" target="_blank" rel="noopener noreferrer">${esc(x.how.link)}</a></p>` : "");
}

/** The rows of kind k: one per refusal, each with its route; the Python packages share the first one's command, and a
 * tool with an acknowledgment and a setup gets one action (its setup records the acknowledgment). */
export function rowsOf(k) {
  const refs = k.refusals || [], route = (r) => (r.how || {}).route || "";
  const both = new Set(refs.filter((r) => route(r) === "acknowledge" && refs.some((s) => route(s) === "setup" && s.how.tool === r.how.tool))
    .map((r) => r.how.tool));
  let pipSeen = false;
  return refs.map((r) => {
    const t = route(r), x = { reason: r.reason, value: r.value, how: r.how || {}, tool: (r.how || {}).tool || "" };
    if (t === "acknowledge" && both.has(x.tool)) return { ...x, route: "acksetup" };
    if (t === "setup" && both.has(x.tool)) return { ...x, route: "covered", text: "Acknowledge and Download above sets this up too." };
    if (t === "pip" && pipSeen) return { ...x, route: "covered", text: "The command above installs it too." };
    if (t === "pip") pipSeen = true;
    return { ...x, route: ACTIONS[t] ? t : "covered", text: "" };
  });
}

const licenseOf = (k, value) => ((k.components || []).find((c) => c.name === value) || {}).license || "";

/** Open the dialog for kind k (its manifest entry); ctx is the command's context (the open document). */
export function open(H, k, ctx = null) {
  const esc = H.esc;
  let rows = rowsOf(k), kind = k;
  const doc = ctx ? disabledReason({ ...docRule(H, k) }, ctx) : "";
  const body = document.createElement("div");
  body.className = "bns";
  const d = dialog({ id: ID, title: `${k.title}: Needs Setup`, body,
    foot: '<span class="bns-say" role="status"></span><button type="button" class="tb-btn-text" data-r="recheck">Recheck</button>'
      + '<button type="button" class="tb-btn-text primary" data-r="close">Close</button>' });
  const say = (text) => { d.querySelector(".bns-say").textContent = text; };
  const draw = () => {
    body.innerHTML = `<p class="bns-lead">${esc(kind.title)} runs once what it needs is set up here:</p>`
      + (doc ? `<p class="bns-doc">${esc(doc)}</p>` : "")
      + `<ol class="bns-rows">${rows.map((x, i) => {
        const lic = licenseOf(kind, x.value);
        return `<li class="bns-row" data-i="${i}" data-route="${esc(x.route)}"><p class="bns-why">${esc(x.reason)}</p>`
          + (lic ? `<p class="bns-lic">License: ${esc(lic)}</p>` : "")
          + `<div class="bns-act">${ACTIONS[x.route].html(x, esc)}</div>`
          + `<p class="bns-open"><button type="button" class="tb-btn-text" data-open aria-label="Open in Settings: ${esc(x.value)}">Open in Settings</button></p>`
          + '<p class="bns-out" role="status"></p></li>';
      }).join("")}</ol>`;
    body.querySelectorAll(".bns-row").forEach((li) => {
      const x = rows[Number(li.dataset.i)], ui = { out: (text) => { li.querySelector(".bns-out").textContent = text; }, recheck };
      const act = li.querySelector("[data-act]");
      if (act) act.addEventListener("click", () => ACTIONS[x.route].run(H, x, ui));
      const cp = li.querySelector("[data-copy]");
      if (cp) cp.addEventListener("click", () => copy(li.querySelector("code").textContent).then((ok) => ui.out(ok ? "Copied." : "Select the command and copy it.")));
      // Open in Settings: this dialog closes first (never two dialogs), then Settings › Install and set up opens at the
      // row of the same item (mace setup list's ids): a package on Python packages, a setup, download or program on
      // Builder tools, a key or an acknowledgment on Data access (a covered row goes where its own route goes)
      li.querySelector("[data-open]").addEventListener("click", () => {
        const t = x.route === "covered" ? x.how.route || "" : x.route;
        const page = t === "pip" ? "python" : t === "key" || t === "acknowledge" ? "access" : "builder";
        const id = t === "pip" ? String(x.value).toLowerCase().replace(/[-_.]+/g, "-") : t === "key" ? `${x.value}-key` : x.value;
        d.close();
        H.openSettings(`${page}:${id}`);
      });
    });
  };
  async function recheck() {
    say("Checking again…");
    const m = await reload(H);
    const now = m && (m.kinds || []).find((x) => x.id === kind.id);
    if (!m || !now) { say("The builders could not be listed again: try Recheck later."); return; }
    if (now.available !== false) {
      d.close();
      H.toast(`${now.title} is available now.`, "success");
      return;
    }
    kind = now;
    rows = rowsOf(now);
    draw();
    say("Still needed: the rows above.");
  }
  d.querySelector('[data-r="close"]').addEventListener("click", () => d.close());
  d.querySelector('[data-r="recheck"]').addEventListener("click", () => recheck());
  draw();
  return d;
}

async function copy(text) {
  try { if (navigator.clipboard && navigator.clipboard.writeText) { await navigator.clipboard.writeText(text); return true; } } catch (e) { /* not allowed here */ }
  return false;
}

/** Set Up <tool>… (and, academic, Acknowledge and Download…): the plan first, the setup only after Start. */
export async function setUp(H, x, academic, ui) {
  let lic = null, plan = [];
  try {
    await H.api(`builder/setup/${x.tool}`, { body: { plan: true } });
  } catch (e) {
    if (e.status !== 409 || !e.data) { ui.out(`The setup of ${x.tool} could not be asked: ${e.message}`); return; }
    lic = e.data.license || {};
    plan = e.data.plan || [];
  }
  if (!lic || !plan.length) {
    ui.out(`MACE cannot show what this setup does, so it is not started here: run mace build setup ${x.tool}${academic ? " --accept-academic-license" : ""} in a terminal.`);
    return;
  }
  if (!(await confirmPlan(H, x.tool, lic, plan, academic))) return;
  ui.out(`Setting up ${lic.label || x.tool}…`);
  try {
    await H.apiTask(`builder/setup/${x.tool}`, academic ? { accept: true, accept_academic: true } : { accept: true }, () => {});
  } catch (e) {
    ui.out(`Setting up ${lic.label || x.tool} stopped: ${e.message}${e.hint ? ` (${e.hint.split("\n").pop()})` : ""}`);
    return;
  }
  ui.out(`${lic.label || x.tool} is set up.`);
  await ui.recheck();
}

/** The plan, the license and (academic) its statement; resolves true only on the user's click on Start. */
export function confirmPlan(H, tool, lic, plan, academic) {
  return new Promise((resolve) => {
    let ok = false;
    const esc = H.esc, p = (t) => (t ? `<p>${esc(t)}</p>` : "");
    const old = document.getElementById("builder-needs-plan"); if (old && !old.open) old.remove();   // its late close event is not this opening's
    const d = dialog({ id: "builder-needs-plan", title: `Set Up ${lic.label || tool}`, narrow: true,
      body: `<ul class="bns-plan">${plan.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>`
        + (academic ? p(lic.text) + p(lic.statement) : `<p class="bns-lic">License: ${esc(lic.license || "")}</p>`),
      foot: '<button type="button" class="tb-btn-text" data-r="no">Cancel</button>'
        + `<button type="button" class="tb-btn-text${academic ? " danger" : " primary"}" data-r="yes">${academic ? "Acknowledge and Download" : "Start"}</button>`,
      onClose: () => resolve(ok) });
    d.querySelectorAll("[data-r]").forEach((b) => b.addEventListener("click", () => { ok = b.dataset.r === "yes"; d.close(); }));
    d.querySelector('[data-r="no"]').focus();
  });
}

/** Acknowledge…: the GUI's acknowledgment of one component (its license and statement first, nothing recorded before
 * the click on Acknowledge, which is never the default button). */
export async function acknowledge(H, x, ui) {
  let lic;
  try { await H.api(`builder/acknowledge/${x.tool}`, { body: {} }); } catch (e) {
    if (e.status !== 409 || !e.data || !e.data.license) { ui.out(`The acknowledgment could not be asked: ${e.message}`); return; }
    lic = e.data.license;
  }
  if (!lic) return;
  const { confirm } = await import("../fileops.js");
  const p = (t) => (t ? `<p>${H.esc(t)}</p>` : "");
  const old = document.getElementById("builder-acknowledge"); if (old && !old.open) old.remove();   // its late close event is not this opening's
  const ok = await confirm({ id: "builder-acknowledge", title: `Acknowledge ${lic.label || x.tool}`, yes: "Acknowledge", danger: true,
    body: p(lic.text) + p(lic.statement) + p(lic.where ? `MACE records the date in ${lic.where}.` : "") });
  if (!ok) return;
  try { await H.api(`builder/acknowledge/${x.tool}`, { body: { accept: true } }); } catch (e) { ui.out(`Not recorded: ${e.message}`); return; }
  ui.out("Acknowledged.");
  await ui.recheck();
}
