/* Settings › Programs and codes (mace setup list --page programs): the codes MACE runs (the visible codes of mace
 * codes: CRYSTAL23, Quantum ESPRESSO and LAMMPS today), the programs MACE uses (xtb, DFTB+ and its Slater-Koster set,
 * Zeo++, ffmpeg) and the QE pseudopotential families, each with where MACE finds it or what to do when it does not.
 * MACE installs none of them: Check runs mace site check for the codes (POST submit/site-check, never a test job);
 * Set Module or Folder… runs mace site set (POST site/edit, refused while MACE GUI is open to the network); a program's
 * Copy field holds one runnable line for this environment or none (then its words and its upstream page). */
import { dialog } from "../ui.js";
import { mountPage } from "./install_common.js";
import { command } from "./builder_needs.js";

const LINE = "Codes and programs MACE uses but does not install: where MACE finds each one, and what to do when it does "
  + "not (<code>mace setup list --page programs</code>).";
const PSEUDO = "MACE never downloads pseudopotentials: install one from a tarball you downloaded";
const PSEUDO_LINE = "mace qe pseudo install FAMILY --from-tarball PATH";
let said = "";      // the last Check's outcome, kept while the page redraws

const codesOf = (s) => ((s && s.rows) || []).filter((r) => r.group === "codes").map((r) => r.id);

export function mount(el, H, at) {
  const say = (text) => { said = text; const s = el.querySelector(".ins-say"); if (s) s.textContent = text; };
  return mountPage(el, H, { page: "programs", line: LINE, at,
    buttons: (s, esc) => `<button type="button" class="tb-btn-text primary" data-ins="check" aria-label="Check the codes (mace site check)"${
      codesOf(s).length ? "" : " disabled"}>Check</button><span class="ins-say small" role="status">${esc(said)}</span>`,
    act: (r, esc) => actionOf(r, esc),
    wire: (host, ctl) => {
      host.querySelector('[data-ins="check"]').addEventListener("click", (e) => check(H, ctl, e.currentTarget, say));
      host.querySelectorAll("[data-site]").forEach((b) => b.addEventListener("click", () =>
        siteDialog(H, ctl, ctl.rows.find((r) => r.id === b.dataset.site))));
      // the families MACE has; one that is not bundled is installed from a tarball the user downloaded (words only)
      const note = document.createElement("p");
      note.className = "ins-note small";
      note.innerHTML = `${ctl.esc(PSEUDO)} (<code>${ctl.esc(PSEUDO_LINE)}</code>).`;
      const fam = host.querySelector('table[aria-labelledby="ins-g-programs-pseudopotentials"]');
      if (fam) fam.after(note); else host.querySelector(".ins-pane").append(note);
    } });
}

/** A row's control: a code's Set Module or Folder…; a program's one line to copy, or its words and upstream page. */
function actionOf(r, esc) {
  const a = r.action || {};
  if (r.group === "codes") {
    return `<button type="button" class="tb-btn-text" data-site="${esc(r.id)}" aria-label="Set the module or folder of ${esc(r.label)}…">Set Module or Folder…</button>`;
  }
  if (r.state === "found") return "";
  // the reason is already in the status cell: the same words are not said twice
  const where = a.where && !String(r.reason || "").includes(a.where) ? a.where : "";
  if (!a.command && !where && !a.link) return "";
  return (a.command ? `<p class="ins-how small">${esc(a.label || "How to Install")}</p>` : "")
    + command({ how: { command: a.command, where, link: a.link } }, esc);
}

/** Check: mace site check for the visible codes, never with a test job (no_sbatch); the rows are read again after. */
async function check(H, ctl, btn, say) {
  btn.disabled = true;
  say("Checking… (mace site check)");
  let r;
  try {
    r = await H.apiTask("submit/site-check", { codes: codesOf(ctl.state), no_sbatch: true });
  } catch (e) {
    say(`mace site check stopped: ${e.message}`);
    btn.disabled = false;
    return;
  }
  const sm = ((r && r.report) || {}).summary || {};
  said = `Checked ${new Date().toISOString().slice(0, 10)} (mace site check): ${sm.ok || 0} OK · ${sm.warn || 0} warnings · ${sm.fail || 0} failed.`;
  await ctl.refresh(true);          // the rows as the check left them, the outcome beside Check
  say(said);
}

/** Set Module or Folder…: mace site set modules.<code> MODULE and <code>.bin_dir FOLDER, each only when filled in. */
async function siteDialog(H, ctl, r) {
  const esc = ctl.esc;
  let site;
  try { site = await H.api("site/settings"); } catch (e) { ctl.out(r.id, e.message); return; }
  const keys = [[`modules.${r.id}`, "Module", `The module MACE loads before it runs ${r.label}`],
    [`${r.id}.bin_dir`, "Folder", `The folder that holds ${r.label}'s programs`]];
  const d = dialog({ id: "install-site", title: `Set Module or Folder: ${r.label}`, narrow: true,
    body: keys.map(([k, label, help], i) => `<label class="fo-label" for="install-site-${i}">${esc(label)}</label>
      <input class="field" id="install-site-${i}" data-key="${esc(k)}" type="text" spellcheck="false" autocomplete="off" aria-describedby="install-site-h${i}">
      <p class="muted small" id="install-site-h${i}">${esc(help)} (<code>mace site set ${esc(k)}</code>).</p>`).join("")
      + '<p class="ins-site-err small" role="alert"></p>',
    foot: '<button type="button" class="tb-btn-text" data-r="no">Cancel</button><button type="button" class="tb-btn-text primary" data-r="yes" disabled>Save</button>' });
  const yes = d.querySelector('[data-r="yes"]'), fields = [...d.querySelectorAll("[data-key]")];
  fields.forEach((f) => f.addEventListener("input", () => { yes.disabled = !fields.some((x) => x.value.trim()); }));
  d.querySelector('[data-r="no"]').addEventListener("click", () => d.close());
  yes.addEventListener("click", async () => {
    yes.disabled = true;
    d.querySelector(".ins-site-err").textContent = "";
    fields.forEach((f) => f.removeAttribute("aria-invalid"));
    const outs = [];
    for (const f of fields.filter((x) => x.value.trim())) {
      let res;
      try {
        res = await H.api("site/edit", { body: { action: "set", key: f.dataset.key, value: f.value.trim(), root_gen: site.root_gen } });
      } catch (e) { res = { ok: false, output: e.message }; }
      if (!res.ok) {
        d.querySelector(".ins-site-err").textContent = res.output || `mace site set ${f.dataset.key}: refused`;
        f.setAttribute("aria-invalid", "true");
        yes.disabled = false;
        return;
      }
      outs.push(String(res.output || "").trim());
    }
    d.close();
    ctl.out(r.id, outs.filter(Boolean).join(" "));
  });
}
