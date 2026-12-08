/* Build › Transform Cell… (plan T7): spglib's primitive or conventional
 * standard cell, or the Niggli-reduced cell, or (PB-SYM D-8) another setting,
 * origin or axes of the same space group, which keeps every atom where it is
 * (a slab: its layer group's standard setting and origin on CRYSTAL's axes).
 * The preview draws the new cell's outline over the atoms, its atoms as ghosts
 * and its a′ b′ c′ axes; the readout says what changes ("8 → 2 atoms · a 4.212
 * → 2.978 Å · Fm-3m kept", or "Now: P b n m (No. 62). CRYSTAL reads No. 62 as
 * P n m a."). In place by default (one undo step "Transform to Primitive",
 * "Transform to P n m a"). The setting rows come from the structure's own
 * symmetry payload (mace.gui.structures.setting_rows), the list `mace analyze
 * symmetry` prints. */
import { openBuilder, fmtN, stemOf } from "./builder_util.js";
import { dialog } from "../ui.js";

const KINDS = [["primitive", "Primitive", "prim"], ["conventional", "Conventional", "conv"], ["niggli", "Niggli reduced", "niggli"],
  ["setting", "Setting or origin", "setting"]];
// mace.builder.cell SETTING_HELP, SETTING_HINT, SETTING_RESET (the kind's own texts)
const HELP = "Another setting, origin or axes of the same space group; keeps every atom where it is";
const HINT = "CRYSTAL decks are always written in the standard setting";
const RESET = "Tags, magnetic moments, constraints and atom names are reset.";

// Read this file as… (PB-SYM b2, cif_setting): the texts of mace.gui.structures READ_AS_*
const READ_AS = "Read this file as…";
const READ_AS_HINT = "Use this when the file does not say which setting its coordinates are in. The atoms are built again from the file's records.";
const READ_AS_NO_CIF = "Read as… needs a structure opened from a CIF file";

/** The rows of Read this file as… for a CIF (GET /api/read-as): the settings that fit first, the reading the
 * document holds marked "(as read now)"; a row whose atoms overlap is shown disabled with the reason. */
export async function readAsRows(H, path, session) {
  if (!path || !/\.cif$/i.test(path)) return { rows: [], reason: READ_AS_NO_CIF };
  const q = new URLSearchParams({ path, ...(session ? { session } : {}) });
  return H.api("read-as?" + q.toString());
}
const rowOption = (H, r) => `<option value="${H.esc(r.value)}"${r.fits ? "" : " disabled"}${r.fits ? "" : ` title="${H.esc(r.reason || "")}"`}>${
  H.esc(r.label)}${r.now ? " (as read now)" : ""}${r.fits ? "" : " (atoms overlap)"}</option>`;

/** The Read this file as… group of the dialog: enabled for a document opened from a CIF without operators and
 * not edited since; "Read" is one undo step "Read as P b n m" (editor op read_as). */
async function readAsGroup(H, api, host) {
  const sel = host.querySelector(".tr-readas-setting"), go = host.querySelector(".tr-readas-go");
  const note = host.querySelector(".tr-readas-note"), ed = api.ed;
  let r;
  // a session still opening (a file just read through Read as…) is the reading the rows mark "as read now"
  if (ed && ed.opening) await ed.opening.catch(() => null);
  try { r = await readAsRows(H, api.d.path, ed && ed.srv && ed.srv.session); } catch (e) { r = { rows: [], reason: e.message }; }
  if (r.reason || !r.rows.length) {              // disabled: its reason in place of the list and the button
    note.textContent = r.reason || READ_AS_NO_CIF;
    sel.closest(".bld-row").hidden = true;
    return;
  }
  sel.innerHTML = r.rows.map((x) => rowOption(H, x)).join("");
  const pick = r.rows.find((x) => x.fits && !x.now) || r.rows.find((x) => x.fits);
  if (pick) sel.value = pick.value;
  sel.disabled = false; go.disabled = !pick;
  go.addEventListener("click", async () => {
    const row = r.rows.find((x) => x.value === sel.value), name = row.label.replace(/ \(.*\)$/, "");
    api.frame.teardown();
    try { await api.E.api.edit(ed, "read_as", { setting: row.value }, { label: `Read as ${name}`, wait: true }); }
    catch (e) { H.toast(`${READ_AS} ${e.message}`, "error"); }
    api.frame.close();
  });
}

/** A CIF whose open was refused (its setting cannot be told): the list of its settings, then the file opened in
 * the one chosen (the open error's "Read as…" button). */
export async function chooseAndOpen(H, path) {
  const r = await readAsRows(H, path, null);
  if (r.reason || !r.rows.length) { H.toast(r.reason || READ_AS_NO_CIF, "error"); return null; }
  const d = dialog({ id: "readas-dlg", title: `${READ_AS} ${path.split("/").pop()}`, narrow: true,
    body: `<p class="bld-note">${READ_AS_HINT}</p><div class="bld-row"><span>Setting</span><select class="tr-readas-setting" aria-label="${READ_AS}">${
      r.rows.map((x) => rowOption(H, x)).join("")}</select></div>`,
    foot: `<span class="grow"></span><button class="tb-btn-text" data-act="cancel">Cancel</button><button class="tb-btn-text primary" data-act="read">Read</button>` });
  d.classList.add("readas-dialog");
  const value = await new Promise((resolve) => {
    d.querySelector('[data-act="cancel"]').addEventListener("click", () => d.close());
    d.querySelector('[data-act="read"]').addEventListener("click", () => { const v = d.querySelector("select").value; resolve(v); d.close(); });
    d.addEventListener("close", () => resolve(null), { once: true });
  });
  return value ? H.openPath(path, { cif_setting: value }) : null;
}

const periodic = (s) => (s.pbc || [true, true, true]).filter(Boolean).length;

/** The setting rows of a structure: a crystal's settings of its group, a slab's one row, else none. */
function settingRows(s) {
  const y = s.symmetry || {};
  if (periodic(s) === 3) return y.settings || [];
  if (periodic(s) === 2) return (y.layer_group && y.layer_group.settings) || [];
  return [];
}

/** "Now: P b n m (No. 62). CRYSTAL reads No. 62 as P n m a." (a slab: its layer group's row) */
function nowLine(s) {
  const y = s.symmetry || {};
  if (periodic(s) === 2) return y.layer_group ? `Now: ${y.layer_group.label}.` : "";
  if (!y.setting || !y.crystal_reads_as) return "";
  const own = y.setting.symbol ? y.setting.symbol : y.setting.label;
  const reads = y.crystal_reads_as.label.replace(/^No\. \d+ as /, "");
  return `Now: ${own} (No. ${y.number}). CRYSTAL reads No. ${y.number} as ${reads}.`;
}

export function open(H, opts = {}) {
  let kind = opts.kind || "primitive", last = null, setting = opts.setting || null;
  return openBuilder(H, {
    id: "transform", title: "Transform Cell", route: "build/standardize", defaultResult: "inplace", primary: "Create",
    render(host, api) {
      const s = api.structure(), rows = settingRows(s), flat = periodic(s) === 2;
      if (flat) kind = "setting";                     // a slab: only the layer group's own setting
      if (!setting || !rows.some((r) => r.value === setting)) {
        const other = rows.find((r) => !r.current);
        setting = (other || rows[0] || { value: "standard" }).value;
      }
      host.innerHTML = `<div class="bld-row"><span>Cell</span><span class="segment" role="radiogroup" aria-label="Cell" style="display: inline-grid; grid-template-columns: repeat(2, auto)">${KINDS.map(([k, t]) =>
        `<button type="button" role="radio" data-k="${k}" aria-checked="${k === kind}"${(flat && k !== "setting") || (k === "setting" && periodic(s) < 2) ? " hidden" : ""}>${t}</button>`).join("")}</span></div>
        <div class="bld-row tr-setrow"${kind === "setting" ? "" : " hidden"}><span>Setting</span><select class="tr-setting" aria-label="Setting">${rows.map((r) =>
          `<option value="${H.esc(r.value)}"${r.value === setting ? " selected" : ""}>${H.esc(r.label)}${r.current ? " (this cell)" : ""}</option>`).join("")}</select></div>
        <p class="bld-note" data-k="note"></p>`;
      // the second group, below the move's readout: it changes the atoms, the move above never does
      const frame = api.frame, old = frame.dlg && frame.dlg.querySelector(".tr-readas");
      if (old) old.remove();
      const group = document.createElement("div");
      group.className = "tr-readas";
      group.setAttribute("role", "group");
      group.setAttribute("aria-labelledby", "tr-readas-h");
      group.innerHTML = `<div class="bld-row"><b id="tr-readas-h" style="white-space: nowrap">${READ_AS}</b></div>
          <div class="bld-row"><span>Setting</span><select class="tr-readas-setting" aria-label="${READ_AS}" disabled></select>
          <button type="button" class="tb-btn-text tr-readas-go" disabled>Read</button></div>
          <p class="bld-note tr-readas-note">${READ_AS_HINT}</p>`;
      (frame.readout || host).after(group);
      readAsGroup(H, api, group);
      host.querySelectorAll("button[data-k]").forEach((b) => b.addEventListener("click", () => {
        kind = b.dataset.k;
        host.querySelectorAll("button[data-k]").forEach((x) => x.setAttribute("aria-checked", String(x.dataset.k === kind)));
        host.querySelector(".tr-setrow").hidden = kind !== "setting";
        last = null; api.changed();
      }));
      const sel = host.querySelector(".tr-setting");
      sel.addEventListener("change", () => { setting = sel.value; last = null; api.changed(); });
    },
    params(api) {
      const d = api.d, s = api.structure(), t = KINDS.find((k) => k[0] === kind);
      const note = api.frame.params.querySelector('[data-k="note"]');
      const L = s.lattice, y = s.symmetry || {};
      if (kind === "setting") {
        const rows = settingRows(s), row = rows.find((r) => r.value === setting) || { value: setting, name: setting };
        note.textContent = `${HELP}. ${HINT}. ${RESET}`;
        const low = y.rod_group || y.point_group;
        const now = nowLine(s) || (low ? low.label : "");
        const ro = `<p>${H.esc(now)}</p>` + (last ? `<p><b>${fmtN(last.before)}</b> → <b>${fmtN(last.n)}</b> atoms${
          last.change ? ` · ${H.esc(last.change)}` : " · already in this setting"}</p>` : "<p>…</p>");
        return { params: { kind, setting: row.value, symprec: api.ed ? api.ed.symprec : 1e-3 }, n: last ? last.n : s.numbers.length,
          name: `${stemOf(d.title)}_${row.value}`, label: `Transform ${d.title} to ${row.name}`, readout: ro,
          inPlace: { op: "transform", args: { kind, setting: row.value }, label: `Transform to ${row.name}` } };
      }
      note.textContent = kind === "niggli"
        ? "The shortest, most orthogonal cell of the same lattice (Niggli); the atoms are mapped into it"
        : "spglib's standard setting of the space group";
      const ro = last ? `<p><b>${fmtN(last.before)}</b> → <b>${fmtN(last.n)}</b> atoms · a <b>${L.a.toFixed(3)}</b> → <b>${last.a.toFixed(3)}</b> Å · ${
        y.available ? `${H.esc(y.international)} kept` : "group unknown"}</p>` : "<p>…</p>";
      const name = `${stemOf(d.title)}_${t[2]}`;
      return { params: { kind, symprec: api.ed ? api.ed.symprec : 1e-3 }, n: last ? last.n : s.numbers.length, name,
        label: `Transform to ${t[1]} of ${d.title}`, readout: ro,
        inPlace: { op: "transform", args: { kind }, label: `Transform to ${t[1]}` } };
    },
    drawPreview(r, api, core) {
      if (r.preview || r.cell) {
        const c = r.cell, a = Math.hypot(...c[0]);
        const n0 = api.structure().numbers.length;
        const change = (r.info && r.info.change) || "";
        const changed = !last || last.n !== r.n || Math.abs(last.a - a) > 1e-9 || last.change !== change;
        last = { n: r.n, a, before: n0, change };
        if (changed) setTimeout(() => api.changed(), 0);
      }
      return { kind: "transform", atoms: r.preview ? core.decodePacked(r.preview) : null, cell: r.cell, triad: true };
    },
  });
}
