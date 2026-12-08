/* The panel of Strain/Deform Cell… (cell.strain, BUILDER BK109): the generic dialog (builder_dialog.js) on the open
 * structure, with
 *  - Result: This structure (the default, as Supercell and Transform Cell: one undo step) or New tab, remembered per
 *    builder (builder_util.js). This structure applies the preview's strain to the open document through the
 *    editor's set_cell op: the new periodic vectors are the preview's cell_map times the document's own (a matrix in
 *    lattice terms, so it holds in any frame), the box of a non-periodic direction stays, and the atoms follow the
 *    cell or keep their positions as the form says. It waits for a preview that is up to date (Apply disabled);
 *  - a value left in a field another mode hides is reset (the build refuses a value of a field that does not apply).
 * The preview pane and the viewport's ghosts (the new cell's dashed outline) are the frame's own. */
import { open as openDialog } from "./builder_dialog.js";

/** The document's new cell: each periodic row i becomes Σ_j T[i][j] × periodic row j (T = the preview's cell_map). */
export function strainedCell(cell, pbc, T) {
  const per = [0, 1, 2].filter((k) => (pbc ? pbc[k] : true));
  if (!T || T.length !== per.length) return null;
  const out = cell.map((r) => r.slice());
  per.forEach((k, i) => {
    out[k] = [0, 1, 2].map((x) => per.reduce((s, kj, j) => s + T[i][j] * cell[kj][x], 0));
  });
  return out;
}

/** Open cell.strain (a manifest entry) in this panel. */
export async function open(H, kind) {
  let box = null;
  const opts = {
    results: ["inplace", "new"],
    defaultResult: "inplace",
    drawPreview(p, r, api) {
      // the frame drew its Result row before this answer: again, with it (This structure needs the cell map)
      const fr = api.frame;
      if (fr && !fr.closed && !fr.busy) setTimeout(() => { if (!fr.closed && !fr.busy) { fr.updateResult(fr.current()); fr.updateGo(); } }, 0);
      return p;
    },
    params(api, live) {
      const fresh = !!live && live.el.querySelector(".bp-view").dataset.state === "fresh";
      const info = fresh && live.last ? live.last.info : null, s = api.ed && api.ed.structure, fr = api.frame;
      const label = `Strain ${(info && info.strain_text) || ""}`.trim();
      const cell = info && s && s.cell ? strainedCell(s.cell, s.pbc, info.cell_map) : null;
      if (!cell) {
        // This structure applies the preview's strain: until a preview shows it, Apply waits
        const waiting = (fr.effective || fr.result) === "inplace";
        return { inPlace: { op: "set_cell", args: null, label }, ...(waiting ? { blocked: true } : {}) };
      }
      return { inPlace: { op: "set_cell", args: { matrix: cell, scale_atoms: info.atoms_follow !== false }, label } };
    },
  };
  const fr = await openDialog(H, kind, opts);
  if (!fr || !fr.dlg) return fr;
  fr.dlg.dataset.panel = "builder_strain";
  box = fr.dlg.querySelector(".bld-form");
  function dropHidden() {
    for (let k = 0; k < 10; k++) {
      const b = box && box.querySelector(".sf-field[hidden] [data-sf-reset]");
      if (!b) return;
      b.click();
    }
  }
  if (box) box.addEventListener("change", () => setTimeout(dropHidden, 0));
  return fr;
}
