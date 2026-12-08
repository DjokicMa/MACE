/* The protein cartoon (1.1.7): ribbons for helices, arrows for strands and tubes for the coil, drawn by the vendored
 * 3Dmol's cartoon style (no spline code of MACE's own) as one extra model on the structure view's viewer, for the
 * document on screen. Its atoms are the backbone atoms 3Dmol's cartoon reads (N, CA, C and O of a protein residue;
 * P and C4' of a nucleotide, drawn as a tube), with the PDB fields it needs (atom name, residue name and number,
 * chain, secondary structure) from the document's chain and residue names (the payload's residues, BK110) and the
 * secondary structure the bio.secondary kind assigns (mace/builder/bio_ss.py). The model is not pickable: picking,
 * the selection and measurements stay on the structure layer's atoms. The structure view draws a new layer set after
 * every change (viewport/scene.js removes every model), so the caller draws the cartoon again after each
 * "mace-scene" event (viewport/pores.js createOverlay's rule). A viewer without the cartoon style never breaks the
 * view: draw() answers why it drew nothing. Loaded with lazy/builder_bio.js, never at boot. */

export const ATOMS = { protein: ["N", "CA", "C", "O"], nucleic: ["P", "C4'"] };
/* level of detail (design values): above HIGH_MAX residues High draws as Medium, above TRACE_MAX the shape is the Trace */
export const HIGH_MAX = 2000, TRACE_MAX = 10000;
/* 3Dmol's curve subdivision per level (its cartoonQuality; 10 is its default) */
export const QUALITY = { low: 5, medium: 10, high: 20 };
/* 3Dmol's ribbon thickness (its default, Å) */
const THICKNESS = 0.4;

/** What the cartoon of these names and states draws: one atom per backbone atom of each polymer residue in a shown
 * chain, in the report's order. `states`: {chains: [{chain, residues: [group], ss}]} (the kind's report). */
export function cartoonAtoms(s, residues, states, { chainsOff = null } = {}) {
  const at = new Map();
  residues.of.forEach((k, i) => {
    if (k < 0) return;
    const g = residues.groups[k];
    if (!at.has(g)) at.set(g, {});
    const names = at.get(g), lab = residues.labels[i];
    if (!(lab in names)) names[lab] = i;
  });
  // where the structure view draws each atom's home copy (geom/core.js displayList: fractional × cell, not wrapped
  // here, so a protein crystal's molecule stays whole: one cartoon, for the home cell)
  const C = s.cell, F = s.frac;
  const xyz = (i) => {
    const f = F[i];
    return [0, 1, 2].map((k) => f[0] * C[0][k] + f[1] * C[1][k] + f[2] * C[2][k]);
  };
  const out = [];
  let residuesDrawn = 0;
  for (const c of states.chains) {
    if (chainsOff && chainsOff.has(c.chain)) continue;
    let resi = 0, last = null;
    c.residues.forEach((g, k) => {
      const names = at.get(g);
      if (!names) return;
      const kind = ATOMS.protein.every((n) => n in names) ? "protein" : ATOMS.nucleic.some((n) => n in names) ? "nucleic" : null;
      if (!kind) return;
      const [, resn, seq] = g.split(":");
      const num = parseInt(seq, 10);
      // 3Dmol breaks the cartoon where the residue numbers jump: a gap in the chain's numbering stays a gap
      resi = last === null || !Number.isFinite(num) ? resi + 1 : resi + Math.max(1, Math.min(num - last, 2));
      last = Number.isFinite(num) ? num : null;
      residuesDrawn += 1;
      for (const name of ATOMS[kind]) {
        if (!(name in names)) continue;
        const i = names[name], p = xyz(i);
        out.push({ elem: s.symbols ? s.symbols[i] : name[0], x: p[0], y: p[1], z: p[2], atom: name, resn, resi, chain: c.chain || "A",
          ss: kind === "protein" ? c.ss[k] || "c" : "c", hetflag: false, bonds: [], index: out.length, serial: out.length + 1,
          properties: { base: i, cartoon: true } });
      }
    });
  }
  return { atoms: out, residues: residuesDrawn };
}

/** The cartoon layer of one viewer: draw(…) replaces it, clear() removes it. */
export function createCartoon({ viewer }) {
  let model = null;
  const v = () => { try { return viewer(); } catch (e) { return null; } };
  function clear(render = false) {
    const vw = v();
    // only while the viewer still holds it: after the scene removed every model, its id may be another model's
    if (model && vw) { try { if (vw.getModel(model.getID()) === model) vw.removeModel(model); } catch (e) { /* gone with the scene */ } }
    model = null;
    if (render && vw) vw.render();
  }
  /** Draw the cartoon; answers {atoms, residues, shape, quality, simplified} or {error}. `look`: the cartoon.*
   * values ({shape, width, coilRadius, arrows, opacity, quality}); `colorOf(atom)`: a color for each atom. */
  function draw({ s, residues, states, look, colorOf, chainsOff = null }) {
    clear();
    const vw = v();
    if (!vw || !s || !residues || !states) return { error: "Nothing to draw" };
    const { atoms, residues: n } = cartoonAtoms(s, residues, states, { chainsOff });
    let shape = look.shape || "ribbon", quality = look.quality || "medium", simplified = "";
    if (n > TRACE_MAX && shape !== "trace") { shape = "trace"; simplified = `Drawn as the Trace above ${TRACE_MAX.toLocaleString("en-US")} residues`; }
    else if (n > HIGH_MAX && quality === "high") { quality = "medium"; simplified = `Simplified above ${HIGH_MAX.toLocaleString("en-US")} residues`; }
    if (!atoms.length) { vw.render(); return { atoms: 0, residues: 0, shape, quality, simplified }; }
    const r = Math.max(0.05, Number(look.coilRadius) || 0.3);
    const base = { colorfunc: colorOf, opacity: Math.min(1, Math.max(0.1, Number(look.opacity) || 1)), arrows: look.arrows !== false };
    const spec = shape === "trace" ? { ...base, style: "trace", thickness: r }
      : shape === "tube" ? { ...base, style: "oval", ribbon: true, thickness: 2 * r }
        : { ...base, style: "rectangle", thickness: THICKNESS };
    try {
      model = vw.addModel(undefined, undefined, { cartoonQuality: QUALITY[quality] || QUALITY.medium });
      model.addAtoms(atoms);
      model.setStyle({}, { cartoon: spec });
      if (shape === "ribbon") {
        // the helices' width and the coil's (3Dmol's own widths otherwise: 1.3 Å helix and strand, 0.5 Å coil);
        // strands keep 3Dmol's widths so their arrowheads stay wider than the strand
        const w = Math.min(4, Math.max(0.2, Number(look.width) || 1.3));
        model.setStyle({ ss: "h" }, { cartoon: { ...spec, width: w } });
        model.setStyle({ ss: "c" }, { cartoon: { ...spec, width: 2 * r } });
        if (!base.arrows) model.setStyle({ ss: "s" }, { cartoon: { ...spec, width: w } });
      }
      model.maceCartoon = true;
      vw.render();
    } catch (e) {
      clear();
      return { error: `The cartoon could not be drawn: ${e && e.message ? e.message : e}` };
    }
    return { atoms: atoms.length, residues: n, shape, quality, simplified };
  }
  return { draw, clear, model: () => model };
}
