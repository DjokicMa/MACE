/* The Builder's topology net over the structure (Build › Frameworks › Identify Topology…): the underlying net a
 * topology report holds (its vertices as spheres at frac · cell, its edges as sticks to the neighbor in the
 * image cell), in the viewport's accent color, as Analysis › Structure Analysis draws its net (pores.js).
 *
 * The pattern of pores.js's createOverlay, for one net: drawn only for the document the report was computed for
 * and while that document is unedited since (``foreign``/``stale``), drawn again after each "mace-scene" (the
 * structure layer removes every shape), hidden when another document is shown and back with its own; drawn in
 * each cell of the display range (cell_tiles.js), built once for the cell. Loaded with its panel, never at boot. */

import { keepBuilt } from "./shape_cache.js";
import * as MQ from "./mesh_quality.js";
import { tile, tileShifts } from "./cell_tiles.js";

const RADIUS = 0.45, STICK = 0.12;     // Å: the Analysis net's sphere and stick (pores.js)

/** One net overlay. ``viewer()`` the structure view's 3Dmol viewer, ``activeDocId()`` the shown document,
 * ``cssVar(name)`` a theme token, ``docRev(id)`` a document's edit revision, ``display(id)`` its display range
 * ({cell, pbc, box}, as pores.js takes it; none: the net's cell alone). */
export function createTopologyOverlay({ viewer, activeDocId, cssVar, docRev = null, display = null }) {
  let it = null;                       // { data: {frac, edges, cell}, doc, rev, shapes }
  const listeners = new Set();
  const css = (k, d) => { try { return (cssVar && cssVar(k)) || d; } catch (e) { return d; } };
  const v = () => { try { return viewer(); } catch (e) { return null; } };
  const changed = (why) => listeners.forEach((f) => { try { f(why); } catch (e) { /* a listener's own trouble */ } });

  function stale(x) {
    if (x.rev != null && docRev) { try { return docRev(x.doc) !== x.rev; } catch (e) { return false; } }
    return false;
  }
  function foreign(x) { return (activeDocId && activeDocId() !== x.doc) || stale(x); }
  function drop() {
    const vw = v();
    if (it && vw) it.shapes.forEach((s) => { try { vw.removeShape(s); } catch (e) { /* gone with the scene */ } });
    if (it) it.shapes = [];
  }
  function shiftsOf(x) {
    let dsp = null;
    try { dsp = display ? display(x.doc) : null; } catch (e) { dsp = null; }
    return tileShifts(x.data.cell, (dsp && dsp.pbc) || [true, true, true], dsp && dsp.box).shifts;
  }
  function draw(render = true) {
    const vw = v();
    if (!it || !vw) return;
    drop();
    if (!foreign(it)) {
      const d = it.data, L = d.cell, f2c = (f) => [0, 1, 2].map((k) => f[0] * L[0][k] + f[1] * L[1][k] + f[2] * L[2][k]);
      const shifts = shiftsOf(it), add = (s) => { if (s) it.shapes.push(keepBuilt(tile(s, shifts))); };
      const col = css("--accent", ""), q = MQ.SPHERE[MQ.presetOf()];
      const pos = d.frac.map(f2c);
      pos.forEach((p) => add(vw.addSphere({ center: { x: p[0], y: p[1], z: p[2] }, radius: RADIUS, color: col, quality: q })));
      d.edges.forEach(([a, b, t]) => {
        const p = pos[a], e = f2c(d.frac[b].map((x, k) => x + t[k]));
        add(vw.addCylinder({ start: { x: p[0], y: p[1], z: p[2] }, end: { x: e[0], y: e[1], z: e[2] }, radius: STICK, color: col,
          fromCap: 1, toCap: 1 }));
      });
    }
    if (render) vw.render();
  }

  /** Draw ``data`` ({frac, edges, cell}: a report's ``overlay``) for document ``doc`` at its edit revision now. */
  function show(data, doc) {
    drop();
    let rev = null;
    if (docRev) { try { rev = docRev(doc); } catch (e) { rev = null; } }
    it = data && data.cell && Array.isArray(data.frac) ? { data, doc, rev, shapes: [] } : null;
    draw();
    changed("show");
    return !!it;
  }
  /** Take the net away (the panel's switch off, or the panel closed). */
  function hide() {
    const vw = v();
    drop();
    it = null;
    if (vw) vw.render();
    changed("hide");
  }
  /** How many shapes are on screen now (0 while its document is not shown). */
  const count = () => (it ? it.shapes.length : 0);
  const shown = () => !!it && it.shapes.length > 0;
  function onChange(f) { listeners.add(f); return () => listeners.delete(f); }

  const onScene = () => { if (it) { it.shapes = []; draw(); } };
  const onSwitch = () => { if (it) { draw(); changed("switch"); } };
  document.addEventListener("mace-scene", onScene);
  document.addEventListener("mace-doc-switch", onSwitch);
  function dispose() {
    hide();
    document.removeEventListener("mace-scene", onScene);
    document.removeEventListener("mace-doc-switch", onSwitch);
    listeners.clear();
  }
  return { show, hide, count, shown, onChange, dispose, redraw: onScene };
}
