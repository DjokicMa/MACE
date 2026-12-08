/* Frames on demand for a LAMMPS dump read from its file (properties/frames at=): loaded with the first such dump, so
 * the page's first load does not carry it. app.js hands over what it uses of it (init). */
let A = null;          // app.js: api, q, setting, state, frameOut, $
export function init(app) {
  A = app;
  return { onDemand, fetchFrames, dumpGrown, frameText };
}
/* Frames on demand (a dump read from its file, properties/frames at=): every frame of the file has its place on the
 * Step slider. The frames the open read stay (t.index, with their table rows); any other is read when it is shown,
 * the frames beside it asked ahead, and the page keeps at most "Frames shown by Auto" atom positions of them (the
 * oldest read go first; never the frame on screen). t.frames and t.labels are by the frame's place in the file. */
function onDemand(t, r) {
  const frames = new Array(r.n), labels = new Array(r.n);
  t.index.forEach((k, i) => { frames[k] = t.frames[i]; labels[k] = t.labels[i]; });
  Object.assign(t, { ondemand: true, n: r.n, steps: r.steps, frames, labels, fetched: new Map() });
}
/** The frames start, start + every, ... below stop, and stop − 1 (the route's own range), read once: each frame's
 * promise waits in t.pending until the reply places it. */
function fetchFrames(t, start, stop, every = 1) {
  const at = stop - start === 1 ? String(start) : `${start}:${stop}:${every}`;
  const p = A.api("properties/frames?" + A.q({ path: t.path, at, shape: "structure" })).then((r) => placeFrames(t, r));
  const ks = [];
  for (let k = start; k < stop; k += every) ks.push(k);
  if (ks[ks.length - 1] !== stop - 1) ks.push(stop - 1);
  for (const k of ks) {
    if (t.frames[k] || t.pending.has(k)) continue;
    const pk = p.then(() => t.frames[k]);
    t.pending.set(k, pk);
    pk.then(() => { if (t.pending.get(k) === pk) t.pending.delete(k); }, () => { if (t.pending.get(k) === pk) t.pending.delete(k); });
  }
  return p;
}
function placeFrames(t, r) {
  if (Number.isInteger(r.n) && r.n > t.n) growDump(t, r.n);
  (r.index || []).forEach((k, j) => {
    if (t.frames[k] || !r.structures || !r.structures[j]) return;
    t.frames[k] = { ...r.structures[j], path: t.path, energy_ev: (r.energy_ev || [])[j] ?? null };
    t.labels[k] = (r.label || [])[j] || "";
    if (k !== t.n - 1) t.fetched.set(k, (t.frames[k].cart || []).length);      // the last frame stays, as the open's
  });
  const placed = new Set(r.index || []);
  // the bound: the frames read on demand hold at most "Frames shown by Auto" atom positions
  const bound = Number(A.setting("files.atomFramesShown", 250000)) || 250000;
  let held = 0;
  for (const a of t.fetched.values()) held += a;
  for (const [k, a] of t.fetched) {
    if (held <= bound) break;
    // the frame on screen and the comparison's reference stay (js/lazy/traj_cmp.js)
    if ((k === A.state.frame && A.state.traj === t) || k === t.refAt || placed.has(k)) continue;
    t.fetched.delete(k);
    delete t.frames[k];
    held -= a;
  }
}
/** The dump grew while it was open (a running job): the slider reaches its new frames. */
function growDump(t, n) {
  t.frames.length = n; t.labels.length = n; t.n = n;
  delete t.outCh;
  if (A.state.traj !== t) return;
  A.$("#o-frame").max = n - 1;
  const tb = A.$("#o-dump-table");
  if (tb) tb.dataset.frames = String(n);
  A.frameOut(t, A.state.frame);
}
/** Did the dump grow since it was read? (its last frame asked again: the reply holds the file's frame count now) */
async function dumpGrown(t) {
  const n0 = t.n;
  try { await fetchFrames(t, t.n - 1, t.n, 1); } catch (e) { return false; }
  return t.n > n0;
}
/** A dump read on demand: "Frame 6 of 100,000 · timestep 5000" with the reader's own word ("Frame" for MD, "Step" for
 * an optimization's dump) and the file's count as it is now; the open's energy and time after it when energy. */
function frameText(t, i, energy = true) {
  const parts = String((t.labels || [])[i] || "").split(" · "), m = /^timestep (\S+)$/.exec(parts[1] || "");
  const word = (/^(\S+) \d+ of /.exec(parts[0] || (t.labels || [])[0] || "") || [0, "Frame"])[1];
  const ts = m ? m[1] : stepAt(t, i), short = `${word} ${i + 1} of ${t.n}${ts !== null && ts !== undefined ? ` · timestep ${ts}` : ""}`;
  return energy && parts.length > 2 ? [short, ...parts.slice(2)].join(" · ") : short;
}
/** The TIMESTEP of a dump's frame k from the open's steps ({first, stride} or the list); null when it does not say. */
function stepAt(t, k) {
  const s = t.steps;
  if (!s) return null;
  if (Array.isArray(s)) return k < s.length ? s[k] : null;
  return k < t.n || !s.stride ? s.first + k * s.stride : null;
}
