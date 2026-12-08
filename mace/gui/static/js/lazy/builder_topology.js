/* The topology kinds' panel (BUILDER BK109, PB-S3): Build › Frameworks › Identify Topology (RCSR)… and
 * Identify Topology (CrystalNets.jl)… open the generic dialog (builder_dialog.js) on the open 3D structure, whose
 * pane shows the report instead of its JSON:
 *  - the net's names (RCSR's symbols, or CrystalNets.jl's), the interpenetration note, each net's vertex classes
 *    (count, coordination, coordination sequence, point symbol, what a vertex is made of) and td10, as
 *    Analysis › Structure Analysis › Topology shows them;
 *  - RCSR's identify: the organic building units' 2D drawings (RDKit's, in the theme's ink: builder_preview's
 *    themedSvg) and a "Show net" switch (CRYSTAL's switch) that draws the net over the structure in the viewport
 *    (viewport/topology_overlay.js), for the document the report came from only; it goes when the dialog closes;
 *  - every report's citation (RCSR's, or CrystalNets.jl's);
 *  - footer: Copy (the report as JSON), Save as… (<formula>_topology.json), Close (B11).
 * Budget: this file, the overlay and css/builder_topology.css each ≤ 20 KB gzip (BK88). */
import { open as openDialog } from "./builder_dialog.js";
import { loadCss } from "./lazy_util.js";
import { subs, formulaOf, themedSvg } from "./builder_preview.js";
import { createTopologyOverlay } from "../viewport/topology_overlay.js";

const css = loadCss(import.meta.url, "../../css/builder_topology.css");
const DOI = /doi:(\S+?)\.?$/;
let overlay = null;

function net(H) {
  if (overlay) return overlay;
  const S = H.shell(), M = () => (H.M ? H.M() : window.MACE);
  overlay = createTopologyOverlay({
    viewer: () => { const m = M(); return m && m.state && m.state.viewers ? m.state.viewers["viewer-main"] : null; },
    activeDocId: () => { const d = S.activeDoc ? S.activeDoc() : null; return d ? d.id : null; },
    cssVar: (k) => { const m = M(); return m && m.vpVar ? m.vpVar(k) : getComputedStyle(document.documentElement).getPropertyValue(k).trim(); },
    // the edit revision of the document the net was found for: an edit since hides it
    docRev: (id) => { const d = S.docById ? S.docById(id) : null; return d && S.editRev ? S.editRev(d) : null; },
    // the display range (the N × M × L cells): the net is drawn in each of its cells, as the atoms are
    display: (id) => {
      const d = S.docById ? S.docById(id) : null, st = d && H.structureOf ? H.structureOf(d) : null;
      const vo = S.viewOpts ? S.viewOpts() : null;
      return st && st.cell && vo ? { cell: st.cell, pbc: st.pbc || [true, true, true], box: vo.box } : null;
    },
  });
  return overlay;
}

/** Open `kind` (topology.identify or topology.crystalnets) in this panel. */
export async function open(H, kind) {
  await css;
  const S = H.shell(), doc = S.activeDoc && S.activeDoc();
  const docId = doc ? doc.id : null, title = doc ? doc.title : "";
  const fr = await openDialog(H, kind, {});
  if (!fr || !fr.dlg) return fr;
  const dlg = fr.dlg, live = dlg.__bp;
  dlg.dataset.panel = "builder_topology";
  dlg.classList.add("bt-dlg");
  const ov = net(H);
  const sync = () => { dlg.dataset.netShapes = String(ov.count()); };
  const off = ov.onChange(sync);
  const st = { report: null, on: false };
  dlg.addEventListener("close", () => { off(); ov.hide(); }, { once: true });
  if (!live) return fr;
  const shown = live.report.bind(live);
  live.report = (rr) => {
    shown(rr);
    if (!rr || !Array.isArray(rr.nets)) return;
    st.report = rr;
    live.text = JSON.stringify(rr, null, 1);
    live.format = "json";
    const copy = dlg.querySelector('.bld-foot [data-act="copy"]');
    if (copy) copy.dataset.copy = live.text;
    const rep = dlg.querySelector(".bp-report");
    rep.classList.add("bt-report");
    rep.innerHTML = view(H, rr, kind);
    const sw = rep.querySelector(".bt-net input");
    if (sw) {
      sw.checked = st.on;
      sw.setAttribute("aria-checked", String(st.on));
      sw.addEventListener("change", () => {
        st.on = sw.checked;
        sw.setAttribute("aria-checked", String(st.on));
        draw();
      });
    }
    draw();
  };
  function draw() {
    const r = st.report;
    if (st.on && r && r.overlay) ov.show(r.overlay, docId); else ov.hide();
    sync();
  }
  live.saveName = () => `${formulaOf((((H.editor() || {}).ed || {}).structure || {}).symbols) || title || "structure"}_topology.json`;
  return fr;
}

const esc = (H, s) => H.esc(String(s == null ? "" : s));
const num = (x, n) => (x == null || Number.isNaN(Number(x)) ? "–" : Number(x).toFixed(n));

/** The report's HTML: names, nets, building units, citation. */
function view(H, r, kind) {
  // EPINET's report (topology.epinet) has identify's shape, its own source, the license tag and the acknowledgment date
  const s = r.summary || {}, epi = r.source === "EPINET", rcsr = kind.id === "topology.identify" || epi;
  const names = (s.topologies || []).map((t) => `<b class="bt-name">${esc(H, t)}</b>`).join(", ") || "<b>unknown</b>";
  const src = epi ? "EPINET" : rcsr ? "RCSR" : `CrystalNets.jl${r.crystalnets && r.crystalnets.version ? ` ${esc(H, r.crystalnets.version)}` : ""}`;
  const head = [`${names} <span class="bt-src">(${src})</span>`];
  if (epi) head.push(`<span class="bt-src" data-o="license">${esc(H, r.license_tag)} · acknowledged ${esc(H, r.acknowledged)}</span>`);
  if (rcsr) head.push(`${r.vertices} vertices, ${r.edges} edges · ${esc(H, MODE[r.mode] || r.mode)}`);
  const note = s.note || (s.interpenetration > 1 ? `${s.interpenetration}-fold interpenetrated` : "");
  let html = `<div class="bt-head"><p class="bt-title">${head.join("<br>")}</p>`;
  if (rcsr && r.overlay) {
    html += `<span class="su-switch bt-net"><input type="checkbox" role="switch" aria-checked="false" aria-label="Show net">
      <span aria-hidden="true">Show net</span></span>`;
  }
  html += "</div>";
  if (note) html += `<p class="bt-note">${esc(H, note)}</p>`;
  if (rcsr) html += nets(H, r);
  else html += (r.nets || []).map((n, i) => `<p class="bt-line">${(r.nets.length > 1 ? `Subnet ${i + 1}: ` : "")}${n.topology
    ? `<b>${esc(H, n.topology)}</b>${(n.names || []).length > 1 ? ` (${esc(H, n.names.slice(1).join(", "))})` : ""}`
    : "not a named net"}</p><p class="bt-raw" title="${esc(H, n.text)}">${esc(H, clip(n.text, 160))}</p>`).join("");
  if (rcsr) html += units(H, r.units || []);
  html += epi ? `<p class="bt-hint bt-cite" data-o="citation">Reference nets: EPINET (CC BY-NC-SA 4.0, for non-commercial work). Please cite ${esc(H, r.citation)
    .replace(/doi:([^\s;]+)/g, (m, d) => `<a href="https://doi.org/${d}" target="_blank" rel="noopener">doi:${d}</a>`)}</p>` : cite(H, r.citation, rcsr);
  return html;
}

const MODE = { sbu: "building units", atoms: "atoms", all: "all atoms" };
const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
/** A point symbol with real superscripts ("6^2.8^2.10^2" -> "6².8².10²"). */
const sup = (t) => String(t).replace(/\^(\d+)/g, (m, d) => [...d].map((c) => SUP[c]).join(""));
const clip = (t, n) => (String(t).length > n ? String(t).slice(0, n - 1) + "…" : String(t));

function nets(H, r) {
  return (r.nets || []).map((n, i) => {
    const alt = (n.matches || []).slice(1).map((m) => m.name).join(", ");
    const per = n.periodicity === 3 ? "" : `${n.periodicity}-periodic, `;
    const line = `${(r.nets.length > 1 ? `Component ${i + 1}: ` : "")}${per}${n.topology ? `<b>${esc(H, n.topology)}</b>` : "not in the reference set"}`
      + `${alt ? ` (same sequences: ${esc(H, alt)})` : ""}${n.copies > 1 ? `, ${n.copies} interpenetrating copies` : ""} · td10 ${num(n.td10, 1)}`;
    const rows = (n.vertex_classes || []).map((c) => `<tr><td>${c.count}</td><td>${c.cn}</td><td class="bt-cs">${esc(H, (c.cs || []).join(" "))}</td>`
      + `<td>${c.point_symbol ? esc(H, `{${sup(c.point_symbol)}}`) : "–"}</td><td>${esc(H, (c.labels || []).slice(0, 4).map(subs).join(", "))}</td></tr>`).join("");
    return `<p class="bt-line">${line}</p><table class="bt-table"><thead><tr><th>Count</th><th>CN</th><th>Coordination sequence</th>`
      + `<th>Point symbol</th><th>Made of</th></tr></thead><tbody>${rows}</tbody></table>`;
  }).join("") + '<p class="bt-hint">Identification compares coordination sequences (10 shells); a few different nets share them.</p>';
}

function units(H, list) {
  if (!list.length) return "";
  const cards = list.map((u) => {
    const charge = u.charge ? ` · charge ${u.charge < 0 ? "−" : "+"}${Math.abs(u.charge)}` : "";
    const pic = u.svg ? `<img alt="${esc(H, `2D drawing of ${u.label}`)}" src="data:image/svg+xml;charset=utf-8,${encodeURIComponent(themedSvg(u.svg))}">`
      : `<p class="bt-hint">${esc(H, u.note || "No drawing")}</p>`;
    return `<figure class="bt-unit">${pic}<figcaption><b>${esc(H, subs(u.label))}</b> · <span>${u.count} per cell</span>${charge ? ` · <span>${charge.slice(3)}</span>` : ""}</figcaption></figure>`;
  }).join("");
  return `<p class="bt-sub">Building units</p><div class="bt-units">${cards}</div>`;
}

function cite(H, text, rcsr) {
  if (!text) return "";
  const m = DOI.exec(text), body = esc(H, text);
  const linked = m ? body.replace(esc(H, `doi:${m[1]}`), `<a href="https://doi.org/${esc(H, m[1])}" target="_blank" rel="noopener">doi:${esc(H, m[1])}</a>`) : body;
  const what = rcsr ? `Net symbols and reference nets: <a href="http://rcsr.net" target="_blank" rel="noopener">RCSR</a>. Please cite `
    : "Topology by CrystalNets.jl. Please cite ";
  return `<p class="bt-hint bt-cite" data-o="citation">${what}${linked}</p>`;
}
