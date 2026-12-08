/* Charged systems (1.1.6): the charged-system switches of `mace convert` (cif2d12) and
 * `mace opt2d12` (--ion-charges, --net-charge, --site-states, --chemod, --fragment-bond-scale,
 * --spinlock, --spinlock-cycles; convert's --atomspin, the starting spin per CIF site), shared by
 * Calculation Setup and Batch Setup. The list, labels
 * and hints come from the server (setup/schema: charge_flags). The GUI sends them as switches only:
 * what they mean is the CLI's to check, and its refusal is shown in its own words. */
export const SECTION = "Charged system";

const NUM = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;

const SPINS = [["1", "1 (alpha)"], ["-1", "-1 (beta)"], ["0", "0"]];

/** The starting-spin rows ({key, name, spin}): one per element, one per CIF site label where an element's sites carry
 * several ("Ni1 (Ni)"), as Quantum ESPRESSO's starting magnetization rows; `sites` is the Setup run's site_labels. */
export function siteRows(sites) {
  const els = [...new Set((sites || []).map((s) => s.element))];
  return els.flatMap((el) => {
    const own = sites.filter((s) => s.element === el);
    if (own.length > 1) return own.map((s) => ({ key: s.label, name: `${s.label} (${el})`, spin: s.spin }));
    return [{ key: el, name: el, spin: own[0].spin }];
  });
}

function sitesHtml(d, value, sites, esc, prefix) {
  const cur = value && typeof value === "object" ? value : {};
  const rows = siteRows(sites).map((r, i) => {
    const has = Object.prototype.hasOwnProperty.call(cur, r.key);
    // an unset site says what is written there and where it comes from: the structure's spin (a magnetic CIF's) or the sites' "from" (a follow-up: the parent deck's), else nothing
    const unset = typeof r.spin === "number" ? `Not set: ${r.spin > 0 ? "+" : ""}${r.spin} from ${(sites.find((s) => s.from) || {}).from || "the structure"}` : "Not set";
    const opts = SPINS.map(([v, t]) => `<option value="${v}"${has && String(cur[r.key]) === v ? " selected" : ""}>${esc(t)}</option>`).join("");
    return `<tr><td><select id="${prefix}-${d.id}${i ? `-${i}` : ""}" data-charge="${esc(d.id)}" data-site="${esc(r.key)}" aria-label="${esc(d.label)} ${esc(r.name)}"`
      + ` aria-describedby="${prefix}-${d.id}-h"><option value=""${has ? "" : " selected"}>${esc(unset)}</option>${opts}</select></td>`
      + `<th scope="row" style="text-align:left;font-weight:500;padding:1px 0 1px 8px;white-space:nowrap">${esc(r.name)}</th></tr>`;
  }).join("");
  // the layout of Quantum ESPRESSO's per-site table (schema_form.js .sf-emap), which this pane does not load
  return `<table class="sf-emap cf-sites" style="border-collapse:collapse;flex:1 1 auto"><tbody>${rows}</tbody></table>`;
}

/** The text form of a site map ("Ni1=1,Ni2=-1", or "none") before the Setup run names the sites. */
const siteText = (v) => (v && typeof v === "object" ? Object.entries(v).map(([k, x]) => `${k}=${x}`).join(",") : String(v ?? ""));

/** One control per switch. layout "setup": the Setup panel's rows; "batch": Batch Setup's fields
 * (no site states or starting spins: they name atoms of one structure). `sites`: the structure's site labels
 * (the Setup run's site_labels) for the Starting spins row. */
export function rowsHtml(defs, flags, { esc, prefix, layout = "setup", sites = null }) {
  const f = flags || {};
  const batch = layout === "batch";
  return (defs || []).filter((d) => !batch || d.batch).map((d) => {
    const id = `${prefix}-${d.id}`;
    const set = d.id in f;
    const off = d.id === "fragment_bond_scale" && !("ion_charges" in f);
    const hint = off ? `Needs Find ions. ${d.hint}` : d.hint;
    const attrs = `id="${id}" data-charge="${esc(d.id)}" aria-describedby="${id}-h"`;
    // contract R4: an unset switch says what the CLI does without it (the server's not_set)
    const unset = d.not_set || "Not set";
    let ctl;
    if (d.kind === "choice" && d.choices.length === 1) {
      ctl = `<input type="checkbox" role="switch" ${attrs} aria-checked="${set}"${set ? " checked" : ""}>`;
    } else if (d.kind === "choice") {
      ctl = `<select ${attrs}${batch ? ' class="field"' : ""}><option value=""${set ? "" : " selected"}>${esc(unset)}</option>` +
        d.choices.map((c) => `<option value="${esc(c)}"${f[d.id] === c ? " selected" : ""}>${esc(c)}</option>`).join("") + "</select>";
    } else if (d.kind === "site_map" && sites && sites.length) {
      ctl = sitesHtml(d, f[d.id], sites, esc, prefix);
    } else if (d.kind === "site_map") {
      ctl = `<input ${attrs} class="mono${batch ? " field" : ""}" value="${esc(set ? siteText(f[d.id]) : "")}" `
        + `placeholder="${esc(unset)}" autocomplete="off" spellcheck="false">`;
    } else if (d.kind === "json") {
      ctl = `<textarea ${attrs} class="mono${batch ? " field" : ""}" rows="3" spellcheck="false" placeholder='[{"atom": 1, "shell_charges": [2, 0, 0, 0, 0]}]'>${esc(set ? f[d.id] : "")}</textarea>`;
    } else {
      ctl = `<input ${attrs} class="mono${batch ? " field" : ""}" inputmode="${d.kind === "int" ? "numeric" : "decimal"}" value="${esc(set ? String(f[d.id]) : "")}" ` +
        `placeholder="${esc(unset)}" autocomplete="off" spellcheck="false"${off ? " disabled" : ""}>`;
    }
    const sw = `<code class="cf-switch">${esc(d.switch)}</code>`;
    if (batch) {
      return `<div class="cf-field${set ? " changed" : ""}" data-charge-row="${esc(d.id)}"><label for="${id}">${esc(d.label)}</label>${ctl}` +
        `<span class="note" id="${id}-h">${sw} ${esc(hint)}</span></div>`;
    }
    return `<div class="cf-row${set ? " changed" : ""}" data-charge-row="${esc(d.id)}">
      <label for="${id}" class="su-l">${esc(d.label)}</label><div class="su-ctl">${ctl}</div>
      <div class="su-meta">${sw}</div><span class="su-h su-ro-h sf-meta" id="${id}-h"${hint ? "" : " hidden"}>${esc(hint)}</span></div>`;
  }).join("");
}

/** The value a control holds (undefined: the switch is not given). A number field keeps
 * text that is not a number, so the server names what is wrong with it. */
export function valueOf(def, el) {
  if (def.kind === "choice" && def.choices.length === 1) return el.checked ? def.choices[0] : undefined;
  if (def.kind === "site_map" && el.dataset.site !== undefined) {
    // every site's select of the row: {key: spin} of the ones set
    const out = {};
    for (const s of el.closest("[data-charge-row]").querySelectorAll("select[data-site]")) if (s.value !== "") out[s.dataset.site] = Number(s.value);
    return Object.keys(out).length ? out : undefined;
  }
  if (def.kind === "site_map") {
    // "Ni1=1,Ni2=-1" or "none"; text that is not pairs goes to the server as it is, which says what is wrong
    const raw = String(el.value || "").trim();
    if (!raw) return undefined;
    if (raw.toLowerCase() === "none") return "none";
    const out = {};
    for (const p of raw.split(/[\s,]+/).filter(Boolean)) {
      const m = /^([^=]+)=([-+]?[01])$/.exec(p);
      if (!m) return raw;
      out[m[1]] = Number(m[2]);
    }
    return out;
  }
  const raw = String(el.value || "").trim();
  if (!raw) return undefined;
  if (def.kind === "number" || def.kind === "int") return NUM.test(raw) ? Number(raw) : raw;
  return raw;
}

/** flags with one switch set (or removed); the fragment bond scale goes with Find ions. */
export function withValue(flags, key, value) {
  const out = { ...(flags || {}) };
  if (value === undefined) delete out[key]; else out[key] = value;
  if (!("ion_charges" in out)) delete out.fragment_bond_scale;
  return out;
}

/** "--chemod yes --net-charge -1": the switches as a command line shows them. */
export function argsText(defs, flags) {
  const q = (v) => (/[\s"'[\]{}]/.test(String(v)) ? `'${String(v).replace(/'/g, "'\\''")}'` : String(v));
  return (defs || []).filter((d) => d.id in (flags || {})).map((d) => {
    const v = flags[d.id];
    // a site map: one pair per switch, as the CLI takes them
    if (d.kind === "site_map" && v && typeof v === "object") return Object.entries(v).map(([k, x]) => `${d.switch} ${q(`${k}=${x}`)}`).join(" ");
    return `${d.switch} ${q(v)}`;
  }).join(" ");
}

/** Only the switches a batch takes. */
export function forBatch(defs, flags) {
  const ok = new Set((defs || []).filter((d) => d.batch).map((d) => d.id));
  return Object.fromEntries(Object.entries(flags || {}).filter(([k]) => ok.has(k)));
}
