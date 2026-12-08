/* The Basic / Advanced switch of one option-form section (round 52: "a basic/advanced selection like inspector has
 * ... for that section"). The state of every section of every code is one profile entry, ui.setupTier
 * ({"<code>|<section id>": "basic" | "advanced"}; a Builder form's code is "builder:<kind id>", CRYSTAL's "crystal"),
 * so it follows the profile as the Setup folds do (ui.setupCollapsed). Basic is the default. The markup is the
 * Inspector's (inspector_tiers.js): a segment of two radio buttons and, in Basic, a last-row "N more in Advanced". */
import * as profile from "../profile.js";

export const KEY = "setupTier";
export const TIERS = ["basic", "advanced"];

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);
const slot = (code, sec) => `${code || ""}|${sec || ""}`;

/** The tier of section `sec` of `code`'s form: "basic" unless "advanced" was picked. */
export function tierOf(code, sec) {
  const t = (profile.ui(KEY, {}) || {})[slot(code, sec)];
  return t === "advanced" ? "advanced" : "basic";
}

/** Keep `tier` for section `sec` of `code` (Basic is the default, so it is kept as no entry). */
export function setTier(code, sec, tier) {
  if (!TIERS.includes(tier)) throw new Error(`no section tier ${tier}`);
  const all = { ...(profile.ui(KEY, {}) || {}) };
  if (tier === "basic") delete all[slot(code, sec)]; else all[slot(code, sec)] = tier;
  profile.setUi(KEY, all);
}

/** The switch for the section header (after its title); `label` is the section's label. */
export function switchHtml(code, sec, label, tier) {
  const t = tier || tierOf(code, sec);
  return `<span class="segment su-tier" role="radiogroup" aria-label="${esc(label)} detail" data-su-tier-sec="${esc(sec)}">`
    + TIERS.map((x) => `<button type="button" role="radio" data-su-tier="${x}" aria-checked="${t === x}">${x === "basic" ? "Basic" : "Advanced"}</button>`).join("")
    + `</span>`;
}

/** The section's last row in Basic: the count of the Advanced rows it hides. */
export function moreHtml(n) {
  return `<button type="button" class="tier-more" data-su-more="1" data-n="${n}" title="Show this section's Advanced settings">${n} more in Advanced</button>`;
}

/** The Advanced rows of section element `sec` its visible_when shows (a row inside another Advanced row counted with
 * it): a section whose Advanced rows are all hidden draws no switch, as there is nothing to reveal (b43c). */
export function shownAdvanced(sec) {
  return [...sec.querySelectorAll('[data-sf-tier="advanced"]')]
    .filter((x) => !x.hidden && !(x.parentElement && x.parentElement.closest('[data-sf-tier="advanced"]'))).length;
}
