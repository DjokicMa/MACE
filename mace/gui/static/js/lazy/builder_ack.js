/* F456-30: the GUI's acknowledgment of a Builder kind refused only by its licenses (licenses.ACK_HOW): loaded by
 * builder_dialog.js when such a kind is opened. */
/** A kind whose every refusal is a license one (each names the fix "acknowledge", licenses.ACK_FIX; builder_manifest.js keeps
 * its command enabled). */
export const isAckOnly = (kind) => kind.available === false && (kind.refusals || []).length > 0
  && kind.refusals.every((r) => r.fix === "acknowledge" && r.value);

/** Ask the user to acknowledge each component of a license-refused kind (POST builder/acknowledge/<c>: its license
 * and statement first; nothing is recorded unless they press Acknowledge, which is never the default button).
 * The kind's new manifest entry once all are recorded, false when the user cancels, null when a component takes
 * no acknowledgment (a key, say: the kind's reason is shown as before). */
export async function acknowledged(H, kind, title) {
  const { confirm } = await import("../fileops.js");
  for (const c of [...new Set(kind.refusals.map((r) => r.value))]) {
    let lic;
    try { await H.api(`builder/acknowledge/${c}`, { body: {} }); return null; } catch (e) {
      if (e.status !== 409 || !e.data || !e.data.license) return null;
      lic = e.data.license;
    }
    const p = (t) => (t ? `<p>${H.esc(t)}</p>` : "");
    const ok = await confirm({ id: "builder-acknowledge", title: `Acknowledge ${lic.label || c}`, yes: "Acknowledge", danger: true,
      body: p(lic.text) + p(lic.statement) + p(`${title} runs once you acknowledge this; its results are tagged ${lic.tag || "with the license"}.`)
        + p(lic.where ? `MACE records the date in ${lic.where}.` : "") });
    if (!ok) return false;
    await H.api(`builder/acknowledge/${c}`, { body: { accept: true } });
  }
  const { reload } = await import("./builder_manifest.js");
  const m = await reload(H);
  const k = m && (m.kinds || []).find((x) => x.id === kind.id);
  return k && k.available !== false ? k : null;
}
