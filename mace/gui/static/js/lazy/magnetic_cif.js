/* Save Structure as Magnetic CIF… (MAG-SPEC §4.9 (c)), loaded on first use: the file name (<stem>.mcif, written
 * beside the document), the server's magnetic_cif route (the structure and its starting spins, by the save rules; an
 * existing file asks Replace? as Save As does), then the new file opened with Setup on it. */
import { ask } from "./save_dialog.js";

export const NOT_CARRIED = "The input's other settings are not saved in a magnetic CIF.";

/** Asks the name and writes the magnetic CIF of the document at `path`; `then(saved)` opens it (Setup on it).
 * Resolves the saved path, or null when nothing was written. */
export async function save(H, path, then) {
  const stem = path.split("/").pop().replace(/\.[^.]+$/, "");
  const body = document.createElement("div");
  body.innerHTML = `<label class="f">File name<input class="field" data-k="name" spellcheck="false" autocomplete="off" aria-label="File name"></label>
    <p class="note">${H.esc(NOT_CARRIED)}</p>`;
  const input = body.querySelector("input");
  input.value = `${stem}.mcif`;
  const go = await ask(H, { id: "save-mcif", title: "Save Structure as Magnetic CIF", body,
    buttons: [["cancel", "Cancel"], ["save", "Save", true]] });
  if (go !== "save") return null;
  const name = input.value.trim();
  const post = (overwrite) => H.api("magnetic_cif", { body: { path, name, overwrite } });
  try {
    let r = await post(false);
    if (r.exists) {
      const again = await ask(H, { id: "save-replace", title: "Replace?", body: `<p>${H.esc(r.exists)} already exists. Replace it?</p>`,
        buttons: [["cancel", "Cancel"], ["replace", "Replace", true]] });
      if (again !== "replace") return null;
      r = await post(true);
    }
    await then(r.saved);
    return r.saved;
  } catch (e) {
    H.toast(e.message || String(e), "error");
    return null;
  }
}
