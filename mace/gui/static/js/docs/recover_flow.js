/* The Recover flow shared by the Jobs panel (a failed job, or Recover
 * Failed… for the folder) and the Workflows view (one failed step): show
 * what `mace recover --dry-run` would do (the cause and the change of each
 * calculation, how many jobs it resubmits; its own text folded under
 * Details), confirm with the command a run uses, ask separately about jobs
 * that ended too long ago (the queue manager does not resubmit those by
 * itself), then run `mace recover --yes` and say what it resubmitted. The
 * server answers both routes the same way (recover.py); the words are the
 * dry run's own (each entry's error_text, fix and why).
 *
 * o: {preview(): the preview task's answer, run(body): the run task's answer,
 *     title: the dialog's title, one: true for one step (singular wording)} */
import { dialog, esc } from "../ui.js";

const jobs = (n) => `${n} job${n === 1 ? "" : "s"}`;

/* why an entry is not resubmitted, in the dry run's words (its why), else its state's */
function notWhy(e, p) {
  if (e.why) return e.why;
  if (e.state === "stale") return `it ended more than ${p.stale_days} days ago; the next question asks about it`;
  if (e.state === "limit") return "the retry limit is reached";
  if (e.state === "manual") return "it needs a person";
  if (e.state === "blocked") return e.blocked || "";
  return "";
}

/* the dialog: resolves true for Resubmit (or Continue), false for Keep As Is, Close or Escape */
function ask(p, o) {
  const entries = p.entries || [];
  const live = !!(p.ready || p.stale);
  // with nothing to resubmit, the entry's why is the reason Resubmit is grayed
  const off = live ? "" : (entries.map((e) => e.why).find(Boolean) || "mace recover found nothing it can resubmit");
  let whyId = false;
  const whyLine = (e) => {
    const w = e.state === "ready" ? "" : notWhy(e, p);
    if (!w) return "";
    let id = "";
    if (!live && !whyId && w === off) { whyId = true; id = ' id="recover-why"'; }
    return `<div class="rec-why" data-part="why">Not resubmitted: <span${id}>${esc(w)}</span></div>`;
  };
  const one = (e) => `<div class="rec-one">
      <div data-part="cause">Cause: ${esc(e.error_text || e.error_type || "not known")}</div>
      <div data-part="change">Change: ${esc(e.fix || "none")}</div>${whyLine(e)}</div>`;
  const table = () => `<table class="rec-table"><thead><tr><th>Calculation</th><th>Cause</th><th>Change</th></tr></thead><tbody>${
    entries.map((e) => `<tr><td data-part="calc">${esc(`${e.material_id || e.calc_id} · ${e.calc_type || ""}`)}</td>
      <td data-part="cause">${esc(e.error_text || e.error_type || "not known")}</td>
      <td><span data-part="change">${esc(e.fix || "none")}</span>${whyLine(e)}</td></tr>`).join("")}</tbody></table>`;
  const count = p.ready ? `Resubmits ${jobs(p.ready)}` : "Nothing would be resubmitted";
  const lead = live ? `This runs: ${p.run_argv.join(" ")}`
    : `mace recover found nothing it can resubmit${o.one ? " for this step" : ""}.`;
  const body = `<p class="rec-lead">${esc(lead)}</p>
    ${entries.length === 1 ? one(entries[0]) : entries.length ? table() : ""}
    <p class="rec-count" data-part="count">${esc(count)}</p>
    <details class="rec-raw"><summary>Details</summary><pre class="confirm-pre">${esc(p.text || "")}</pre></details>`;
  const yes = p.ready ? (o.one ? "Resubmit" : `Resubmit ${p.ready}`) : live ? "Continue" : "Resubmit";
  const foot = live
    ? `<button type="button" class="tb-btn-text" data-r="no">Keep As Is</button><button type="button" class="tb-btn-text primary" data-r="yes">${esc(yes)}</button>`
    : `<button type="button" class="tb-btn-text primary" data-r="no">Close</button><button type="button" class="tb-btn-text" data-r="yes" disabled title="${esc(off)}"${whyId ? ' aria-describedby="recover-why"' : ""}>${esc(yes)}</button>`;
  return new Promise((resolve) => {
    let ok = false;
    const d = dialog({ id: "recover-dialog", title: o.title, body, foot, onClose: () => resolve(ok) });
    d.classList.add("rec-dlg");
    d.querySelectorAll("[data-r]").forEach((b) => b.addEventListener("click", () => { ok = b.dataset.r === "yes" && live; d.close(); }));
    if (!whyId && !live) {
      // the why is in no line of the summary (no entry): the grayed button carries it as its own description
      const s = document.createElement("span");
      s.id = "recover-why"; s.hidden = true; s.textContent = off;
      d.querySelector(".dlg-foot").appendChild(s);
      d.querySelector("[data-r=yes]").setAttribute("aria-describedby", "recover-why");
    }
  });
}

export async function recoverFlow(h, o) {
  const { toast } = h;
  const p = await o.preview();
  if (!p || p.error) { toast((p && p.error) || "The preview failed", "error"); return null; }
  if (p.network && (p.ready || p.stale)) toast("Recovering jobs is turned off while MACE GUI is open to the network", "warning");
  if (!(await ask(p, o))) return null;
  let stale = false;
  if (p.stale) {
    stale = await h.confirm(o.one
      ? { title: "Resubmit an Old Job?", body: `It ended more than ${p.stale_days} days ago; the queue manager does not resubmit those by itself. Resubmit it anyway?`,
        yes: "Resubmit It", no: "Leave It", defaultNo: true }
      : { title: "Resubmit Old Jobs Too?", body: `${p.stale} of them ended more than ${p.stale_days} days ago; the queue manager does not resubmit those by itself. Resubmit them too?`,
        yes: "Resubmit Them", no: "Leave Them", defaultNo: true });
  }
  if (!p.ready && !stale) return null;
  const r = await o.run({ preview_id: p.preview_id, include_stale: stale });
  if (!r || r.error) { toast((r && r.error) || "mace recover failed", "error"); return r; }
  const done = (r.results || []).filter((x) => x.status === "submitted");
  const not = (r.results || []).filter((y) => y.status !== "submitted");
  if (done.length) toast(`Resubmitted ${o.one ? "as job " : ""}${done.map((x) => x.job_id).join(", ")}`, "success");
  else if (!not.length) toast("Nothing was resubmitted", "warning");
  // one toast per calculation that was not resubmitted, with the run's reason
  for (const x of not) toast(`${x.calc_id}: nothing was resubmitted: ${x.why}`, "warning");
  return r;
}
