/* Settings › Data access and licenses (mace setup acknowledgments; mace setup list --page access): whether the
 * Materials Project key and a Hugging Face sign-in are there (never their values), each academic acknowledgment the
 * user gave with its date and Withdraw…, an opt-in component not acknowledged only where a kind on this machine needs
 * it (with the page whose button acknowledges it), and the dated license acceptances, read-only. Withdraw… asks
 * POST install/withdraw without accept first, which answers what withdrawing does (MACE refuses the component again;
 * what is downloaded stays; results already made keep their tag and date), shows it, and withdraws only on the click
 * on Withdraw, never the default button. */
import { mountPage } from "./install_common.js";
import { command } from "./builder_needs.js";

const LINE = "Keys, sign-ins, the acknowledgments you gave and the licenses you accepted (<code>mace setup acknowledgments</code>). "
  + "MACE shows whether a key is set, never its value.";
const CONNECT = "With mace gui connect, set it in the cluster node's environment, where the MACE server runs.";

export async function mount(el, H, at) {
  let managed = false;
  try { managed = !!(await H.api("info")).managed; } catch (e) { /* a plain server */ }
  return mountPage(el, H, { page: "access", line: LINE, at,
    act: (r, esc) => actionOf(r, esc, managed),
    wire: (host, ctl) => {
      host.querySelectorAll("[data-withdraw]").forEach((b) => b.addEventListener("click", () =>
        withdraw(H, ctl, ctl.rows.find((r) => r.id === b.dataset.withdraw))));
      host.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => H.openSettings(b.dataset.goto)));
    } });
}

/** A row's control: Withdraw… for an acknowledgment; the page whose button acknowledges a component; the line to copy;
 * none for a dated license acceptance (a record of what was accepted, not withdrawn here). */
function actionOf(r, esc, managed) {
  const a = r.action || {};
  const where = a.where && !String(r.reason || "").includes(a.where) ? a.where : "";
  const said = where ? `<p class="bns-where">${esc(where)}</p>` : "";
  if (a.kind === "withdraw") {
    return `<button type="button" class="tb-btn-text" data-withdraw="${esc(r.id)}" aria-label="Withdraw the ${esc(r.label)} acknowledgment…">Withdraw…</button>`;
  }
  if (a.kind === "link" && a.link && !/^https?:/.test(a.link)) {
    return said + `<button type="button" class="tb-btn-text" data-goto="${esc(a.link)}" aria-label="${esc(`${a.label}: ${r.label}`)}">${esc(a.label)}</button>`;
  }
  if (r.state === "found") return "";
  const key = r.id === "materials-project-key" && managed ? `<p class="bns-where">${esc(CONNECT)}</p>` : "";
  if (a.command) return `<p class="ins-how small">${esc(a.label || "How to Install")}</p>` + command({ how: { command: a.command, where } }, esc) + key;
  return said + key;
}

/** Withdraw…: what it does first (the server's words), then the withdrawal only on the click on Withdraw. */
async function withdraw(H, ctl, r) {
  let info = null;
  try {
    await H.api("install/withdraw", { body: { id: r.id } });
  } catch (e) {
    if (e.status !== 409 || !e.data || !e.data.withdraw) { ctl.out(r.id, e.message); return; }
    info = e.data.withdraw;
  }
  if (!info) return;
  const { confirm } = await import("../fileops.js");
  // a closed dialog from the last opening goes: its close event may still be on its way and must not answer this one
  const old = document.getElementById("install-withdraw"); if (old && !old.open) old.remove();
  const ok = await confirm({ id: "install-withdraw", title: `Withdraw ${info.label}`, yes: "Withdraw", danger: true,
    body: `<p>${H.esc(info.text)}</p>` });
  if (!ok) return;
  let res;
  try {
    res = await H.api("install/withdraw", { body: { id: r.id, accept: true } });
  } catch (e) { ctl.out(r.id, `Not withdrawn: ${e.message}`); return; }
  const done = (res.withdrawn && res.withdrawn.done) || `Withdrawn. ${info.label} needs your acknowledgment again.`;
  H.toast(done, "success");
  await ctl.refresh();
  ctl.out(r.id, done);
}
