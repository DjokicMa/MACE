/* Settings › Advanced: cluster defaults (1.1.6). The site settings MACE writes into job
 * scripts, as `mace site` shows them (every value with where it comes from), and edits
 * made by running the CLI itself: `mace site set KEY VALUE`, `mace site unset KEY` and
 * `mace site --init` (site_routes.py). Its words are the answer; nothing is written while
 * MACE GUI is open to the network. */
let H = null, host = null, data = null, last = null, busy = false;

export async function mount(el, handle) {
  H = handle; host = el;
  host.addEventListener("click", onClick);
  host.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.id === "cd-value") { e.preventDefault(); edit("set"); } });
  await load();
}

async function load() {
  try { data = await H.api("site/settings"); } catch (e) { data = { error: e.message }; }
  render();
}

function render() {
  if (!host || !host.isConnected) return;
  const { esc, icon } = H;
  if (!data) { host.innerHTML = `<p class="muted">Loading…</p>`; return; }
  if (data.error) { host.innerHTML = `<p class="set-note" role="alert">${esc(data.error)}</p>`; return; }
  const off = !!data.network;
  const key = (host.querySelector("#cd-key") || {}).value || "", val = (host.querySelector("#cd-value") || {}).value || "";
  const dis = off || busy ? " disabled" : "";
  host.innerHTML = `<p class="set-folder-file">What MACE writes into every job script it makes, here and in the CLI.
      ${data.exists ? `Your site settings: <code>${esc(data.path || "")}</code>.` : `There is no <code>${esc(data.path || "site.toml")}</code> yet: every value is built in.`}
      Each change runs <code>mace site</code> itself.</p>` +
    (off ? `<p class="set-note" role="note">Changing the cluster defaults is turned off while MACE GUI is open to the network. They can still be read here; change them with <code>mace site set</code> in a shell.</p>` : "") +
    `<h4 class="set-sub" id="cd-now">Now in effect <span class="muted small">(<code>${esc(data.command)}</code>; the origin of each value is in brackets)</span></h4>
    <pre class="cd-text mono" tabindex="0" aria-labelledby="cd-now" data-part="site-text">${esc(data.text || "")}</pre>
    <h4 class="set-sub">Change a setting</h4>
    <div class="cd-form" role="group" aria-label="Change a site setting">
      <label class="f" for="cd-key">Key<input class="field mono" id="cd-key" list="cd-keys" value="${esc(key)}" placeholder="resources.ntasks" autocomplete="off" spellcheck="false"${dis}></label>
      <datalist id="cd-keys">${(data.keys || []).map((k) => `<option value="${esc(k)}"></option>`).join("")}</datalist>
      <label class="f" for="cd-value">Value<input class="field mono" id="cd-value" value="${esc(val)}" placeholder="16" autocomplete="off" spellcheck="false"${dis}></label>
      <div class="cd-acts"><button type="button" class="tb-btn-text primary" data-cd="set"${dis}>${icon("check")}<span>Set</span></button>
        <button type="button" class="tb-btn-text" data-cd="unset"${dis}>${icon("rotate-ccw")}<span>Unset</span></button></div>
    </div>
    <p class="muted small">Set writes <code>mace site set KEY VALUE</code> into your site.toml (created when absent, its comments kept); Unset removes the line.</p>
    ${accountRow(dis)}
    <div class="set-actions"><button type="button" class="tb-btn-text" data-cd="no_account"${dis}>${icon("minus")}<span>No Account Line</span></button>
      <span class="muted small">Runs <code>mace site set slurm.account ""</code>: job scripts get no <code>#SBATCH -A</code> line and SLURM charges your default account.</span></div>
    ${data.exists ? "" : `<div class="set-actions"><button type="button" class="tb-btn-text" data-cd="init"${dis}>${icon("plus")}<span>Create site.toml</span></button>
      <span class="muted small">Runs <code>mace site --init</code>: every setting commented out, ready to edit.</span></div>`}
    <div class="cd-result" aria-live="polite" data-part="site-result">${last ? resultHtml(last) : ""}</div>`;
}

// your SLURM accounts here (describe()'s account.choice, the list mace submit asks from): one chooser, in the words of
// the terminal's question and the Submit dialog's; Use runs mace site set slurm.account NAME (or "" for no line)
function accountRow(dis) {
  const { esc, icon } = H;
  const ch = data.account_choice, cur = data.account || {};
  if (!ch || !(ch.accounts || []).length) return "";
  const sel = cur.set ? (cur.value || "") : ch.proposal;
  const opts = ch.accounts.map((a) => { const tags = [a.default && "your SLURM default", a.open && "open"].filter(Boolean);
    return `<option value="${esc(a.name)}"${a.name === sel ? " selected" : ""}>${esc(a.name)}${tags.length ? ` (${esc(tags.join(", "))})` : ""}</option>`; }).join("")
    + `<option value=""${sel === "" ? " selected" : ""}>${esc(ch.none)}</option>`;
  return `<div class="set-actions" role="group" aria-label="Your SLURM account" data-part="account-choice">
      <label class="f" for="cd-acct">Account<select class="field mono" id="cd-acct"${dis}>${opts}</select></label>
      <button type="button" class="tb-btn-text" data-cd="account"${dis}>${icon("check")}<span>Use This Account</span></button>
      <span class="muted small">${ch.ask ? "You have more than one SLURM account here. Which should your job scripts name? " : ""}Runs <code>mace site set slurm.account NAME</code>.</span></div>`;
}

function resultHtml(r) {
  const { esc } = H;
  return `<p class="${r.ok ? "cd-ok" : "cd-bad"}"><code>${esc(r.command || "")}</code>: ${r.ok ? "done" : `the CLI refused (exit ${esc(String(r.code))})`}</p>` +
    (r.output ? `<pre class="cd-out mono">${esc(r.output)}</pre>` : "");
}

async function edit(action) {
  if (busy || !data || data.network) return;
  let key = (host.querySelector("#cd-key") || {}).value || "", value = (host.querySelector("#cd-value") || {}).value || "";
  if (action === "account") {           // the chooser: a name, or "" for no account line
    value = (host.querySelector("#cd-acct") || {}).value || "";
    key = "slurm.account";
    action = value ? "set" : "no_account";
  }
  busy = true; render();
  try {
    const r = await H.api("site/edit", { body: { action, key: key.trim(), value: value.trim(), root_gen: data.root_gen } });
    last = r;
    data = r.settings || data;
    H.toast(r.ok ? `${r.command}: done` : `${r.command}: refused`, r.ok ? "success" : "error");
  } catch (e) {
    last = { ok: false, command: action === "init" ? "mace site --init" : action === "no_account" ? "mace site set slurm.account ''" : `mace site ${action} ${key.trim()}`, code: "-", output: e.message };
    H.toast(e.message, "error");
  } finally {
    busy = false;
    render();
  }
}

function onClick(e) {
  const b = e.target.closest("[data-cd]");
  if (b && !b.disabled) edit(b.dataset.cd);
}
