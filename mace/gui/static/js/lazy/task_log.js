/* A task with a live log, shared by the pages of Settings › Install and set up (ML potentials, Python packages):
 * H.apiTask(path, body) runs it; its log streams into dlg's logSel, its result (onDone) or its error into resultSel.
 * While it runs dlg carries data-task; when it ends dlg gets the event "mlip-idle" and the page's own onRefresh runs.
 * Canceled (tasks/<id>/cancel), the result reads canceledText: a sentence, or a function of the ended task; onFail
 * (if given) sees the error of a task that did not succeed, before its words are shown. */
export function runTask(H, dlg, path, body, { logSel, resultSel, onDone, onRefresh, canceledText, onFail }) {
  const log = dlg.querySelector(logSel), out = dlg.querySelector(resultSel);
  let taskId = null;
  log.hidden = false; out.hidden = true;
  const p = H.apiTask(path, body, (t) => {
    taskId = t.id; dlg.dataset.task = t.id;
    if (t.log) { log.textContent = t.log; log.scrollTop = log.scrollHeight; }
  });
  p.then((r) => {
    out.hidden = false; out.className = "mlip-result";
    onDone(r, out);
    onRefresh();
  }).catch((e) => {
    out.hidden = false; out.className = "mlip-result bad";
    const t = e.task || {};
    if (onFail) onFail(e);
    if (t.log) log.textContent = t.log;
    out.textContent = e.state === "canceled" ? (typeof canceledText === "function" ? canceledText(t) : canceledText) : (e.message || "It failed");
    onRefresh();
  }).finally(() => { delete dlg.dataset.task; dlg.dispatchEvent(new Event("mlip-idle")); });
  return { cancel: () => { if (taskId) H.api(`tasks/${taskId}/cancel`, { body: {} }).catch(() => {}); } };
}
