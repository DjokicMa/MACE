/* Playback speed, shared by the FREQ document's mode animation and a trajectory's Play: the Speed row of the
 * Inspector and the clock behind it. The clock draws on demand through requestAnimationFrame, at most FPS times a
 * second (or less, as its caller's gap asks), and waits while the tab is hidden or the window has no focus; it starts
 * again on focus or when the tab shows. Under reduced motion its callers do not start it by themselves. */

export const FPS = 30;

/** The Speed row: a range input with its readout ("1.0/s", "×8"). `attrs` adds attributes to the input (a tooltip,
 * aria-valuetext); without them the row is FREQ's as it was. */
export function speedRow({ id, min, max, step, value, text, attrs = "" }) {
  return `<label class="po-row"><span>Speed</span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"${attrs}><span class="po-u">${text}</span></label>`;
}

/** A clock: `tick(dt, now)` runs when at least `gap()` ms (less 1 ms of slack) passed since the last run, while
 * `active()` holds. start() and stop() turn it on and off; it waits by itself while the page is hidden or unfocused. */
export function playClock({ active, gap = () => 1000 / FPS, tick }) {
  let timer = 0, last = 0;
  function frame(now) {
    timer = 0;
    if (!active()) return;
    if (document.hidden || !document.hasFocus()) { last = now; return; }        // resumes on focus / visibility
    if (now - last >= gap() - 1) {
      const dt = now - last;
      last = now;
      tick(dt, now);
    }
    if (active() && !timer) timer = requestAnimationFrame(frame);
  }
  function start() { if (!timer) { last = performance.now(); timer = requestAnimationFrame(frame); } }
  function stop() { if (timer) { cancelAnimationFrame(timer); timer = 0; } }
  const wake = () => { if (active() && !timer && !document.hidden) { last = performance.now(); timer = requestAnimationFrame(frame); } };
  document.addEventListener("visibilitychange", wake);
  addEventListener("focus", wake);
  return { start, stop, running: () => !!timer };
}

/** A trajectory's Speed stops: ×¼ to ×1024, each twice the one before; ×1 is RATE frames a second. */
export const STOPS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
export const RATE = 10;
export const speedText = (m) => (m === 0.25 ? "¼" : m === 0.5 ? "½" : String(m));
/** frames a second at ×m, the stride (frames moved per drawn frame) that keeps the draws at FPS or under */
export function playRate(m) {
  const rate = RATE * m, stride = Math.max(1, Math.ceil(rate / FPS - 1e-9));
  return { rate, stride, draws: rate / stride };
}
/** "×8: 80 frames a second, one in 3 drawn" (the input's tooltip and aria-valuetext) */
export function speedWords(m) {
  const { rate, stride } = playRate(m);
  return `×${speedText(m)}: ${rate.toLocaleString("en-US")} frames a second${stride > 1 ? `, one in ${stride} drawn` : ""}`;
}
