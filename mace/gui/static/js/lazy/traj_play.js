/* A trajectory's Play, its Playback section and Go to (a LAMMPS dump or an extended XYZ): loaded with the first
 * trajectory that needs them, so the page's first load does not carry them. shell.js hands over what they use of
 * it (init); a CRYSTAL run keeps shell.js's 700 ms a step and has no Go to. */
import { $, esc } from "../ui.js";
import * as settings from "../settings.js";
import { loadCss } from "./lazy_util.js";
import { playClock, playRate, speedRow, speedText, speedWords, STOPS } from "../playspeed.js";

// the rules of Go to and the Playback line come with this module; shell.js waits for them before the first use
export const ready = loadCss(import.meta.url, "../../css/traj_play.css");
const M = () => window.MACE;
let S = null;          // shell.js: pieces, trajSteps, trajStep, refresh, syncTransport, timer (its playTimer)
export function init(shell) { S = shell; return { playing: () => play.on, playStart, playStop, playbackPiece, gotoPart, grow }; }
/** Last on a dump read from its file: ask whether the dump grew (a running job) and go on to its new last frame. */
function grow(t) {
  if (t.growing) return;
  t.growing = true;
  M().dumpGrown(t).then((grew) => { t.growing = false; if (grew && M().state.traj === t) S.trajStep(Infinity); });
}
/* A trajectory's Play (a LAMMPS dump or an extended XYZ; a CRYSTAL run keeps 700 ms a step): the Speed of the
 * Inspector's Playback section, ×1 = 10 frames a second over the slider's frames, on FREQ's clock (js/playspeed.js:
 * at most 30 draws a second, waiting while the page is hidden or unfocused). Above 30 frames a second it steps over
 * frames; a frame not read yet is skipped, never waited for, and the frames ahead are asked in ranges (at most four
 * requests open). The Playback line says what is really drawn. */
const play = { on: false, pos: 0, log: [], t0: 0, open: 0, ahead: 0, clock: null };
const speedOf = (t) => {
  if (t && t.speed === undefined) { const m = Number(settings.get("trajectory.playSpeed")); t.speed = STOPS.includes(m) ? m : 1; }
  return t ? t.speed : 1;
};
function playStart() {
  const t = M().state.traj;
  play.on = true; M().state.playing = true; S.timer(-1);          // -1: the clock plays (trajPlaying, the button)
  play.pos = Number($("#o-frame").value); play.log = []; play.t0 = performance.now(); play.ahead = 0;
  if (!play.clock) play.clock = playClock({ active: () => play.on, gap: () => 1000 / playRate(speedOf(M().state.traj)).draws, tick: playTick });
  play.clock.start();
  rateLine(t);
  S.refresh(); S.syncTransport();
}
function playStop() {
  play.on = false; M().state.playing = false; S.timer(0);
  if (play.clock) play.clock.stop();
  const r = $("#tr-rate");
  if (r) r.hidden = true;
  S.refresh(); S.syncTransport();
  document.dispatchEvent(new CustomEvent("mace-play-stopped"));
}
function playTick(dt, now) {
  const t = M().state.traj, n = S.trajSteps(), el = $("#o-frame");
  if (!t || !t.dump || !n || !el) { playStop(); return; }
  const { rate, stride } = playRate(speedOf(t));
  play.pos += (dt / 1000) * rate;
  const k = Math.min(n - 1, Math.floor(play.pos + 1e-6)), cur = Number(el.value);
  if (t.ondemand) playAhead(t, k, stride);
  if (k > cur) {
    // the latest frame already here up to k (the frames asked ahead lie on the stride's grid); none: skipped
    let j = k;
    while (j > cur && !t.frames[j]) j--;
    if (j > cur) S.trajStep(j, true);
    play.log.push(j > cur ? [performance.now(), j - cur, 1, j < k ? 1 : 0] : [performance.now(), 0, 0, 1]);
  }
  // each draw timed when it is done; kept: the last two seconds, and the two latest draws however long ago
  const end = performance.now(), drawn = play.log.filter((x) => x[2]);
  const from = Math.min(end - 2000, drawn.length ? drawn[Math.max(0, drawn.length - 2)][0] : Infinity);
  while (play.log.length && play.log[0][0] < from) play.log.shift();
  rateLine(t, end);
  if (k >= n - 1 && t.frames[k]) playStop();
}
/** the next frames at the stride, asked in ranges of a quarter of the window ("Frames asked ahead"), four at most */
function playAhead(t, k, stride) {
  const w = Math.max(1, Number(settings.get("trajectory.prefetchFrames")) || 16), part = Math.max(1, Math.ceil(w / 4));
  if (play.ahead <= k || play.ahead > k + stride * w * 2) play.ahead = k + stride;
  const end = Math.min(t.n, k + stride * w + 1);
  while (play.open < 4 && play.ahead < end) {
    const a = play.ahead, last = Math.min(t.n - 1, a + stride * (part - 1));
    play.ahead = last + stride;
    let need = false;
    for (let j = a; j <= last; j += stride) if (!t.frames[j] && !t.pending.has(j)) { need = true; break; }
    if (!need) continue;
    play.open++;
    M().fetchFrames(t, a, last + 1, stride).catch(() => {}).finally(() => { play.open--; });
  }
}
/** "Drawn: 20 frames a second, one frame in 4": the draws kept in play.log, from the first of them to now (the frames a
 * second really drawn, however long a draw takes; one decimal under 10); a skip says so. Empty until two draws. */
function rateLine(t, now = performance.now()) {
  const r = $("#tr-rate");
  if (!r) return;
  r.hidden = !play.on;
  if (!play.on) return;
  const drawn = play.log.filter((x) => x[2]), m = drawn.length - 1;
  if (m < 1) { r.textContent = ""; return; }
  const fps = (m * 1000) / Math.max(1, now - drawn[0][0]), d = fps >= 9.95 ? String(Math.round(fps)) : fps.toFixed(1);
  const per = Math.round(drawn.slice(1).reduce((a, x) => a + x[1], 0) / m), skipped = play.log.some((x) => x[3]);
  r.textContent = `Drawn: ${d} frames a second${per > 1 ? `, one frame in ${per}` : ""}${skipped ? ": frames not read yet are skipped" : ""}`;
}
document.addEventListener("mace-trajectory", () => { if (play.on) playStop(); });
/* The Inspector's Playback section of a trajectory: its Speed (FREQ's row, js/playspeed.js), ×¼ to ×1024 */
const bound = new WeakSet();
function playbackPiece() {
  const t = M().state.traj, m = speedOf(t), i = STOPS.indexOf(m), words = speedWords(m);
  if (!S.pieces.playback) S.pieces.playback = document.createElement("div");      // shell.js may have placed it
  if (!bound.has(S.pieces.playback)) {
    bound.add(S.pieces.playback);
    // the Speed row is FREQ's, laid out by css/plot.css: loaded with the first Playback section, as FREQ loads it
    loadCss(new URL("../docs/freq.js", import.meta.url).href, "../../css/plot.css");
    S.pieces.playback.addEventListener("input", (e) => {
      const tt = M().state.traj;
      if (e.target.id !== "tr-speed" || !tt) return;
      tt.speed = STOPS[Number(e.target.value)] ?? 1;
      speedLabels(e.target, tt.speed);
    });
  }
  S.pieces.playback.innerHTML = speedRow({ id: "tr-speed", min: 0, max: STOPS.length - 1, step: 1, value: i, text: `×${speedText(m)}`,
    attrs: ` aria-valuetext="${words}" title="${words}"` }) + `<p class="muted small" id="tr-rate"${play.on ? "" : " hidden"}></p>`;
  if (play.on) rateLine(t);
  return S.pieces.playback;
}
function speedLabels(input, m) {
  const words = speedWords(m);
  input.setAttribute("aria-valuetext", words);
  input.title = words;
  const u = input.parentElement.querySelector(".po-u");
  if (u) u.textContent = `×${speedText(m)}`;
}
/* Go to, in the Steps group of a trajectory (a dump or an extended XYZ; a CRYSTAL run has none: built the first time
 * a trajectory needs it, hidden for a CRYSTAL run): a frame by the readout's number, or, for a dump, a timestep (the
 * frame whose TIMESTEP is nearest, the earlier on a tie, the first of a restart's repeated timestep). A frame that is
 * not read at the open comes from the file; a trajectory without frames on demand shows the nearest of its frames
 * and says so. What it cannot do is a sentence under the field. */
const GOTO_TIP = "Go to a frame (numbered as the readout counts them) or a timestep, then press Enter. Frame k is --frame k-1 on the command line";
function gotoPart(bar) {
  const t = M().state.traj, on = !!(t && t.dump);
  let w = $("#o-goto-wrap");
  if (!w && !on) return;
  const made = !w;
  if (!w) {
    w = document.createElement("span");
    w.className = "o-goto";
    w.id = "o-goto-wrap";
    w.dataset.trj = "";
    w.innerHTML = `<input type="text" inputmode="numeric" id="o-goto" size="8" autocomplete="off" spellcheck="false" aria-label="Go to"
      aria-describedby="o-goto-msg" data-tip="${esc(GOTO_TIP)}"><select id="o-goto-kind" aria-label="Go to a frame or a timestep"></select><span
      class="o-goto-msg" id="o-goto-msg" role="status" aria-live="polite"></span>`;
    bar.appendChild(w);
    $("#o-goto", w).addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); goTo(); } });
    $("#o-goto", w).addEventListener("input", () => { $("#o-goto-msg").textContent = ""; });
  }
  w.style.display = on ? "" : "none";
  if (!on) return;
  const kind = $("#o-goto-kind"), was = kind.value;
  kind.innerHTML = `<option value="frame">Frame</option>${t.steps ? '<option value="timestep">Timestep</option>' : ""}`;
  kind.value = was === "timestep" && t.steps ? "timestep" : "frame";
  $("#o-goto-msg").textContent = "";
  // the field, built after the open put the Step row in view (lazy/trajectory.js loadDump), can move the row to the
  // line under the slider: in view again
  if (made) bar.scrollIntoView({ block: "nearest" });
}
const whole = (x) => Number(x).toLocaleString("en-US");
/** The frame (its place in the file) whose TIMESTEP is nearest s, scanned in file order (a restart's steps repeat);
 * null outside the first to the last timestep. */
function nearestStep(t, s) {
  const st = t.steps;
  if (Array.isArray(st)) {
    if (!st.length || s < Math.min(...st) || s > Math.max(...st)) return null;
    let best = 0;
    for (let i = 1; i < st.length; i++) if (Math.abs(st[i] - s) < Math.abs(st[best] - s)) best = i;
    return best;
  }
  const hi = st.first + (t.n - 1) * st.stride;
  if (s < st.first || s > hi) return null;
  return st.stride ? Math.min(t.n - 1, Math.max(0, Math.ceil((s - st.first) / st.stride - 0.5))) : 0;
}
function stepRange(t) {
  const st = t.steps;
  return Array.isArray(st) ? [Math.min(...st), Math.max(...st)] : [st.first, st.first + (t.n - 1) * st.stride];
}
function goTo() {
  const t = M().state.traj, box = $("#o-goto"), msg = $("#o-goto-msg");
  if (!t || !t.dump || !box) return;
  const timestep = $("#o-goto-kind").value === "timestep" && !!t.steps, raw = box.value.trim();
  const say = (x) => { msg.textContent = x; };
  if (!raw) return say(timestep ? "Enter a timestep." : "Enter a frame number.");
  if (!/^[-+]?\d+$/.test(raw)) return say("Enter a whole number.");
  const v = Number(raw), n = t.ondemand ? t.n : t.index.length ? Math.max(...t.index) + 1 : t.frames.length;
  let k;
  if (timestep) {
    k = nearestStep(t, v);
    if (k === null) { const [lo, hi] = stepRange(t); return say(`No timestep ${v}: this dump has timesteps ${lo} to ${hi}.`); }
  } else {
    if (v < 1 || v > n) return say(`No frame ${whole(v)}: this trajectory has frames 1 to ${whole(n)}.`);
    k = v - 1;
  }
  say("");
  if (t.ondemand) { S.trajStep(k, true); return; }
  // the frames the open read only: the nearest of them, the earlier on a tie
  let best = 0;
  t.index.forEach((x, i) => { if (Math.abs(x - k) < Math.abs(t.index[best] - k)) best = i; });
  if (t.index[best] !== k) say(`Frame ${whole(v)} is not one of the frames shown: showing frame ${whole(t.index[best] + 1)}, the nearest (one in ${t.every}).`);
  S.trajStep(best, true);
}
