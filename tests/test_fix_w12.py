"""FIX-W12: Setup's absolute-μ rows (REVIEW-W11c minor 7) and `mace cluster`'s "about" for a start in the
repeated fall-back hour (W12-cluster-about).

Setup: when an output has no trustworthy Fermi energy, interactive `mace opt2d3` TRANSPORT asks "Minimum μ (eV,
absolute)" and "Maximum μ (eV, absolute)", with no default. Setup has a row for each, shown only when the CLI
asks them; unanswered, it asks for both energies instead of guessing, and with both the deck is the CLI's for
the same answers. examples/gui/outputs/Si_sp.out prints no Fermi energy (a spin-locked SCF with no BAND or DOSS
run beside it); graphene_slab_sp.out prints one.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from listed_fix_w12 import NOW, run_child

pytest.importorskip("numpy")
sys.path.insert(0, str(REPO_ROOT))
from mace.gui import clirun  # noqa: E402
from mace.gui import setup as S  # noqa: E402

OUTPUTS = REPO_ROOT / "examples" / "gui" / "outputs"


def _source(tmp_path, name):
    d = tmp_path / "src"
    shutil.copytree(OUTPUTS, d)
    (d / (Path(name).stem + ".f9")).write_text("wavefunction placeholder\n")   # as test_setup_prompts' staged()
    return d / name


def _setup(tmp_path, src, answers, preview=True, sub="w"):
    req = S.Request({"answers": answers, "patches": {}, "preview": preview})
    return S.run_setup(req, "opt2d3", "TRANSPORT", tmp_path / sub, src, src.name, S.source_key("opt2d3", src),
                       lambda k: None, lambda k, v, n: None, None)


def _rows(r):
    return {f["id"]: f for f in r["form"]}


def _after(deck, key):
    lines = deck.splitlines()
    return lines[lines.index(key) + 1]


# ------------------------------------------------------------ item 1: Setup's absolute-μ rows
def test_no_fermi_energy_shows_both_rows_and_asks_for_both_energies(tmp_path):
    src = _source(tmp_path, "Si_sp.out")
    r = _setup(tmp_path, src, {}, preview=False)
    assert r["json_text"] is None and r["deck"] is None
    assert r["save_blocked"] == S.ABSOLUTE_MU_REFUSAL and "give both energies" in r["save_blocked"]
    rows = _rows(r)
    for fid, label in (("transport_mu_min", "Minimum μ (eV, absolute)"), ("transport_mu_max", "Maximum μ (eV, absolute)")):
        assert rows[fid]["label"] == label and rows[fid]["section"] == "TRANSPORT"
        # no default and no value: never a guessed -2..+2 eV
        assert rows[fid]["default"] is None and rows[fid]["value"] is None, rows[fid]
    # one energy is not enough: the CLI asks the maximum next, and Setup still waits
    r = _setup(tmp_path, src, {"transport_mu_min": "-7"}, preview=False, sub="w1")
    assert r["json_text"] is None and r["save_blocked"] == S.ABSOLUTE_MU_REFUSAL
    assert {"transport_mu_min", "transport_mu_max"} <= set(_rows(r))
    # not a number: the CLI asks again, and that ask stops the same way (never 400 asks)
    r = _setup(tmp_path, src, {"transport_mu_min": "low", "transport_mu_max": "-3"}, preview=False, sub="w2")
    assert r["json_text"] is None and r["save_blocked"] == S.ABSOLUTE_MU_REFUSAL


def test_both_energies_give_the_cli_deck_for_the_same_answers(tmp_path):
    src = _source(tmp_path, "Si_sp.out")
    answers = {"transport_mu_min": "-7", "transport_mu_max": "-3"}
    r = _setup(tmp_path, src, answers)
    assert not r.get("save_blocked"), r.get("save_blocked")
    assert r["deck"], r.get("log", "")[-3000:]
    assert json.loads(r["json_text"])["configuration"]["mu_reference"] == "absolute"
    rows = _rows(r)
    assert rows["transport_mu_min"]["value"] == "-7.0" and rows["transport_mu_max"]["value"] == "-3.0", rows
    # MURANGE: the typed answers and the step at the prompt's default "μ step (eV) [0.01]"; TDFRANGE: the
    # prompts' defaults "Minimum energy (eV) [-5.0]", "Maximum energy (eV) [5.0]", "Energy step (eV) [0.01]"
    assert _after(r["deck"], "MURANGE") == "-7.0 -3.0 0.01"
    assert _after(r["deck"], "TDFRANGE") == "-5.0 5.0 0.01"
    # the interactive run's deck equals the printed command's (the saved settings)
    assert r.get("control_same") is True
    # the CLI for the same answers: interactive mace opt2d3 with them piped in, no answer driver
    st = S.stage("opt2d3", "TRANSPORT", tmp_path / "pipe", src, src.name, None, None)
    asked = S.ask(st, tmp_path / "pipe", S.answer_rules("opt2d3", answers), "pipe")
    typed = [q["answer"] for q in asked["questions"]]
    out = tmp_path / "pipe_out"
    out.mkdir()
    res = clirun.run(clirun.mace_argv("--no-banner", *S.ask_args(st, tmp_path / "pipe.json", out)), st.tree, None,
                     timeout=180, stdin_text="\n".join(typed) + "\n")
    decks = sorted(out.glob("*.d3"))
    assert res.returncode == 0 and len(decks) == 1, res.log[-3000:]
    assert decks[0].read_text() == r["deck"]


def test_an_output_with_a_fermi_energy_has_no_absolute_rows(tmp_path):
    src = _source(tmp_path, "graphene_slab_sp.out")
    r = _setup(tmp_path, src, {}, preview=False)
    assert r["json_text"] is not None and not r.get("save_blocked"), r.get("save_blocked")
    rows = _rows(r)
    assert not {"transport_mu_min", "transport_mu_max"} & set(rows)
    # the CLI asked relative to E_F instead (an "Other questions" row of TRANSPORT)
    assert any("μ (eV below Fermi)" in (f.get("question") or "") for f in r["form"]), list(rows)
    # Enter never answers the absolute questions
    assert not any(re.search(k, "Minimum μ (eV, absolute): ") for k in S.known_questions("opt2d3"))


# ------------------------------------------------------------ item 2: "about" in the repeated hour
# TZ=America/Detroit in the child (time.tzset()). By hand: US daylight time ends 2026-11-01 at 02:00 EDT, so
# 01:30 local occurs twice, at 05:30Z (EDT, UTC-4) and 06:30Z (EST, UTC-5); 03:30 local occurs once, at
# 08:30Z (EST). 2026-11-01T00:00Z = 20758 x 86400 = 1793491200 s; now = 04:00Z (00:00 EDT).
def test_a_start_in_the_repeated_hour_says_about():
    got = run_child("2026-11-01T01:30:00")
    assert got["approx_start"] is True
    assert got["start_ts"] == 1793491200 + 5.5 * 3600       # the first instant (fold=0), as before
    assert got["start_ts"] - NOW == 5400                     # 1 h 30 min
    assert "starts in about 1 h 30 min" in got["overview"]
    assert "starts in about 1 h 30 min" in got["fit"] and "running past about 2026-11-01T01:30:00" in got["fit"]
    assert "about 2026-11-01T01:30:00" in got["table"] and "about 1 h 30 min" in got["table"]


def test_a_start_outside_the_repeated_hour_prints_as_before():
    for start, ts in (("2026-11-01T03:30:00", 1793491200 + 8.5 * 3600),
                      # spring forward, 2026-03-08 02:00 EST -> 03:00 EDT: 02:30 does not exist (fold 0 and 1
                      # differ there too, but neither reads back as 02:30), so it is no repeated hour
                      ("2026-03-08T02:30:00", None)):
        got = run_child(start)
        assert got["approx_start"] is False, (start, got)
        assert "about" not in (got["overview"] or "") and "about" not in (got["table"] or ""), got
        if ts is not None:
            assert got["start_ts"] == ts


def test_the_gui_cluster_view_says_about_from_the_record():
    js = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "docs" / "cluster.js").read_text(encoding="utf-8")
    assert js.count('starts in ${x.approx_start ? "about " : ""}${fmtDur(x.starts_in_s)}') == 2
