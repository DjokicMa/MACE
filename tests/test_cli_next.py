"""``mace next <run>``: the next calculation from a finished run of any code (decision 40; decision 43).

The command lists what each code can run after a run (the parent's code from ``base.options``, another code from
``codes.handoff.check_handoff``), defaults to the parent's code, writes a same-code follow-up exactly as ``mace convert
--code <code> <run>`` does, hands a CRYSTAL run to ``mace opt2d12``/``mace opt2d3`` and writes another code's input
through the cross-code handoff, which ``mace convert --code``, GUI Setup and the MCP setup tools serve from the one
builder (``cli.follow_up_values``). Most cases run ``mace_cli`` as a child process; the hand-over and the route
parity with the workflow engine run in process.

Fixtures: QE and LAMMPS parents of ``tests/route_parity.py`` (``parent_run``: PQ-HPCC's and PL-HP1's recorded runs with
their run records), the suite's CRYSTAL diamond OPT (``examples/suite/2-dense-3d/diamond/OPT/diamond_opt.{d12,out.xz}``)
and the engine harness of ``tests/test_engine_codes.py`` (fake SLURM, an isolated site file). V2: every refusal and
banner text is read from the code at run time (``mace.codes.handoff``'s constants, ``check_handoff`` itself).
"""
import json
import lzma
import re
import shutil
import sys
from pathlib import Path

import pytest

import route_parity
from helpers import REPO_ROOT
from test_cli_code_qe import DIAMOND_CIF, child_env, mace
from test_mace_run_cli import box  # noqa: F401  (the stub CRYSTAL tree mace run --track runs)

NEXT_FLAGS = ("--code", "--calc-type", "--list", "--json", "--batch", "--output-dir", "--frame", "--freq-geometry",
              "--md-supercell", "--handoff-dispersion-drop", "--lammps-supercell-from")
CROSS_CODE_WORDS = "arrives with MACE's cross-code follow-ups"


def _ase():
    pytest.importorskip("ase", reason="the QE writer and the LAMMPS parents need ASE")


def _qe_parent(tmp_path, kind="OPT", dim=3):
    """A finished QE run with its run record, and its input beside it (the parent's intent for the ladder)."""
    _ase()
    parent = route_parity.parent_run("qe", "default", kind, dim, tmp_path / "parent")
    (pwi,) = (tmp_path / "parent" / "parent-writer").glob("*.pwi")
    shutil.copyfile(pwi, parent.out.with_suffix(".pwi"))
    return parent.out


def _lammps_parent(tmp_path, kind="OPT", dim=3):
    _ase()
    return route_parity.parent_run("lammps", "default", kind, dim, tmp_path / "parent").out


def _crystal_parent(tmp_path):
    folder = tmp_path / "cry"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "diamond_opt.out"
    out.write_bytes(lzma.decompress((DIAMOND_CIF.parent / "diamond_opt.out.xz").read_bytes()))
    shutil.copyfile(DIAMOND_CIF.parent / "diamond_opt.d12", folder / "diamond_opt.d12")
    return out


def _files(folder, records=True):
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).iterdir())
            if p.is_file() and (records or not p.name.endswith(".mace.json"))}


def _run(env, folder, *args):
    folder.mkdir(parents=True, exist_ok=True)
    return mace(env, *args, cwd=folder)


# --- (1) the command and its group ----------------------------------------------------------------------------------

def test_help_names_itself_and_its_flags(tmp_path):
    proc = mace(child_env(tmp_path), "next", "--help", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "Usage: mace next" in proc.stdout
    for flag in NEXT_FLAGS:
        assert flag in proc.stdout, flag
    manual = mace(child_env(tmp_path), "help", "manual", cwd=tmp_path)
    assert manual.returncode == 0
    assert len(re.findall(r"^  next\s", manual.stdout, re.M)) == 1, manual.stdout
    general = mace(child_env(tmp_path), "--help", cwd=tmp_path)
    assert len(re.findall(r"^  next\s", general.stdout, re.M)) == 1, general.stdout


def test_crystal_kinds_are_the_scripts_choices(tmp_path):
    """``next.OPT2D12_KINDS``/``OPT2D3_KINDS`` are the ``--calc-type`` choices of ``mace opt2d12``/``mace opt2d3``."""
    from mace.codes import next as code_next
    for command, kinds in (("opt2d12", code_next.OPT2D12_KINDS), ("opt2d3", code_next.OPT2D3_KINDS)):
        proc = mace(child_env(tmp_path), command, "--help", cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        braces = re.search(r"--calc-type \{([^}]*)\}", proc.stdout)
        named = re.search(r"Type of property calculation: ((?:[A-Z+]+, )*[A-Z+]+) or ([A-Z+]+)",
                          " ".join(proc.stdout.split()))
        listed = braces.group(1).split(",") if braces else named.group(1).split(", ") + [named.group(2)]
        assert tuple(listed) == kinds, (command, listed)


# --- (2) the listing ------------------------------------------------------------------------------------------------

def test_list_rows_and_reasons(tmp_path):
    """Every visible code's kinds, the parent's code first; a grayed row's reason is ``base.options``' (the parent's
    code) or ``check_handoff``'s (another code); ``--json`` gives the same rows."""
    from mace import codes
    from mace.codes import cli, handoff
    from mace.codes import next as code_next
    from mace.codes.next import child_spec
    out = _qe_parent(tmp_path)
    rows = code_next.offers(out)
    assert rows[0]["code"] == "qe" and rows[0]["parent"] and rows[0]["default"]
    assert {r["code"] for r in rows} == set(codes.names())
    assert [r["kind"] for r in rows if r["code"] == "qe"] == cli._calc_types(codes.get("qe"))
    parent = code_next.foreign_read(out, codes.get("qe"), "CRYSTAL").handoff["parent"]
    for r in rows:
        if r["code"] != "crystal" or r["kind"] not in ("SP", "OPT", "FREQ"):
            continue
        verdict = handoff.check_handoff(parent, child_spec("crystal", r["kind"], "x", {}))
        assert r["offered"] == (verdict.status != "refused"), r
    band = next(r for r in rows if r["code"] == "crystal" and r["kind"] == "BAND")
    assert not band["offered"]
    assert band["reason"] == handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    env = child_env(tmp_path)
    shown = mace(env, "next", "--list", str(out), cwd=tmp_path)
    assert shown.returncode == 0, shown.stderr
    assert "(the parent's code)" in shown.stdout and "    %s: BAND, " % code_next.GROUP_AFTER_SP.format(
        child="CRYSTAL") in shown.stdout
    assert shown.stdout.index("Quantum ESPRESSO") < shown.stdout.index("CRYSTAL23")
    data = mace(env, "next", "--list", "--json", str(out), cwd=tmp_path)
    assert data.returncode == 0, data.stderr
    assert json.loads(data.stdout)["rows"] == json.loads(json.dumps(rows))


def test_not_a_run_is_refused(tmp_path):
    from mace.codes import next as code_next
    junk = tmp_path / "notes.txt"
    junk.write_text("hello\n")
    proc = mace(child_env(tmp_path), "next", "--list", str(junk), cwd=tmp_path)
    assert proc.returncode == 2
    assert code_next.NOT_A_RUN.format(name=junk.name) in proc.stderr


# --- (3), (4) same code: mace convert --code's bytes ---------------------------------------------------------------

#: an MD child's seed is drawn anew unless given (the LAMMPS contract, G6): both commands get the same one
SEED = ("--md-seed", "4242")


@pytest.mark.parametrize("code,kind,extra", [("qe", "SP", ()), ("lammps", "MD", SEED),
                                             ("lammps", "MD", SEED + ("--lammps-supercell-from", "rule"))])
def test_same_code_writes_convert_bytes(tmp_path, code, kind, extra):
    out = _qe_parent(tmp_path) if code == "qe" else _lammps_parent(tmp_path)
    env = child_env(tmp_path)
    nxt = _run(env, tmp_path / "next", "next", "--batch", "--calc-type", kind, *extra, str(out))
    assert nxt.returncode == 0, nxt.stderr[-3000:]
    conv = _run(env, tmp_path / "convert", "convert", "--code", code, "--batch", "--calc-type", kind, *extra, str(out))
    assert conv.returncode == 0, conv.stderr[-3000:]
    assert _files(tmp_path / "next") == _files(tmp_path / "convert")
    assert nxt.stdout == conv.stdout


# --- (5) CRYSTAL hands over to its own scripts ----------------------------------------------------------------------

@pytest.mark.parametrize("kind,route,flag", [("SP", "opt2d12", "--out-file"), ("BAND", "opt2d3", "--input")])
def test_crystal_hand_over_argv(tmp_path, monkeypatch, kind, route, flag):
    from mace.codes import next as code_next
    out = _crystal_parent(tmp_path)
    seen = {}
    module = ("mace.codes.crystal.d12.CRYSTALOptToD12" if route == "opt2d12"
              else "mace.codes.crystal.d3.CRYSTALOptToD3")
    __import__(module)
    monkeypatch.setattr(sys.modules[module], "main", lambda: seen.setdefault("argv", list(sys.argv)))
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    monkeypatch.chdir(tmp_path)
    assert code_next.main(["--batch", "--calc-type", kind, "--doss-step", "0.1", str(out)]) == 0
    assert seen["argv"] == ["mace " + route, flag, str(out), "--calc-type", kind, "--non-interactive",
                            "--doss-step", "0.1"]


def test_crystal_sp_deck_equals_opt2d12s(tmp_path):
    out = _crystal_parent(tmp_path)
    env = child_env(tmp_path)
    nxt = _run(env, tmp_path / "a", "next", "--batch", "--calc-type", "SP", "--output-dir", str(tmp_path / "a"),
               str(out))
    assert nxt.returncode == 0, nxt.stderr[-3000:]
    own = _run(env, tmp_path / "b", "opt2d12", "--out-file", str(out), "--calc-type", "SP", "--non-interactive",
               "--output-dir", str(tmp_path / "b"))
    assert own.returncode == 0, own.stderr[-3000:]
    decks = {p.name: p.read_text() for p in (tmp_path / "a").glob("*.d12")}
    assert decks and decks == {p.name: p.read_text() for p in (tmp_path / "b").glob("*.d12")}


# --- (6) LAMMPS MD -> QE: the frame and the MD supercell question --------------------------------------------------

def test_md_frame_and_supercell(tmp_path):
    from mace.codes.handoff import MD_SUPERCELL_STOP, MD_SUPERCELL_USE, _supercell_copies, parent_structure
    from mace.codes import next as code_next, parent_run
    from mace.core.trajectory import FrameRule
    _ase()
    from test_codes_lammps_read import assemble
    out = assemble("h5-hBN-md", tmp_path / "md")
    s, _, _ = parent_structure(parent_run.handle(out, "x", "lammps"), frame=FrameRule("last"))
    m = _supercell_copies(s)
    assert m > 1
    env = child_env(tmp_path)
    base = ("next", "--batch", "--code", "qe", "--calc-type", "SP", "--frame", "last")
    stop = _run(env, tmp_path / "stop", *base, "--md-supercell", "stop", str(out))
    assert stop.returncode == 2 and MD_SUPERCELL_STOP.format(m=m, child="QE") in stop.stderr
    unanswered = _run(env, tmp_path / "unanswered", *base, str(out))
    assert unanswered.returncode == 2
    assert (MD_SUPERCELL_STOP.format(m=m, child="QE") + code_next.MD_SUPERCELL_FLAG.format(flag="--md-supercell")
            in unanswered.stderr)
    assert not list((tmp_path / "unanswered").iterdir())
    use = _run(env, tmp_path / "use", *base, "--md-supercell", "use", str(out))
    assert use.returncode == 0, use.stderr[-3000:]
    note = MD_SUPERCELL_USE.format(child="QE", m=m, n=len(s.numbers))
    assert note in use.stdout
    (side,) = (tmp_path / "use").glob("*.mace.json")
    run = json.loads(side.read_text())["run"]
    assert run["handoff"]["answers"] == {"md_supercell": "use"}
    assert note in run["handoff"]["notes"] and run["handoff"]["frame"]["rule"]["kind"] == "last"
    assert json.loads(run["flags_json"])["from_trajectory_frame"]["rule"] == "last"
    assert run["parent"]["path"].endswith(out.name)


# --- (6b) PX-E2E's smoke (defect 5): forwarded flag pairs, the frame the run record keeps -------------------------

def _md_parent(tmp_path):
    _ase()
    from test_codes_lammps_read import assemble
    return assemble("h5-hBN-md", tmp_path / "md")


def test_forwarded_flag_value_pairs_around_the_run(tmp_path):
    """The smoke's command: two forwarded ``--flag VALUE`` pairs before the run write what the ``--flag=VALUE`` form
    writes, and so does the run given first."""
    out = _md_parent(tmp_path)
    env = child_env(tmp_path)
    base = ("next", "--batch", "--code", "qe", "--calc-type", "OPT", "--frame", "last", "--md-supercell", "use")
    pairs = _run(env, tmp_path / "pairs", *base, "--method-functional", "PBE", "--method-dispersion", "D3BJ",
                 str(out))
    assert pairs.returncode == 0, pairs.stderr[-3000:]
    joined = _run(env, tmp_path / "joined", *base, "--method-functional=PBE", "--method-dispersion=D3BJ", str(out))
    assert joined.returncode == 0, joined.stderr[-3000:]
    first = _run(env, tmp_path / "first", "next", str(out), *base[1:], "--method-functional", "PBE",
                 "--method-dispersion", "D3BJ")
    assert first.returncode == 0, first.stderr[-3000:]
    want = _files(tmp_path / "joined", records=False)
    assert any("PBE" in name for name in want), want
    assert _files(tmp_path / "pairs", records=False) == want == _files(tmp_path / "first", records=False)


def test_a_frame_child_record_reads_back(tmp_path):
    """The run record of a child of an MD frame is read by the code's own reader (``record_from_sidecar``:
    ``RunRecord.from_row``), its frame the verdict's ``FrameChoice``; the CRYSTAL child's record keeps the same
    form."""
    from mace.codes.qe.extract import record_from_sidecar
    from mace.core.trajectory import FrameChoice
    out = _md_parent(tmp_path)
    env = child_env(tmp_path)
    proc = _run(env, tmp_path / "qe", "next", "--batch", "--code", "qe", "--calc-type", "SP", "--frame", "last",
                "--md-supercell", "use", str(out))
    assert proc.returncode == 0, proc.stderr[-3000:]
    (side,) = (tmp_path / "qe").glob("*.mace.json")
    data = json.loads(side.read_text())
    record = record_from_sidecar(data, "SP", side.with_name(side.name.replace(".mace.json", ".pwo")))
    assert isinstance(record.frame, FrameChoice) and record.frame.rule.text() == "last"
    assert data["run"]["handoff"]["frame"] == record.frame.to_dict()
    assert data["run"]["frame_rule"] == "last"
    cry = _run(env, tmp_path / "cry", "next", "--batch", "--code", "crystal", "--calc-type", "SP", "--frame", "last",
               "--md-supercell", "use", str(out))
    assert cry.returncode == 0, cry.stderr[-3000:]
    held = json.loads(next((tmp_path / "cry").glob("*.handoff/handoff.json")).read_text())
    assert FrameChoice.from_dict(held["geometry_frame"]).rule.text() == "last"


# --- (7), (8), (9) another code into CRYSTAL; FREQ; refusals -------------------------------------------------------

def test_qe_into_crystal_sp_deck_and_banner(tmp_path):
    from mace.codes import cli, handoff, next as code_next
    from mace.codes.crystal import handoff_in
    from mace.core.selection import PartialSelection
    import dataclasses
    out = _qe_parent(tmp_path)
    env = child_env(tmp_path)
    proc = _run(env, tmp_path / "a", "next", "--batch", "--code", "crystal", "--calc-type", "SP", str(out))
    assert proc.returncode == 0, proc.stderr[-3000:]
    found = cli.follow_up_values(out, "crystal", PartialSelection(code="crystal", calc_type="SP"))
    verdict = found.handoff["verdict"]
    assert verdict.intent.method is not None              # the parent's HSE06-D3 reached the ladder
    for line in found.banner:
        assert line in proc.stdout
    for s in verdict.substitutions:
        assert s.reason in proc.stdout
    calc = dataclasses.replace(found.handoff["child"], method=verdict.intent.method)
    want = handoff_in.write_deck(calc, verdict.structure, tmp_path / "b", code_next._job_name(found.material, "SP"))
    (deck,) = (tmp_path / "a").glob("*.d12")
    assert deck.name == want.name and deck.read_text() == want.read_text()
    assert handoff.check_handoff(found.handoff["parent"], found.handoff["child"]).status == "ok"


def test_qe_into_crystal_freq(tmp_path):
    from mace.codes import next as code_next
    from mace.codes.handoff import FREQ_REOPTIMIZE
    out = _qe_parent(tmp_path)
    env = child_env(tmp_path)
    base = ("next", "--batch", "--code", "crystal", "--calc-type", "FREQ")
    direct = _run(env, tmp_path / "direct", *base, "--freq-geometry", "direct", str(out))
    assert direct.returncode == 0, direct.stderr[-3000:]
    record = json.loads(next((tmp_path / "direct").glob("*.handoff/handoff.json")).read_text())
    assert record["flags"]["nonstationary"] is True and record["handoff"]["answers"] == {"freq_geometry": "direct"}
    again = _run(env, tmp_path / "reopt", *base, "--freq-geometry", "reoptimize", str(out))
    assert again.returncode == 2
    assert FREQ_REOPTIMIZE.format(child="CRYSTAL") in again.stderr and "--calc-type OPT" in again.stderr
    default = _run(env, tmp_path / "default", *base, str(out))
    assert default.returncode == 2
    assert code_next.ASK_DEFAULT.format(flag="--freq-geometry", value="reoptimize") in default.stdout


def test_refusals_with_reason(tmp_path):
    from mace import codes
    from mace.codes import handoff
    out = _qe_parent(tmp_path)
    env = child_env(tmp_path)
    band = _run(env, tmp_path / "band", "next", "--batch", "--code", "crystal", "--calc-type", "BAND", str(out))
    assert band.returncode == 2
    assert handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE") in band.stderr
    broken = tmp_path / "broken"
    broken.mkdir()
    cut = broken / out.name
    text = out.read_text()
    cut.write_text(text[: len(text) // 2])
    shutil.copyfile(out.with_suffix(".mace.json"), cut.with_suffix(".mace.json"))
    status = codes.get("qe").classify(cut)[0]
    assert status != "completed"
    failed = _run(env, tmp_path / "failed", "next", "--batch", "--code", "crystal", "--calc-type", "SP", str(cut))
    assert failed.returncode == 2
    assert handoff.PARENT_NOT_COMPLETED.format(parent="QE", job=cut.stem, status=status) in failed.stderr


# --- (7b) a CRYSTAL child keeps its lineage: tracked by mace run, or ingested after the fact -------------------------

def _rows(db):
    import sqlite3
    con = sqlite3.connect(str(db))
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM calculations ORDER BY created_at, rowid")]
    finally:
        con.close()


def _qe_row_and_crystal_child(tmp_path, folder):
    """A finished QE OPT stored by the folder build (``mace analyze --extract-properties``) in
    ``<folder>/materials.db``, then ``mace next --code crystal --calc-type SP`` of it into ``<folder>/cry/``: (the QE
    row, the deck)."""
    env = child_env(tmp_path)
    out = route_parity.parent_run("qe", "default", "OPT", 3, folder / "qe").out
    _ase()
    (pwi,) = (folder / "qe" / "parent-writer").glob("*.pwi")
    shutil.copyfile(pwi, out.with_suffix(".pwi"))
    shutil.rmtree(folder / "qe" / "parent-writer")
    built = mace(env, "analyze", "--extract-properties", str(folder / "qe"), "--db-path", str(folder / "materials.db"),
                 cwd=folder)
    assert built.returncode == 0, built.stdout[-2000:] + built.stderr[-2000:]
    (qe,) = _rows(folder / "materials.db")
    nxt = mace(env, "next", "--batch", "--code", "crystal", "--calc-type", "SP", "--output-dir", str(folder / "cry"),
               str(out), cwd=folder)
    assert nxt.returncode == 0, nxt.stderr[-3000:]
    (deck,) = (folder / "cry").glob("*.d12")
    return qe, deck


def _lineage(row, qe, deck):
    from mace.codes import next as code_next
    held = json.loads((deck.parent / (deck.stem + ".handoff") / code_next.HANDOFF_RECORD).read_text())
    settings = json.loads(row["settings_json"] or "{}")
    assert row["geometry_source_calc_id"] == qe["calc_id"]
    assert settings["handoff"] == held["handoff"] and settings["handoff"]["not_carried"]
    assert settings["parent"]["calc_id"] == qe["calc_id"]


@pytest.mark.skipif(__import__("test_mace_run_cli")._module_in_login_shell(),
                    reason="a login shell here has `module`: the job script would load the real CRYSTAL")
def test_a_tracked_crystal_child_records_its_parent(box, tmp_path):
    """``mace run --track`` of a deck ``mace next`` wrote from a QE run: the row has the QE row as its geometry source
    and the handoff record, as the engine's child of the same edge; a plain deck's row has none of them."""
    qe, deck = _qe_row_and_crystal_child(tmp_path, box.work)
    r = box.run("--track", "-n", "1", deck.relative_to(box.work))
    assert r.returncode == 0, r.text
    (row,) = [x for x in _rows(box.work / "materials.db") if x["code"] == "crystal"]
    assert row["status"] == "completed"
    _lineage(row, qe, deck)
    box.deck("t.d12")
    r = box.run("--track", "-n", "1", "t.d12")
    assert r.returncode == 0, r.text
    (plain,) = [x for x in _rows(box.work / "materials.db") if x["input_file"].endswith("t.d12")]
    _plain(plain)


def _plain(row):
    """A deck without a handoff record: the row a CRYSTAL deck always got (no geometry source, no lineage settings)."""
    assert row["geometry_source_calc_id"] is None and row["flags_json"] in (None, "{}")
    assert not {"handoff", "parent", "geometry_frame"} & set(json.loads(row["settings_json"] or "{}"))


def test_a_submitted_crystal_child_records_its_parent(tmp_path):
    """``mace submit --track`` (fake SLURM) of a deck ``mace next`` wrote from a QE run records that lineage on the
    submitted row; a plain deck submitted beside it does not."""
    from fake_slurm import FakeSlurm
    from test_array_default_path_golden import _env
    from test_submitqe_template import FIXTURE_SITE
    folder = tmp_path / "proj"
    qe, deck = _qe_row_and_crystal_child(tmp_path, folder)
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    site = tmp_path / "fake_site.toml"
    site.write_text(FIXTURE_SITE, encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    sub = mace(env, "submit", "--track", deck.name, cwd=deck.parent)
    assert sub.returncode == 0, sub.stdout[-2000:] + sub.stderr[-2000:]
    (db,) = [d for d in (deck.parent / "materials.db", folder / "materials.db") if d.is_file()
             and any(x["code"] == "crystal" for x in _rows(d))][:1]
    (row,) = [x for x in _rows(db) if x["code"] == "crystal"]
    assert row["status"] == "submitted"
    # the QE row is in ../materials.db, not in the database this row is stored in: no edge names it here
    assert row["geometry_source_calc_id"] is None
    assert json.loads(row["settings_json"])["parent"]["calc_id"] == qe["calc_id"]
    plain = deck.parent / "diamond_sp.d12"
    shutil.copyfile(DIAMOND_CIF.parent.parent / "SP" / "diamond_sp.d12", plain)
    sub = mace(env, "submit", "--track", plain.name, cwd=deck.parent)
    assert sub.returncode == 0, sub.stdout[-2000:] + sub.stderr[-2000:]
    (other,) = [x for x in _rows(db) if x["input_file"].endswith("diamond_sp.d12")]
    _plain(other)


def test_the_queues_register_run_of_a_crystal_child_records_its_parent(tmp_path):
    """The queue's ``register_run`` of a deck ``mace next`` wrote from a QE run carries that lineage; a deck without a
    handoff record gets the row it got before (no geometry source, no flags, settings only those given)."""
    from mace.queue.manager import EnhancedCrystalQueueManager
    folder = tmp_path / "proj"
    qe, deck = _qe_row_and_crystal_child(tmp_path, folder)
    m = EnhancedCrystalQueueManager(d12_dir=str(folder / "cry"), enable_tracking=True, organize_outputs=False,
                                    db_path=str(folder / "materials.db"))
    calc_id = m.register_run(deck, work_dir=deck.parent, status="pending")
    _lineage(next(x for x in _rows(folder / "materials.db") if x["calc_id"] == calc_id), qe, deck)
    plain = folder / "plain" / "diamond_sp.d12"
    plain.parent.mkdir()
    shutil.copyfile(DIAMOND_CIF.parent.parent / "SP" / "diamond_sp.d12", plain)
    other = m.register_run(plain, work_dir=plain.parent, status="pending", settings={"run_mode": "local"})
    row = next(x for x in _rows(folder / "materials.db") if x["calc_id"] == other)
    assert row["geometry_source_calc_id"] is None and row["flags_json"] in (None, "{}")
    assert json.loads(row["settings_json"] or "{}") == {"run_mode": "local"}


def test_an_ingested_crystal_child_records_its_parent(tmp_path):
    """The folder build of a finished CRYSTAL run whose deck ``mace next`` wrote from a QE run stores that lineage; a
    plain CRYSTAL run in another folder is stored as before."""
    folder = tmp_path / "proj"
    qe, deck = _qe_row_and_crystal_child(tmp_path, folder)
    sp = DIAMOND_CIF.parent.parent / "SP" / "diamond_sp.out.xz"
    deck.with_suffix(".out").write_bytes(lzma.decompress(sp.read_bytes()))
    env = child_env(tmp_path)
    built = mace(env, "analyze", "--extract-properties", str(folder / "cry"), "--db-path",
                 str(folder / "materials.db"), cwd=folder)
    assert built.returncode == 0, built.stdout[-2000:] + built.stderr[-2000:]
    (row,) = [x for x in _rows(folder / "materials.db") if x["code"] == "crystal"]
    _lineage(row, qe, deck)
    plain = folder / "plain"
    plain.mkdir()
    shutil.copyfile(DIAMOND_CIF.parent.parent / "SP" / "diamond_sp.d12", plain / "diamond_sp.d12")
    (plain / "diamond_sp.out").write_bytes(lzma.decompress(sp.read_bytes()))
    built = mace(env, "analyze", "--extract-properties", str(plain), "--db-path", str(folder / "materials.db"),
                 cwd=folder)
    assert built.returncode == 0, built.stdout[-2000:] + built.stderr[-2000:]
    (other,) = [x for x in _rows(folder / "materials.db") if x["input_file"] and x["input_file"].endswith(
        "diamond_sp.d12")]
    assert other["geometry_source_calc_id"] is None and other["flags_json"] in (None, "{}")
    assert "handoff" not in json.loads(other["settings_json"] or "{}")


# --- (10) one edge, every surface: mace next, mace convert, GUI Setup's command, the workflow engine ---------------

def test_lammps_into_qe_on_every_route(tmp_path, monkeypatch):
    """LAMMPS OPT -> QE SP: ``mace next --code qe``, ``mace convert --code qe <log>``, GUI Setup's (and MCP
    ``setup_code_*``'s) command for the run (``code_setup.command``) and the engine's child of a v2 plan whose SP step
    runs in QE write the same input; the child's record carries the engine's handoff keys."""
    from test_engine_codes import WID, _put, children, engine, plan, row_of, settings_of
    from test_engine_codes import env as engine_env           # noqa: F401  (the fixture, below by hand)
    from mace.codes import cli
    from mace.gui import code_setup
    out = _lammps_parent(tmp_path / "lmp")
    folder = out.parent
    env = child_env(tmp_path)
    nxt = _run(env, tmp_path / "next", "next", "--batch", "--code", "qe", "--calc-type", "SP", str(out))
    assert nxt.returncode == 0, nxt.stderr[-3000:]
    conv = _run(env, tmp_path / "convert", "convert", "--code", "qe", "--batch", "--calc-type", "SP", str(out))
    assert conv.returncode == 0, conv.stderr[-3000:]
    written = _files(tmp_path / "next", records=False)
    assert written and written == _files(tmp_path / "convert", records=False)

    class St:
        root = folder

        def rel(self, p):
            return Path(p).relative_to(folder).as_posix()

        def resolve(self, rel, must_exist=True):
            return folder / rel
    ans = code_setup.resolve(St(), {"selection": {"code": "qe", "calc_type": "SP"}, "values": {}, "path": out.name})
    assert ans.follow is not None and not ans.follow.refusal
    argv = code_setup.command(St(), ans)["argv"]
    assert argv == ["convert", "--code", "qe", "--batch", out.name, "--magnetic-order", "not-set", "--calc-type", "SP"]
    gui = tmp_path / "gui"
    gui.mkdir()
    monkeypatch.chdir(folder)
    assert cli.convert_main(argv[1:] + ["--output-dir", str(gui)]) == 0
    assert _files(gui, records=False) == written

    # the engine: the same files as a completed LAMMPS row, a v2 plan whose SP step is QE's
    from fake_slurm import FakeSlurm
    root = tmp_path / "eng"
    root.mkdir()
    fake = FakeSlurm(root / "fs")
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    for k in ("MACE_SITE_CONFIG", "HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(k, env[k]) if k in env else monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    monkeypatch.chdir(root)
    plan(root, ["OPT", "SP"], {"OPT": {"code": "lammps", "calculation_type": "OPT"},
                               "SP": {"code": "qe", "calculation_type": "SP"}})
    eng = engine(root)
    side = json.loads(out.with_suffix(".mace.json").read_text())
    files = {p.name[len(out.stem):]: p for p in folder.iterdir() if p.is_file() and p.name.startswith(out.stem)}
    parent_id = _put(eng, root, "step_001_OPT", out.stem, files, "OPT", side["material_id"], code="lammps",
                     workflow_step=1)
    eng.execute_workflow_step(side["material_id"], parent_id)
    (child,) = children(root, parent_id)
    made = Path(child["input_file"])
    assert {made.name: made.read_text()} == {k: v for k, v in written.items() if k.endswith(".pwi")}
    engine_keys = set(settings_of(row_of(root, child["calc_id"])).get("handoff") or {})
    (rec,) = (tmp_path / "next").glob("*.mace.json")
    assert set(json.loads(rec.read_text())["run"].get("handoff") or {}) == engine_keys
    assert WID


# --- (11) dimensionalities: the surface-parity rows -----------------------------------------------------------------

def test_next_rows_run_every_dimensionality():
    import test_surface_parity as sp
    rows = [r for r in sp.ROUTES if r[1] == "cli:next"]
    assert sorted((r[0], r[4]) for r in rows) == [("lammps", (3, 2, 1, 0)), ("qe", (3, 2, 1, 0))]
    assert all(r[5] is None for r in rows)


# --- (12) decision 58: every default of a cross-code child with its origin ------------------------------------------

def test_explain_defaults_names_each_origin(tmp_path):
    out = _crystal_parent(tmp_path)
    env = child_env(tmp_path)
    proc = _run(env, tmp_path / "x", "next", "--batch", "--code", "qe", "--calc-type", "SP", "--explain-defaults",
                str(out))
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "(a cross-code follow-up)" in proc.stdout
    assert re.search(r"^  Functional: .*\(from the parent[;)].*$", proc.stdout, re.M), proc.stdout
    values = [ln for ln in proc.stdout.splitlines() if re.match(r"^  [A-Z][^:]*: ", ln) and "not carried" not in ln]
    words = r"yours|from the parent|MACE's default[^;)]*|pw\.x's default|from the structure|your [^;)]*|written|default"
    assert values and all(re.search(r"\((%s)[;)]" % words, ln)
                          for ln in values), [ln for ln in values if not re.search(r"\((%s)[;)]" % words, ln)]
    assert not list((tmp_path / "x").glob("*.pwi"))


# --- (13) the deleted refusal ---------------------------------------------------------------------------------------

def test_the_cross_code_refusal_is_gone():
    for top in ("mace", "docs"):
        for path in (REPO_ROOT / top).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".md", ".js", ".txt"):
                assert CROSS_CODE_WORDS not in path.read_text(encoding="utf-8", errors="replace"), path
