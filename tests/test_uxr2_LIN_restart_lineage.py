"""The geometry source a folder build infers for a CRYSTAL restart of a CRYSTAL run of its own type (an OPT from
an OPT, an SP from an SP): the restart's deck asks for GUESSP and the parent's ``.f9`` is staged beside it as
``<deck stem>.f20`` (as `mace opt2d12` and the workflow engine stage it). The restart's source is the run whose
``.f9`` that file is, byte for byte, and whose final geometry is the restart's starting one; two runs that only
share a geometry are never linked. The other edges keep the module's rule (an SP or a FREQ in a sibling folder
takes the OPT whose final geometry it starts from).

Built through `mace analyze --extract-properties DIR --register` on the example suite's hBN slab (no stored
starting positions: the restart's output is read). The restart outputs are the suite's own outputs: an OPT
restart's output is the OPT's output from its final geometry on (its first printed geometry is the OPT's last),
dated a day later; an SP restart's output is the SP's output, dated a day later. The ``.f9`` files are stand-ins
(the suite keeps none); a restart's ``.f20`` is a copy of its parent's, as the staging copies it.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_db_record as T  # noqa: E402

HBN = "3-slab-2d/hBN"


def _later(text: str, day: int) -> str:
    """The output dated ``day`` October 2026 (the suite's hBN runs are dated 22 October 2026)."""
    assert text.count("DATE 22 10 2026") >= 2, "the suite's hBN output is no longer dated 22 October 2026"
    return text.replace("DATE 22 10 2026", f"DATE {day} 10 2026")


def _from_final(text: str) -> str:
    """An OPT output that starts where ``text`` ends: its first printed geometry is ``text``'s final one."""
    cut = text.index(" GEOMETRY FOR WAVE FUNCTION")
    resume = text.rindex("\n", 0, text.index("* OPT END")) + 1
    assert "ATOMS IN THE ASYMMETRIC UNIT" in text[resume:]
    return text[:cut] + text[resume:]


def _with_guessp(deck: str) -> str:
    lines = deck.splitlines(keepends=True)
    k = next(i for i, line in enumerate(lines) if line.strip().upper() == "SCFDIR")
    return "".join(lines[:k] + ["GUESSP\n"] + lines[k:])


def _run(folder: Path, stem: str, deck: str, out: str, f9: bytes = None, f20: Path = None):
    folder.mkdir(parents=True)
    (folder / f"{stem}.d12").write_text(deck)
    (folder / f"{stem}.out").write_text(out)
    if f9 is not None:
        (folder / f"{stem}.f9").write_bytes(f9)
    if f20 is not None:
        shutil.copy2(f20, folder / f"{stem}.f20")


def _suite(root: Path):
    T.cli(root, "examples", "copy", "suite")
    src = root / "suite" / HBN
    return {k: (src / k / f"hBN_{k.lower()}.d12").read_text() for k in ("OPT", "SP", "FREQ")}, \
        {k: (src / k / f"hBN_{k.lower()}.out").read_text() for k in ("OPT", "SP", "FREQ")}


def _edges(db: Path) -> dict:
    """{output file name: (geometry source's output file name or None, its flag)} and the materials."""
    got = T.rows(db, "SELECT calc_id, material_id, output_file, geometry_source_calc_id, flags_json FROM "
                     "calculations")
    name = {r["calc_id"]: Path(r["output_file"]).name for r in got}
    assert len({r["material_id"] for r in got}) == 1, sorted({(name[r["calc_id"]], r["material_id"]) for r in got})
    return {name[r["calc_id"]]: (name.get(r["geometry_source_calc_id"]),
                                 json.loads(r["flags_json"] or "{}").get("lineage")) for r in got}


def test_restarts_take_the_run_whose_matrix_they_start_from(tmp_path):
    decks, outs = _suite(tmp_path)
    w = tmp_path / "w"
    opt9, sp9 = b"OPT density matrix\n" * 4096, b"SP density matrix\n" * 4096
    _run(w / "opt", "hBN_opt", decks["OPT"], outs["OPT"], f9=opt9)
    # an OPT restarted from the OPT (GUESSP, the OPT's .f9 staged)
    _run(w / "optg", "hBN_opt_opt_PBE-D3_optimized", _with_guessp(decks["OPT"]),
         _later(_from_final(outs["OPT"]), 23), f20=w / "opt" / "hBN_opt.f9")
    # the same output without GUESSP: it only shares the OPT's geometry
    _run(w / "optn", "hBN_opt_again", decks["OPT"], _later(_from_final(outs["OPT"]), 24))
    T.build(tmp_path, "w", "w/materials.db")
    e = _edges(w / "materials.db")
    assert e["hBN_opt_opt_PBE-D3_optimized.out"] == ("hBN_opt.out", "inferred"), e
    assert e["hBN_opt_again.out"] == (None, None), e
    assert e["hBN_opt.out"] == (None, None), e

    v = tmp_path / "v"
    _run(v / "opt", "hBN_opt", decks["OPT"], outs["OPT"], f9=opt9)
    _run(v / "sp", "hBN_sp", decks["SP"], outs["SP"], f9=sp9)
    # an SP restarted from the SP
    _run(v / "spg", "hBN_sp_sp_PBE-D3_optimized", _with_guessp(decks["SP"]), _later(outs["SP"], 23),
         f20=v / "sp" / "hBN_sp.f9")
    # a second SP of the OPT, without GUESSP, and one whose staged matrix is no run's
    _run(v / "sp2", "hBN_sp2", decks["SP"], _later(outs["SP"], 24))
    (tmp_path / "other.f9").write_bytes(b"another density matrix\n" * 4096)
    _run(v / "spx", "hBN_sp_x", _with_guessp(decks["SP"]), _later(outs["SP"], 25), f20=tmp_path / "other.f9")
    _run(v / "freq", "hBN_freq", decks["FREQ"], outs["FREQ"])
    T.build(tmp_path, "v", "v/materials.db")
    e = _edges(v / "materials.db")
    assert e["hBN_sp_sp_PBE-D3_optimized.out"] == ("hBN_sp.out", "inferred"), e
    for name in ("hBN_sp.out", "hBN_sp2.out", "hBN_sp_x.out", "hBN_freq.out"):
        assert e[name] == ("hBN_opt.out", "inferred"), (name, e)
    assert e["hBN_opt.out"] == (None, None), e


def test_a_restart_stored_before_its_parent_gets_the_same_edge(tmp_path):
    decks, outs = _suite(tmp_path)
    want = {}
    for order in (("opt", "optg"), ("optg", "opt")):
        w = tmp_path / "-".join(order)
        _run(w / "opt", "hBN_opt", decks["OPT"], outs["OPT"], f9=b"OPT density matrix\n" * 4096)
        _run(w / "optg", "hBN_opt_opt_PBE-D3_optimized", _with_guessp(decks["OPT"]),
             _later(_from_final(outs["OPT"]), 23), f20=w / "opt" / "hBN_opt.f9")
        for sub in order:               # one build per run, as the queue's completion step stores one run
            T.cli(tmp_path, "analyze", "--extract-properties", f"{w.name}/{sub}", "--db-path",
                  f"{w.name}/materials.db", "--register")
        want[order] = _edges(w / "materials.db")
    assert want[("opt", "optg")]["hBN_opt_opt_PBE-D3_optimized.out"] == ("hBN_opt.out", "inferred"), want
    assert want[("optg", "opt")] == want[("opt", "optg")], want
