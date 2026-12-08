"""``mace next --list`` after another code's run: the CRYSTAL kinds that cannot follow it are listed by group.

After a QE run, CRYSTAL offers OPT, SP and FREQ; every other CRYSTAL kind is refused for one of two reasons, and the
listing printed each refused kind on its own line with its full reason (16 lines of up to 190 characters). Each
refused row now carries a ``group`` sentence beside its own reason (``mace.codes.next.offers``), and the listing
prints the offered kinds, then one line per group: "After an SP in CRYSTAL: BAND, DOSS, ..." and "From a finished
CRYSTAL run only: TAU, ELASTIC, ...". ``--json`` keeps every row with its reason and gains ``group``.

The group of a row is read from the reason it carries (``handoff.RESTART_NEEDS_SAME_CODE`` and
``crystal.handoff_in.KIND_REFUSED``, the product's own sentences), never retyped here.
"""
import json

from test_cli_code_qe import child_env, mace
from test_cli_next import _crystal_parent, _qe_parent


def _rows(env, out, cwd):
    r = mace(env, "next", "--list", "--json", str(out), cwd=cwd)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["rows"]


def test_each_refused_kind_carries_its_group(tmp_path):
    from mace.codes import handoff
    from mace.codes import next as code_next
    from mace.codes.crystal import handoff_in
    out = _qe_parent(tmp_path)
    rows = _rows(child_env(tmp_path), out, tmp_path)
    assert all("group" in r for r in rows)
    cry = [r for r in rows if r["code"] == "crystal"]
    after_sp = [r["kind"] for r in cry if r["reason"] == handoff.RESTART_NEEDS_SAME_CODE.format(
        kind=r["kind"], child="CRYSTAL", parent="QE")]
    from_run = [r["kind"] for r in cry if r["reason"] == handoff_in.KIND_REFUSED.format(kind=r["kind"])]
    assert "BAND" in after_sp and "ELASTIC" in from_run
    for r in cry:
        if r["kind"] in after_sp:
            assert r["group"] == code_next.GROUP_AFTER_SP.format(child="CRYSTAL") == "After an SP in CRYSTAL", r
        elif r["kind"] in from_run:
            assert r["group"] == code_next.GROUP_FROM_RUN.format(child="CRYSTAL") == \
                "From a finished CRYSTAL run only", r
        else:
            assert r["offered"] and r["group"] == "", r
    # every row keeps its own reason (the GUI and MCP read it)
    assert all(r["reason"] for r in cry if not r["offered"])


def test_list_prints_one_line_per_group(tmp_path):
    out = _qe_parent(tmp_path)
    env = child_env(tmp_path)
    rows = _rows(env, out, tmp_path)
    shown = mace(env, "next", "--list", str(out), cwd=tmp_path)
    assert shown.returncode == 0, shown.stderr
    text = shown.stdout
    block = text[text.index("CRYSTAL23"):text.index("LAMMPS")]
    lines = block.splitlines()
    cry = [r for r in rows if r["code"] == "crystal"]
    for group in ("After an SP in CRYSTAL", "From a finished CRYSTAL run only"):
        kinds = [r["kind"] for r in cry if r["group"] == group]
        assert "    %s: %s" % (group, ", ".join(kinds)) in lines, block
    # the refused CRYSTAL kinds are not listed one by one any more; the offered ones are
    assert "not available" not in block, block
    for r in cry:
        if r["offered"]:
            assert any(ln.strip().split(": ", 1)[-1].startswith(r["kind"]) for ln in lines if ln.strip()[:1].isdigit())
    assert max(len(ln) for ln in lines) < 120, block


def test_a_crystal_run_lists_as_before(tmp_path):
    """A CRYSTAL parent: every row's group is empty and TAU keeps its numbered line with its reason."""
    from mace.codes import next as code_next
    out = _crystal_parent(tmp_path)
    env = child_env(tmp_path)
    rows = _rows(env, out, tmp_path)
    assert {r["group"] for r in rows} == {""}
    shown = mace(env, "next", "--list", str(out), cwd=tmp_path)
    assert shown.returncode == 0, shown.stderr
    assert "    7: TAU (not available: %s)" % code_next.NO_CRYSTAL_ROUTE.format(kind="TAU") in shown.stdout.splitlines()
