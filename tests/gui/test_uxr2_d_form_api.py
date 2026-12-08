"""UXR2-d's server rows of GUI Setup's other-code pane and "next" pane, without a browser (the routes in process, the
preview over HTTP): a changed row's line names the default it replaces (U-032 b: the layout's ``initial``), the kinds
that cannot follow a run come with their group (U-034 a), the MD supercell stop names the row above it, not a flag
(U-034 b), and a family's first use puts the pseudopotentials as one line before the notes (U-016 i). The lines the
two JavaScript files gained take their colors from the theme's tokens only.

Every expected text is read at test time: the form's own default lines, ``mace next``'s offers and refusal, the run's
notes from the route's log. Runs: the suite's diamond_opt.cif, its Quantum ESPRESSO SP of diamond and its LAMMPS MD of
diamond (examples/suite/{qe,lammps}/2-dense-3d/diamond)."""
import lzma
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
from test_code_setup_api import Handler, St, form

pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
QE_SP = SUITE / "qe" / "2-dense-3d" / "diamond" / "SP"
LMP_MD = SUITE / "lammps" / "2-dense-3d" / "diamond" / "MD"
PWO = "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"
MD_LOG = "diamond_md_lmp_nvt298p15K_UFF4MOF.log"
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"


def _copy(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix == ".xz":
            (dst / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, dst / f.name)
    return dst


def _field(f, key):
    return next(x for x in f["fields"] if x["key"] == key)


def _shown(line):
    """A default line's value as the line names it: without "Default " and the source; a "Not set" line whole."""
    return line[len("Default "):].split(" · ", 1)[0] if line.startswith("Default ") else line


# ------------------------------------------------------------------------------------------- U-032 b
def test_a_changed_row_names_the_default_it_replaces(tmp_path, monkeypatch):
    """The layout's ``initial`` holds, for each value the form sets, the default line's value of the same form
    without it (a choice, a number, and a key whose default is not set), and nothing for the keys it does not set."""
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    shutil.copyfile(DIAMOND, tmp_path / DIAMOND.name)
    sel = {"code": "qe", "calc_type": "SP"}
    st, plain = form(tmp_path, sel, path=DIAMOND.name)
    assert st == 200, plain
    fn = _field(plain, "method.functional")
    pick = next(c["value"] for c in fn["choices"] if c["offered"] and c["value"] != fn["default"]["value"])
    moment = _field(plain, "spin.initial_moment")["default"]["value"]
    unset = _field(plain, "qe.mixing_beta")                  # a key whose default is not set (pw.x's own)
    assert unset["default"]["value"] is None, unset["default"]
    values = {"method.functional": pick, "spin.initial_moment": moment + 0.5, unset["key"]: 0.3}
    st, f = form(tmp_path, sel, values, path=DIAMOND.name)
    assert st == 200 and not f["refusals"], f["refusals"]
    want = {k: _shown(_field(plain, k)["default"]["line"]) for k in values}
    assert f["layout"]["initial"] == want, (f["layout"].get("initial"), want)
    assert want[unset["key"]].startswith("Not set"), want
    # the field's own line still names your value (the pane composes the changed row's line from both)
    assert _shown(_field(f, "method.functional")["default"]["line"]) != want["method.functional"]
    st, f = form(tmp_path, sel, path=DIAMOND.name)
    assert "initial" not in f["layout"], f["layout"].get("initial")


# ------------------------------------------------------------------------------------------- U-034 a, b
def _next_form(root, path, kind):
    from mace.gui import code_setup
    h = Handler(St(root))
    code_setup.next_form_route(h, {"path": path, "calc_type": kind, "values": {}})
    return h.out


def test_the_next_form_names_each_kind_s_group(tmp_path, monkeypatch):
    """CRYSTAL after the suite's QE SP: ``groups`` is each kind ``mace next`` refuses there with its group sentence."""
    from mace.codes import next as code_next
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    _copy(QE_SP, tmp_path / "qe")
    st, out = _next_form(tmp_path, "qe/" + PWO, "SP")
    assert st == 200, out
    rows = code_next.offers(tmp_path / "qe" / PWO)
    want = {r["kind"]: r["group"] for r in rows if r["code"] == out["code"] and r["kind"] and not r["offered"]
            and r.get("group")}
    assert want and out["groups"] == want, (out.get("groups"), want)
    assert len(set(want.values())) <= 3, want


def _cli(cwd, *argv):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none")
    return subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *argv], cwd=str(cwd),
                          env=env, capture_output=True, text=True, timeout=300)


def test_the_md_supercell_stop_names_the_row_not_the_flag(tmp_path, monkeypatch):
    """CRYSTAL SP after the suite's LAMMPS MD of diamond (a supercell, the row's default "stop"): ``mace next`` refuses
    and names its flag; the pane's refusal is the same stop with the row's sentence in place of the flag."""
    from mace.codes import handoff
    from mace.gui import code_setup
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    md = _copy(LMP_MD, tmp_path / "md")
    p = _cli(md, "next", "--code", "crystal", "--calc-type", "SP", "--batch", MD_LOG)
    assert p.returncode == 2, p.stdout + p.stderr
    cli = p.stderr.strip().splitlines()[-1]
    stop = handoff.MD_SUPERCELL_STOP.split("{m}")[0]
    assert cli.startswith(stop) and "--md-supercell" in cli, cli
    st, out = _next_form(tmp_path, "md/" + MD_LOG, "SP")
    assert st == 200, out
    got = out["refusal"]
    assert "--md-supercell" not in got, got
    row = code_setup.HANDOFF_ROWS["md_supercell"]
    assert got.endswith('. Set "%s" above to Use to run on it.' % row), got
    assert got.startswith(cli[:cli.index(" (")]), (got, cli)


# ------------------------------------------------------------------------------------------- U-016 i
@pytest.fixture
def served(tmp_path):
    import submit_util as SU
    site = tmp_path / "site.toml"
    site.write_text("")
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp_path, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    shutil.copyfile(DIAMOND, s.root / DIAMOND.name)
    try:
        yield s, pseudo
    finally:
        s.stop()
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def test_a_first_use_puts_the_pseudopotentials_first(served):
    """The first preview of a family: ``preview_head`` is the run record's family as one line, ``notes`` the log's
    notes with the first-use note (it names the family's folder) last; the second preview: no head, the notes as
    printed."""
    from mace.codes import cli
    from mace.gui import code_setup
    s, pseudo = served
    body = {"selection": {"code": "qe", "calc_type": "OPT"}, "values": {}, "path": DIAMOND.name, "wait": 120,
            "preview": True}
    lead = cli.NOTE_LINE.format(text="")
    for n in (1, 2):
        st, r = s.task_result(s.req("api/setup/code/write", body), timeout=300)
        assert st == 200 and r["code"] == 0, r
        printed = [x[len(lead):] for x in r["log"].splitlines() if x.startswith(lead)]
        first = [x for x in printed if str(pseudo) in x]
        if n == 1:
            assert len(first) == 1 and len(printed) >= 2, printed
            head = r["preview_head"]
            assert head.startswith(code_setup.PSEUDO_HEAD.format(name="")) and "\n" not in head, head
            assert head[len(code_setup.PSEUDO_HEAD.format(name="")):] in first[0], (head, first)
            assert r["notes"] == [x for x in printed if x not in first] + first, (r["notes"], printed)
        else:
            assert not first and r["preview_head"] == "" and r["notes"] == printed, r


# ------------------------------------------------------------------------------------------- the theme's tokens
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white|black|red|green|blue|gray|grey|orange|yellow)(?![-\w])")  # british-ok: a CSS color name


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def test_the_rows_lines_name_no_color_literal():
    sw = (STATIC / "js" / "setup" / "code_switch.js").read_text(encoding="utf-8")
    sf = (STATIC / "js" / "setup" / "schema_form.js").read_text(encoding="utf-8")
    regions = {
        "code_switch.js groupedLines": _between(sw, "function groupedLines(", "\n}\n"),
        "code_switch.js options message": _between(sw, "// the message of Load", "const optionsBody"),
        "code_switch.js busy": _between(sw, "// U-034 c:", "if (h.foot)"),
        "code_switch.js initial": _between(sw, "// the default each value you set", "if (L && Array.isArray(L.questions)"),
        "schema_form.js changedLine": _between(sf, "function changedLine(", "\n}\n"),
        "schema_form.js fitLists": _between(sf, "export function fitLists(", "\n}\n"),
        "schema_form.js noneSet": _between(sf, "function noneSet(", "\n}\n"),
    }
    for name, text in regions.items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
