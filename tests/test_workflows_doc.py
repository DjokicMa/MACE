"""docs/workflows.md says what the code does (Marcus, decision 30: mixed-code workflows ship in 1.1.7).

The page explains the steps of one workflow that run in different codes, so every fact it states that the code can
check is checked here against the code itself (never a copy of the page's text):

1. the page exists, has the section "Mixed-code workflows", stays under 400 lines, every relative link and anchor
   in it resolves (``test_doc_links``' check), and it names no planning path and no developer switch;
2. the edge table: for each of the nine parent -> child code pairs, the link word is the one the GUI's workflow
   builder shows for ``mace.codes.handoff.check_edge``'s status, the method column says whether the method is
   matched or the child's own (``"method"`` in ``not_carried``), and the answers it lists are the asks the check
   makes on that pair (plus the frame after an MD run);
3. the answers table: one row per ``steps.<KEY>.handoff`` key of a version 2 spec, each with the code's choices,
   the code's default, a plan key the spec accepts, and its flag in ``mace workflow --help`` and ``mace next
   --help`` (subprocesses: the real invocation path);
4. every quoted MACE message (a ``> `` line) is the rendering of one code constant, listed below with its format
   arguments, and every listed rendering is quoted;
5. the banner the page shows is the one ``mace next`` prints for the example suite's hBN OPT (CRYSTAL, HSEsol-3c)
   followed by a Quantum ESPRESSO SP; what never crosses is what the code leaves out: the "not carried" words, the
   restart refusal, the velocities and the k mesh rule;
6. the example spec the page shows is ``examples/workflows/mixed_lammps_qe_crystal.json``, it validates, and
   ``mace workflow --spec <copy> --write-plan`` writes a plan whose steps carry the codes and answers it shows;
7. every ``mace ...`` command line of the page parses (its flags are in that command's help).
"""
import dataclasses
import json
import lzma
import re
import shutil
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env
from test_doc_links import _broken

PAGE = REPO_ROOT / "docs" / "workflows.md"
EXAMPLE = REPO_ROOT / "examples" / "workflows" / "mixed_lammps_qe_crystal.json"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN_OPT = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "OPT"
WORKFLOW_DIALOG = REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "workflow_dialog.js"
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```", re.M | re.S)
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*(?![\w-])")
CODES = ("crystal", "qe", "lammps")
#: the step kinds each code's rows are checked with: the parent's (an MD run first for LAMMPS) and the child's
PARENT_KINDS = {"crystal": ("OPT",), "qe": ("OPT",), "lammps": ("MD", "OPT")}
CHILD_KINDS = {"crystal": ("SP", "FREQ"), "qe": ("SP", "OPT"), "lammps": ("OPT", "MD")}
#: a LAMMPS parent whose supercell the user set (the one case the LAMMPS -> LAMMPS question is asked)
USER_SUPERCELL = {"lammps.supercell": {"value": [2, 2, 2], "origin": "user"}}
TIMEOUT = 300


def _text():
    return PAGE.read_text(encoding="utf-8")


def _prose(text):
    return FENCE.sub("", text)


def _tables(text, first_header):
    """[(header cells, [row cells])] of each Markdown table whose header starts with ``first_header``."""
    out = []
    lines = _prose(text).splitlines()
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[:len(first_header)] == list(first_header):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip().strip("|").split("|")])
            out.append((cells, rows))
    return out


def _ticks(cell):
    return re.findall(r"`([^`]+)`", cell)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """An empty site file: the reference build of every code (no machine's site settings)."""
    path = tmp_path / "site.toml"
    path.write_text("", encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(path))
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    return path


# --- 1. the page -----------------------------------------------------------------------------------------------------

def test_the_page_has_its_section_and_its_links_resolve():
    text = _text()
    assert re.search(r"^# Workflows across codes$", text, re.M)
    assert re.search(r"^## Mixed-code workflows$", text, re.M)
    assert len(text.splitlines()) < 400
    assert _broken(PAGE) == []
    assert "MACE_DEV_FAKE_CODES" not in text and ".planning" not in text


def test_cli_and_gui_docs_link_the_page():
    """The two link lines: the end of docs/cli.md's "Workflow specs" and the lead of docs/gui.md's "Workflows"."""
    cli = (REPO_ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
    specs = cli.split("#### Workflow specs", 1)[1].split("\n### ", 1)[0]
    assert "[Workflows across codes](workflows.md)" in specs.strip().splitlines()[-1]
    gui = (REPO_ROOT / "docs" / "gui.md").read_text(encoding="utf-8")
    lead = gui.split("\n## Workflows\n", 1)[1].split("\n\n", 2)[:2]
    assert any("[Workflows across codes](workflows.md)" in p for p in lead), lead


# --- 2. the edge table -----------------------------------------------------------------------------------------------

def _label(code):
    from mace import codes
    return codes.entry(code).label


def _edge_words():
    """The GUI builder's word for each check status (workflow_dialog.js ``EDGE``)."""
    js = WORKFLOW_DIALOG.read_text(encoding="utf-8")
    line = re.search(r"const EDGE = \{(.*?)\};", js).group(1)
    return {word: status for status, word in re.findall(r'(\w+): \["\w+", "([^"]+)"\]', line)}


def _spec(pcode, pkind, ccode, ckind, handoff=None):
    steps = {}
    if pcode != "crystal":
        steps[f"{pkind}_1"] = {"code": pcode}
    entry = {} if ccode == "crystal" else {"code": ccode}
    if handoff:
        entry["handoff"] = dict(handoff)
    if entry:
        steps[f"{ckind}_2"] = entry
    return {"version": 2, "inputs": {"type": "cif", "files": []}, "sequence": [pkind, ckind], "steps": steps}


def _edge(pcode, pkind, ccode, ckind, *, handoff=None, structure=None, parent_options=None):
    """check_edge on a two-step plan, with the parent intent and child spec the workflow builds (spec.py)."""
    from mace.codes.handoff import check_edge
    from mace.workflow import spec as S
    s = _spec(pcode, pkind, ccode, ckind, handoff)
    return check_edge(pcode, pkind, S._child_spec(s, 1), structure=structure, parent_intent=S._first_intent(s),
                      parent_options=parent_options)


def _edge_rows():
    tables = _tables(_text(), ("Parent → child", "Link"))
    assert len(tables) == 1, "one edge table"
    header, rows = tables[0]
    labels = {_label(c): c for c in CODES}
    out = {}
    for row in rows:
        cells = dict(zip(header, row))
        pairs = re.findall(r"(\w+) → (\w+)", cells["Parent → child"])
        assert pairs, row
        for p, c in pairs:
            out[(labels[p], labels[c])] = cells
    return header, out


def test_the_edge_table_has_every_code_pair(site):
    _, rows = _edge_rows()
    assert set(rows) == {(p, c) for p in CODES for c in CODES}


@pytest.mark.parametrize("pcode", CODES)
@pytest.mark.parametrize("ccode", CODES)
def test_each_edge_row_is_the_checks_verdict(pcode, ccode, site):
    _, rows = _edge_rows()
    cells = rows[(pcode, ccode)]
    words = _edge_words()
    pkind, ckind = PARENT_KINDS[pcode][0], CHILD_KINDS[ccode][0]
    answers = {"md_supercell": "use"} if pcode == "lammps" and ckind != "MD" else None
    v = _edge(pcode, pkind, ccode, ckind, handoff=answers)
    word = cells["Link"].strip()
    assert words.get(word) == v.status, (pcode, ccode, word, v.status)
    method = cells["Method"]
    if pcode == ccode:
        assert method.startswith("The step's own"), method
    elif "method" in v.not_carried:
        assert method.startswith("The child code's own"), method
    else:
        assert method.startswith("Matched"), method
    asked = set()
    for pk in PARENT_KINDS[pcode]:
        for ck in CHILD_KINDS[ccode]:
            opts = USER_SUPERCELL if pcode == ccode == "lammps" else None
            asked |= {a.id for a in _edge(pcode, pk, ccode, ck, parent_options=opts).asks}
            if pk == "MD":
                asked.add("frame")
    assert set(_ticks(cells["Asked"])) == asked, (pcode, ccode, cells["Asked"], asked)


# --- 3. the answers table --------------------------------------------------------------------------------------------

def _answer_rows():
    tables = _tables(_text(), ("Answer", "What it decides"))
    assert len(tables) == 1, "one answers table"
    header, rows = tables[0]
    return {_ticks(row[0])[0]: dict(zip(header, row)) for row in rows}


@pytest.fixture(scope="module")
def helps(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("workflows-doc-help")
    env = mace_env(tmp, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", COLUMNS="1000")
    out = {}
    for command in ("workflow", "next"):
        r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", command, "--help"], cwd=str(tmp), env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
        assert r.returncode == 0, r.stderr[-2000:]
        out[command] = r.stdout
    return out


def _code_defaults():
    """Each answer's default as the code applies it: the asks' defaults, map_intent's dispersion_drop, and mace next's
    help (the frame rule a parent's trajectory is read with when none is given)."""
    import inspect
    from mace.codes import next as N
    from mace.core import handoff as CH
    freq = _edge("qe", "OPT", "crystal", "FREQ").asks
    md = _edge("lammps", "MD", "qe", "SP").asks
    lam = _edge("lammps", "MD", "lammps", "MD", parent_options=USER_SUPERCELL).asks
    helps = {key: re.search(r"default (\w+)\)", text).group(1) for _, key, text in N.HANDOFF_FLAGS}
    out = {"frame": helps["frame"],
           "freq_geometry": next(a.default for a in freq if a.id == "freq_geometry"),
           "md_supercell": next(a.default for a in md if a.id == "md_supercell"),
           "dispersion_drop": inspect.signature(CH.map_intent).parameters["dispersion_drop"].default,
           "lammps_supercell": next(a.default for a in lam if a.id == "lammps_supercell")}
    for key, value in helps.items():
        assert out[key] == value, (key, out[key], value)      # mace next says the default the code applies
    return out


def test_the_answers_table_has_every_handoff_key():
    from mace.workflow import spec as S
    assert list(_answer_rows()) == list(S.HANDOFF_KEYS)


@pytest.mark.parametrize("key", ["frame", "freq_geometry", "md_supercell", "dispersion_drop", "lammps_supercell"])
def test_each_answer_row_is_the_codes(key, helps, site):
    from mace.codes.handoff import HANDOFF_ANSWERS
    from mace.core.trajectory import parse_frame_rule
    from mace.workflow import spec as S
    row = _answer_rows()[key]
    choices = _ticks(row["Choices"])
    if key == "frame":
        assert choices == ["representative", "last", "N", "sample:K"], choices
        for form in ("representative", "last", "5", "-1", "sample:3"):
            parse_frame_rule(form)
    else:
        assert tuple(choices) == HANDOFF_ANSWERS[key], (key, choices)
    assert _ticks(row["Default"])[0] == _code_defaults()[key], (key, row["Default"])
    plan_key = _ticks(row["Plan key"])
    assert plan_key == [f"handoff.{key}"], plan_key
    assert "`steps.<KEY>.handoff`" in _text()
    S._check_handoff_shape("X_2", {key: "last" if key == "frame" else HANDOFF_ANSWERS[key][0]})
    flag = _ticks(row["Flag"])[0]
    assert flag == S.HANDOFF_FLAGS[key]
    assert flag in FLAG.findall(helps["workflow"]) and flag in FLAG.findall(helps["next"]), flag


def test_a_spec_must_answer_the_md_supercell(site):
    """The answers table: an MD supercell is never run on silently; a spec without the answer is refused."""
    from mace.workflow import spec as S
    row = _answer_rows()["md_supercell"]
    assert "spec" in row["Default"] and "must" in row["Default"], row["Default"]
    s = _spec("lammps", "MD", "qe", "SP")
    with pytest.raises(S.SpecError) as err:
        S.check_edges(s, S.edge_verdicts(s, structures=[None]))
    assert "set steps.SP_2.handoff.md_supercell to use or stop" in str(err.value)


# --- 4. quoted messages ----------------------------------------------------------------------------------------------

def _renderings():
    """(constant name, rendered text) of every message the page quotes, in the page's order."""
    from mace.codes import handoff as H
    from mace.codes.lammps import capabilities as LC
    from mace.core import refusal as R
    from mace.workflow import spec as S
    from mace.workflow import status as ST
    return [
        ("FREQ_QUESTION", H.FREQ_QUESTION.format(child="CRYSTAL", source="a QE run")),
        ("FREQ_REOPTIMIZE", H.FREQ_REOPTIMIZE.format(child="CRYSTAL")),
        ("FREQ_DIRECT", H.FREQ_DIRECT),
        ("status.handoff_lines nonstationary", ST.handoff_lines({}, {"nonstationary": True})[-1]),
        ("MD_SUPERCELL_QUESTION_PLAN", H.MD_SUPERCELL_QUESTION_PLAN.format(parent="LAMMPS", child="QE")),
        ("LAMMPS_SUPERCELL_RULE", H.LAMMPS_SUPERCELL_RULE.format(child="LAMMPS")),
        ("BRANCH_TAU_NOT_RUN", S.BRANCH_TAU_NOT_RUN),
        ("FUNCTIONAL_FAMILY", R.FUNCTIONAL_FAMILY.format(child="QE", source="PBE0-13", target="PBE0")),
        ("FUNCTIONAL_RUNG_CLOSEST", R.FUNCTIONAL_RUNG_CLOSEST.format(child="QE", source="B1WC", target="B3LYP",
                                                                     rung="hybrid")),
        ("METHOD_SET_FOR_STEP", H.METHOD_SET_FOR_STEP.format(child="QE", name="PBE", source="HSE06")),
        ("KMESH_OWN_RULE", R.KMESH_OWN_RULE.format(child="CRYSTAL")),
        ("RESTART_NEEDS_SAME_CODE", H.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")),
        ("MD_SUPERCELL_STOP", H.MD_SUPERCELL_STOP.format(m=125, child="QE")),
        ("lammps RL4", LC.RL4),
    ]


def _quotes(text):
    return [line[2:].strip() for line in _prose(text).splitlines() if line.startswith("> ")]


def test_every_quote_is_a_code_message():
    rendered = [t for _, t in _renderings()]
    quotes = _quotes(_text())
    assert [q for q in quotes if q not in rendered] == []
    assert [t for t in rendered if t not in quotes] == []


def test_the_quoted_renderings_are_what_the_code_says(site):
    """The renderings with format arguments are the texts the check gives on those edges."""
    from mace.codes import handoff as H
    from mace.core.structure import Structure
    v = _edge("qe", "OPT", "crystal", "FREQ")
    assert [a.question for a in v.asks] == [dict(_renderings())["FREQ_QUESTION"]]
    v = _edge("lammps", "MD", "qe", "SP")
    assert [a.question for a in v.asks] == [dict(_renderings())["MD_SUPERCELL_QUESTION_PLAN"]]
    v = _edge("qe", "OPT", "crystal", "BAND")
    assert v.status == "refused" and v.inserts == ("SP@crystal",)
    assert v.refusals[0].reason == dict(_renderings())["RESTART_NEEDS_SAME_CODE"]
    a = 3.567
    diamond = Structure(numbers=(6, 6), positions=((0.0, 0.0, 0.0), (a / 4, a / 4, a / 4)),
                        lattice=((0.0, a / 2, a / 2), (a / 2, 0.0, a / 2), (a / 2, a / 2, 0.0)))
    v = _edge("crystal", "OPT", "lammps", "MD", structure=dataclasses.replace(diamond, charge=1))
    assert v.status == "refused" and v.refusals[0].reason == dict(_renderings())["lammps RL4"]
    v = _edge("qe", "OPT", "lammps", "OPT", structure=dataclasses.replace(diamond, magmoms=(1.0, -1.0)))
    assert v.not_carried == ("method", "magnetic moments")
    assert H.FREQ_DIRECT == dict(_renderings())["FREQ_DIRECT"]
    for functional, name in (("PBE0-13", "FUNCTIONAL_FAMILY"), ("B1WC", "FUNCTIONAL_RUNG_CLOSEST")):
        v = _crystal_parent_edge(functional, "qe")
        assert [s.reason for s in v.substitutions] == [dict(_renderings())[name]], functional
    v = _crystal_parent_edge("HSE06", "qe", options={"method.functional": "PBE"})
    assert v.substitutions == () and v.notes == (dict(_renderings())["METHOD_SET_FOR_STEP"],)
    assert (v.intent.method.name, v.intent.method.dispersion) == ("PBE", "D3BJ")


def _crystal_parent_edge(functional, ccode, options=None):
    """A CRYSTAL OPT of ``functional`` (no D3) followed by an SP in ``ccode`` (with the step's own ``options``)."""
    from mace.codes.handoff import check_edge
    from mace.workflow import spec as S
    child = {"code": ccode}
    if options:
        child["options"] = dict(options)
    s = {"version": 2, "inputs": {"type": "cif", "files": []}, "sequence": ["OPT", "SP"],
         "steps": {"OPT_1": {"overrides": {"dft_functional": functional,
                                           "use_dispersion": functional == "HSE06"}}, "SP_2": child}}
    return check_edge("crystal", "OPT", S._child_spec(s, 1), parent_intent=S._first_intent(s))


# --- 5. the banner and what never crosses ----------------------------------------------------------------------------

def _hbn_banner(tmp_path):
    from mace.codes import next as N
    from mace.codes.handoff import check_handoff
    from mace.core.calculation import CalculationSpec
    from mace.core.run import RunHandle
    from mace.workflow import spec as S
    work = tmp_path / "hbn"
    work.mkdir()
    shutil.copyfile(HBN_OPT / "hBN_opt.d12", work / "hBN_opt.d12")
    (work / "hBN_opt.out").write_bytes(lzma.decompress((HBN_OPT / "hBN_opt.out.xz").read_bytes()))
    child = CalculationSpec(method=S.step_method("qe", "SP"), calc_type="SP", code="qe", settings={})
    v = check_handoff(RunHandle("hBN", "crystal", str(work), "hBN_opt"), child)
    return v, list(N.banner(v, _label("crystal"), _label("qe"), "hBN_opt"))


def test_the_banner_is_what_mace_next_prints(tmp_path, site):
    pytest.importorskip("ase", reason="the page shows the banner of a parent deck MACE reads (LG reads it with ASE)")
    v, banner = _hbn_banner(tmp_path)
    shown = [body.rstrip("\n").splitlines() for _, body in FENCE.findall(_text())
             if body.startswith(banner[0].split(" run ")[0])]
    assert shown == [banner], (shown, banner)
    assert v.status == "ok"


def _carried_line(text):
    paragraphs = [" ".join(x.split()) for x in _prose(text).split("\n\n")]
    paragraphs = [p for p in paragraphs if "names what stays behind" in p]
    assert len(paragraphs) == 1, paragraphs
    return set(_ticks(paragraphs[0].split("names what stays behind", 1)[1].split(".")[0]))


def test_the_not_carried_words_are_the_codes(tmp_path, site):
    """Every word the page lists is one the code leaves out, and every word the code leaves out is listed."""
    from mace.codes import handoff as H
    from mace.core.structure import Structure
    a = 3.567
    magnetic = Structure(numbers=(6, 6), positions=((0.0, 0.0, 0.0), (a / 4, a / 4, a / 4)),
                         lattice=((0.0, a / 2, a / 2), (a / 2, 0.0, a / 2), (a / 2, a / 2, 0.0)), magmoms=(1.0, -1.0))
    seen = set(_hbn_banner(tmp_path)[0].not_carried)
    from mace.utils import lowdim_groups
    (tmp_path / "unread").mkdir()
    with pytest.MonkeyPatch.context() as mp:     # a parent deck MACE cannot read (its layer group taken out of the
        mp.setattr(lowdim_groups, "LAYER_GROUP_PROVED", lowdim_groups.LAYER_GROUP_PROVED - {78})   # proved set)
        seen |= set(_hbn_banner(tmp_path / "unread")[0].not_carried)
    for p in CODES:
        for c in CODES:
            if p != c:
                for pk in PARENT_KINDS[p]:
                    for ck in CHILD_KINDS[c]:
                        seen |= set(_edge(p, pk, c, ck, handoff={"md_supercell": "use"} if pk == "MD" and ck != "MD"
                                          else None, structure=magnetic).not_carried)
    assert _carried_line(_text()) == seen, seen
    assert H._KMESH_CHILDREN == frozenset({"qe"})      # the page: only QE takes a parent's k mesh


def test_velocities_cross_only_within_lammps():
    from mace.core.handoff import structure_for_child
    from mace.core.structure import Structure
    s = Structure(numbers=(1, 1), positions=((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)), lattice=(None, None, None),
                  velocities=((0.1, 0.0, 0.0), (0.0, 0.1, 0.0)))
    assert structure_for_child(s, child_code="qe").velocities == ()
    assert structure_for_child(s, child_code="lammps", same_md_code=True).velocities == s.velocities
    assert "velocities" in _text()


# --- 6. the example --------------------------------------------------------------------------------------------------

def _example_block():
    blocks = [json.loads(body) for lang, body in FENCE.findall(_text()) if lang.strip() == "json"]
    assert len(blocks) == 1, "one JSON spec"
    return blocks[0]


def test_the_example_is_the_shipped_spec_and_writes_its_plan(tmp_path):
    from mace.workflow.spec import validate_spec
    block = _example_block()
    assert block == json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert "../examples/workflows/mixed_lammps_qe_crystal.json" in _text()
    validate_spec(block, EXAMPLE.parent)
    wf = tmp_path / "examples" / "workflows"
    wf.mkdir(parents=True)
    spec = wf / EXAMPLE.name
    spec.write_text(json.dumps(block), encoding="utf-8")
    cif = tmp_path / DIAMOND.relative_to(REPO_ROOT)
    cif.parent.mkdir(parents=True)
    shutil.copyfile(DIAMOND, cif)
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MACE_DEV_FAKE_CODES="1")
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", spec.name, "--write-plan",
                        "--json"], cwd=str(wf), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=TIMEOUT)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    out = json.loads(p.stdout)
    plan = json.loads(open(out["plan_file"], encoding="utf-8").read())
    steps = plan["step_configurations"]
    assert plan["plan_version"] == 2 and list(steps) == [f"{t}_{i + 1}" for i, t in enumerate(block["sequence"])]
    for key, entry in steps.items():
        given = block["steps"].get(key, {})
        assert entry.get("code") == given.get("code"), key
        assert entry.get("handoff") == given.get("handoff"), key


# --- 7. command lines ------------------------------------------------------------------------------------------------

def test_every_command_line_parses(helps):
    bad = []
    lines = [line.strip() for _, body in FENCE.findall(_text()) for line in body.splitlines()
             if line.strip().startswith("mace ")]
    lines += re.findall(r"`(mace [^`\n]+)`", _prose(_text()))
    assert lines
    for line in lines:
        line = re.split(r"\s+#\s", line, maxsplit=1)[0]
        if "<" in line:
            continue                    # a form with a placeholder (``mace convert --code <code>``), not a command
        command = line.split()[1]
        if command not in helps:
            bad.append(f"{line}: not a command this test reads the help of")
            continue
        listed = set(FLAG.findall(helps[command]))
        bad += [f"{line}: {f}" for f in FLAG.findall(line) if f not in listed]
    assert not bad, bad
