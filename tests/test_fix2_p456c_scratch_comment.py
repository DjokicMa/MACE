"""FIX2-P456c row 1, F456-134 (Marcus, round 209 item 7, option 1): the scratch guard's comment list in a job script
of a site with ``[paths] scratch_fallback`` set numbers from 1 and names, in order, the directories the written
guard tries.

At the base, ``site.customize_generator_text`` replaced the guard and deleted the comment item "1. /mnt/scratch/$USER
resolved ..." that named the built-in directory, so the list began at "2." (a set fallback was not named at all).
Now a set fallback is item 1 in the built-in directory's place, and with ``""`` (no fallback) the items that stay
are numbered 1 and 2. A site without the key gets the template's bytes, as before (round 207: no byte of a default
CRYSTAL job script moves).

V2 sources: the guard's candidates and their order are the written script's own lines (``MACE_SCRATCH_TRY+=``
after ``$SCRATCH``: the fallback, ``$DIR/.mace_scratch``, ``$TMPDIR``); the byte oracle for the default is the
template run by hand (``test_site_jobscript._template_output``). The CLI cases run the real ``mace_cli``.
"""
import json
import re
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_array_default_path_golden import BAND_D3, SP_D12
from test_site_jobscript import PROP, SCF, _deck, _env, _mace, _template_output, _toml

from mace.submission import site

SUB = REPO_ROOT / "mace" / "submission"
ITEM = re.compile(r"^#   (\d+)\. (.*)$")


@pytest.fixture(autouse=True)
def _fresh():
    site._MEMO.clear()
    site._SLURM_MEMO.clear()
    yield
    site._MEMO.clear()
    site._SLURM_MEMO.clear()


def comment_items(text):
    """[(number, first line's text)] of the scratch guard's numbered comment list (between "the path after
    $SCRATCH:" and "With none writable")."""
    lines = text.split("\n")
    s = next(i for i, l in enumerate(lines) if l.startswith("# the path after $SCRATCH:"))
    e = next(i for i, l in enumerate(lines) if l.startswith("# With none writable"))
    return [(int(m.group(1)), m.group(2)) for m in (ITEM.match(l) for l in lines[s + 1:e]) if m]


def guard_tries(text):
    """The candidates the written guard adds after $SCRATCH, in order: the fallback directory (as written, $USER
    for $MACE_USER), "the submit directory" for $DIR/.mace_scratch, "$TMPDIR"."""
    out = []
    for l in text.split("\n"):
        m = re.match(r'^\s*MACE_SCRATCH_TRY\+=\("\$\(readlink -f "([^"]+)"\)\$MACE_SCRATCH_SUFFIX"\)$', l)
        if m:
            out.append(m.group(1).replace("$MACE_USER", "$USER"))
        elif l.startswith('[ -n "$DIR" ] && MACE_SCRATCH_TRY+=("$DIR/.mace_scratch'):
            out.append("the submit directory")
        elif l.startswith('[ -n "$TMPDIR" ] && MACE_SCRATCH_TRY+=("$TMPDIR'):
            out.append("$TMPDIR")
    return out


def check_list(text, setting):
    items = comment_items(text)
    assert [n for n, _ in items] == list(range(1, len(items) + 1)), items       # numbered from 1, no gap
    tries = guard_tries(text)
    assert len(items) == len(tries), (items, tries)
    for (_, words), tried in zip(items, tries):
        if tried == "the submit directory":
            assert words.startswith(".mace_scratch under the submit directory"), (words, tried)
        elif tried == "$TMPDIR":
            assert words.startswith("$TMPDIR"), (words, tried)
        else:
            assert words.startswith(f"{tried} resolved"), (words, tried)
    if setting:
        assert tries[0] == setting and items[0][1].startswith(f"{setting} resolved"), items
        assert site.DEFAULT_SCRATCH_FALLBACK not in "\n".join(w for _, w in items)
    else:
        assert tries == ["the submit directory", "$TMPDIR"], tries


@pytest.mark.parametrize("kind", ["d12", "d3"])
@pytest.mark.parametrize("setting", ["/work/$USER", ""])
def test_the_comment_list_numbers_what_the_guard_tries(tmp_path, kind, setting):
    """``mace submit --nosubmit`` through ``mace_cli`` with ``[paths] scratch_fallback`` set and with ``""``."""
    env = _env(tmp_path)
    _toml(tmp_path, "[paths]\nscratch_fallback = " + json.dumps(setting) + "\n")
    d = tmp_path / "decks"
    name, text = ("m.d12", SP_D12) if kind == "d12" else ("m_band.d3", BAND_D3)
    _deck(d, name, text)
    if kind == "d3":
        (d / "m_band.f9").write_text("fort9\n")
    p = _mace(d, env, "submit", "--nosubmit", name)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    check_list((d / (Path(name).stem + ".sh")).read_text(), setting)


@pytest.mark.parametrize("kind", ["d12", "d3"])
def test_a_site_without_the_key_writes_the_template_bytes(tmp_path, kind):
    """The guard: no setting, the job script is the template's output byte for byte (and its list is 1, 2, 3)."""
    env = _env(tmp_path)
    d = tmp_path / "decks"
    name, text, tmpl = ("m.d12", SP_D12, SCF) if kind == "d12" else ("m_band.d3", BAND_D3, PROP)
    _deck(d, name, text)
    if kind == "d3":
        (d / "m_band.f9").write_text("fort9\n")
    p = _mace(d, env, "submit", "--nosubmit", name)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    got = (d / (Path(name).stem + ".sh")).read_text()
    assert got == _template_output(tmp_path, tmpl, Path(name).stem).decode()
    assert [n for n, _ in comment_items(got)] == [1, 2, 3]


@pytest.mark.parametrize("template, code", [("submitqe.sh", "qe"), ("submitlammps.sh", "lammps"),
                                            ("submit_prop.sh", None), ("submitcrystal23.sh", None)])
@pytest.mark.parametrize("setting", ["/work/$USER", ""])
def test_every_generator_numbers_its_list(template, code, setting):
    """Every generator that carries the guard (CRYSTAL's two templates and the shared prelude of QE and LAMMPS):
    the same rewrite, applied twice gives the same text."""
    text = site.expand_prelude((SUB / template).read_text(), generator=SUB / template)
    s = site.Site()
    s.scratch_fallback = setting
    kw = {"code": code} if code else {}
    kind = "prop" if template == "submit_prop.sh" else "scf"
    new = site.customize_generator_text(text, kind, s, None, **kw)[0]
    check_list(new, setting)
    assert site.customize_generator_text(new, kind, s, None, **kw)[0] == new
