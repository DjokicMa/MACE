"""Calls of the FIX-P456b listed-change pin F456-92-opt2d12-questions (tests/data/listed_changes/): the questions
``mace opt2d12`` asks, in order, on the diamond suite's optimization parent, for piped answers. ``text`` is the
answers, one per line; Enter answers the rest. Every run pipes exactly the answers it gives, no more (RF456-R2-1:
padding hid the end of the answers): "Enter answers the rest" is the fewest Enter answers after ``text`` that write a
deck, and one Enter fewer must end with F456-93's stdin-ran-out sentence (both edges are checked on every call)."""
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PARENT = REPO / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond" / "OPT"
#: the questions the pin follows: 1.1.6's (MAXTRADIUS, the method type, HISTDIIS) and the ones 1.2.0 asks around them
QUESTIONS = ("Set maximum step size (MAXTRADIUS) for geometry optimization?", "Target pressure (GPa, 0 = none)",
             "Keep some atoms fixed (FRAGMENT)?", "Select method type", "Use HISTDIIS (keep more SCF history)?",
             "Direct SCF (SCFDIR)?", "Select dispersion form", "Select gCP correction")
#: F456-93's sentence: a piped session that runs out of answers writes no deck (CRYSTALOptToD12.py)
RAN_OUT = "before every question was answered; nothing was written."
#: more Enter answers than any session on this parent asks for (1.1.6 asked 24 on an all-Enter session)
MOST = 64


def _run(text, f9=True):
    """``mace opt2d12`` on the parent (its ``.f9`` beside the output when ``f9``, as after a run) with exactly the
    answers ``text`` (one per line; "" is no answer at all): (process, the written deck's text or None)."""
    with tempfile.TemporaryDirectory(prefix="f456-92-") as tmp:
        d = Path(tmp)
        (d / "diamond_opt.out").write_bytes(lzma.decompress((PARENT / "diamond_opt.out.xz").read_bytes()))
        shutil.copy(PARENT / "diamond_opt.d12", d / "diamond_opt.d12")
        if f9:
            (d / "diamond_opt.f9").write_bytes(b"x")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        site = d / "site.toml"
        site.write_text("")
        env.update(HOME=str(d), MACE_SITE_CONFIG=str(site), XDG_CONFIG_HOME=str(d / "config"),
                   XDG_DATA_HOME=str(d / "data"), XDG_CACHE_HOME=str(d / "cache"))
        p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "opt2d12", "--out-file",
                            "diamond_opt.out", "--d12-file", "diamond_opt.d12"], cwd=str(d), env=env,
                           input=text if not text or text.endswith("\n") else text + "\n", capture_output=True,
                           text=True, timeout=300)
        decks = [x for x in sorted(d.glob("*.d12")) if x.name != "diamond_opt.d12"]
        return p, (decks[0].read_text() if len(decks) == 1 else None)


def _with_enters(text, enters):
    """The answers ``text`` and ``enters`` Enter answers after them."""
    return (text + "\n" if text else "") + "\n" * enters


def _ran_out(p, deck):
    return p.returncode == 2 and deck is None and RAN_OUT in " ".join(p.stderr.split())


def enters_needed(text, f9=True):
    """(the fewest Enter answers after ``text`` that write a deck, that run's (process, deck)); (None, the run of
    ``text`` alone) when even MOST do not. The edge is checked: one Enter fewer ends with RAN_OUT."""
    p, deck = _run(_with_enters(text, MOST), f9)
    if deck is None:
        return None, _run(text, f9)
    lo, hi, best = 0, MOST, (p, deck)          # hi writes a deck, every number below lo does not
    while lo < hi:
        mid = (lo + hi) // 2
        got = _run(_with_enters(text, mid), f9)
        if got[1] is not None:
            hi, best = mid, got
        else:
            lo = mid + 1
    if hi > 0:
        fewer = _run(_with_enters(text, hi - 1), f9)
        assert _ran_out(*fewer), (hi - 1, fewer[0].returncode, fewer[0].stderr[-500:])
    return hi, best


def answers(enters, f9=True):
    """[exit code, a deck written, the stdin-ran-out sentence printed] for exactly ``enters`` Enter answers."""
    p, deck = _run(_with_enters("", enters), f9)
    return [p.returncode, deck is not None, _ran_out(p, deck)]


def questions(text):
    """The questions of QUESTIONS that these answers meet, in the order asked (Enter answers the rest)."""
    _, (p, _) = enters_needed(text)
    out = p.stdout
    found = [(out.find(q), q) for q in QUESTIONS if q in out]
    return [q for _, q in sorted(found)]


def deck_method(text):
    """[exit code, the written deck's functional record (the line after DFT), its SPIN record kept] for these
    answers (Enter answers the rest); [exit code, None, None] when no deck is written."""
    _, (p, deck) = enters_needed(text)
    if deck is None:
        return [p.returncode, None, None]
    lines = [x.strip() for x in deck.splitlines()]
    k = lines.index("DFT") if "DFT" in lines else None
    body = [x for x in lines[k + 1:k + 4] if x != "SPIN"] if k is not None else []
    return [p.returncode, body[0] if body else None, "SPIN" in lines]
