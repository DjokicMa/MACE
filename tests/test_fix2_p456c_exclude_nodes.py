"""FIX2-P456c row 4, RF456-R2-3: ``mace submit --exclude-nodes`` refuses only what Marcus accepted, and warns about
every name it does not recognize.

Marcus, round 209 item 13 (option 1) accepted h's deviation: "an ``--exclude-nodes`` name with a space, a quote or
``;`` refused, exit 2"; question 24 "b" (round 206): every other name is passed on to the scheduler as typed, with
one warning naming those MACE does not recognize. At the base ``mace_cli`` refused any character outside
``[A-Za-z0-9._-[]]`` (so ``a*b`` was refused), and ``NodeExclusionManager.exclude_string_from_node_list`` used a
value with ``[`` and ``]`` anywhere as given (so ``acm-001,css-[001-003],n1`` passed ``n1`` without the warning).
Now the bracket form is taken per name (kept as typed), the other names are checked and warned as N5 does, and the
refused set is the accepted one plus only what the job script's ``#SBATCH`` line cannot hold (a newline and the
other control characters; ``crystal.py`` writes the value inside ``echo '#SBATCH --exclude=...'``).

V2 sources: the expected ``#SBATCH --exclude=`` values are the typed names themselves (hand values), MSU names
compacted by ``create_exclude_string`` (``amr-042,amr-043`` -> ``amr-[042-043]``, the N5 listed change's case).
Every case runs the real ``mace_cli`` with the fake SLURM and the golden's MSU host (``MACE_HOSTNAME``).
"""
import pytest

import test_scheduler_local as L
from test_array_default_path_golden import _env as msu_env
from test_scheduler_pbs import _deck
from test_scheduler_pbs import _env as other_env


def _submit(tmp_path, value, where="msu", job="m"):
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    env = msu_env(tmp_path, fake) if where == "msu" else other_env(tmp_path, fake)
    d = tmp_path / "d"
    _deck(d, job)
    r = L._mace(env, "submit", "--nosubmit", "--exclude-nodes", value, f"{job}.d12", cwd=d)
    out = r.stdout + r.stderr
    sh = d / f"{job}.sh"
    lines = sh.read_text().splitlines() if sh.exists() else None
    return r.returncode, out, lines


def _warned(out):
    return [l for l in out.splitlines() if "Warning: --exclude-nodes:" in l]


@pytest.mark.parametrize("value, written, warned", [
    ("acm-001,css-[001-003],n1", "acm-001,css-[001-003],n1", ["n1"]),     # R2's case: n1 named
    ("css-[001,003],n1", "css-[001,003],n1", ["n1"]),                      # a comma inside the brackets
    ("amr-[042-050]", "amr-[042-050]", []),                                # the bracket form alone: as before
    ("a*b", "a*b", ["a*b"]),                                               # passed on as typed, warned
    ("n1,amr-042,amr-043", "amr-[042-043],n1", ["n1"]),                    # N5's listed case, unchanged
])
def test_every_name_is_checked_and_passed_on(tmp_path, value, written, warned):
    rc, out, lines = _submit(tmp_path, value)
    assert rc == 0, out[-3000:]
    assert f"#SBATCH --exclude={written}" in lines, lines
    w = _warned(out)
    if not warned:
        assert w == [], out
    else:
        assert len(w) == 1 and w[0].endswith("passed on to the scheduler as typed"), out
        named = w[0].split("does not recognize ", 1)[1].split(" as ", 1)[0]
        assert named == ", ".join(repr(n) for n in warned), w[0]


def test_another_cluster_passes_a_star_on_with_the_warning(tmp_path):
    rc, out, lines = _submit(tmp_path, "gpu.a7,a*b", where="elsewhere")
    assert rc == 0, out[-3000:]
    assert "#SBATCH --exclude=gpu.a7,a*b" in lines, lines
    w = _warned(out)
    assert len(w) == 1 and "'a*b'" in w[0] and "'gpu.a7'" not in w[0], out


@pytest.mark.parametrize("value, bad", [
    ("n1,bad name;x", "bad name;x"),
    ("n1,x;y", "x;y"),
    ("x'y", "x'y"),
    ('x"y', 'x"y'),
    ("x\ty", "x\ty"),
    ("x\ny", "x\ny"),
    ("x\x07y", "x\x07y"),
])
def test_a_name_no_sbatch_line_holds_is_refused(tmp_path, value, bad):
    """A space, a quote or ``;`` (round 209 item 13) and a control character (a newline breaks the line): exit 2,
    nothing written, the refusal names the name and the characters."""
    rc, out, lines = _submit(tmp_path, value)
    assert rc == 2, out[-3000:]
    assert lines is None
    err = [l for l in out.splitlines() if "Error: --exclude-nodes:" in l]          # ui.err may tag the line
    assert len(err) == 1, out
    assert repr(bad) in err[0] and "nothing was submitted" in err[0], err
    assert "a space, a quote, ';' or a control character" in err[0], err
