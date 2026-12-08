"""Tests for ``mace/core/trajectory.py`` (CORE contract §3; decisions 45, 56)."""
import json
import math
import random
import shutil
from fractions import Fraction

import pytest

from helpers import REPO_ROOT, mace_env, run_mace
from mace.core.identity import canonical_json
from mace.core.structure import Structure
from mace.core.trajectory import (FRAME_RULE_KINDS, MSER_BATCH, MSER_MIN_BATCHES, TRAJ_FORMATS,
                                  FrameChoice, FrameRule, FrameSummary, TrajectoryRef, _mser_values,
                                  frame, mser_cut, parse_frame_rule, select_frames, sha256_file)

SHA = "0" * 63 + "a"
T, F = True, False
NOTE = ("no equilibrated part found in potential_energy_ev: the last frame is used; set the cut with "
        "--frame representative:d=<fraction>")


def ref(n=20, stride=10.0, variable_cell=False, **kw):
    base = dict(path="run_md.traj", fmt="ase-traj", sha256=SHA, n_frames=n,
                time_ps=(0.0, (n - 1) * stride / 1000.0), stride_fs=stride, pbc=(T, T, T),
                variable_cell=variable_cell, code="lammps")
    base.update(kw)
    return TrajectoryRef(**base)


def summary(r, **series):
    times = tuple(r.time_ps[0] + i * r.stride_fs / 1000.0 for i in range(r.n_frames))
    return FrameSummary(times, {k: tuple(float(x) for x in v) for k, v in series.items()})


def rt(obj):
    return type(obj).from_dict(json.loads(canonical_json(obj.to_dict())))


# --- T1 / T3 ----------------------------------------------------------------------------------------

def test_constants():
    assert MSER_BATCH == 5 and MSER_MIN_BATCHES == 4
    assert TRAJ_FORMATS == ("extxyz", "lammps-dump", "ase-traj", "xtc", "trr", "trg")
    assert FRAME_RULE_KINDS == ("representative", "last", "index", "sample")


@pytest.mark.parametrize("bad", [
    {"fmt": "xyz"}, {"sha256": "ABC"}, {"sha256": "A" * 64}, {"n_frames": 0}, {"n_frames": 2.0},
    {"time_ps": (1.0, 0.5)}, {"time_ps": (0.0,)}, {"time_ps": [0.0, 1.0]}, {"stride_fs": -1.0},
    {"stride_fs": 0.0}, {"pbc": (T, T)}, {"pbc": (1, 1, 1)}, {"variable_cell": 0}, {"code": ""},
    {"path": ""}])
def test_t1_errors(bad):
    with pytest.raises(ValueError, match="^T1: "):
        ref(**bad)


def test_t1_single_frame_has_zero_stride():
    r = TrajectoryRef("a.extxyz", "extxyz", SHA, 1, (0.0, 0.0), 0.0, (F, F, F), False, "ase")
    assert r.n_frames == 1


def test_t3_errors_and_unit_suffix():
    with pytest.raises(ValueError, match="^T3: "):
        FrameSummary((0.0, 1.0), {"energy": (1.0, 2.0)})
    with pytest.raises(ValueError, match="^T3: "):
        FrameSummary((0.0, 1.0), {"energy_ev": (1.0,)})
    with pytest.raises(ValueError, match="^T3: "):
        FrameSummary((0.0, 1.0), {"energy_ev": (1.0, math.nan)})
    with pytest.raises(ValueError, match="^T3: "):
        FrameSummary((0.0, 1.0), {"energy_ev": (1, 2)})
    s = FrameSummary((0.0, 1.0), {"potential_energy_ev": [1.0, 2.0], "temperature_k": (300.0, 301.0),
                                  "pressure_gpa": (0.0, 0.1), "volume_a3": (10.0, 10.0),
                                  "density_g_cm3": (1.0, 1.0)})
    assert s.series["potential_energy_ev"] == (1.0, 2.0)
    with pytest.raises(TypeError):
        s.series["x_ev"] = (0.0, 0.0)
    with pytest.raises(TypeError):
        hash(s)


# --- sha256_file and frame() ------------------------------------------------------------------------

def test_sha256_file_streams(isolated_dir):
    import hashlib
    p = isolated_dir / "blob.bin"
    data = bytes(range(256)) * 5000
    p.write_bytes(data)
    assert sha256_file(p, chunk=1000) == sha256_file(str(p)) == hashlib.sha256(data).hexdigest()


def _toy_reader(periodic):
    lattice = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)) if periodic else (None, None, None)

    def reader(r, i):
        return Structure(numbers=(1,), positions=((float(i), 0.0, 0.0),), lattice=lattice)
    return reader


def test_frame_normalizes_checks_pbc_and_records_provenance():
    r = ref(n=5)
    s = frame(r, -1, _toy_reader(True))
    assert s.positions == ((4.0, 0.0, 0.0),)
    assert s.provenance == (("frame", "4"), ("trajectory_sha256", SHA), ("code", "lammps"))
    with pytest.raises(IndexError):
        frame(r, 5, _toy_reader(True))
    with pytest.raises(IndexError):
        frame(r, -6, _toy_reader(True))
    with pytest.raises(ValueError, match="^T2: "):
        frame(r, 0, _toy_reader(False))


# --- FrameRule / parse_frame_rule -------------------------------------------------------------------

RULES = [FrameRule("representative"), FrameRule("representative", discard_fraction=0.3),
         FrameRule("representative", discard_fraction=0.0), FrameRule("last"),
         FrameRule("index", index=0), FrameRule("index", index=-1), FrameRule("index", index=42),
         FrameRule("sample", count=1), FrameRule("sample", count=5),
         FrameRule("sample", count=3, discard_fraction=1e-05)]


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.text())
def test_parse_frame_rule_inverts_text_and_dict_round_trip(rule):
    assert parse_frame_rule(rule.text()) == rule
    assert rt(rule) == rule


def test_frame_rule_texts_and_dicts():
    assert FrameRule("representative", discard_fraction=0.3).text() == "representative:d=0.3"
    assert FrameRule("sample", count=3, discard_fraction=0.25).text() == "sample:3:d=0.25"
    assert FrameRule("index", index=-1).text() == "-1"
    assert FrameRule("last").to_dict() == {"kind": "last"}
    assert FrameRule("sample", count=2).to_dict() == {"kind": "sample", "count": 2}
    assert parse_frame_rule("+3") == FrameRule("index", index=3)


@pytest.mark.parametrize("text", ["sample:0", "first", "representative:d=1", "", "last:d=0.1",
                                  "representative:d=-0.1", "sample:2:d=nan", "sample:", "3:d=0.1"])
def test_parse_frame_rule_rejects(text):
    with pytest.raises(ValueError, match="representative:d=F"):
        parse_frame_rule(text)


@pytest.mark.parametrize("kw", [dict(kind="first"), dict(kind="index"), dict(kind="last", index=1),
                                dict(kind="sample", count=0), dict(kind="representative", count=2),
                                dict(kind="last", discard_fraction=0.1),
                                dict(kind="representative", discard_fraction=1.0),
                                dict(kind="representative", discard_fraction=0)])
def test_frame_rule_constructor_errors(kw):
    with pytest.raises(ValueError):
        FrameRule(**kw)


# --- MSER-5: exact cases ----------------------------------------------------------------------------

Y = (5, 1, 0, 1, 0, 1, 0, 1)
SERIES40 = [float(y) for y in Y for _ in range(5)]


def test_mser_values_exact():
    expected = [Fraction(151, 512), Fraction(12, 343), Fraction(1, 24), Fraction(6, 125), Fraction(1, 16)]
    got = _mser_values(SERIES40)
    assert len(got) == 5
    for g, e in zip(got, expected):
        assert math.isclose(g, float(e), rel_tol=1e-12)
    assert mser_cut(SERIES40) == 5          # k* = 1; the wrong (nb - k) denominator gives k* = 3
    assert mser_cut([7.0, -3.0] + SERIES40) == 7      # the 2 leftover values are cut too


def test_mser_minimum_at_search_limit_is_none():
    # batch means 0, 0, 0, 1, 2, 3, 4, 5: still drifting, minimum at k = floor(8 / 2)
    v = [float(y) for y in (0, 0, 0, 1, 2, 3, 4, 5) for _ in range(5)]
    vals = _mser_values(v)
    assert min(range(len(vals)), key=lambda k: (vals[k], k)) == 4
    assert mser_cut(v) is None


def test_mser_constant_and_short_series():
    assert mser_cut([2.0] * 40) == 0
    assert mser_cut([2.0] * 43) == 3
    assert all(x == 0 for x in _mser_values([2.0] * 40))
    assert mser_cut([1.0] * 19) is None
    assert mser_cut([float(i % 3) for i in range(20)]) is not None


# --- MSER-5: statistical cases ----------------------------------------------------------------------

def _relaxation(seed=1, n=200, tau=20.0, noise=0.1):
    r = random.Random(seed)
    return [5.0 * math.exp(-i / tau) + r.gauss(0.0, noise) for i in range(n)]


def test_mser_exponential_relaxation_pinned():
    x = _relaxation()
    assert mser_cut(x) == 75                 # seed 1, tau = 20 frames, noise 0.1: computed and pinned
    assert mser_cut([v + 100.0 for v in x]) == 75
    assert mser_cut([v * 4.0 for v in x]) == 75


def test_mser_stationary_and_drift():
    r = random.Random(2)
    x = [r.gauss(0.0, 1.0) for _ in range(203)]
    assert mser_cut(x) == 3                  # k* = 0 plus the 3 leftover values
    assert mser_cut([v * 4.0 for v in x]) == 3
    assert mser_cut([float(i) for i in range(200)]) is None


# --- select_frames ----------------------------------------------------------------------------------

def _plateau(n=60, drift=20):
    """Exponential drift for ``drift`` frames, then a plateau with a small deterministic wiggle."""
    return [(-50.0 + 3.0 * math.exp(-i / 4.0)) if i < drift else (-50.0 + 0.01 * (((i * 7) % 5) - 2))
            for i in range(n)]


def test_representative_picks_the_plateau_frame_closest_to_the_mean():
    r = ref(n=60)
    e = _plateau()
    choice = select_frames(r, summary(r, potential_energy_ev=e, temperature_k=[300.0 + i for i in range(60)]),
                           FrameRule("representative"))
    c = mser_cut(e)
    assert c is not None and c >= 15
    assert choice.method == "mser5" and choice.discarded == c and choice.notes == ()
    mean = math.fsum(e[c:]) / (60 - c)
    expected = min(range(c, 60), key=lambda i: (abs(e[i] - mean), i))
    assert choice.indices == (expected,)
    assert set(choice.stats) == {"potential_energy_ev"}
    assert math.isclose(choice.stats["potential_energy_ev"], mean, rel_tol=1e-15)
    assert choice.as_provenance(expected) == (("frame", str(expected)), ("frame_rule", "representative"),
                                              ("frame_method", "mser5"), ("frame_discarded", str(c)))


def test_energy_ev_is_used_without_potential_energy():
    r = ref(n=60)
    a = select_frames(r, summary(r, energy_ev=_plateau()), FrameRule("representative"))
    b = select_frames(r, summary(r, potential_energy_ev=_plateau()), FrameRule("representative"))
    assert a.indices == b.indices and set(a.stats) == {"energy_ev"}


def test_nvt_uses_energy_only_and_constant_volume_is_skipped():
    r = ref(n=60)
    vol = [100.0 + 5.0 * math.sin(i) for i in range(60)]
    nvt = select_frames(r, summary(r, potential_energy_ev=_plateau(), volume_a3=vol), FrameRule("representative"))
    assert set(nvt.stats) == {"potential_energy_ev"}
    rv = ref(n=60, variable_cell=True)
    const = select_frames(rv, summary(rv, potential_energy_ev=_plateau(), volume_a3=[100.0] * 60),
                          FrameRule("representative"))
    assert set(const.stats) == {"potential_energy_ev"} and const.indices == nvt.indices
    both = select_frames(rv, summary(rv, potential_energy_ev=_plateau(),
                                     volume_a3=[100.0 + 0.1 * ((i * 3) % 4) for i in range(60)]),
                         FrameRule("representative"))
    assert set(both.stats) == {"potential_energy_ev", "volume_a3"}


def test_ties_go_to_the_lower_index():
    r = ref(n=40)
    e = [1.0 if i % 2 == 0 else -1.0 for i in range(40)]
    choice = select_frames(r, summary(r, potential_energy_ev=e), FrameRule("representative"))
    assert choice.method == "mser5" and choice.indices == (choice.discarded,)


def test_user_cut():
    r = ref(n=60)
    choice = select_frames(r, summary(r, potential_energy_ev=_plateau()), parse_frame_rule("representative:d=0.5"))
    assert choice.method == "user" and choice.discarded == 30 and choice.indices[0] >= 30
    drifting = select_frames(r, summary(r, potential_energy_ev=[float(i) for i in range(60)]),
                             parse_frame_rule("representative:d=0.5"))
    assert drifting.method == "user" and drifting.discarded == 30


def test_drift_falls_back_to_the_last_frame_with_the_note():
    r = ref(n=60)
    choice = select_frames(r, summary(r, potential_energy_ev=[float(i) for i in range(60)]),
                           FrameRule("representative"))
    assert choice.indices == (59,) and choice.method == "fallback_last" and choice.discarded == 0
    assert choice.notes == (NOTE,)


def test_sample_rules():
    r = ref(n=20)
    s = summary(r, potential_energy_ev=_plateau(20, 0))
    choice = select_frames(r, s, parse_frame_rule("sample:3:d=0.5"))
    p = list(range(10, 20))
    assert choice.indices == (p[1], p[5], p[8]) and choice.method == "user" and choice.discarded == 10
    every = select_frames(r, s, parse_frame_rule("sample:50:d=0.5"))
    assert every.indices == tuple(p)
    one = select_frames(r, s, parse_frame_rule("sample:1:d=0.5"))
    assert one.indices == (p[5],)


def test_sample_on_fallback_uses_the_second_half_with_the_note():
    r = ref(n=40)
    choice = select_frames(r, summary(r, potential_energy_ev=[float(i) for i in range(40)]),
                           parse_frame_rule("sample:4"))
    p = list(range(20, 40))
    assert choice.indices == tuple(p[(2 * j + 1) * 20 // 8] for j in range(4))
    assert choice.method == "fallback_last" and choice.notes == (NOTE,)


def test_no_usable_series_falls_back():
    r = ref(n=30)
    for summ in (None, summary(r, temperature_k=[300.0 + i for i in range(30)]),
                 summary(r, potential_energy_ev=[1.0] * 30)):
        choice = select_frames(r, summ, FrameRule("representative"))
        assert choice.indices == (29,) and choice.method == "fallback_last"
        assert len(choice.notes) == 1 and "the last frame is used" in choice.notes[0]


def test_series_constant_after_the_cut_contributes_zero():
    r = ref(n=40, variable_cell=True)
    vol = [110.0 - i for i in range(20)] + [90.0] * 20
    e = [(-5.0 + 0.01 * ((i * 7) % 5)) for i in range(40)]
    with_vol = select_frames(r, summary(r, potential_energy_ev=e, volume_a3=vol),
                             parse_frame_rule("representative:d=0.5"))
    alone = select_frames(r, summary(r, potential_energy_ev=e), parse_frame_rule("representative:d=0.5"))
    assert with_vol.indices == alone.indices
    assert with_vol.stats["volume_a3"] == 90.0


def test_last_index_and_alignment():
    r = ref(n=10)
    s = summary(r, potential_energy_ev=[float(i) for i in range(10)])
    assert select_frames(r, s, parse_frame_rule("-1")).indices == select_frames(r, s, FrameRule("last")).indices == (9,)
    assert select_frames(r, None, FrameRule("index", index=3)).indices == (3,)
    with pytest.raises(IndexError, match="-10 to 9"):
        select_frames(r, None, FrameRule("index", index=10))
    # one extra final thermo row (LAMMPS prints the last step) still aligns
    r40 = ref(n=40)
    e = _plateau(40, 10)
    base = summary(r40, potential_energy_ev=e)
    extra = FrameSummary(base.time_ps + (base.time_ps[-1] + 0.004,),
                         {"potential_energy_ev": tuple(e) + (123.0,)})
    assert select_frames(r40, extra, FrameRule("representative")) == select_frames(r40, base, FrameRule("representative"))
    # denser thermo (every half stride) aligns too
    dense = FrameSummary(tuple(i * 0.005 for i in range(80)),
                         {"potential_energy_ev": tuple(x for v in e for x in (v, 999.0))})
    assert select_frames(r40, dense, FrameRule("representative")).indices == \
        select_frames(r40, base, FrameRule("representative")).indices
    # a frame with no row within stride / 2 raises
    gap = FrameSummary(base.time_ps[:5] + base.time_ps[6:], {"potential_energy_ev": tuple(e[:5] + e[6:])})
    with pytest.raises(ValueError, match="frame 5 has no thermo row"):
        select_frames(r40, gap, FrameRule("representative"))


def test_no_usable_series_with_a_user_cut():
    r = ref(n=40)
    rep = select_frames(r, None, parse_frame_rule("representative:d=0.5"))
    assert rep.indices == (39,) and rep.method == "fallback_last" and rep.discarded == 0
    assert rep.notes == ("no usable energy or volume series: the last frame is used",)
    assert "--frame" not in rep.notes[0]
    smp = select_frames(r, None, parse_frame_rule("sample:3:d=0.5"))
    assert smp.method == "user" and smp.discarded == 20 and smp.notes == ()
    assert len(smp.indices) == 3 and smp.indices[0] >= 20


def test_from_dict_refuses_non_integral_ints():
    r = ref(n=60)
    with pytest.raises(TypeError):
        TrajectoryRef.from_dict(dict(r.to_dict(), n_frames=3.7))
    with pytest.raises(TypeError):
        FrameRule.from_dict(dict(FrameRule("index", index=2).to_dict(), index=2.5))


# --- JSON round trips -------------------------------------------------------------------------------

def test_dict_round_trips():
    r = ref(n=60)
    assert rt(r) == r
    s = summary(r, potential_energy_ev=_plateau(), temperature_k=[300.0] * 60)
    assert rt(s) == s
    for rule in RULES[:2] + [FrameRule("sample", count=3, discard_fraction=0.5)]:
        choice = select_frames(r, s, rule)
        assert rt(choice) == choice
    fb = select_frames(r, None, FrameRule("representative"))
    assert rt(fb) == fb and fb.notes
    with pytest.raises(ValueError):
        FrameChoice(FrameRule("last"), (3, 1), 0, "none", {})
    with pytest.raises(ValueError):
        FrameChoice(FrameRule("last"), (1,), 0, "guess", {})


# --- the mace calc round trip -----------------------------------------------------------------------

def test_mace_calc_md_round_trip(tmp_path, isolated_dir):
    ase_io = pytest.importorskip("ase.io")
    cif = REPO_ROOT / "examples" / "suite" / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"
    shutil.copy(cif, isolated_dir / cif.name)
    proc = run_mace("calc", "md", cif.name, "-b", "uff", "--md-steps", "20", "--interval", "5",
                    cwd=isolated_dir, env=mace_env(tmp_path / "env"), timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    traj = sorted(isolated_dir.glob("EC_opt_*_md.traj"))
    xyz = sorted(isolated_dir.glob("EC_opt_*_md.extxyz"))
    assert len(traj) == 1 and len(xyz) == 1
    frames = ase_io.read(str(traj[0]), index=":")
    n = len(frames)
    assert n >= 2
    stride = 5 * 1.0            # --interval 5 at the default 1 fs timestep
    pbc = tuple(bool(x) for x in frames[0].pbc)
    for path, fmt in ((traj[0], "ase-traj"), (xyz[0], "extxyz")):
        r = TrajectoryRef(path=str(path), fmt=fmt, sha256=sha256_file(path),
                          n_frames=len(ase_io.read(str(path), index=":")),
                          time_ps=(0.0, (n - 1) * stride / 1000.0), stride_fs=stride, pbc=pbc,
                          variable_cell=False, code="uff")
        assert r.n_frames == n and rt(r) == r

        def reader(rr, i):
            return Structure.from_ase(ase_io.read(rr.path, index=i), pbc=rr.pbc)
        for i in range(n):
            s = frame(r, i, reader)
            want = ase_io.read(str(path), index=i)
            assert s.numbers == tuple(int(z) for z in want.numbers)
            assert all(abs(a - float(b)) <= 1e-10 for p, q in zip(s.positions, want.positions)
                       for a, b in zip(p, q))
            assert s.provenance[-3:] == (("frame", str(i)), ("trajectory_sha256", r.sha256), ("code", "uff"))
        assert frame(r, -1, reader).provenance[-3][1] == str(n - 1)
