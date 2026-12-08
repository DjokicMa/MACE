"""F456-223: the thermal properties `mace analyze phonopy` writes do not depend on the
CPU's rounding of the acoustic modes at Gamma.

The three acoustic frequencies at Gamma are zero by the acoustic sum rule. Computed,
they are noise of either sign (phonopy's NaCl-CRYSTAL example, mesh length 100 =
31x31x31, numpy 1.26.4, phonopy 4.8.6; FIX2-P456k probe `pgam.py`):
-2.474e-07, -2.380e-07, -2.205e-07 THz on dev-amd20 (EPYC 7H12) and dev-amd24
(EPYC 9654), but -5.141e-08, +5.380e-08, +8.478e-08 THz on dev-intel18 (Xeon Gold
6148, AVX-512). phonopy sums a mode when its frequency is above the cutoff (zero by
default), so each positive one added R/29791 = 2.791e-4 J/K/mol to Cv at 300 K and
kT ln(h nu / kT)/29791 to the free energy: on dev-intel18 Cv 47.146671 against
47.146113, F -3.818403 against -3.815331 kJ/mol.

The tests below give the product both signs of the same noise (the run_mesh result
patched to +|f| and to -|f| at Gamma's three smallest |f|, as the CPUs above did) and
require the same file, with the three acoustic modes out of the sums. The value
asserted comes from phonopy's command line (REF_CV_300 of test_phonopy_collect,
47.1469502, run where all three were positive) minus 3 R/29791.
"""
import inspect
import json
import shutil

import numpy as np
import pytest

phonopy = pytest.importorskip("phonopy")
yaml = pytest.importorskip("yaml")

from conftest import phonopy_set  # noqa: E402

from mace.analysis.cli import main as analyze  # noqa: E402

import test_phonopy_collect as T  # noqa: E402

R = 8.31446261815324            # J/K/mol (CODATA 2018, the gas constant phonopy uses)
NQ = 31 ** 3                    # mesh length 100 on NaCl's primitive cell: 31x31x31, Gamma weight 1
CV_DETERMINED = T.REF_CV_300 - 3 * R / NQ     # 47.146112921


def _run(tmp_path, monkeypatch, sign, old_api=False):
    from phonopy import Phonopy

    run_mesh = Phonopy.run_mesh

    def noisy_mesh(self, *a, **k):
        run_mesh(self, *a, **k)
        f = self.mesh.frequencies
        gi = int(np.flatnonzero(np.linalg.norm(self.mesh.qpoints, axis=1) < 1e-12)[0])
        ac = np.argsort(np.abs(f[gi]))[:3]
        f[gi, ac] = sign * (np.abs(f[gi, ac]) + 5e-8)

    monkeypatch.setattr(Phonopy, "run_mesh", noisy_mesh)
    if old_api:
        # A phonopy without exclude_gamma_acoustic (phonopy < 4.8.6's signature).
        rtp = Phonopy.run_thermal_properties

        def old(self, t_min=0, t_max=1000, t_step=10, temperatures=None,
                cutoff_frequency=None, pretend_real=False, band_indices=None,
                is_projection=False):
            return rtp(self, t_min=t_min, t_max=t_max, t_step=t_step, temperatures=temperatures,
                       cutoff_frequency=cutoff_frequency, pretend_real=pretend_real,
                       band_indices=band_indices)

        monkeypatch.setattr(Phonopy, "run_thermal_properties", old)
        assert "exclude_gamma_acoustic" not in inspect.signature(Phonopy.run_thermal_properties).parameters
    d = tmp_path / ("plus" if sign > 0 else "minus") / ("old" if old_api else "new")
    d.mkdir(parents=True)
    for f in ("parent.out", "parent.d12"):
        shutil.copy(T.FIX / f, d / f)
    ok, s = phonopy_set(d, dim="4 4 4")
    assert ok
    man = json.loads((s / "mace_phonopy.json").read_text())
    for i, job in enumerate(man["jobs"], start=1):
        shutil.copy(T.FIX / f"supercell-{i:03d}.o", s / f"{job}.out")
    monkeypatch.chdir(d)
    assert analyze(["phonopy", str(s), "--band", "none", "--tmin", "100", "--tmax", "300",
                    "--tstep", "100"]) == 0
    monkeypatch.undo()
    mesh = yaml.safe_load((s / "mesh.yaml").read_text())
    g = [q for q in mesh["phonon"] if np.allclose(q["q-position"], 0)][0]
    acoustic = sorted((b["frequency"] for b in g["band"]), key=abs)[:3]
    assert all(np.sign(a) == sign for a in acoustic), acoustic      # the patch reached the product
    return yaml.safe_load((s / "thermal_properties.yaml").read_text())["thermal_properties"]


def _check(rows_plus, rows_minus):
    keys = ("free_energy", "entropy", "heat_capacity", "energy")
    for a, b in zip(rows_plus, rows_minus):
        assert a["temperature"] == b["temperature"]
        for k in keys:
            assert abs(a[k] - b[k]) < 1e-6, (k, a, b)
    at300 = [r for r in rows_plus if abs(r["temperature"] - 300) < 1e-9][0]
    assert abs(at300["heat_capacity"] - CV_DETERMINED) < 1e-6, at300


def test_the_sign_of_the_acoustic_noise_at_gamma_does_not_reach_the_thermal_file(tmp_path, monkeypatch):
    _check(_run(tmp_path, monkeypatch, +1), _run(tmp_path, monkeypatch, -1))


def test_the_same_without_phonopys_exclude_gamma_acoustic_option(tmp_path, monkeypatch):
    _check(_run(tmp_path, monkeypatch, +1, old_api=True), _run(tmp_path, monkeypatch, -1, old_api=True))
