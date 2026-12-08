"""F456-215: the HKUST-1 framework (PORMAKE, the RCSR net tbo with the blocks N10 and N409) is one structure on
every CPU (Marcus, round 212: fix the CPU dependence in the build).

PORMAKE 0.2.3 let rounding differences of the CPU's own math kernels choose the result at three places (named in
``mace/builder/workers/pormake_worker.py``'s docstring): the topology's float32 cell and ASE's neighbor order, the
locator's choice between permutations of equal RMSD, and the scaler's float32 objective. The recipe's command gave
three structures 0.16-0.18 Å RMS apart (after atom matching) on AMD EPYC 7H12 (AVX2), on AMD EPYC 9654 and Xeon Gold
6148 (AVX-512) with OpenBLAS's Haswell kernels, and with its SkylakeX kernels.

1. ``mace build run framework.build`` with the recipe's own settings (``examples/gui/build_recipes.py``, recipe
   ``hkust-1``) writes the committed reference atom by atom within ``record.EXACT_TOL`` (1e-6 Å). The reference,
   ``tests/data/fix2_p456h/hkust1_tbo_N10_N409.cif.xz``, is that command's file at the fix on dev-amd24 (AMD EPYC
   9654); the command gave it within 3e-14 Å on dev-amd20 (EPYC 7H12) and dev-intel18 (Xeon Gold 6148), three runs
   each.
2. Its accuracy against a published HKUST-1 structure, COD 4002052 (V. K. Peterson et al., Chem. Mater. 26, 4712
   (2014), doi:10.1021/cm501138g; ``tests/data/analysis/HKUST1_COD4002052.cif``, public domain per its lines 9-11,
   read here), next to the shipped record (``examples/suite/builder/frameworks/hkust-1``), whose structure one of the
   CPU outcomes was. Measured at the fix (Å, degrees): the mean cell edge 27.1405 against the record's 27.1393
   (COD: 26.2711; the 3 % excess is the blocks' own size), its spread 0.0007 (record 0.0011), the largest angle
   from 90° 0.30 (record 0.45), the mean Cu-Cu 2.65804 (record 2.65798; COD 2.48984), the mean Cu-O 1.97888
   (record 1.97888; COD 1.93183). PORMAKE's L-BFGS-B stops on a relative change of 2.2e-9: run on to convergence, the
   record's mean edge moves by 0.0006 Å and the three CPU outcomes span 0.0005 Å, so edges are compared with the
   record within 0.002 Å; bond lengths are the rigid blocks' own and are compared within 1e-3 Å.

Runs only where the PORMAKE environment is set up (``mace build setup pormake``; part B of
``tests/test_bld_frameworks.py`` skips the same way). The child is ``mace_cli`` with HOME and config under the
test's folder and the caller's data folder (where the environment lives), as ``tests/test_bld_recipes_e2e.py``.

The structures are PORMAKE's (MIT License; S. Lee et al., ACS Appl. Mater. Interfaces 13, 23647 (2021),
doi:10.1021/acsami.1c02471), from the RCSR net tbo and the blocks N10 (ToBaCCo) and N409 (CoRE MOF 2019); MACE
asserts no license on them (``examples/suite/builder/frameworks/hkust-1/PROVENANCE.txt``).
"""
import lzma
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DATA = REPO_ROOT / "tests" / "data" / "fix2_p456h"
REFERENCE = DATA / "hkust1_tbo_N10_N409.cif.xz"
COD = REPO_ROOT / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif"
RECORD = REPO_ROOT / "examples" / "suite" / "builder" / "frameworks" / "hkust-1" / "C288H96Cu48O192_build.cif.xz"
#: the recipe's step (examples/gui/build_recipes.py, recipe "hkust-1")
STEP = ["framework.build", "--framework-topology", "tbo", "--framework-nodes", "N10,N409"]


def _read(path):
    from ase.io import read
    path = Path(path)
    if path.suffix == ".xz":
        with lzma.open(path, "rt", encoding="utf-8") as fh:
            return read(fh, format="cif")
    return read(str(path), format="cif")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from mace.builder import envs
    if not envs.ready("pormake"):
        pytest.skip("the PORMAKE environment is not set up here (mace build setup pormake; XDG_DATA_HOME="
                    f"{os.environ.get('XDG_DATA_HOME', '')!r})")
    pytest.importorskip("ase")
    tmp = tmp_path_factory.mktemp("hkust1")
    data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    env = mace_env(tmp, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                   XDG_CONFIG_HOME=str(tmp / "xdgc"), XDG_DATA_HOME=data)
    out = tmp / "hkust1.cif"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", *STEP, "--no-input",
                        "--out", str(out)], cwd=str(tmp), env=env, text=True, capture_output=True, timeout=1800,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    return _read(out)


def test_the_build_is_the_reference_atom_by_atom(built):
    import numpy as np
    from mace.builder import record
    ref = _read(REFERENCE)
    assert list(built.numbers) == list(ref.numbers)
    df = built.get_scaled_positions(wrap=False) - ref.get_scaled_positions(wrap=False)
    df -= np.round(df)                                        # an atom on a face may be written at 0 or at 1
    moved = np.linalg.norm(df @ ref.cell[:], axis=1)
    cell = np.abs(built.cell[:] - ref.cell[:]).max()
    assert moved.max() <= record.EXACT_TOL and cell <= record.EXACT_TOL, (
        f"atoms {moved.max():.3e} Å (atom {int(moved.argmax())}), cell {cell:.3e} Å")


def _accuracy(atoms):
    import numpy as np
    from ase.neighborlist import neighbor_list
    par = atoms.cell.cellpar()
    i, j, d = neighbor_list("ijd", atoms, {("Cu", "Cu"): 3.0, ("Cu", "O"): 2.3})
    s = np.array(atoms.get_chemical_symbols())
    cucu = d[(s[i] == "Cu") & (s[j] == "Cu")]
    cuo = d[(s[i] == "Cu") & (s[j] == "O")]
    return {"edge": float(par[:3].mean()), "spread": float(par[:3].max() - par[:3].min()),
            "angle": float(np.abs(par[3:] - 90.0).max()), "cucu": float(cucu.mean()), "cuo": float(cuo.mean())}


def test_the_build_is_as_close_to_the_published_structure_as_the_record(built):
    cod, rec, new = _accuracy(_read(COD)), _accuracy(_read(RECORD)), _accuracy(built)
    assert abs(new["edge"] - cod["edge"]) <= abs(rec["edge"] - cod["edge"]) + 0.002, (new, rec, cod)
    assert new["spread"] <= rec["spread"] and new["angle"] <= rec["angle"], (new, rec)
    for bond in ("cucu", "cuo"):
        assert abs(new[bond] - cod[bond]) <= abs(rec[bond] - cod[bond]) + 1e-3, (bond, new, rec, cod)
