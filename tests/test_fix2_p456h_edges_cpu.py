"""F456-V2F-6: PORMAKE frameworks with an edge block are one structure on every CPU (F456-215's rule, round 212).

``Locator.locate_with_permutation`` fits an edge block's two connection points to the edge's two directions with
SciPy's Kabsch fit; two antiparallel directions leave the turn about the edge free, and the last bits of the SVD
set it: on AMD EPYC 7H12 (AVX2) the E19 ring lay in another plane than on AMD EPYC 9654 and Xeon Gold 6148
(AVX-512), 1.2-2.3 Å apart, and E38 and the E41 swap of HKUST-1 moved by 3e-3 and 3.5e-2 Å (V1-FIX2-P456, second
sitting; the worker's ``_locator`` names the fix).

Each case runs ``mace build run`` with the settings of ``tests/test_bld_frameworks.py``'s recorded enumeration
(``record_transcript.py`` ``ENUM``: pcu and cds, nodes N105, N106, N223, N4, edges E19 and E38) and the E41 swap of
HKUST-1 (tbo, N10, N409; part B's ``test_live_swap_slot_inserts_e41``), and compares the file with the committed
reference atom by atom, in the same order, within ``record.EXACT_TOL`` (1e-6 Å). The references
(``tests/data/fix2_p456h/<case>.cif.xz``) are those commands' files at the fix on dev-amd24 (AMD EPYC 9654); the
same commands gave them within 1e-11 Å on dev-amd20 (EPYC 7H12) and dev-intel18 (Xeon Gold 6148).

Runs only where the PORMAKE environment is set up (``mace build setup pormake``), as part B of
``tests/test_bld_frameworks.py``. The structures are PORMAKE's (MIT License; S. Lee et al., ACS Appl. Mater.
Interfaces 13, 23647 (2021), doi:10.1021/acsami.1c02471) on RCSR nets (O'Keeffe et al., Acc. Chem. Res. 41, 1782
(2008)) with blocks of PORMAKE's library (ToBaCCo; CoRE MOF 2019, CC BY 4.0); MACE asserts no license on them.
"""
import lzma
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DATA = REPO_ROOT / "tests" / "data" / "fix2_p456h"
#: case -> (topology, nodes, edges)
BUILDS = {"pcu_N105_E19": ("pcu", "N105", "E19"), "pcu_N106_E38": ("pcu", "N106", "E38"),
          "cds_N223_E19": ("cds", "N223", "E19"), "cds_N4_E38": ("cds", "N4", "E38")}
SWAP = "tbo_N10_N409_swap_E41"


def _read(path):
    from ase.io import read
    path = Path(path)
    if path.suffix == ".xz":
        with lzma.open(path, "rt", encoding="utf-8") as fh:
            return read(fh, format="cif")
    return read(str(path), format="cif")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from mace.builder import envs
    if not envs.ready("pormake"):
        pytest.skip("the PORMAKE environment is not set up here (mace build setup pormake; XDG_DATA_HOME="
                    f"{os.environ.get('XDG_DATA_HOME', '')!r})")
    pytest.importorskip("ase")
    tmp = tmp_path_factory.mktemp("edges")
    data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    env = mace_env(tmp, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                   XDG_CONFIG_HOME=str(tmp / "xdgc"), XDG_DATA_HOME=data)

    def mace(*args):
        r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", *args, "--no-input"],
                           cwd=str(tmp), env=env, text=True, capture_output=True, timeout=1800,
                           stdin=subprocess.DEVNULL)
        assert r.returncode == 0, (args, r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    return tmp, mace


def _same(built, ref):
    import numpy as np
    from mace.builder import record
    assert list(built.numbers) == list(ref.numbers)
    df = built.get_scaled_positions(wrap=False) - ref.get_scaled_positions(wrap=False)
    df -= np.round(df)                                        # an atom on a face may be written at 0 or at 1
    moved = np.linalg.norm(df @ ref.cell[:], axis=1)
    cell = np.abs(built.cell[:] - ref.cell[:]).max()
    assert moved.max() <= record.EXACT_TOL and cell <= record.EXACT_TOL, (
        f"atoms {moved.max():.3e} Å (atom {int(moved.argmax())}), cell {cell:.3e} Å")


@pytest.mark.parametrize("case", sorted(BUILDS))
def test_an_edge_block_build_is_the_reference(run, case):
    tmp, mace = run
    topology, nodes, edges = BUILDS[case]
    out = tmp / f"{case}.cif"
    mace("framework.build", "--framework-topology", topology, "--framework-nodes", nodes, "--framework-edges",
         edges, "--out", str(out))
    _same(_read(out), _read(DATA / f"{case}.cif.xz"))


def test_the_e41_swap_of_hkust1_is_the_reference(run):
    tmp, mace = run
    hk = tmp / "hkust1.cif"
    mace("framework.build", "--framework-topology", "tbo", "--framework-nodes", "N10,N409", "--out", str(hk))
    out = tmp / f"{SWAP}.cif"
    mace("framework.swap_slot", "--input", str(hk), "--swap-slot", "edge:0-1", "--swap-block", "E41",
         "--out", str(out))
    _same(_read(out), _read(DATA / f"{SWAP}.cif.xz"))
