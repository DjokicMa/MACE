#!/usr/bin/env python3
"""Build examples/suite: the bundled five-archetype example suite.

    python examples/gui/build_examples.py --suite [--corpus /path/to/test]

Every output file is a copy of a real CRYSTAL23 run: either from the group's
own output corpus (the gitignored ``test/`` folder, pass its location with
--corpus or MACE_TEST_CORPUS) or from files MACE's tests already carry
(tests/data). Nothing is invented. Where no real output exists for an
archetype x calculation-type cell, the input deck is written by MACE itself
(``mace convert``, ``mace opt2d12``, ``mace opt2d3`` on a real output) and
the manifest marks the cell "pending": its output is added when the deck has
been run (--results). A run CRYSTAL did not finish normally is still shipped,
as a "failed" cell whose note quotes the line CRYSTAL stopped with.

Storage: wavefunction (fort.9) and scratch files are never copied; text files
over 32 KiB are stored xz-compressed and unpacked by ``mace examples hydrate``
(mace/examples_suite.py), and cube grids are decimated by 2 along each axis,
by 4 for a grid of more than CUBE_FINE_POINTS points (each cube's manifest note
says which).

The manifest is schema 2 (mace/examples_suite.py): the archetype cells above, plus SECTIONS below, the
QE, LAMMPS and Builder sections in their own folders. ``--upgrade-manifest`` adds schema 2's keys to the
committed manifest without a rebuild.
"""
from __future__ import annotations

import copy
import hashlib
import json
import lzma
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITE = REPO / "examples" / "suite"
sys.path.insert(0, str(REPO))

from mace import examples_suite as ES  # noqa: E402
from mace.codes.lammps import capabilities as _lammps_caps  # noqa: E402
from mace.codes.lammps.backend import LammpsBackend  # noqa: E402
from mace.codes.qe import capabilities as _qe_caps  # noqa: E402
from mace.codes.qe.backend import QEBackend  # noqa: E402
from mace.examples_suite import CALC_TYPES, KIND  # noqa: E402
from mace.submission.site import MSU_HOST_RE  # noqa: E402

COMPRESS_OVER = 32 * 1024
# A cube grid with more points than this is decimated by 4, not 2: a chain's RANGE grid
# (polyacetylene: 100 x 518 x 404 points, 275 MB per cube) would otherwise add 14 MB
CUBE_FINE_POINTS = 8_000_000
PY = sys.executable
MACE = str(REPO / "mace_cli")

ARCHETYPES = [
    ("porous", "1-porous", "Porous framework (zeolite/MOF/COF-like)"),
    ("dense-3d", "2-dense-3d", "Dense 3D crystal"),
    ("slab-2d", "3-slab-2d", "2D material / slab"),
    ("polymer-1d", "4-polymer-1d", "1D polymer"),
    ("molecule-0d", "5-molecule-0d", "0D molecule"),
]


def _supported(caps) -> list:
    """The calc kinds a capability record supports, in its order."""
    return [k for k, (status, _) in caps.calc_kinds.items() if status == "supported"]


# The suite's sections: other codes' example cells and the Builder recipes, each in its own folder next to the
# archetype folders (Marcus, B13: "some example QE and llampps runs should be bundled intot he example suite and
# sperated from the crystal ones"; C10: "in example suite, just make sure the stuff is organized"). The
# calculation types, variants and output suffixes come from each code's capability record and backend. A code
# cell's files go under <folder>/<archetype folder>/<entry>/<kind>/ (a variant in <kind>-<variant slug>/), a
# recipe's under builder/<family>/<recipe>/. The one section table: mace/examples_suite.py names no code.
SECTIONS = {
    "qe": {"kind": "code", "folder": "qe", "title": "Quantum ESPRESSO",
           "calc_types": list(_qe_caps.RUNS), "variants": {"OPT": list(_qe_caps.OPT_TYPES)},
           "outputs": [QEBackend().output_for(Path("x.pwi")).suffix]},
    "lammps": {"kind": "code", "folder": "lammps", "title": "LAMMPS",
               "calc_types": _supported(_lammps_caps.record(LammpsBackend().model.kind)),
               "outputs": [LammpsBackend().output_for(Path("x.lmp")).suffix]},
    "builder": {"kind": "recipes", "folder": "builder", "title": "Builder recipes", "families": []},
}


# a section's keys that SECTIONS derives from the code records; the others (a recipe section's families) are
# the manifest's own
SECTION_DERIVED = ("kind", "folder", "title", "calc_types", "variants", "outputs")


def upgrade(man: dict) -> dict:
    """A schema-1 manifest as schema 2: the archetype cells' code, SECTIONS and an empty ``codes`` per entry,
    every schema-1 key kept in its place. On schema 2 it adds a section SECTIONS has and the manifest lacks,
    and refreshes each section's SECTION_DERIVED keys from SECTIONS (``families``, the entries' ``codes`` and
    the order of the sections are kept)."""
    out = ES.view(man)
    out["schema"] = 2
    for name, sec in SECTIONS.items():
        old = out["sections"].get(name)
        if not isinstance(old, dict):
            out["sections"][name] = copy.deepcopy(sec)
            continue
        new = {k: copy.deepcopy(v) if k in SECTION_DERIVED or k not in old else old[k] for k, v in sec.items()}
        new.update((k, v) for k, v in old.items() if k not in new and k not in SECTION_DERIVED)
        out["sections"][name] = new
    return out


def ignore_text(man: dict) -> str:
    """examples/suite/.gitignore: the files hydration unpacks from their .xz copies."""
    ign = ["# unpacked from the .xz copies by `mace examples hydrate` (or by the GUI when it lists this folder)", "*.part"]
    ign += sorted(f["path"] for f in man["files"] if f.get("stored"))
    return "\n".join(ign) + "\n"


def upgrade_manifest(path: Path = SUITE / ES.MANIFEST) -> None:
    """--upgrade-manifest: rewrite the committed manifest as schema 2 (no rebuild, no other file)."""
    try:
        man = upgrade(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as exc:
        sys.exit(f"The manifest cannot be upgraded ({exc}); nothing was written")
    bad = ES.problems(man)
    if bad:
        sys.exit("The upgraded manifest breaks the suite's rules; nothing was written:\n  " + "\n  ".join(bad))
    path.write_text(json.dumps(man, indent=1) + "\n")
    print(f"{path} is schema 2 ({len(man['sections'])} sections)")


# The cells CRYSTAL23 does not run for a system of that dimensionality, with the manual page that says so
# (and, where a probe run on the MSU HPCC stopped, the line CRYSTAL stopped with).
MOLECULE_NA = {
    "BAND": "a molecule has no band structure (CRYSTAL23 manual, BAND: \"does not run for molecules\", p.309)",
    "DOSS": "CRYSTAL computes no density of states for a molecule (CRYSTAL23 manual, DOSS: \"do not run for molecules\", p.320)",
    "TRANSPORT": "BOLTZTRA's transport distribution function sums band velocities over the k points of the "
                 "Brillouin zone (CRYSTAL23 manual, eq. 14.4, p.314), and a molecule has no bands (BAND: \"does not "
                 "run for molecules\", p.309)",
    "COOP": "CRYSTAL computes the bonding populations as it computes the density of states (CRYSTAL23 manual, "
            "COOP/COHP: \"As with the calculation of the density of states\", p.321; DOSS: \"do not run for "
            "molecules\", p.320); a probe run of COOP and COHP on EC stopped with \"DOSS CALCULATION REQUEST FOR "
            "MOLECULE - FORBIDDEN\"",
    "XFAC": "the structure factors are those of a crystalline system over its reciprocal lattice vectors (CRYSTAL23 "
            "manual, XFAC, p.357); a probe run of XFAC on EC computed F(000) alone, the electron count",
    "PHONON_BAND": "a phonon dispersion samples k points defined by a SCELPHONO supercell of a 1D, 2D or 3D periodic "
                   "system (CRYSTAL23 manual, pp.232-233; SCELPHONO takes a 3D, 2D or 1D expansion matrix, p.73); "
                   "CRYSTAL23 stops a MOLECULE at SCELPHONO (SUPERCELL OPTION NOT ALLOWED FOR MOLECULES)",
    "ELASTIC": "elastic constants are strain derivatives along the periodic directions, and the elements of a "
               "non-periodic direction are null by definition (CRYSTAL23 manual, ch. 13, p.288): a molecule has none; "
               "a probe run of ELASTCON on EC stopped with \"SYSTEM MUST BE PERIODIC FOR ELAPIEZO\"",
    "EOS": "EOS scans the cell volume with volume-constrained optimizations (CRYSTAL23 manual, ch. 12, p.282), "
           "which CRYSTAL23 runs for 3D systems only (p.12: \"Constant volume or pressure constrained geometry "
           "optimizations (3D only)\"); a molecule has no cell volume",
    "QHA": "QHA fits phonon frequencies against the cell volume, relaxing the structure at each volume "
           "(CRYSTAL23 manual, sec. 9.2, p.253); it is generalized to 1D and 2D systems (p.14), not to molecules: a "
           "probe run of QHA on EC stopped with \"ELASTIC OPTION NOT ALLOWED FOR MOLECULES\"",
}
SLAB_NA = {
    "EOS": "EOS scans the cell volume with volume-constrained optimizations (CRYSTAL23 manual, ch. 12, p.282), "
           "which CRYSTAL23 runs for 3D systems only (p.12: \"Constant volume or pressure constrained geometry "
           "optimizations (3D only)\"); probe runs of EOS on h-BN and polyacetylene stopped with \"FOR EOS "
           "CALCULATION THE SYSTEM MUST BE 3D\"",
}
POLYMER_NA = dict(SLAB_NA)
# the entries whose closed-shell (all-zero) SPIN cube is shipped, as an example of the file
KEEP_ZERO_SPIN = ("SOD", "diamond")
# what to say of a finished run, by entry and calculation type (else "at the optimized geometry" or
# "from the SP wavefunction")
ORB_BETA = ("the ALPHA orbitals pass the GUI's orthonormality check; CRYSTAL23 writes the BETA coefficients of this "
            "spin-polarized closed-shell run as {0}, so only ALPHA is drawn (alpha = beta here)")
# round 232 item 4 (b): the phonon examples' supercells are for speed; converged ones come with the MACE 1.2.0
# full release
PHONON_FAST = {"diamond": "The 2 × 2 × 2 supercell keeps this example fast; it is not converged.",
               "hBN": "The 2 × 2 supercell keeps this example fast; it is not converged.",
               "polyacetylene": "The doubled cell keeps this example fast; it is not converged."}
RAN = {
    "diamond": {
        "SP": "at the optimized geometry (a = 3.5448 A); spin-polarized, closed shell (alpha = beta)",
        "BAND": "SeeK-path path; indirect gap 5.99 eV (B3LYP-D3), alpha = beta",
        "DOSS": "E_F -24.2 to +15 eV, opt2d3's default window with its lower bound moved below the valence band by "
                "the BAND run, at the Standard energy step (1959 points, 0.02 eV apart; E_F from the BAND run, the "
                "SP's spins being locked), projected on C s, p, d",
        "ELASTIC": "C11 1150.4, C12 122.6, C44 618.2 GPa; K_Hill 465.2 GPa",
        "EOS": "Birch-Murnaghan B0 464.5 GPa, V0 11.142 A^3, 7 volumes",
        "QHA": "CRYSTAL's default QHA of the 2-atom cell: Gamma-only phonons at 4 volumes (only the Raman mode "
               "enters, so the thermal expansion is near zero; a supercell, mace elastic --scelphono, gives a "
               "physical one); K_T(300 K) 458.9 GPa",
        "CPHF": "eps_inf 5.387 (exp. 5.7), n 2.321",
        "ORBITALS": ORB_BETA.format("numbers that are not orbitals"),
        "FREQ": "F2g (Raman active, IR inactive) at 1379.9 cm-1 with this method and basis (exp. 1332 cm-1); "
                "IR and Raman spectra; spin-polarized CPKS, about 7 h on 16 cores",
        "PHONON_BAND": "SCELPHONO 2x2x2; X-GAMMA-L-W-GAMMA as integer records; all real (0 to 1388 cm-1, the "
                       "optical branch overbending above its Gamma value of 1380 cm-1). " + PHONON_FAST["diamond"],
        "PHONON_DOS": "SCELPHONO 2x2x2 (8 k points); 0-2000 cm-1, 200 bins, atom-projected; the Gamma optical (F2g, "
                      "Raman) mode at 1380 cm-1 with this method and basis (exp. 1332 cm-1), zone-boundary modes "
                      "583-1318 cm-1, all real. " + PHONON_FAST["diamond"],
    },
    "hBN": {
        "OPT": "a = 2.4949 A",
        "SP": "at the optimized geometry; spin-polarized, closed shell (alpha = beta)",
        "BAND": "M-Gamma-K label path; direct gap 5.99 eV at K (HSEsol-3c), alpha = beta",
        "FREQ": "ZO 835 cm-1, E' (LO/TO) 1415 cm-1, IR and Raman spectra; all real",
        "PHONON_BAND": "SCELPHONO 2x2; M-Gamma-K up to 1412 cm-1; acoustic branches -3.5 cm-1 at Gamma (numerical "
                       "noise). " + PHONON_FAST["hBN"],
        "ELASTIC": "C11 3.827, C12 0.873, C66 1.477 Ha (2D): E 293 N/m, Poisson ratio 0.228",
        "QHA": "the 2D QHA: area S(300 K) 5.419 A^2, K_T 1871 GPa A",
        "CPHF": "polarizability alpha_xx 30.6, alpha_zz 4.7 bohr^3 (no dielectric tensor for a slab)",
        "PHONON_DOS": "SCELPHONO 2x2; 0-2000 cm-1, 200 bins, atom-projected. " + PHONON_FAST["hBN"],
        "ORBITALS": ORB_BETA.format("numbers that are not orbitals"),
    },
    "polyacetylene": {
        "SP": "at the optimized geometry; spin-polarized, closed shell (alpha = beta)",
        "BAND": "Gamma-X; direct gap 0.92 eV at X (HSEsol-3c), alpha = beta",
        "TRANSPORT": "from the SP wavefunction; for a chain BOLTZTRA writes the components along the chain axis only "
                     "(S_xx, sigma_xx, kappa_xx)",
        "FREQ": "339.7 to 3150.3 cm-1, all real (four zero modes: three translations and the rotation about the chain); "
                "IR and Raman spectra",
        "PHONON_BAND": "SCELPHONO 2, Gamma-X; the optical branches are real (up to 3150 cm-1); the four zero modes of "
                       "Gamma come out at -58.6 to 0.1 cm-1, as the dispersion does not project out the rotation about "
                       "the chain the Gamma FREQ run does (Eckart), and are positive beyond 9% of Gamma-X. "
                       + PHONON_FAST["polyacetylene"],
        "PHONON_DOS": "SCELPHONO 2; 0-4000 cm-1, 200 bins, atom-projected. " + PHONON_FAST["polyacetylene"],
        "ELASTIC": "C11 4.804 Ha (along the chain; 1D)",
        "QHA": "the 1D QHA: length L(300 K) 2.466 A, K_T 8462 GPa A^2",
        "CPHF": "polarizability alpha_xx 2264 (along the chain), alpha_yy 17.4, alpha_zz 5.6 bohr^3",
        "ORBITALS": ORB_BETA.format("numbers that are not orbitals"),
    },
    "EC": {
        "SP": "at the optimized geometry; spin-polarized, closed shell (alpha = beta)",
        "FREQ": "158 to 3123 cm-1, all real (C=O stretch 1987 cm-1); IR and Raman spectra",
        "PHONON_DOS": "the Gamma-only phonon DOS of the molecule (manual p.236), 0-4000 cm-1, 200 bins: 3N = 30 states",
        "CPHF": "polarizability tensor, mean alpha 35.5 bohr^3 (no dielectric tensor for a molecule)",
        "ORBITALS": ORB_BETA.format("zeros"),
    },
}


def hbn_cif(a=2.504, box=20.0) -> str:
    """A planar h-BN monolayer in P-6m2, B and N on the mirror plane z = 0 (layer group 78's origin)."""
    lines = ["data_hBN_monolayer", "_chemical_name_common 'hexagonal boron nitride monolayer'",
             f"_cell_length_a {a:.4f}", f"_cell_length_b {a:.4f}", f"_cell_length_c {box:.4f}",
             "_cell_angle_alpha 90.00", "_cell_angle_beta 90.00", "_cell_angle_gamma 120.00",
             "_symmetry_space_group_name_H-M 'P -6 m 2'", "_symmetry_Int_Tables_number 187", "", "loop_",
             "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
             "_atom_site_fract_z", "_atom_site_occupancy",
             "B1 B 0.3333333333 0.6666666667 0.0000000000 1.0", "N1 N 0.6666666667 0.3333333333 0.0000000000 1.0"]
    return "\n".join(lines) + "\n"


def nio_cif(a=4.17) -> str:
    """NiO, rocksalt (Fm-3m), the conventional cell: the magnetic-order example of the 3D archetype."""
    lines = ["data_NiO", f"_cell_length_a {a}", f"_cell_length_b {a}", f"_cell_length_c {a}", "_cell_angle_alpha 90",
             "_cell_angle_beta 90", "_cell_angle_gamma 90", "_symmetry_space_group_name_H-M 'F m -3 m'",
             "_symmetry_Int_Tables_number 225", "loop_", "_atom_site_label", "_atom_site_type_symbol",
             "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", "Ni1 Ni 0 0 0", "O1 O 0.5 0.5 0.5"]
    return "\n".join(lines) + "\n"


def cri3_cif(a=6.867, box=20.0, x=0.318, z=1.56) -> str:
    """A CrI3 monolayer in P-31m (layer group p-31m): Cr at (1/3, 2/3, 0) and (2/3, 1/3, 0), I at (x, 0, +-z) and its
    images under the three-fold axis (z in Angstrom); h-BN's vacuum (box)."""
    lines = ["data_CrI3_monolayer", "_chemical_name_common 'chromium triiodide monolayer'",
             f"_cell_length_a {a:.4f}", f"_cell_length_b {a:.4f}", f"_cell_length_c {box:.4f}",
             "_cell_angle_alpha 90.00", "_cell_angle_beta 90.00", "_cell_angle_gamma 120.00",
             "_symmetry_space_group_name_H-M 'P -3 1 m'", "_symmetry_Int_Tables_number 162", "", "loop_",
             "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
             "_atom_site_fract_z", "_atom_site_occupancy",
             "Cr1 Cr 0.3333333333 0.6666666667 0.0000000000 1.0", f"I1 I {x:.10f} 0.0000000000 {z / box:.10f} 1.0"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------- helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def cube_strides(n, s: int):
    """The stride along each axis: the divisor of the axis's point count closest to s (by ratio; a tie takes the
    smaller), so the thinned grid keeps an even step and stays periodic: N/stride points at stride x the step.
    An axis whose nearest divisor is 1 (a prime count) stays whole."""
    import math
    out = []
    for nk in n:
        divs = [d for d in range(1, nk + 1) if nk % d == 0]
        out.append(min(divs, key=lambda d: (abs(math.log(d / s)), d)))
    return out


def decimate_cube(text: str, s: int = 2) -> str:
    """A Gaussian cube thinned along each axis by the divisor of its point count nearest s (cube_strides), so the
    step stays even and the grid periodic; header kept, voxel vectors x stride."""
    lines = text.split("\n")
    nat = int(lines[2].split()[0])
    n = [int(lines[3 + k].split()[0]) for k in range(3)]
    vox = [[float(x) for x in lines[3 + k].split()[1:4]] for k in range(3)]
    head = lines[:6 + abs(nat)]
    vals = " ".join(lines[6 + abs(nat):]).split()
    assert len(vals) == n[0] * n[1] * n[2], "cube value count differs from its header"
    st = cube_strides(n, s)
    keep = []
    for i in range(0, n[0], st[0]):
        for j in range(0, n[1], st[1]):
            base = (i * n[1] + j) * n[2]
            keep.extend(vals[base + k] for k in range(0, n[2], st[2]))
    m = [x // k for x, k in zip(n, st)]
    for k in range(3):
        v = vox[k]
        head[3 + k] = f"{m[k]:5d} {v[0] * st[k]:12.6f} {v[1] * st[k]:12.6f} {v[2] * st[k]:12.6f}"
    if len(set(st)) == 1:
        nth = {2: "2nd", 3: "3rd"}.get(st[0], f"{st[0]}th")
        tail = f" (every {nth} grid point of the original)" if st[0] > 1 else ""
    else:
        tail = f" (grid strides {st[0]}, {st[1]}, {st[2]} of the original)"
    head[0] = head[0].split("./")[0].rstrip() + tail
    body = ["".join(f"{x:>13s}" for x in keep[a:a + 6]) for a in range(0, len(keep), 6)]
    return "\n".join(head + body) + "\n"


def cube_note(text: str) -> str:
    """The manifest note of a thinned cube: its strides."""
    lines = text.split("\n", 6)
    st = cube_strides([int(lines[3 + k].split()[0]) for k in range(3)], cube_step(text))
    if len(set(st)) == 1:
        return f"grid decimated by {st[0]} along each axis" if st[0] > 1 else "full grid"
    return f"grid decimated by {st[0]}, {st[1]}, {st[2]} along its axes (each stride divides that axis's point count)"


def cube_step(text: str) -> int:
    """The decimation step of a cube grid: 2, or 4 above CUBE_FINE_POINTS points."""
    lines = text.split("\n", 6)
    points = 1
    for k in range(3):
        points *= int(lines[3 + k].split()[0])
    return 4 if points > CUBE_FINE_POINTS else 2


def run_mace(args, cwd, answers=""):
    env = dict(os.environ, MPLBACKEND="Agg", NO_COLOR="1", TERM="dumb")
    env.pop("COLORTERM", None)
    r = subprocess.run([PY, MACE, *args], cwd=cwd, input=answers, capture_output=True, text=True,
                       env=env, timeout=300)
    return r


# The calculation types the full-coverage entries run from their SP (the MACE way: OPT -> SP -> these).
# FREQ, PHONON_BAND and PHONON_DOS are opt2d12's frequency templates (4: IR + Raman, 6: phonon band
# structure, 7: phonon density of states), every other prompt answered with Enter (its default, the
# parent's value); ELASTIC, EOS, QHA and CPHF are `opt2d12 --calc-type ... --non-interactive`.
FOLLOW_D12 = ("FREQ", "PHONON_BAND", "PHONON_DOS", "ELASTIC", "EOS", "QHA", "CPHF")
FOLLOW_D3 = ("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")
# the second deck of a CHARGE+POTENTIAL cell (opt2d3's Density 2): the same ECH3 grid for the superposition of
# atomic densities (PATO), whose difference from the cell's density cube is the deformation density
PATO = "CHARGE+POTENTIAL (PATO)"
PATO_MADE_BY = ("`mace opt2d3 -t CHARGE+POTENTIAL --density-question`, Density answered 2 (the difference from the "
                "superposition of atomic densities)")
PATO_NOTE = ("{stem}_charge_pato: the same grid for the superposition of atomic densities (PATO); "
             "{stem}_charge+potential_DENS.CUBE minus {stem}_charge_pato_DENS.CUBE is the deformation density")
# the third deck of a CHARGE+POTENTIAL cell: the 2D potential map (POTENTIAL's type 3, POTM, CRYSTAL23 manual p.353) on a
# plane through atoms of the entry (Cartesian, Angstrom, MAPNET's default unit), the derivative order, ITOL and NPY at
# their defaults (0, 5, 50)
POTM = "CHARGE+POTENTIAL (POTM)"
POTM_PLANES = {
    "diamond": ("0 0 0", "3.5448 3.5448 0", "3.5448 3.5448 3.5448"),          # the (1 -1 0) plane: C-C bonds
    "hBN": ("-1.4404 0 0", "1.0544 0 0", "2.3018 2.1606 0"),                   # the layer, through B at A
    "polyacetylene": ("0 3 5", "2.4593 3 5", "2.4593 7 5"),                    # the chain's plane
    "EC": ("44.654179 52.696732 49.94312", "46.111104 53.064958 50.23507",    # the ring: C1, C2, O1
           "44.43997 51.568084 50.777915"),
}
POTM_MADE_BY = "`mace opt2d3 -t POTENTIAL`, type 3 (POTM), the plane in the cell's note, every other answer Enter"
POTM_NOTE = ("{stem}_potential: the electrostatic potential on a plane (POTM; its fort.25 as {stem}_potential.f25), "
             "the plane's points A, B, C {plane} (Angstrom)")
FREQ_TEMPLATES = {"FREQ": "4", "PHONON_BAND": "6", "PHONON_DOS": "7"}
# template 7 with 4000 cm-1 for "Maximum frequency for DOS" (after NUMDERIV, the DOS type and the supercell
# question), for a system with C-H stretches near 3100 cm-1 above the 2000 cm-1 default
PDOS_4000 = {"PHONON_DOS": "7\n\n\n\n4000"}
DECK_NAME = {"FREQ": "freq", "PHONON_BAND": "phonon_band", "PHONON_DOS": "phonon_dos", "ELASTIC": "elastic",
             "EOS": "eos", "QHA": "qha", "CPHF": "cphf", "BAND": "band", "DOSS": "doss", "TRANSPORT": "transport",
             "CHARGE+POTENTIAL": "charge+potential", "ORBITALS": "orbitals", "COOP": "coop", "XFAC": "xfac", "SPOLBP": "spolbp"}
MADE_BY = {"FREQ": "`mace opt2d12`, FREQ template 4 (IR + Raman spectra)",
           "PHONON_BAND": "`mace opt2d12`, FREQ template 6 (phonon band structure)",
           "PHONON_DOS": "`mace opt2d12`, FREQ template 7 (phonon density of states)",
           **{ct: f"`mace opt2d12 --calc-type {ct}`" for ct in ("ELASTIC", "EOS", "QHA", "CPHF")},
           **{ct: f"`mace opt2d3 -t {ct}`" for ct in FOLLOW_D3}}


def follow_ups(work: Path, sp_out: Path, sp_d12: Path, stem: str, d12_types=(), d3_types=(), tag="sp", templates=None,
               band_dir: Path | None = None):
    """Decks MACE writes from a finished run (<stem>_<tag>.out), renamed <stem>_<calc>.<ext>. Returns {calc: Path}.

    A d12 type in ``templates`` is answered at opt2d12's prompts (FREQ, then that frequency template, Enter for
    the rest) instead of --non-interactive --calc-type. ``band_dir``: the entry's finished BAND run, put beside the
    SP output as it is in a run folder, so a spin-locked SP (no E_F of its own) gets its Fermi level from it for
    the E_F-relative ranges (the DOSS window, TRANSPORT's chemical potentials)."""
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sp_out, work / f"{stem}_{tag}.out")
    shutil.copy2(sp_d12, work / f"{stem}_{tag}.d12")
    if band_dir is not None:
        for name in (f"{stem}_band.BAND.DAT", f"{stem}_band.out"):
            if (band_dir / name).is_file():
                shutil.copy2(band_dir / name, work / name)
    made = {}
    for ct in d12_types:
        od = work / f"d12_{ct}"
        files = ["--out-file", str(work / f"{stem}_{tag}.out"), "--d12-file", str(work / f"{stem}_{tag}.d12")]
        if templates and ct in templates:
            r = run_mace(["opt2d12", *files, "--output-dir", str(od)], work,
                         answers=f"n\n3\n\n{templates[ct]}\n" + "\n" * 120)
        else:
            r = run_mace(["opt2d12", *files, "--calc-type", ct, "--non-interactive", "--output-dir", str(od)], work)
        found = sorted(od.glob("*.d12"))
        if r.returncode or not found:
            raise RuntimeError(f"opt2d12 {ct} failed for {stem}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
        made[ct] = found[0]
    for ct in d3_types:
        od = work / f"d3_{ct}"
        src = work / f"{stem}_{tag}.out"
        if ct == "ORBITALS":
            # the deck names its molden files after the output it was written from: from <stem>.out the
            # deck <stem>_orbitals.d3 writes <stem>_orbitals_orb*.molden, the names MACE's job script and
            # the GUI pair with that deck
            (work / "orb").mkdir(exist_ok=True)
            src = work / "orb" / f"{stem}.out"
            shutil.copy2(sp_out, src)
        if ct == POTM:
            plane = POTM_PLANES[stem]
            r = run_mace(["opt2d3", "-i", str(src), "-t", "POTENTIAL", "-o", str(od)], work,
                         answers="y\n3\n\n\n\nC\n" + "\n".join(plane) + "\n" + "\n" * 20)
            found = [od / f"{stem}_potential.d3"]
            if not found[0].is_file():
                raise RuntimeError(f"opt2d3 POTENTIAL (POTM) failed for {stem}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
            made[POTM] = found[0]
            continue
        if ct == "CHARGE+POTENTIAL":
            # the charge block's Density answered 2 (after its type): the cell's deck as before, and the PATO deck
            r = run_mace(["opt2d3", "-i", str(src), "-t", ct, "--density-question", "-o", str(od)], work,
                         answers="y\n\n2\n" + "\n" * 40)
            found = [od / f"{stem}_charge+potential.d3"]
            if not found[0].is_file() or not (od / f"{stem}_charge_pato.d3").is_file():
                raise RuntimeError(f"opt2d3 {ct} failed for {stem}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
            made[PATO] = od / f"{stem}_charge_pato.d3"
        else:
            r = run_mace(["opt2d3", "-i", str(src), "-t", ct, "-o", str(od)], work,
                         answers="y\n" + "\n" * 40)
            found = sorted(od.glob("*.d3"))
        if not found:
            raise RuntimeError(f"opt2d3 {ct} failed for {stem}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
        made[ct] = found[0]
    return made


# Graphene is a semimetal: with DIIS and no smearing its SCF oscillated (the tests/data SP stopped at 100 cycles,
# its FREQ child at 200). The suite's SP deck smears the Fermi surface and mixes with Broyden, as the CRYSTAL23
# manual suggests for a metallic slab (BROYDEN: FMIXING 80, BROYDEN 0.0001 50 2); the OPT deck written from it keeps
# them, and the d3 decks (BAND, DOSS, TRANSPORT, CHARGE+POTENTIAL) read its wavefunction.
GRAPHENE_SCF = ("SCFDIR\nMAXCYCLE\n100\nFMIXING\n30\nDIIS\nHISTDIIS\n100\n",
                "SMEAR\n0.001000\nSCFDIR\nMAXCYCLE\n200\nFMIXING\n80\nBROYDEN\n0.0001 50 2\n")
# spin-polarized, as MACE writes a deck by default (the tests/data deck is not)
GRAPHENE_SPIN = ("DFT\nHSESOL3C\n", "DFT\nSPIN\nHSESOL3C\n")


# Why the suite has no graphene FREQ (runs on the MSU HPCC for the 1.1.6 suite, FREQ decks written by opt2d12)
GRAPHENE_FREQ_NA = (
    "no usable FREQ for this semimetal: without Fermi smearing its SCF oscillates (the FREQ run stopped with "
    "SCF ENDED - TOO MANY CYCLES at 200 cycles), and with smearing CRYSTAL23's analytic gradients, from which "
    "FREQCALC builds the Hessian, are not reliable for a conducting system (CRYSTAL23 manual, SMEAR, p.127). "
    "FREQ runs from smeared SPs (Broyden mixing) gave the E2g (G) mode at 235 cm-1 with SMEAR 0.005 and at "
    "-719 cm-1 with SMEAR 0.001, where graphene's is near 1580 cm-1, so no FREQ deck or output is shipped")


def graphene_sp_deck(text: str) -> str:
    for old, new in (GRAPHENE_SCF, GRAPHENE_SPIN):
        assert text.count(old) == 1, "the graphene SP deck's DFT or SCF records changed"
        text = text.replace(old, new)
    return text


def suite_options(name: str, ct: str, extra=None) -> dict:
    """The options file of the suite's decks (`mace convert --batch --options-file`): HSEsol-3c / SOLDEF2MSVP, SPIN."""
    return {"version": "1.0", "type": "d12_configuration", "configuration": {
        "name": name, "calculation_type": ct, "optimization_type": "FULLOPTG", "method": "DFT",
        "functional": "HSESOL3C", "is_3c_method": True, "dispersion": False, "basis_set": "SOLDEF2MSVP",
        "basis_set_type": "INTERNAL", "dft_grid": None,
        "tolerances": {"TOLINTEG": "8 8 8 9 24", "TOLDEE": 8},
        "optimization_settings": {"toldeg": 0.0003, "toldex": 0.0012, "toldee": 7, "maxcycle": 800},
        "scf_settings": {"method": "DIIS", "maxcycle": 800, "fmixing": 30}, "spin_polarized": True,
        **(extra or {})}}


def convert_from_cif(W: Path, name: str, calc_types, extra=None):
    """SP/OPT decks `mace convert --batch` writes from the one CIF in W/cif (HSEsol-3c, SPIN). Returns {calc: Path}."""
    decks = {}
    for ct in calc_types:
        cfg = suite_options(name, ct, extra)
        cj = W / f"cfg_{ct}.json"
        cj.write_text(json.dumps(cfg))
        od = W / f"out_{ct}"
        r = run_mace(["convert", "--cif_dir", str(W / "cif"), "--output_dir", str(od), "--batch", "--options_file", str(cj)], W)
        found = sorted(od.glob("*.d12"))
        if not found:
            raise RuntimeError(f"mace convert failed for {name} {ct}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
        decks[ct] = found[0]
    return decks


def polyacetylene_cif(a=2.46, double=1.36, single=1.44, ch=1.09, box=10.0) -> str:
    """Planar zigzag trans-(CH)x along x, 4 atoms per repeat, from literature bond lengths (P1, chain mid-box)."""
    import math
    u = (a * a - (single ** 2 - double ** 2)) / (2 * a)       # x of the second carbon: |C1C2| = double, |C2C1'| = single
    h = math.sqrt(double ** 2 - u * u)                         # zigzag amplitude
    c1, c2 = (0.0, h / 2), (u, -h / 2)

    def unit(v):
        n = math.hypot(*v)
        return v[0] / n, v[1] / n

    def hydrogen(c, nbrs):                                     # on the outer bisector of the two C-C bonds
        us = [unit((n[0] - c[0], n[1] - c[1])) for n in nbrs]
        s = unit((-(us[0][0] + us[1][0]), -(us[0][1] + us[1][1])))
        return c[0] + ch * s[0], c[1] + ch * s[1]

    atoms = [("C1", "C", c1), ("C2", "C", c2), ("H1", "H", hydrogen(c1, [c2, (c2[0] - a, c2[1])])),
             ("H2", "H", hydrogen(c2, [c1, (c1[0] + a, c1[1])]))]
    lines = ["data_trans_polyacetylene", "_chemical_name_common 'trans-polyacetylene (CH)x, planar zigzag chain'",
             f"_cell_length_a {a:.4f}", f"_cell_length_b {box:.4f}", f"_cell_length_c {box:.4f}",
             "_cell_angle_alpha 90.00", "_cell_angle_beta 90.00", "_cell_angle_gamma 90.00",
             "_symmetry_space_group_name_H-M 'P 1'", "_symmetry_Int_Tables_number 1", "", "loop_", "_atom_site_label",
             "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy"]
    lines += [f"{lab} {el} {x / a:.10f} {0.5 + y / box:.10f} 0.5000000000 1.0" for lab, el, (x, y) in atoms]
    return "\n".join(lines) + "\n"


_FAIL_PATTERNS = (
    (re.compile(r"SCF ENDED - TOO MANY CYCLES.*"), "CRYSTAL stopped: {0}"),
    (re.compile(r"^\s*ERROR \*\*\*\*.*", re.M), "CRYSTAL stopped: {0}"),
)


def cube_problem(text: str):
    """None for a usable cube grid, else why it is not (CRYSTAL writes 1 point and an infinite step
    along a non-periodic axis that SCALE gave no extent, e.g. the normal of a planar chain)."""
    lines = text.split("\n", 6)
    for k in range(3):
        f = lines[3 + k].split()
        if int(f[0]) < 2 or any(x.lower() in ("infinity", "inf", "nan") for x in f[1:4]):
            return (f"CRYSTAL ended normally but wrote a degenerate grid ({int(f[0])} point(s) along axis {k + 1}, "
                    f"step {' '.join(f[1:4])}): SCALE on a system with no extent along that axis; RANGE is needed. "
                    f"The cube files are not shipped")
    return None


def cube_is_zero(text: str) -> bool:
    """True for a cube whose every value is zero to 1e-10 (the SPIN cube of a closed-shell run)."""
    lines = text.split("\n")
    nat = abs(int(lines[2].split()[0]))
    return all(abs(float(x)) < 1e-10 for x in " ".join(lines[6 + nat:]).split())


def run_outcome(text: str, calc: str):
    """None for a run that ended normally, else the reason it did not (the CRYSTAL line itself)."""
    for rx, fmt in _FAIL_PATTERNS:
        m = rx.search(text)
        if m:
            return fmt.format(" ".join(m.group(0).split()))
    if "EEEEEEEEEE TERMINATION" not in text:
        return "the run ended before CRYSTAL's normal termination"
    if calc == "OPT" and "OPT END - CONVERGED" not in text:
        return "the geometry optimization did not converge"
    return None


class Builder:
    def __init__(self, corpus: Path, work: Path):
        self.corpus, self.work = corpus, work
        self.files = []          # manifest file records
        self.archetypes = []

    # -- file placement ----------------------------------------------------
    def put(self, rel: str, data: bytes, source: str, note: str = "") -> str:
        dst = SUITE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        rec = {"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "source": source}
        if note:
            rec["note"] = note
        if len(data) > COMPRESS_OVER:
            blob = lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
            (SUITE / (rel + ".xz")).write_bytes(blob)
            rec["stored"] = rel + ".xz"
            rec["stored_bytes"] = len(blob)
        else:
            dst.write_bytes(data)
        self.files.append(rec)
        return rel

    def real(self, rel_dir: str, name: str, src: Path, source_label: str, transform=None, note=""):
        data = src.read_bytes()
        if transform:
            data = transform(data.decode("utf-8", "replace")).encode()
        return self.put(f"{rel_dir}/{name}", data, source_label, note)

    def gen(self, rel_dir: str, name: str, src: Path, how: str):
        return self.put(f"{rel_dir}/{name}", src.read_bytes(), how)


def corpus_label(p: Path, corpus: Path) -> str:
    try:
        return "group corpus: " + p.relative_to(corpus).as_posix()
    except ValueError:
        return "tests/" + p.relative_to(REPO / "tests").as_posix()


def build(corpus: Path, results: Path | None = None):
    if not corpus.is_dir():
        sys.exit(f"The output corpus {corpus} is not there; pass --corpus /path/to/test (or set MACE_TEST_CORPUS).")
    if SUITE.exists():
        shutil.rmtree(SUITE)
    SUITE.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix="suite_build_"))
    B = Builder(corpus, work)
    LDG = REPO / "tests" / "data" / "low_dim_groups"
    cp = lambda sub, name: corpus / sub / name  # noqa: E731
    archs = {}

    folder_of = {aid: folder for aid, folder, _ in ARCHETYPES}

    def adopt_results(arch, eid, cells):
        """A deck-only cell whose run is in RESULTS/<archetype folder>/<entry>/<calc>/ becomes a real cell,
        or a failed one (its output is still shipped) when CRYSTAL did not end normally."""
        if results is None:
            return
        for ct, c in cells.items():
            rd = results / folder_of[arch] / eid / ct
            if c["status"] != "pending" or not rd.is_dir() or not list(rd.glob("*.out")):
                continue
            fl = list(c["decks"])
            rel = f"{folder_of[arch]}/{eid}/{ct}"
            reasons = [r for r in (run_outcome(o.read_text(errors="replace"), ct) for o in sorted(rd.glob("*.out"))) if r]
            bad_cubes = {f.name: cube_problem(f.read_text(errors="replace")) for f in sorted(rd.glob("*.CUBE"))}
            reasons += sorted({r for r in bad_cubes.values() if r})
            # a closed-shell run's SPIN cube is zero everywhere: not worth its 0.3-0.8 MB in the repository
            # (the SOD and diamond ones stay, as the suite's SPIN cubes)
            zero_spin = sorted(f.name for f in rd.glob("*_SPIN.CUBE")
                               if not bad_cubes.get(f.name) and (eid not in KEEP_ZERO_SPIN
                                                                 or cube_step(f.read_text(errors="replace")) == 4)
                               and cube_is_zero(f.read_text(errors="replace")))
            # the SPIN cube of a PATO run (the superposition of atomic densities has no spin density) is never shipped
            pato_spin = sorted(f.name for f in rd.glob("*_charge_pato_SPIN.CUBE"))
            zero_spin = [n for n in zero_spin if n not in pato_spin]
            # a DOSS run's fort.25 holds its DOSS.DAT's numbers in another format: only the DOSS.DAT is
            # shipped (4LG_AA's DOSS keeps one, the suite's example of the format)
            dup_f25 = ct == "DOSS" and any(rd.glob("*.DOSS.DAT"))
            for f in sorted(rd.iterdir()):
                if not f.is_file() or f.suffix.lower() in (".f9", ".sh", ".o") or f.name.startswith("fort."):
                    continue
                if dup_f25 and f.suffix.lower() == ".f25":
                    continue
                if bad_cubes.get(f.name) or f.name in zero_spin or f.name in pato_spin:
                    continue
                if f"{rel}/{f.name}" in fl:
                    # the deck is already there (written by mace here); the run must have used the same one
                    if (SUITE / rel / f.name).read_bytes() != f.read_bytes():
                        raise RuntimeError(f"{f} differs from the deck this build wrote ({rel}/{f.name})")
                    continue
                if f.suffix.lower() in (".d12", ".d3") and c.get("_made_by"):
                    label = c["_made_by"]
                else:
                    label = f"CRYSTAL23 run on the MSU HPCC from the deck(s) above ({f.name})"
                cube = f.suffix.upper() == ".CUBE"
                step = cube_step(f.read_text(errors="replace")) if cube else 0
                fl.append(B.real(rel, f.name, f, label,
                                 transform=(lambda t, s=step: decimate_cube(t, s)) if cube else None,
                                 note=cube_note(f.read_text(errors="replace")) if cube else ""))
            if reasons:
                cells[ct] = {"status": "failed", "files": fl, "note": "; ".join(reasons) + " (run on the MSU HPCC for this suite)"}
            else:
                zero = "the spin density is zero everywhere (a closed-shell result), so its SPIN cube is not shipped" \
                    if zero_spin else ""
                cells[ct] = real_cell(fl, "; ".join(x for x in ("run on the MSU HPCC for this suite", c.get("_ran"), zero)
                                                    if x))

    def entry(arch, eid, title, formula, atoms, dim, method, notes, cells):
        adopt_results(arch, eid, cells)
        for c in cells.values():
            c.pop("_made_by", None)
            c.pop("_ran", None)
        archs.setdefault(arch, []).append({"id": eid, "title": title, "formula": formula, "atoms": atoms,
                                           "dimensionality": dim, "method": method, "notes": notes, "cells": cells})

    def real_cell(files, note=""):
        c = {"status": "real", "files": files}
        if note:
            c["note"] = note
        return c

    def pending_cell(decks, requires, note="", made_by="", ran=""):
        c = {"status": "pending", "decks": decks, "requires": requires}
        if note:
            c["note"] = note
        if made_by:
            c["_made_by"] = made_by        # provenance of a deck that comes with the results; not written out
        if ran:
            c["_ran"] = ran                # what to say about the run once its results are in; not written out
        return c

    def chain(d, stem, opt_out, opt_d12, na, ran=None, only=None, templates=None):
        """The cells after OPT of a full-coverage entry, the MACE way: SP from the OPT output (`mace opt2d12
        --calc-type SP`), then every other type from the SP (its output for the d12 decks, its wavefunction
        for the d3 runs). ``na``: {calc: reason} for what CRYSTAL23 does not run for this system;
        ``ran``: {calc: note} said of a finished run; ``only``: the follow-up types to make (default: all);
        ``templates``: FREQ template answers that differ from FREQ_TEMPLATES."""
        ran = ran or {}
        cells = {}
        W = work / f"chain_{stem}"
        sp_deck = None
        if opt_out is not None and opt_out.is_file():
            fu = follow_ups(W / "sp", opt_out, opt_d12, stem, ("SP",), (), tag="opt")
            sp_deck = fu["SP"]
            cells["SP"] = pending_cell([B.gen(f"{d}/SP", f"{stem}_sp.d12", sp_deck,
                                              "written by `mace opt2d12 --calc-type SP` from the OPT output")], [],
                                       ran=ran.get("SP", "at the optimized geometry"))
        else:
            cells["SP"] = pending_cell([], ["the optimized geometry: run OPT first, then write this deck with "
                                            "`mace opt2d12 --calc-type SP` from its output"],
                                       made_by="written by `mace opt2d12 --calc-type SP` from the OPT output of the run above",
                                       ran=ran.get("SP", "at the optimized geometry"))
        sp_out = results / d / "SP" / f"{stem}_sp.out" if results is not None else None
        d12s = [ct for ct in FOLLOW_D12 if ct not in na and (only is None or ct in only)]
        # SPOLBP's cell has two SCFs of its own (a reference and a polar structure): its own builder writes it
        d3s = [ct for ct in FOLLOW_D3 if ct not in na and ct != "SPOLBP" and (only is None or ct in only)]
        if sp_deck is not None and sp_out is not None and sp_out.is_file() and run_outcome(
                sp_out.read_text(errors="replace"), "SP") is None:
            fu = follow_ups(W / "follow", sp_out, sp_deck, stem, d12s, d3s, tag="sp",
                            templates={**FREQ_TEMPLATES, **(templates or {})}, band_dir=results / d / "BAND")
            for ct in d12s + d3s:
                ext = "d3" if ct in FOLLOW_D3 else "d12"
                answer = " (\"Maximum frequency for DOS\" answered 4000 cm-1)" if (templates or {}).get(ct) == PDOS_4000.get(ct) else ""
                deck = B.gen(f"{d}/{ct}", f"{stem}_{DECK_NAME[ct]}.{ext}", fu[ct],
                             f"written by {MADE_BY[ct]}{answer} from the SP output")
                req = [f"{stem} SP wavefunction (fort.9): run SP/{stem}_sp.d12 first and keep its fort.9"] if ext == "d3" else []
                said = ran.get(ct, "from the SP wavefunction" if ext == "d3" else "at the optimized geometry")
                decks = [deck]
                if ct == "CHARGE+POTENTIAL":
                    decks.append(B.gen(f"{d}/{ct}", f"{stem}_charge_pato.d3", fu[PATO],
                                       f"written by {PATO_MADE_BY} from the SP output"))
                    said = f"{said}; {PATO_NOTE.format(stem=stem)}"
                cells[ct] = pending_cell(decks, req, ran=said)
        else:
            for ct in d12s + d3s:
                cells[ct] = pending_cell([], [f"the SP run: run SP first, then write this deck with {MADE_BY[ct]} from its output"],
                                         made_by=f"written by {MADE_BY[ct]} from the SP output of the run above",
                                         ran=ran.get(ct, ""))
        for ct, why in na.items():
            cells[ct] = {"status": "n/a", "reason": why}
        return cells

    # =============================================================== 5 / molecule: ethylene carbonate
    E = "EC_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized"
    d = "5-molecule-0d/EC"
    lab = lambda p: corpus_label(p, corpus)  # noqa: E731
    p = cp("OPT", E + ".d12"); q = cp("OPT", E + ".out"); c = cp("OPT", E + ".cif")
    cells = {"OPT": real_cell([B.real(f"{d}/OPT", "EC_opt.d12", p, lab(p)), B.real(f"{d}/OPT", "EC_opt.out", q, lab(q)),
                               B.real(f"{d}/OPT", "EC_opt.cif", c, lab(c))])}
    cells.update(chain(d, "EC", q, p, MOLECULE_NA, RAN.get("EC"), templates=PDOS_4000))
    entry("molecule-0d", "EC", "Ethylene carbonate (isolated molecule)", "C3H4O3", 10, 0,
          "HSEsol-3c / SOLDEF2MSVP, MOLECULE, spin-polarized default",
          "A 10-atom organic carbonate (a Li-ion electrolyte solvent), the suite's full-coverage 0D entry: the group's "
          "OPT run, then SP from it and every other calculation from that SP, all decks written by MACE.", cells)

    # =============================================================== 4 / polymer: trans-polyacetylene
    d = "4-polymer-1d/polyacetylene"
    W = work / "polyacetylene"
    (W / "cif").mkdir(parents=True)
    cif = polyacetylene_cif()
    (W / "cif" / "polyacetylene.cif").write_text(cif)
    decks = convert_from_cif(W, "polyacetylene", ("OPT",), {"dimensionality": "POLYMER", "rod_group": 1})
    cells = {"OPT": pending_cell([B.gen(f"{d}/OPT", "polyacetylene_opt.d12", decks["OPT"],
                                        "written by `mace convert --batch` from polyacetylene.cif (POLYMER, rod group 1)")], [])}
    cells.update(chain(d, "polyacetylene", results / d / "OPT" / "polyacetylene_opt.out" if results is not None else None,
                       decks["OPT"], POLYMER_NA, RAN.get("polyacetylene"), templates=PDOS_4000))
    B.put(f"{d}/structure/polyacetylene.cif", cif.encode(),
          "built here: planar zigzag trans-(CH)x, C=C 1.36 A, C-C 1.44 A, C-H 1.09 A, repeat 2.46 A (literature values)")
    entry("polymer-1d", "polyacetylene", "trans-Polyacetylene (CH)x chain", "C2H2", 4, 1,
          "HSEsol-3c / SOLDEF2MSVP, POLYMER (rod group 1), spin-polarized default",
          "A conjugated polymer with alternating single and double bonds, 4 atoms per repeat, the suite's full-coverage "
          "1D entry. The start geometry uses literature bond lengths; the OPT run relaxes the chain and the repeat "
          "length, SP runs at its geometry and every other calculation starts from that SP.", cells)

    # =============================================================== 3 / slab: h-BN, graphene, 4-layer graphene
    d = "3-slab-2d/hBN"
    W = work / "hbn"
    (W / "cif").mkdir(parents=True)
    cif = hbn_cif()
    (W / "cif" / "hBN.cif").write_text(cif)
    decks = convert_from_cif(W, "hBN", ("OPT",), {"dimensionality": "SLAB", "layer_group": 78})
    cells = {"OPT": pending_cell([B.gen(f"{d}/OPT", "hBN_opt.d12", decks["OPT"],
                                        "written by `mace convert --batch` from hBN.cif (SLAB, layer group 78)")], [],
                                 ran=RAN["hBN"]["OPT"])}
    cells.update(chain(d, "hBN", results / d / "OPT" / "hBN_opt.out" if results is not None else None,
                       decks["OPT"], SLAB_NA, RAN.get("hBN")))
    B.put(f"{d}/structure/hBN.cif", cif.encode(),
          "built here: planar h-BN monolayer, a = 2.504 A (bulk h-BN in-plane lattice constant), B-N 1.446 A, P-6m2")
    entry("slab-2d", "hBN", "Hexagonal boron nitride monolayer", "BN", 2, 2,
          "HSEsol-3c / SOLDEF2MSVP, SLAB (layer group 78, p-6m2), spin-polarized default",
          "A wide-gap insulator, two atoms, the suite's full-coverage 2D entry: OPT from the textbook monolayer, "
          "SP at its geometry and every other calculation from that SP.", cells)

    d = "3-slab-2d/graphene"
    base = LDG / "graphene_lg80"
    W = work / "graphene"
    sp_d12 = work / "graphene_sp_deck" / "graphene_sp.d12"
    sp_d12.parent.mkdir(parents=True)
    sp_d12.write_text(graphene_sp_deck(base.with_suffix(".d12").read_text()))
    # the follow-up decks come from the suite's own SP run once it is in RESULTS (else the tests/data output,
    # same geometry; the SCF records come from the deck)
    sp_out = results / "3-slab-2d" / "graphene" / "SP" / "graphene_sp.out" if results is not None else None
    fu = follow_ups(W, sp_out if sp_out is not None and sp_out.is_file() else base.with_suffix(".out"), sp_d12,
                    "graphene", ("OPT",), ("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL"),
                    band_dir=results / "3-slab-2d" / "graphene" / "BAND" if results is not None else None)
    how = "written by `mace %s` from the real SP output (graphene SP run, layer group 80)"
    cells = {}
    cells["SP"] = pending_cell([B.gen(f"{d}/SP", "graphene_sp.d12", sp_d12,
                                      corpus_label(base.with_suffix(".d12"), corpus) + " with SPIN (MACE's default), "
                                      "SMEAR 0.001, FMIXING 80, BROYDEN 0.0001 50 2 and MAXCYCLE 200 in place of DIIS "
                                      "(the semimetal's SCF)")], [],
                               ran="graphene a = 2.4612 A as a SLAB in layer group 80, spin-polarized; Fermi smearing "
                                   "0.001 Ha and Broyden mixing, without which graphene's SCF oscillated")
    req_sp = ["graphene SP wavefunction (fort.9): run SP/graphene_sp.d12 first and keep its fort.9"]
    cells["OPT"] = pending_cell([B.gen(f"{d}/OPT", "graphene_opt.d12", fu["OPT"], how % "opt2d12 --calc-type OPT")], [])
    cells["FREQ"] = {"status": "n/a", "reason": GRAPHENE_FREQ_NA}
    for ct, nm in (("BAND", "band"), ("DOSS", "doss"), ("TRANSPORT", "transport"), ("CHARGE+POTENTIAL", "charge+potential")):
        cells[ct] = pending_cell([B.gen(f"{d}/{ct}", f"graphene_{nm}.d3", fu[ct], how % f"opt2d3 -t {ct}")], req_sp,
                                 ran="from the SP wavefunction")
    entry("slab-2d", "graphene", "Graphene monolayer (compact cell)", "C2", 2, 2,
          "HSEsol-3c / SOLDEF2MSVP, SLAB (layer group 80), spin-polarized, SMEAR 0.001 Ha",
          "Two atoms: every run here takes minutes. A semimetal: Fermi smearing and Broyden mixing in the SP deck "
          "(and the OPT deck written from it) are what let its SCF converge; the BAND, DOSS, TRANSPORT and "
          "CHARGE+POTENTIAL decks read the SP wavefunction. The full-coverage 2D entry is h-BN.", cells)

    d = "3-slab-2d/4LG_AA"
    P = "4LG_2x2_AA_opt_HSESOL3C_optimized"
    cells = {}
    p = cp("OPT", P + ".d12"); q = cp("OPT", P + ".out"); c = cp("OPT", P + ".cif")
    cells["OPT"] = real_cell([B.real(f"{d}/OPT", "4LG_AA_opt.d12", p, lab(p)), B.real(f"{d}/OPT", "4LG_AA_opt.out", q, lab(q)),
                              B.real(f"{d}/OPT", "4LG_AA_opt.cif", c, lab(c))],
                             "four AA-stacked graphene layers in a 2x2 cell; 20 optimization points")
    q = cp("DOSS", P + "_doss.out"); dd3 = cp("DOSS", P + "_doss.d3"); dat = cp("DOSS", P + "_doss.DOSS.DAT"); f25 = cp("DOSS", P + "_doss.f25")
    cells["DOSS"] = real_cell([B.real(f"{d}/DOSS", "4LG_AA_doss.d3", dd3, lab(dd3)), B.real(f"{d}/DOSS", "4LG_AA_doss.out", q, lab(q)),
                               B.real(f"{d}/DOSS", "4LG_AA_doss.DOSS.DAT", dat, lab(dat)), B.real(f"{d}/DOSS", "4LG_AA_doss.f25", f25, lab(f25))])
    entry("slab-2d", "4LG_AA", "Four-layer graphene, 2x2 cell", "C96", 96, 2,
          "HSEsol-3c / SOLDEF2MSVP, SLAB", "A larger real slab: optimization trajectory and density of states.", cells)

    # =============================================================== 2 / dense 3D: diamond + carbon net
    d = "2-dense-3d/diamond"
    D1 = "1_dia_opt_rev1"
    p = cp("OPT", D1 + ".d12"); q = cp("OPT", D1 + ".out"); c = corpus / "CIFs" / (D1 + ".cif")
    cells = {"OPT": real_cell([B.real(f"{d}/OPT", "diamond_opt.d12", p, lab(p)), B.real(f"{d}/OPT", "diamond_opt.out", q, lab(q)),
                               B.real(f"{d}/OPT", "diamond_opt.cif", c, lab(c))])}
    cells.update(chain(d, "diamond", q, p, {}, RAN.get("diamond")))
    entry("dense-3d", "diamond", "Diamond (2-atom primitive cell)", "C2", 2, 3,
          "B3LYP-D3 / pob-TZVP-type carbon basis (external, in the deck), CRYSTAL, spin-polarized default",
          "The suite's full-coverage 3D entry: the group's OPT run, then SP from it and every other calculation from "
          "that SP, all decks written by MACE. The decks embed a published pob-TZVP-type carbon basis.", cells)

    d = "2-dense-3d/C1-RCSR-bcu-f"
    T = "C1-RCSR-bcu-f_optimized_TRANSPORT"
    fl = []
    for suf in (".d3", ".out", ".KAPPA.dat", ".SEEBECK.dat", ".SIGMA.dat", ".SIGMAS.dat", ".TDF.dat"):
        s = cp("TRANSPORT", T + suf)
        fl.append(B.real(f"{d}/TRANSPORT", f"bcu-f_transport{suf}", s, lab(s)))
    entry("dense-3d", "C1-RCSR-bcu-f", "Carbon net bcu-f (RCSR), 8 atoms", "C8", 8, 3, "CRYSTAL BOLTZTRA run",
          "A 3D carbon net from the group's RCSR screening; only its transport run is shipped.",
          {"TRANSPORT": real_cell(fl, "BOLTZTRA: Seebeck, conductivity, electronic thermal conductivity, TDF")})

    # =============================================================== 1 / porous: sodalite framework
    d = "1-porous/SOD"
    W = work / "sod"
    (W / "cif").mkdir(parents=True)
    a = 8.6827
    cif = f"""data_SOD
_chemical_name_common 'sodalite framework (IZA code SOD), pure silica'
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {a}
_cell_angle_alpha 90.00
_cell_angle_beta 90.00
_cell_angle_gamma 90.00
_symmetry_space_group_name_H-M 'I -4 3 m'
_symmetry_Int_Tables_number 217

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Si1 Si 0.2500000000 0.0000000000 0.5000000000 1.0
O1 O 0.1434651800 0.1434651800 0.4504947700 1.0
"""
    (W / "cif" / "SOD.cif").write_text(cif)
    decks = convert_from_cif(W, "sod", ("OPT",))
    cells = {"OPT": pending_cell([B.gen(f"{d}/OPT", "SOD_opt.d12", decks["OPT"], "written by `mace convert --batch` from SOD.cif")], [])}
    opt_out = results / d / "OPT" / "SOD_opt.out" if results is not None else None
    cells.update(chain(d, "SOD", opt_out, decks["OPT"], {}, only=("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL")))
    cells["FREQ"] = pending_cell([], ["the optimized geometry: run OPT first, then write this deck with "
                                      "`mace opt2d12 --calc-type FREQ` from its output"],
                                 made_by="written by `mace opt2d12 --calc-type FREQ` from the OPT output of the run above",
                                 ran="at the optimized geometry")
    B.put(f"{d}/structure/SOD.cif", cif.encode(), "built here: sodalite topology, idealized Si-O 1.610 A, Si-O-Si 145 degrees")
    entry("porous", "SOD", "Sodalite framework, pure silica (idealized)", "Si12O24", 36, 3,
          "HSEsol-3c / SOLDEF2MSVP, CRYSTAL, I-43m",
          "The corpus holds no porous MOF/COF/zeolite output, so every run here was made on the MSU HPCC for this "
          "suite. The start geometry is the "
          "ideal SOD net (all Si-O 1.610 A, tetrahedral), optimized by the OPT run; cages of about 5.5 A diameter. "
          "SP runs at the OPT geometry and the BAND, DOSS, TRANSPORT and CHARGE+POTENTIAL runs read its wavefunction.",
          cells)

    # =============================================================== manifest, ignore list, README
    man = {
        "kind": KIND, "schema": 1, "title": "MACE example suite",
        "calc_types": list(CALC_TYPES),
        "provenance": ("Output files are unmodified copies of CRYSTAL23 runs by the Mendoza group (the group's own data, "
                       "shared for use with MACE), of files in MACE's tests/data, or of CRYSTAL23 runs made for this suite "
                       "on the MSU HPCC from the decks next to them; each file's origin is in `source`. "
                       "Wavefunction (fort.9) and scratch files are not included. Input decks marked "
                       "\"written by mace\" were generated from those outputs by MACE itself. Cube grids are decimated "
                       "by 2 along each axis (by 4 for the polyacetylene grids, 100 x 518 x 404 points in CRYSTAL's run). The diamond decks embed a published pob-TZVP-type carbon basis set."),
        "archetypes": [{"id": aid, "folder": folder, "title": title, "entries": archs.get(aid, [])} for aid, folder, title in ARCHETYPES],
        "files": sorted(B.files, key=lambda f: f["path"]),
    }
    man = upgrade(man)
    bad = ES.problems(man)
    if bad:
        sys.exit("The built manifest breaks the suite's rules:\n  " + "\n  ".join(bad))
    (SUITE / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    (SUITE / ".gitignore").write_text(ignore_text(man))
    (SUITE / "README.md").write_text(readme(man))
    shutil.rmtree(work, ignore_errors=True)
    tot = sum(p.stat().st_size for p in SUITE.rglob("*") if p.is_file())
    print(f"example suite written to {SUITE} ({sum(1 for _ in SUITE.rglob('*') if _.is_file())} files, {tot / 1e6:.2f} MB)")


def readme(man) -> str:
    from mace.examples_suite import STATUS_WORDS
    L = ["# MACE example suite", "",
         "```", "mace examples                 # the table below", "mace examples hydrate         # unpack the compressed files",
         "mace gui --dir examples/suite --open", "```", "",
         "Inputs and CRYSTAL23 outputs for five material archetypes across the calculation types, so the GUI's viewer and "
         "plots can be tried without running anything first. Folders: `<archetype>/<system>/<calculation type>/`.", "",
         "Four entries cover every calculation type, one per dimensionality: diamond (3D), h-BN (2D), polyacetylene (1D) "
         "and EC (0D). Each starts from an OPT run; SP runs at the optimized geometry and every other calculation starts "
         "from that SP (its output for the d12 decks, its wavefunction for the properties runs), with the decks MACE "
         "writes (`mace opt2d12`, `mace opt2d3`). n/a marks only what CRYSTAL23 does not run for that dimensionality, "
         "with the manual page below. The other entries are extra examples.", ""]
    # a system is a row only when it has a cell, a calculation type a column only when a system has one
    shown = [(a, e) for a in man["archetypes"] for e in a["entries"]
             if any(e["cells"].get(ct, {}).get("status", "-") in STATUS_WORDS for ct in man["calc_types"])]
    cts = [ct for ct in man["calc_types"] if any(e["cells"].get(ct, {}).get("status", "-") in STATUS_WORDS
                                                 for _, e in shown)]
    L += ["| Archetype | System | " + " | ".join(cts) + " |", "|---|---|" + "---|" * len(cts)]
    failed, used = [], set()
    for a, e in shown:
        words = [STATUS_WORDS.get(e['cells'].get(ct, {}).get('status', '-'), '-') for ct in cts]
        used |= set(words)
        L.append(f"| {a['title']} | {e['id']} | " + " | ".join(words) + " |")
        failed += [f"- {e['id']} {ct}: {c['note']}" for ct, c in e["cells"].items() if c["status"] == "failed"]
    legend = (("output", "a real CRYSTAL23 output is included"),
              ("failed run", "the run's real output is included, but CRYSTAL stopped before finishing (reason below)"),
              ("deck only", "the input deck is included and its output is added when it has been run (`mace "
                            "examples` lists them; the manifest names what each one needs)"),
              ("n/a", "CRYSTAL does not run it for this system, or gives no usable result (reason below)"),
              ("-", "no example of this system here"))
    L += [""] + [f"- `{w}`: {text}" for w, text in legend if w in used]
    if failed:
        L += ["", "## Failed runs", ""] + failed
    na = {}
    for a in man["archetypes"]:
        for e in a["entries"]:
            for ct in man["calc_types"]:
                c = e["cells"].get(ct, {})
                if c.get("status") == "n/a":
                    na.setdefault(c["reason"], []).append(f"{e['id']} {ct}")
    if na:
        L += ["", "## n/a", ""] + [f"- {', '.join(cells)}: {why}" for why, cells in na.items()]
    L += ["", "## Database", "",
          "`mace examples hydrate` also builds `materials.db` in this folder with MACE's own folder build (the GUI's "
          "Update from Folder, `mace analyze --extract-properties` with `--relative-paths`): every material and "
          "calculation above, their lineage, the outputs' own dates and the arrays the plots are drawn from, so the "
          "GUI's Database document can show a run whose files are not here. It is not committed: it is built on first "
          "use and again when this suite or the installed MACE version changes (`--rebuild-db` builds it again anyway, "
          "`--no-db` skips it). Its paths are relative to this folder, so a copy keeps every file: `mace examples copy "
          "DEST`, then `mace examples hydrate DEST`. A read-only install builds it in the user's data folder "
          "(`~/.local/share/mace/examples/materials.db`). In the GUI, Help › Open Example Database opens it."]
    L += magnetic_readme(man)
    L += section_readme(man)
    L += ["", "## Provenance", "", man["provenance"], "",
          "## Size", "", "Text files over 32 KiB are stored `.xz`-compressed and unpacked in place the first time the GUI lists "
          "this folder or `mace examples hydrate` runs; `MANIFEST.json` carries each file's SHA-256. On a read-only install "
          "use `mace examples copy DEST`. A DOSS run's fort.25 repeats its DOSS.DAT in another format and is left out "
          "(4LG_AA's DOSS keeps one).", "",
          "Rebuild with `python examples/gui/build_examples.py --suite --corpus /path/to/test --results /path/to/runs`: "
          "the runs folder holds the finished runs (`<archetype>/<system>/<calculation type>/`), and every deck the build "
          "writes must be the one that ran."]
    return "\n".join(L) + "\n"


def section_readme(man) -> list:
    """The README part of each section that holds a cell or a recipe (none while the sections are empty)."""
    from mace.examples_suite import STATUS_WORDS
    L = []
    for name, sec in ES.view(man)["sections"].items():
        if sec["kind"] == ES.CODE_SECTION:
            rows = ES.matrix(man, name)
            if not any(s != "-" for r in rows for s in r[2:]):
                continue
            labels = [k if var is None else f"{k} ({var})" for k, var in ES.columns(man, name)]
            title = {a["id"]: a["title"] for a in man["archetypes"]}
            # a system is a row only when it has a cell, a calculation type a column only when a system has one
            rows = [r for r in rows if any(s != "-" for s in r[2:])]
            keep = [i for i in range(len(labels)) if any(r[2 + i] != "-" for r in rows)]
            L += ["", f"## {sec['title']}", "",
                  f"{sec['title']} examples, separate from the CRYSTAL ones above. Folders: "
                  f"`{sec['folder']}/<archetype>/<system>/<calculation type>/`, a variant in `<calculation type>-<variant>/`.", "",
                  "| Archetype | System | " + " | ".join(labels[i] for i in keep) + " |", "|---|---|" + "---|" * len(keep)]
            L += [f"| {title[r[0]]} | {r[1]} | " + " | ".join(STATUS_WORDS.get(r[2 + i], "-") for i in keep) + " |"
                  for r in rows]
            cells = ES.code_cells(man, name)
            hand = [f"{r['entry']} {r['kind']}" for r in cells if r["cell"].get("origin") == "hand-written"]
            if any(r["cell"].get("status") in (ES.REAL, ES.FAILED) for r in cells):
                # E-9: a cell whose note names a SLURM job ran through `mace submit --track`
                made = ("`mace run --track` or `mace submit --track` (each cell's note gives its MPI ranks and run time, its files' source the kind of machine)"
                        if any("SLURM job" in (r["cell"].get("note") or "") for r in cells) else "`mace run --track`")
                L += ["", f"Each output is a real {sec['title']} run made by {made} from the input beside "
                          f"it. MACE wrote the inputs with `mace convert --code {name} --batch` from the archetype's "
                          "own structure (the manifest's `input` gives the structure and the flags)"
                      + (f"; written by hand: {', '.join(hand)}" if hand else "") + ". Each cell's `record` names "
                      "its " + ("pseudopotentials and their checksums" if any(
                          "pseudo_family" in (r["cell"].get("record") or {}) for r in cells) else "force field")
                      + " and the code version. "
                      + (f"In a run's output and sidecar the absolute folders it ran in read `{SCRATCH_MARK}` (each "
                         "such file's manifest note says so); nothing else is changed. "
                         if any(SCRATCH_MARK in f.get("note", "") for f in man["files"]
                                if f["path"].startswith(sec["folder"] + "/")) else "")
                      + "Rebuild with `python examples/gui/build_suite.py --sections /path/to/runs`."]
            below = [f"- {r['entry']} {r['kind'] if r['variant'] is None else r['kind'] + ' (' + r['variant'] + ')'}: "
                     f"{r['cell']['below_default']}" for r in cells if r["cell"].get("below_default")]
            if below:
                L += ["", "Below MACE's default method:", ""] + below
            failed, na = [], {}
            for r in ES.code_cells(man, name):
                c, lab = r["cell"], r["kind"] if r["variant"] is None else f"{r['kind']} ({r['variant']})"
                if c.get("status") == ES.FAILED:
                    failed.append(f"- {r['entry']} {lab}: {c['note']}")
                if c.get("status") == ES.NA:
                    na.setdefault(c["reason"], []).append(f"{r['entry']} {lab}")
            if failed:
                L += ["", "Failed runs:", ""] + failed
            if na:
                L += ["", "n/a:", ""] + [f"- {', '.join(cells)}: {why}" for why, cells in na.items()]
        elif sec["kind"] == ES.RECIPE_SECTION:
            recs = [r for r in ES.recipes(man) if r["section"] == name]
            if recs:
                fams = {f["id"]: f.get("title", f["id"]) for f in sec.get("families", [])}
                stored = {f["path"] for f in man["files"] if f.get("stored")}
                L += ["", f"## {sec['title']}", "", f"Folders: `{sec['folder']}/<family>/<recipe>/`.", "",
                      "| Family | Recipe | What it builds | Periodicity | Kinds | Needs |", "|---|---|---|---|---|---|"]
                for r in recs:
                    x = r["record"]
                    dim = "report" if x.get("dimensionality") is None else f"{x['dimensionality']}D"
                    needs = list(x.get("needs", [])) + (["the network"] if x.get("network") else []) \
                        + (["hydrate first"] if stored & set(x.get("files", [])) else [])
                    L.append(f"| {fams.get(r['family'], r['family'])} | `{r['family']}/{r['recipe']}` | "
                             f"{x.get('title', '')} | {dim} | {', '.join(f'`{k}`' for k in x.get('kinds', []))} | "
                             f"{', '.join(needs) or '-'} |")
                by_note: dict = {}
                for r in recs:
                    for note in r["record"].get("notes", ()):
                        by_note.setdefault(note, []).append(f"`{r['family']}/{r['recipe']}`")
                if by_note:
                    L += ["", "Not working yet, and what to do instead:", ""]
                    L += [f"- {', '.join(names)}: {note}." for note, names in by_note.items()]
                L += ["", "Rebuild any of them: `mace build rebuild <file> --root <its folder>` (a report: "
                          "`mace build rebuild X.build.json --compare X.json --root <its folder>`); open a file in the "
                          "GUI and its Build tab shows the record.", "",
                      "Every file is written by `mace build run` (examples/gui/build_recipes.py) from MACE's own "
                      "inputs or the numbers in the recipe's commands"
                      + "".join(", or from the third-party data named here: " + "; ".join(provs) for provs in [[
                          f"`{r['family']}/{r['recipe']}`: {r['record']['provenance']}" for r in recs
                          if r["record"].get("provenance")]] if provs) + "."]
    return L


# ----------------------------------------------------------------- the code sections' cells (--sections)
# A finished run of a section cell sits in RESULTS/<section folder>/<archetype folder>/<entry>/<kind>/ (a variant
# in <kind>-<variant slug>/, or <kind>/<variant slug>/ as RESULTS trees before FIX-P456m have it; the suite's folder
# is always <kind>-<variant slug>/, within the GUI listing's depth), as a code section's cell does in the suite, with
# the run folder's files as MACE left
# them after `mace run --track` and a cell.json: {"origin": "mace" or "hand-written", "input": {"source": the
# archetype structure the input was written from, "file": the name it was given, "args": the `mace convert --code
# <code> --batch` flags} (a "mace" cell), "ran": what to say of the run, "pending": where the run is when it has not
# ended (the cell ships its input, "deck only"), "below_default": why a cell runs below MACE's default method
# (the README says it too), and for a system with no archetype cells
# "entry": its title, formula, atoms, dimensionality, method and notes (the entry is added to its archetype)}.
# --sections rebuilds every cell of the code sections from RESULTS and leaves the archetype cells, their files and
# the Builder recipes as they are.
CELL_RECORD = "cell.json"
SECTION_BACKENDS = {"qe": QEBackend, "lammps": LammpsBackend}
# what a run folder holds that is not shipped: MACE's databases, hidden markers and scratch, wavefunctions, job
# scripts and job logs (the archetype cells' rule)
SECTION_SKIP = re.compile(r"^(\.|fort\.)|^(materials|structures)\.db|\.(f9|sh|o)$", re.I)
SCRATCH_MARK = "<scratch>"
REDACT_NOTE = f"the folders the run was made in read {SCRATCH_MARK}"
LAMMPS_FF_VERSION = "UFF (Rappé et al. 1992) with the UFF4MOF additions (Addicoat et al. 2014, Coupry et al. 2016)"


# What a cell.json says of its run never names the host it ran on (a public example): a note gives the ranks and
# the time, a source the kind of machine. A development node's name (dev-<family><n>) or one of MSU HPCC's host
# names (mace/submission/site.py MSU_HOST_RE) in these fields stops --sections with the cell named.
HOST_FIELDS = ("ran", "pending", "source", "sources")
DEV_HOST = re.compile(r"dev-[a-z]+[0-9]+", re.I)


def _named_hosts(info: dict) -> list:
    """(field, host) for each host name in ``info``'s run texts (HOST_FIELDS; ``sources`` per file name)."""
    texts = []
    for k in HOST_FIELDS:
        v = info.get(k)
        if isinstance(v, dict):
            texts += [(f"{k}[{f}]", t) for f, t in sorted(v.items())]
        elif v:
            texts.append((k, v))
    return [(k, w) for k, t in texts for w in re.findall(r"[A-Za-z0-9-]+", str(t))
            if DEV_HOST.fullmatch(w) or MSU_HOST_RE.match(w)]


def _redacted(data: bytes, redact) -> tuple:
    """``data`` with each absolute run-folder prefix in ``redact`` read as SCRATCH_MARK (a text file only), and
    whether one was found: a run's output and sidecar name the folders it ran in."""
    if b"\0" in data[:4096]:
        return data, False
    hit = False
    for prefix in sorted(redact, key=len, reverse=True):
        p = prefix.rstrip("/").encode()
        if p and p in data:
            data, hit = data.replace(p, SCRATCH_MARK.encode()), True
    return data, hit


def _cell_record(name: str, rd: Path, out: Path) -> dict:
    """The cell's ``record``: QE's pseudopotential family, version and checksums (its .pseudo.sha256, which the
    sidecar names), LAMMPS's force field; the code version from the output."""
    sidecar = next(iter(sorted(rd.glob("*.mace.json"))), None)
    side = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar else {}
    version = SECTION_BACKENDS[name]().detect_version(out.read_text(errors="replace")) if out else None
    if name == "qe":
        sums = {}
        for line in next(iter(sorted(rd.glob("*.pseudo.sha256")))).read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, upf = line.split()
                sums[upf] = digest
        pseudo = side.get("run", {}).get("pseudo") or {}
        return {"pseudo_family": pseudo.get("family"), "label": pseudo.get("label"), "version": pseudo.get("version"),
                "checksums": sums, "code_version": version}
    method = json.loads(side.get("run", {}).get("method_json") or "{}")
    return {"force_field": method.get("name"), "version": LAMMPS_FF_VERSION, "code_version": version}


class _Staged(Builder):
    """A Builder whose files go to ``root`` (a staging folder), as Builder.put lays them out in the suite."""

    def __init__(self, root: Path):
        super().__init__(Path(), Path())
        self.root = root

    def put(self, rel: str, data: bytes, source: str, note: str = "") -> str:
        rec = {"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "source": source}
        if note:
            rec["note"] = note
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        if len(data) > COMPRESS_OVER:
            blob = lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
            (self.root / (rel + ".xz")).write_bytes(blob)
            rec["stored"] = rel + ".xz"
            rec["stored_bytes"] = len(blob)
        else:
            (self.root / rel).write_bytes(data)
        self.files.append(rec)
        return rel


def build_sections(results: Path, redact=()) -> None:
    """--sections RESULTS: the code sections' cells from RESULTS (see CELL_RECORD), the rest of the committed
    manifest kept; then the manifest, the ignore list and the README are written again."""
    path = SUITE / ES.MANIFEST
    man = ES.view(json.loads(path.read_text(encoding="utf-8")))
    secs = {n: s for n, s in man["sections"].items() if s.get("kind") == ES.CODE_SECTION and n in SECTION_BACKENDS}
    under = tuple(s["folder"] + "/" for s in secs.values())
    # the magnetic-order studies under a section folder are not cells: kept as they are (--magnetic writes them)
    studies = tuple(s["folder"] + "/" for s in ES.magnetic_studies(man) if s["folder"].startswith(under))
    keep = [f for f in man["files"] if not f["path"].startswith(under) or f["path"].startswith(studies)]
    for sec in secs.values():                   # a run text that names its host stops the build: nothing is written
        for cj in sorted((results / sec["folder"]).rglob(CELL_RECORD)):
            named = _named_hosts(json.loads(cj.read_text(encoding="utf-8")))
            if named:
                sys.exit(f"{cj.parent.relative_to(results).as_posix()}: its {CELL_RECORD} names the host the run ran "
                         "on (" + ", ".join(f"{k}: {h}" for k, h in named) + "); a note gives the ranks and the time "
                         "(\"4 MPI ranks, 6 s\"), a source the kind of machine (\"on an MSU HPCC development node\"). "
                         "Nothing was written.")
    stage = Path(tempfile.mkdtemp(prefix="suite_sections_", dir=SUITE.parent))
    B = _Staged(stage)
    archs = {a["folder"]: a for a in man["archetypes"]}
    for a in archs.values():                    # an entry of section cells only is rebuilt from its cells' records
        a["entries"] = [e for e in a["entries"] if e.get("cells") or set(e.get("codes", {})) - set(secs)
                        or e.get("magnetic") or any("magnetic" in b for b in e.get("codes", {}).values())]
    entries = {(a["folder"], e["id"]): e for a in man["archetypes"] for e in a["entries"]}
    for e in entries.values():                  # a section's cells are rebuilt; its magnetic-order study is kept
        e["codes"] = {k: (b if k not in secs else {"cells": {}, "magnetic": b["magnetic"]})
                      for k, b in e["codes"].items() if k not in secs or "magnetic" in b}
    try:
        for name, sec in secs.items():
            slug = {(k, ES.variant_slug(v)): v for k, vs in sec.get("variants", {}).items() for v in vs}
            for cj in sorted((results / sec["folder"]).rglob(CELL_RECORD)):
                rd = cj.parent
                parts = rd.relative_to(results / sec["folder"]).parts
                info = json.loads(cj.read_text(encoding="utf-8"))
                new = info.get("entry")             # a system of this section only: its entry, without CRYSTAL cells
                if len(parts) in (3, 4) and parts[0] in archs and (parts[0], parts[1]) not in entries and new:
                    ent = {"id": parts[1], **{k: new[k] for k in ("title", "formula", "atoms", "dimensionality",
                                                                  "method", "notes")}, "cells": {}, "codes": {}}
                    archs[parts[0]]["entries"].append(ent)
                    entries[(parts[0], parts[1])] = ent
                if len(parts) not in (3, 4) or (parts[0], parts[1]) not in entries:
                    sys.exit(f"{rd}: not <archetype folder>/<entry>/<kind>[/<variant>] of an archetype entry")
                kind, variant = parts[2], (slug.get((parts[2], parts[3])) if len(parts) == 4 else None)
                if len(parts) == 4 and variant is None:
                    sys.exit(f"{rd}: {parts[3]} is not a {kind} variant of section {name}")
                joined = {f"{k}-{s}": (k, v) for (k, s), v in slug.items()}
                if len(parts) == 3 and parts[2] in joined:         # <kind>-<variant slug>, the suite's own form
                    kind, variant = joined[parts[2]]
                # the suite's folder of the cell: ES.code_cells' rule (a variant in <kind>-<variant slug>/)
                cell_dir = parts[:2] + ((kind if variant is None else f"{kind}-{ES.variant_slug(variant)}"),)
                rel = "/".join((sec["folder"],) + cell_dir)
                outs = sorted(f for f in rd.iterdir() if f.is_file() and f.suffix in sec["outputs"])
                if len(outs) != (0 if info.get("pending") else 1):
                    sys.exit(f"{rd}: one output ({', '.join(sec['outputs'])}) expected, found {len(outs)}")
                fl = []
                for f in sorted(rd.iterdir(), key=lambda p: p.name):
                    if not f.is_file() or f.name == CELL_RECORD or SECTION_SKIP.search(f.name):
                        continue
                    data, hit = _redacted(f.read_bytes(), redact)
                    fl.append(B.put(f"{rel}/{f.name}", data, info.get("sources", {}).get(f.name, info["source"]),
                                    REDACT_NOTE if hit else ""))
                if info.get("pending"):             # the input only: its run has not ended yet (the note says where)
                    cell = {"status": ES.PENDING, "decks": fl, "requires": [], "origin": info["origin"]}
                    note = info["pending"]
                else:
                    status, why = SECTION_BACKENDS[name]().classify(outs[0])
                    cell = {"status": ES.REAL if status == "completed" else ES.FAILED, "files": fl,
                            "origin": info["origin"]}
                    note = "; ".join(x for x in (info.get("ran"), None if status == "completed" else
                                                 f"{SECTION_BACKENDS[name]().label} run {status}: {why}") if x)
                if note:
                    cell["note"] = note
                if info.get("input"):
                    cell["input"] = info["input"]
                if info.get("below_default"):
                    cell["below_default"] = info["below_default"]
                cell["record"] = _cell_record(name, rd, outs[0] if outs else None)
                block = entries[(parts[0], parts[1])]["codes"].setdefault(name, {"cells": {}})["cells"]
                if variant is None:
                    block[kind] = cell
                else:
                    block.setdefault(kind, {"variants": {}})["variants"][variant] = cell
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    man["files"] = sorted(keep + B.files, key=lambda f: f["path"])
    bad = ES.problems(man)
    if bad:
        shutil.rmtree(stage)
        sys.exit("The manifest with these section cells breaks the suite's rules; nothing was written:\n  "
                 + "\n  ".join(bad))
    for f in man["files"]:                      # the studies' files go along with the new cells
        if f["path"].startswith(studies):
            name = f.get("stored") or f["path"]
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SUITE / name, stage / name)
    for sec in secs.values():                   # the checked cells replace the old ones
        shutil.rmtree(SUITE / sec["folder"], ignore_errors=True)
        if (stage / sec["folder"]).is_dir():
            shutil.move(str(stage / sec["folder"]), str(SUITE / sec["folder"]))
    shutil.rmtree(stage)
    path.write_text(json.dumps(man, indent=1) + "\n")
    (SUITE / ".gitignore").write_text(ignore_text(man))
    (SUITE / "README.md").write_text(readme(man))
    added = [f for f in man["files"] if f["path"].startswith(under)]
    stored = sum(f.get("stored_bytes", f["bytes"]) for f in added)
    print(f"section cells written to {SUITE}: {len(added)} files, {stored / 1e6:.2f} MB stored")


# The entries --cells adds to: (archetype folder, entry, stem); the full-coverage entries of the four dimensionalities
PROPERTY_CELL_ENTRIES = (("2-dense-3d", "diamond"), ("3-slab-2d", "hBN"), ("4-polymer-1d", "polyacetylene"),
                         ("5-molecule-0d", "EC"))
PROPERTY_CELL_NA = {"EC": MOLECULE_NA}
# the 1.1.7 properties types with a cell of their own in the four entries (their runs in RESULTS/<entry>/<type>/)
PROPERTY_CELL_TYPES = ("COOP", "XFAC")


def _suite_text(rel: str, man: dict) -> bytes:
    """A committed suite file's bytes (unpacked when it is stored compressed)."""
    rec = next(f for f in man["files"] if f["path"] == rel)
    data = (SUITE / (rec.get("stored") or rel)).read_bytes()
    return lzma.decompress(data) if rec.get("stored") else data


def _adopt_run(B, rel: str, rd: Path, ct: str, decks, made_by: str, only=None, redact=()):
    """The files of the finished run(s) in ``rd`` as records under ``rel`` (adopt_results' rules: no wavefunction,
    job script or scratch file; a deck must be the one written here; cubes thinned; a PATO run's SPIN cube left
    out; the run folders in ``redact`` read as build_sections reads them), and the reasons a run did not end
    normally. ``only``: the file-name prefix of the run to adopt."""
    fl, reasons = list(decks), []
    for f in sorted(rd.iterdir()):
        if not f.is_file() or f.name.startswith((".", "fort.")) or f.suffix.lower() in (".f9", ".sh", ".o", ".log"):
            continue
        if only and not f.name.startswith(only):
            continue
        if f.name.endswith("_charge_pato_SPIN.CUBE"):
            continue
        if f"{rel}/{f.name}" in fl:
            if (B.root / rel / f.name).read_bytes() != f.read_bytes():
                raise RuntimeError(f"{f} differs from the deck this build wrote ({rel}/{f.name})")
            continue
        if f.suffix.lower() == ".out":
            why = run_outcome(f.read_text(errors="replace"), ct)
            if why:
                reasons.append(why)
        cube = f.suffix.upper() == ".CUBE"
        if cube and cube_problem(f.read_text(errors="replace")):
            reasons.append(cube_problem(f.read_text(errors="replace")))
            continue
        step = cube_step(f.read_text(errors="replace")) if cube else 0
        label = made_by if f.suffix.lower() == ".d3" else f"CRYSTAL23 run on the MSU HPCC from the deck(s) above ({f.name})"
        data, hit = _redacted(f.read_bytes(), redact)
        if cube:
            data = decimate_cube(data.decode("utf-8", "replace"), step).encode()
        notes = (cube_note(f.read_text(errors="replace")) if cube else "", REDACT_NOTE if hit else "")
        fl.append(B.put(f"{rel}/{f.name}", data, label, "; ".join(x for x in notes if x)))
    return fl, reasons


def add_property_cells(results: Path, redact=()) -> None:
    """--cells RESULTS: the COOP and XFAC cells and the PATO and POTM files of the CHARGE+POTENTIAL cell of the four
    full-coverage entries, from the finished runs in RESULTS/<archetype folder>/<entry>/<type>/ and .../CHARGE+POTENTIAL/
    (a type with no run folder there keeps its committed cell, as do the PATO files without a PATO run)
    (<stem>_charge_pato.*), the rest of the committed manifest kept. Every deck is written here by ``mace opt2d3``
    from the suite's own SP output (follow_ups, as a full build writes it) and must equal the deck that was run;
    a type CRYSTAL23 does not run for the entry is an n/a cell with the manual's page. Then the manifest, the
    ignore list and the README are written again."""
    path = SUITE / ES.MANIFEST
    man = ES.view(json.loads(path.read_text(encoding="utf-8")))
    man["calc_types"] = list(CALC_TYPES)
    entries = {(a["folder"], e["id"]): e for a in man["archetypes"] for e in a["entries"]}
    stage = Path(tempfile.mkdtemp(prefix="suite_cells_", dir=SUITE.parent))
    work = Path(tempfile.mkdtemp(prefix="suite_cells_work_"))
    B = _Staged(stage)
    replaced = set()
    try:
        for folder, stem in PROPERTY_CELL_ENTRIES:
            e, d = entries[(folder, stem)], f"{folder}/{stem}"
            na = PROPERTY_CELL_NA.get(stem, {})
            src = work / stem / "sp"
            src.mkdir(parents=True)
            for name in (f"{stem}_sp.out", f"{stem}_sp.d12"):
                (src / name).write_bytes(_suite_text(f"{d}/SP/{name}", man))
            types = [ct for ct in PROPERTY_CELL_TYPES + ("CHARGE+POTENTIAL",) if ct not in na] + [POTM]
            fu = follow_ups(work / stem / "follow", src / f"{stem}_sp.out", src / f"{stem}_sp.d12", stem, (), types)
            # the cells of their own: COOP, XFAC
            for ct in PROPERTY_CELL_TYPES:
                if ct in na:
                    e["cells"][ct] = {"status": "n/a", "reason": na[ct]}
                    continue
                rel, rd = f"{d}/{ct}", results / d / ct
                if not rd.is_dir() and ct in e["cells"]:
                    continue                    # no new run of this type: its committed cell stays
                name = f"{stem}_{DECK_NAME[ct]}.d3"
                deck = B.gen(rel, name, fu[ct], f"written by {MADE_BY[ct]} from the SP output")
                fl, reasons = _adopt_run(B, rel, rd, ct, [deck], f"written by {MADE_BY[ct]} from the SP output",
                                         redact=redact)
                if not any(f.endswith(".out") for f in fl):
                    raise RuntimeError(f"no finished {ct} run in {rd}")
                note = "; ".join(x for x in ("run on the MSU HPCC for this suite", RAN.get(stem, {}).get(ct)) if x)
                e["cells"][ct] = ({"status": "failed", "files": fl, "note": "; ".join(reasons) + " (run on the MSU "
                                   "HPCC for this suite)"} if reasons else {"status": "real", "files": fl, "note": note})
                replaced.add(rel + "/")
            # the PATO files of the CHARGE+POTENTIAL cell
            cell = e["cells"]["CHARGE+POTENTIAL"]
            rel, rd = f"{d}/CHARGE+POTENTIAL", results / d / "CHARGE+POTENTIAL"
            if _suite_text(f"{rel}/{stem}_charge+potential.d3", man) != fu["CHARGE+POTENTIAL"].read_bytes():
                raise RuntimeError(f"{stem}: opt2d3 with the Density question no longer writes the suite's "
                                   f"CHARGE+POTENTIAL deck")
            pato_new = (rd / f"{stem}_charge_pato.out").is_file()
            fl = []
            if pato_new:
                deck = B.gen(rel, f"{stem}_charge_pato.d3", fu[PATO], f"written by {PATO_MADE_BY} from the SP output")
                fl, reasons = _adopt_run(B, rel, rd, "CHARGE+POTENTIAL", [deck], "", only=f"{stem}_charge_pato",
                                         redact=redact)
                if reasons or not any(f.endswith(".out") for f in fl):
                    raise RuntimeError(f"{stem}: the PATO run in {rd} did not end normally: {reasons}")
            old = [f for f in cell["files"] if (not pato_new or "_charge_pato" not in f) and f"{stem}_potential." not in f]
            # the 2D potential map (POTM): its deck, output and fort.25, beside the cell's grids
            pdeck = B.gen(rel, f"{stem}_potential.d3", fu[POTM], f"written by {POTM_MADE_BY} from the SP output")
            pfl, preasons = _adopt_run(B, rel, rd, "CHARGE+POTENTIAL", [pdeck], "", only=f"{stem}_potential.",
                                       redact=redact)
            if preasons or not any(f.endswith(".out") for f in pfl):
                raise RuntimeError(f"{stem}: the POTM run in {rd} did not end normally: {preasons}")
            cell["files"] = old + fl + pfl
            for said in (PATO_NOTE.format(stem=stem), POTM_NOTE.format(stem=stem, plane="; ".join(POTM_PLANES[stem]))):
                if said not in cell.get("note", ""):
                    cell["note"] = "; ".join(x for x in (cell.get("note"), said) if x)
            if pato_new:
                replaced.add(f"{rel}/{stem}_charge_pato")
            replaced.add(f"{rel}/{stem}_potential.")
        keep = [f for f in man["files"] if not f["path"].startswith(tuple(replaced))]
        man["files"] = sorted(keep + B.files, key=lambda f: f["path"])
        bad = ES.problems(man)
        if bad:
            sys.exit("The manifest with these cells breaks the suite's rules; nothing was written:\n  " + "\n  ".join(bad))
        for rec in B.files:
            name = rec.get("stored") or rec["path"]
            (SUITE / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage / name, SUITE / name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
    path.write_text(json.dumps(man, indent=1) + "\n")
    (SUITE / ".gitignore").write_text(ignore_text(man))
    (SUITE / "README.md").write_text(readme(man))
    stored = sum(f.get("stored_bytes", f["bytes"]) for f in B.files)
    print(f"property cells written to {SUITE}: {len(B.files)} files, {stored / 1e6:.2f} MB stored")


# ------------------------------------------------------------------ spontaneous polarization (SPOLBP) cells
# Each periodic full-coverage entry's SPOLBP cell is a displacement example, not a ferroelectric: the reference is the
# suite SP's structure and the polar structure a copy with atom 1 moved 0.02 A along the first lattice vector, both
# written as P1 CIFs here (the same cell by construction, CRYSTAL23 manual p. 361, comment 2) and turned into SP decks
# by `mace convert` with the suite's settings; then `mace opt2d3 -t SPOLBP --reference` writes the three decks.
SPOLBP_SHIFT = 0.02          # Angstrom
SPOLBP_BOX = {"hBN": 20.0, "polyacetylene": 10.0, "EC": 100.0}
SPOLBP_EXTRA = {"diamond": {}, "hBN": {"dimensionality": "SLAB", "layer_group": 1},
                "polyacetylene": {"dimensionality": "POLYMER", "rod_group": 1}, "EC": {"dimensionality": "MOLECULE"}}
SPOLBP_MADE_BY = "`mace opt2d3 -t SPOLBP --reference <reference>_sp.out`, every other answer Enter"
SPOLBP_NOTE = ("a displacement example, not a ferroelectric: {stem}_ref (the SP's structure) and {stem}_disp (atom 1 "
               "moved 0.02 Å along the first lattice vector), both in P1, SP runs written by mace convert with the "
               "suite's settings; then NEWK + POLARI on each and SPOLBP: P = ({p}) C/m² ({extra})")
SPOLBP_EXTRA_NOTE = {
    "diamond": "zero: diamond's Born effective charges vanish by symmetry",
    "hBN": "along the displacement; for a slab CRYSTAL's cell volume is the area times 1 bohr",
    "polyacetylene": "along the chain; for a polymer CRYSTAL's cell volume is the length times 1 bohr²; its quanta "
                     "along the non-periodic axes print as asterisks",
    "EC": "for a molecule CRYSTAL's cell volume is 1 bohr³ and no quantum is printed: P times 1 bohr³ is the change of "
          "the dipole moment, opposite in sign to the difference of the two SCFs' printed dipole moments",
}
# KNbO3, the manual's ferroelectric (p. 362): Deck 1 (P4/mmm, lambda = 0) and Deck 2 as its comments name the atoms
# (P4mm: K -0.023, O I -0.040, both O II -0.042 along z), the comments' structure, as CRYSTAL23 itself (TESTGEOM on
# HPCC) moves atom 2 = O I by Deck 2's -0.042 when Deck 2 is read as written
KNBO3_DECKS = {
    "KNbO3_l0": ("P 4/m m m", 123, [("K1", "K", 0.5, 0.5, 0.5), ("O1", "O", 0.0, 0.0, 0.5), ("O2", "O", 0.5, 0.0, 0.0),
                                   ("Nb1", "Nb", 0.0, 0.0, 0.0)]),
    "KNbO3_l1": ("P 4 m m", 99, [("K1", "K", 0.5, 0.5, 0.477), ("O1", "O", 0.0, 0.0, 0.460),
                                 ("O2", "O", 0.5, 0.0, -0.042), ("Nb1", "Nb", 0.0, 0.0, 0.0)]),
}


def spolbp_pair_cifs(sp_out: Path, stem: str) -> dict:
    """{"<stem>_ref": cif text, "<stem>_disp": cif text}: the SP output's structure in P1 and the copy with atom 1
    moved SPOLBP_SHIFT along the first lattice vector (a box for the non-periodic axes, as hbn_cif and
    polyacetylene_cif lay them out)."""
    import io
    import numpy as np
    from ase import Atoms
    from ase.io import write
    from mace.analysis.structure import load
    s = load(sp_out)
    cell, cart = s.cell.copy(), s.cart.copy()
    dim = sum(s.pbc)
    for ax in range(dim, 3):
        cell[ax] = 0.0
        cell[ax, ax] = SPOLBP_BOX[stem]
    frac = np.linalg.solve(cell.T, cart.T).T
    if dim == 2:
        frac[:, 2] = cart[:, 2] / SPOLBP_BOX[stem]
    out = {}
    for name, move in ((f"{stem}_ref", False), (f"{stem}_disp", True)):
        f = frac.copy()
        if move:
            a1 = cell[0]
            f[0] += np.linalg.solve(cell.T, SPOLBP_SHIFT * a1 / np.linalg.norm(a1))
        buf = io.BytesIO()
        write(buf, Atoms(numbers=s.numbers, cell=cell, scaled_positions=f % 1.0 if dim == 3 else f, pbc=True),
              format="cif")
        out[name] = buf.getvalue().decode()
    return out


def knbo3_cif(name: str) -> str:
    """The manual's KNbO3 structure ``name`` (KNBO3_DECKS) as a CIF: a 3.997, c 4.063 Angstrom (p. 362)."""
    hm, num, sites = KNBO3_DECKS[name]
    ops = {123: ["x,y,z", "-x,-y,z", "-y,x,z", "y,-x,z", "-x,y,-z", "x,-y,-z", "y,x,-z", "-y,-x,-z", "-x,-y,-z",
                 "x,y,-z", "y,-x,-z", "-y,x,-z", "x,-y,z", "-x,y,z", "-y,-x,z", "y,x,z"],
           99: ["x,y,z", "-x,-y,z", "-y,x,z", "y,-x,z", "x,-y,z", "-x,y,z", "-y,-x,z", "y,x,z"]}[num]
    lines = ["data_KNbO3", "_cell_length_a 3.997", "_cell_length_b 3.997", "_cell_length_c 4.063",
             "_cell_angle_alpha 90", "_cell_angle_beta 90", "_cell_angle_gamma 90",
             f"_symmetry_space_group_name_H-M '{hm}'", f"_symmetry_Int_Tables_number {num}", "loop_",
             "_symmetry_equiv_pos_as_xyz", *ops, "loop_", "_atom_site_label", "_atom_site_type_symbol",
             "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"]
    lines += [f"{lab} {el} {x} {y} {z}" for lab, el, x, y, z in sites]
    return "\n".join(lines) + "\n"


def _spolbp_decks(work: Path, structure: Path, reference: Path) -> dict:
    """{deck name: Path}: the three decks `mace opt2d3 -t SPOLBP --reference` writes for the pair (stand-in .f9)."""
    work.mkdir(parents=True, exist_ok=True)
    for p in (structure, reference):
        shutil.copy2(p, work / p.name)
        if p.with_suffix(".d12").is_file():
            shutil.copy2(p.with_suffix(".d12"), work / p.with_suffix(".d12").name)
        (work / f"{p.stem}.f9").write_text("stand-in wavefunction")
    r = run_mace(["opt2d3", "-i", structure.name, "-t", "SPOLBP", "--reference", reference.name, "--non-interactive"],
                 work)
    found = {p.name: p for p in work.glob("*_spolbp*.d3")}
    if len(found) != 3:
        raise RuntimeError(f"opt2d3 SPOLBP wrote {sorted(found)} for {structure.name}:\n{r.stdout[-800:]}\n"
                           f"{r.stderr[-800:]}")
    return found


def _spolbp_cell(B, rel: str, rd: Path, work: Path, pair: dict, sp_extra: dict, stem: str, redact=()) -> tuple:
    """The SPOLBP cell's files under ``rel``: the pair's CIFs, the SP decks (mace convert) and the three decks
    (opt2d3) written here and equal to the ones that ran in ``rd``, with the runs' outputs. (files, reasons)."""
    decks = []
    for name, cif in pair.items():
        decks.append(B.put(f"{rel}/{name}.cif", cif.encode(), "built here: " + (
            "the SP output's structure in P1" if name.endswith(("_ref", "_l0")) else
            "the SP output's structure in P1 with atom 1 moved 0.02 Å along the first lattice vector")
            if stem != "KNbO3" else "built here from the CRYSTAL23 manual's KNbO3 decks (p. 362)"))
        W = work / name
        (W / "cif").mkdir(parents=True)
        (W / "cif" / f"{name.split('_')[0] if stem == 'KNbO3' else name}.cif").write_text(cif)
        made = convert_from_cif(W, name.split("_")[0] if stem == "KNbO3" else name, ("SP",), sp_extra)["SP"]
        decks.append(B.gen(rel, f"{name}_sp.d12", made, "written by `mace convert --batch` from the CIF beside it "
                           "with the suite's settings" + (", P1" if stem != "KNbO3" else "")))
    names = list(pair)
    ref, pol = (names[0], names[1])
    got = _spolbp_decks(work / "opt2d3", rd / f"{pol}_sp.out", rd / f"{ref}_sp.out")
    for n in sorted(got):
        decks.append(B.gen(rel, n, got[n], f"written by {SPOLBP_MADE_BY} from the two SP outputs"))
    return _adopt_run(B, rel, rd, "SPOLBP", decks, f"written by {SPOLBP_MADE_BY}", redact=redact)


def add_spolbp_cells(results: Path, redact=()) -> None:
    """--spolbp RESULTS: the SPOLBP cell of the four full-coverage entries and the KNbO3 entry (its SP and SPOLBP
    cells), from the finished runs in RESULTS/<archetype folder>/<entry>/SPOLBP/ (each pair's two SP runs and the
    three properties runs), the rest of the committed manifest kept; then the manifest, the ignore list and the README
    are written again."""
    from mace.codes.crystal.properties.spolbp import read_spolbp
    path = SUITE / ES.MANIFEST
    man = ES.view(json.loads(path.read_text(encoding="utf-8")))
    man["calc_types"] = list(CALC_TYPES)
    entries = {(a["folder"], e["id"]): e for a in man["archetypes"] for e in a["entries"]}
    stage = Path(tempfile.mkdtemp(prefix="suite_spolbp_", dir=SUITE.parent))
    work = Path(tempfile.mkdtemp(prefix="suite_spolbp_work_"))
    B = _Staged(stage)
    replaced = set()
    try:
        for folder, stem in PROPERTY_CELL_ENTRIES:
            e, d = entries[(folder, stem)], f"{folder}/{stem}"
            rel, rd = f"{d}/SPOLBP", results / d / "SPOLBP"
            na = PROPERTY_CELL_NA.get(stem, {})
            if "SPOLBP" in na:
                e["cells"]["SPOLBP"] = {"status": "n/a", "reason": na["SPOLBP"]}
                continue
            sp = work / stem / "sp.out"
            sp.parent.mkdir(parents=True)
            sp.write_bytes(_suite_text(f"{d}/SP/{stem}_sp.out", man))
            fl, reasons = _spolbp_cell(B, rel, rd, work / stem, spolbp_pair_cifs(sp, stem),
                                       dict(SPOLBP_EXTRA[stem], symmetry_handling="P1"), stem, redact)
            p = read_spolbp(rd / f"{stem}_disp_spolbp.out")["polarization"]
            note = SPOLBP_NOTE.format(stem=stem, p=", ".join(f"{x:g}" for x in p), extra=SPOLBP_EXTRA_NOTE[stem])
            e["cells"]["SPOLBP"] = ({"status": "failed", "files": fl, "note": "; ".join(reasons)} if reasons else
                                    {"status": "real", "files": fl, "note": note + "; run on the MSU HPCC for this suite"})
            replaced.add(rel + "/")
        # KNbO3: the manual's ferroelectric, a fifth 3D material for this example only
        folder, d = "2-dense-3d", "2-dense-3d/KNbO3"
        rel, rd = f"{d}/SPOLBP", results / d / "SPOLBP"
        pair = {n: knbo3_cif(n) for n in ("KNbO3_l0", "KNbO3_l1")}
        fl, reasons = _spolbp_cell(B, rel, rd, work / "KNbO3", pair, {}, "KNbO3", redact)
        got = read_spolbp(rd / "KNbO3_l1_spolbp.out")
        p, q = got["polarization"], got["quantum"]
        note = (f"KNbO3_l0 is the manual's Deck 1 (P4/mmm, λ = 0) and KNbO3_l1 Deck 2 as its comments name the atoms "
                f"(P4mm; CRYSTAL23 manual p. 362); P = ({', '.join(f'{x:g}' for x in p)}) C/m², the quantum "
                f"({', '.join(f'{x:g}' for x in q)}) C/m²: Pz is below half its quantum, so no quantum is taken off "
                f"(p. 361, comment 7); run on the MSU HPCC for this suite")
        arch = next(a for a in man["archetypes"] if a["folder"] == folder)
        ent = {"id": "KNbO3", "title": "Potassium niobate, tetragonal (the CRYSTAL23 manual's ferroelectric)",
               "formula": "KNbO3", "atoms": 5, "dimensionality": 3,
               "method": "HSEsol-3c / SOLDEF2MSVP, spin-polarized default",
               "notes": ("The spontaneous-polarization example (SPOLBP): the CRYSTAL23 manual's own KNbO3 pair (p. 362). "
                         "Deck 2 as CRYSTAL23 reads it moves atom 2, O I, by the -0.042 its comment gives an O II, "
                         "which is not the P4mm structure the comments describe; the structure here is the comments' "
                         "one (K -0.023, O I -0.040, both O II -0.042). The other calculation types are on the four "
                         "full-coverage materials."),
               "cells": {"SPOLBP": ({"status": "failed", "files": fl, "note": "; ".join(reasons)} if reasons else
                                    {"status": "real", "files": fl, "note": note})},
               "codes": {}}
        arch["entries"] = [x for x in arch["entries"] if x["id"] != "KNbO3"] + [ent]
        replaced.add(rel + "/")
        keep = [f for f in man["files"] if not f["path"].startswith(tuple(replaced))]
        man["files"] = sorted(keep + B.files, key=lambda f: f["path"])
        bad = ES.problems(man)
        if bad:
            sys.exit("The manifest with these cells breaks the suite's rules; nothing was written:\n  " + "\n  ".join(bad))
        for rec in B.files:
            name = rec.get("stored") or rec["path"]
            (SUITE / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage / name, SUITE / name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
    path.write_text(json.dumps(man, indent=1) + "\n")
    (SUITE / ".gitignore").write_text(ignore_text(man))
    (SUITE / "README.md").write_text(readme(man))
    stored = sum(f.get("stored_bytes", f["bytes"]) for f in B.files)
    print(f"SPOLBP cells written to {SUITE}: {len(B.files)} files, {stored / 1e6:.2f} MB stored")


# ----------------------------------------------------------------- the magnetic-order studies (--magnetic)
# MAG-SPEC §8.3 (round 230 item 4): NiO (3D) and a CrI3 monolayer (2D), each written by `mace convert
# --magnetic-order antiferromagnetic --magnetic-pick all --magnetic-with-fm` in every ordering its list holds (NiO in
# cells up to 2x the primitive cell, CrI3 in its own cell) and run as a single point, in both codes: Quantum
# ESPRESSO at PBE (round 206 item 23: NiO stays at PBE there; its NM run too), CRYSTAL at the suite's own method
# (suite_options, SP; the CrI3 monolayer at PBEsol0-3c, MAGNETIC_METHOD). A study sits in <entry folder>/MAGNETIC/ (ES.MAGNETIC; the archetype folder for CRYSTAL, the
# section's for Quantum ESPRESSO): the structure (and CRYSTAL's options file), <material>/magnetic_orderings.json and
# one folder per ordering, <material>/<ordering id>/, as the command writes them, with the run's files beside its
# input. RESULTS/<the same folder>/ holds the finished study as `mace run --track` left each ordering folder, and
# MAGNETIC_RECORD: {"ran": {ordering id: what to say of its run ("8 MPI ranks, 15 s")}, "source": the kind of
# machine, "below_default": why a study runs below MACE's default method, "open": {ordering id: why its run has
# not finished}}. An ordering in "open" ships its input only (a deck-only cell whose note says why).
MAGNETIC_RECORD = "study.json"
MAG_QE = ("--calc-type", "SP", "--method-functional", "PBE", "--method-dispersion", "none")
# (code, archetype folder, entry, structure, its writer, --magnetic-cell, flags after --magnetic-with-fm)
MAGNETIC_STUDIES = (
    ("qe", "2-dense-3d", "NiO", "NiO.cif", nio_cif, "2x", ("--magnetic-with-nm",)),
    ("crystal", "2-dense-3d", "NiO", "NiO.cif", nio_cif, "2x", ()),
    ("qe", "3-slab-2d", "CrI3", "CrI3.cif", cri3_cif, "this", ()),
    ("crystal", "3-slab-2d", "CrI3", "CrI3.cif", cri3_cif, "this", ("--magnetic-moment", "Cr=3")),
)
# A CRYSTAL study's functional when it is not the suite's (Marcus, round 358): both CrI3 orderings at PBEsol0-3c, so
# that they compare, and the note the README gives for it
MAGNETIC_METHOD = {
    "CrI3": ("PBESOL03C",
             "CRYSTAL23's HSE-type screened exchange stops on the ferromagnetic state of this slab (DIIS NaN at cycle "
             "5, then the ranks crash; the same deck converges with the global hybrid), so this example uses "
             "PBEsol0-3c for both orderings; NiO uses HSEsol-3c."),
}
MAGNETIC_SOURCES = {
    "NiO.cif": "made by MACE for its examples; a = 4.17 Å as the suite's magnetic CIF",
    "CrI3.cif": ("made by MACE for its examples from the lattice constant of McGuire et al., Chem. Mater. 27, 612 "
                 "(2015); positions idealized, not relaxed"),
}
# an entry the studies add (no other cell of the suite is on it)
MAGNETIC_ENTRIES = {
    "CrI3": {"id": "CrI3", "title": "Chromium triiodide monolayer", "formula": "CrI3", "atoms": 8, "dimensionality": 2,
             "method": "PBEsol0-3c / SOLDEF2MSVP (CRYSTAL), PBE (Quantum ESPRESSO), spin-polarized",
             "notes": ("A magnetic-order example only (MAGNETIC/): the ferromagnetic and the antiferromagnetic "
                       "starting ordering of the monolayer's own cell, in both codes. No database file is copied: "
                       "the structure is written by MACE (examples/gui/build_suite.py cri3_cif).")},
}
# the order of energies the literature gives, which the README compares with (MAG-i row 6): NiO's lowest is the
# type II antiferromagnet (AFM-2: ferromagnetic (111) planes, alternating), and a CrI3 monolayer is a ferromagnet
TEXTBOOK_LOWEST = {"NiO": "AFM-2", "CrI3": "FM"}
MAGNETIC_RUN_SOURCE = "`mace run --track` of the input beside it ({ran}), {source}"
# what an ordering's run folder holds that is not shipped (SECTION_SKIP's, the pseudopotentials pw.x read, its
# out/ folder and the driver's own log of the run)
MAGNETIC_SKIP = re.compile(SECTION_SKIP.pattern + r"|^run\.log$", re.I)


def magnetic_command(code: str, structure: str, cell: str, extra=()) -> list:
    """The `mace` arguments that write a study: Quantum ESPRESSO from the structure with its flags, CRYSTAL in the
    folder of the structure and its options file."""
    order = ["--magnetic-order", "antiferromagnetic", "--magnetic-cell", cell, "--magnetic-pick", "all",
             "--magnetic-with-fm", *extra]
    if code == "crystal":
        return ["convert", "--batch", *order]
    return ["convert", "--code", code, "--batch", structure, *MAG_QE, *order]


def magnetic_inputs(code: str, structure: str, writer) -> dict:
    """{file name: bytes} of what the study's command reads (CRYSTAL's options file with MAGNETIC_METHOD's
    functional where it names one)."""
    files = {structure: writer().encode()}
    if code == "crystal":
        stem = Path(structure).stem
        extra = {"functional": MAGNETIC_METHOD[stem][0]} if stem in MAGNETIC_METHOD else None
        files["cif2d12_options.json"] = (json.dumps(suite_options(stem, "SP", extra)) + "\n").encode()
    return files


def _formula_units(formula: str, atoms: int) -> int:
    """How many formula units ``atoms`` atoms are ("CrI3", 8 -> 2)."""
    per = sum(int(n or 1) for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))
    return atoms // per


def magnetic_result(code: str, out: Path, formula: str) -> dict:
    """What an ordering's run reached, from MACE's own readers and the run's own record (its materials.db, written
    by `mace run --track`; the magnetic rows of MAG-SPEC §7): the energy per formula unit (the reported, corrected
    energy), the state the moments form and whether the order set was kept."""
    import sqlite3
    from mace import codes
    from mace.properties import registry
    backend = codes.get(code)
    st = backend.final_structure(out)
    n = _formula_units(formula, len(st.numbers) if st is not None else 0)
    energy = backend.facts(out).energy_ev
    with sqlite3.connect(str(out.parent / "materials.db")) as conn:
        hit = [cid for cid, f in conn.execute("SELECT calc_id, output_file FROM calculations")
               if f and Path(f).name == out.name]
        values = registry.stored_values(conn, hit[0]) if len(hit) == 1 else {}
    return {"formula_units": n, "energy_ev_per_formula_unit": round(energy / n, 6) if energy is not None and n else None,
            "state": values.get("magnetic_state_reached"), "kept": values.get("magnetic_order_kept")}


def add_magnetic(results: Path, redact=(), only=()) -> None:
    """--magnetic RESULTS: the magnetic-order studies of MAGNETIC_STUDIES from the finished runs in RESULTS (see
    MAGNETIC_RECORD), the rest of the committed manifest kept; ``only`` ("<code>:<entry>", --only): those studies,
    the others kept as committed. Each study's inputs are written again here by its
    command and must be the ones that ran; an ordering whose run did not finish is left out (and printed). Then the
    manifest, the ignore list and the README are written again."""
    from mace import codes
    path = SUITE / ES.MANIFEST
    man = ES.view(json.loads(path.read_text(encoding="utf-8")))
    archs = {a["folder"]: a for a in man["archetypes"]}
    stage = Path(tempfile.mkdtemp(prefix="suite_magnetic_", dir=SUITE.parent))
    work = Path(tempfile.mkdtemp(prefix="suite_magnetic_work_"))
    B = _Staged(stage)
    replaced, left_out = set(), []
    try:
        for code, afolder, eid, structure, writer, cell, extra in MAGNETIC_STUDIES:
            if only and f"{code}:{eid}" not in only:
                continue
            arch = archs[afolder]
            ent = next((e for e in arch["entries"] if e["id"] == eid), None)
            if ent is None:
                ent = {**MAGNETIC_ENTRIES[eid], "cells": {}, "codes": {}}
                arch["entries"].append(ent)
            under = "" if code == man["code"] else man["sections"][code]["folder"] + "/"
            rel = f"{under}{afolder}/{eid}/{ES.MAGNETIC}"
            rd = results / rel
            info = json.loads((rd / MAGNETIC_RECORD).read_text(encoding="utf-8"))
            named = _named_hosts(info)
            if named:
                sys.exit(f"{rd / MAGNETIC_RECORD}: it names the host the runs ran on ("
                         + ", ".join(f"{k}: {h}" for k, h in named) + "); nothing was written.")
            material = Path(structure).stem
            command, inputs = magnetic_command(code, structure, cell, extra), magnetic_inputs(code, structure, writer)
            w = work / rel
            w.mkdir(parents=True)
            for name, data in inputs.items():
                if (rd / name).read_bytes() != data:
                    raise RuntimeError(f"{rd / name} is not the file this build writes")
                (w / name).write_bytes(data)
            r = run_mace(command, w)
            if r.returncode != 0:
                raise RuntimeError(f"mace {' '.join(command)} failed:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
            written = sorted(f.relative_to(w) for f in (w / material).rglob("*") if f.is_file())
            for f in written:                   # each input that ran is the one the command writes today
                if f.suffix != ".json" or f.name == ES.STUDY_FILE:
                    if (rd / f).read_bytes() != (w / f).read_bytes():
                        raise RuntimeError(f"{rd / f} differs from the one `mace {' '.join(command)}` writes")
            src = {name: MAGNETIC_SOURCES.get(name, "written by examples/gui/build_suite.py (suite_options, SP)")
                   for name in inputs}
            made = f"written by `mace {' '.join(command)}`"
            fl_in = [B.put(f"{rel}/{name}", data, src[name]) for name, data in inputs.items()]
            study = B.put(f"{rel}/{material}/{ES.STUDY_FILE}", (rd / material / ES.STUDY_FILE).read_bytes(), made)
            listed = json.loads((rd / material / ES.STUDY_FILE).read_text(encoding="utf-8"))
            backend = codes.get(code)
            orderings = {}
            for o in listed["orderings"]:
                oid, od = o["id"], rd / material / o["id"]
                ins = {Path(i).name for i in o.get("inputs") or []}
                outs = [f for f in (backend.output_for(od / i) for i in sorted(ins)) if f.is_file()]
                status = backend.classify(outs[0])[0] if len(outs) == 1 else "missing"
                result = magnetic_result(code, outs[0], ent["formula"]) if status == "completed" else None
                if result is not None:          # finished only in the order it was asked for
                    result["asked"] = o.get("class")
                    if result["state"] != result["asked"] or result["kept"] is False:
                        status = f"ended {result['state']}, asked {result['asked']}"
                if status != "completed" and (info.get("open") or {}).get(oid):
                    decks = [B.put(f"{rel}/{material}/{oid}/{f.name}", f.read_bytes(), made)
                             for f in sorted((w / material / oid).iterdir(), key=lambda p: p.name) if f.is_file()]
                    orderings[oid] = {"status": ES.PENDING, "decks": decks, "requires": [], "input": sorted(ins)[0],
                                      "origin": "mace", "note": info["open"][oid]}
                    continue
                if status != "completed":
                    left_out.append(f"{rel}/{material}/{oid}: {status}")
                    continue
                fl = []
                for f in sorted(od.iterdir(), key=lambda p: p.name):
                    if not f.is_file() or MAGNETIC_SKIP.search(f.name):
                        continue
                    data, hit = _redacted(f.read_bytes(), redact)
                    srcf = made if (w / material / oid / f.name).is_file() else \
                        MAGNETIC_RUN_SOURCE.format(ran=info["ran"][oid], source=info["source"])
                    fl.append(B.put(f"{rel}/{material}/{oid}/{f.name}", data, srcf, REDACT_NOTE if hit else ""))
                c = {"status": ES.REAL, "files": fl, "input": sorted(ins)[0], "origin": "mace", "note": info["ran"][oid],
                     "result": result}
                if code in SECTION_BACKENDS:
                    c["record"] = _cell_record(code, od, outs[0])
                orderings[oid] = c
            block = {"inputs": fl_in, "command": command, "study": study, "orderings": orderings}
            if info.get("below_default"):
                block["below_default"] = info["below_default"]
            if code == man["code"] and eid in MAGNETIC_METHOD:
                block["note"] = MAGNETIC_METHOD[eid][1]
            if code == man["code"]:             # the archetype cells' code: the entry's own; a section's: its block
                ent["magnetic"] = block
            else:
                ent["codes"].setdefault(code, {"cells": {}})["magnetic"] = block
            replaced.add(rel + "/")
        keep = [f for f in man["files"] if not f["path"].startswith(tuple(replaced))]
        man["files"] = sorted(keep + B.files, key=lambda f: f["path"])
        for a in man["archetypes"]:             # a study kept as committed: each result's asked order, from its study file
            for e in a["entries"]:
                blocks = [e.get("magnetic")] + [b.get("magnetic") for b in e.get("codes", {}).values()]
                for block in (b for b in blocks if isinstance(b, dict) and b.get("study")):
                    if block["study"].rsplit("/", 2)[0] + "/" in replaced:
                        continue
                    classes = {o["id"]: o.get("class")
                               for o in json.loads(_suite_text(block["study"], man))["orderings"]}
                    for oid, c in block["orderings"].items():
                        if isinstance(c.get("result"), dict):
                            c["result"].setdefault("asked", classes.get(oid))
        bad = ES.problems(man)
        if bad:
            sys.exit("The manifest with these studies breaks the suite's rules; nothing was written:\n  "
                     + "\n  ".join(bad))
        for rel in sorted(replaced):
            shutil.rmtree(SUITE / rel, ignore_errors=True)
        for rec in B.files:
            name = rec.get("stored") or rec["path"]
            (SUITE / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage / name, SUITE / name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
    path.write_text(json.dumps(man, indent=1) + "\n")
    (SUITE / ".gitignore").write_text(ignore_text(man))
    (SUITE / "README.md").write_text(readme(man))
    stored = sum(f.get("stored_bytes", f["bytes"]) for f in B.files)
    print(f"magnetic-order studies written to {SUITE}: {len(B.files)} files, {stored / 1e6:.2f} MB stored")
    for line in left_out:
        print(f"left out (the run did not finish): {line}")


def magnetic_readme(man) -> list:
    """The README part of the magnetic-order studies (none while there are none): the folders, the commands, and
    each study's energies per formula unit, ΔE against its lowest, the state reached and whether the order was kept,
    from the manifest's results."""
    studies = ES.magnetic_studies(man)
    if not studies:
        return []
    names = {"crystal": "CRYSTAL", **{n: s["title"] for n, s in man["sections"].items()}}
    L = ["", "## Magnetic orderings", "",
         "Each `MAGNETIC/` folder holds one structure written in several starting magnetic orderings by `mace convert "
         "--magnetic-order antiferromagnetic --magnetic-pick all --magnetic-with-fm` (the manifest's `command`) and "
         "each ordering run as a single point by `mace run --track`: `<system>/magnetic_orderings.json` is the study "
         "file, `<system>/<ordering>/` the ordering's magnetic CIF, input and run. CRYSTAL's are in the archetype "
         "folders, the other codes' under their section's folder.", "",
         "| Code | System | Ordering | E per formula unit (eV) | ΔE (meV per formula unit) | State reached | Kept the order set |",
         "|---|---|---|---|---|---|---|"]
    notes, opened = [], []
    for s in studies:
        runs = {oid: c for oid, c in s["block"]["orderings"].items() if c.get("status") == ES.REAL}
        opened += [f"- {names.get(s['code'], s['code'])} {s['entry']} {oid}: the input only; {c['note']}"
                   for oid, c in s["block"]["orderings"].items() if c.get("status") == ES.PENDING]
        if not runs:
            continue
        es = {oid: c["result"]["energy_ev_per_formula_unit"] for oid, c in runs.items()}
        low = min(es, key=es.get)
        for oid, c in runs.items():
            res = c["result"]
            kept = {True: "yes", False: "no", None: "-"}[res.get("kept") if res.get("kept") is None else bool(res["kept"])]
            L.append(f"| {names.get(s['code'], s['code'])} | {s['entry']} | {oid} | {es[oid]:.4f} | "
                     f"{(es[oid] - es[low]) * 1000:.0f} | {res.get('state') or '-'} | {kept} |")
            if res.get("kept") is not None and not res["kept"]:
                notes.append(f"{names.get(s['code'], s['code'])} {s['entry']} {oid} did not keep its pattern: it "
                             f"ended {res.get('state')}.")
        want = TEXTBOOK_LOWEST.get(s["entry"])
        if want in runs and low != want:
            notes.append(f"The order of energies of {s['entry']} in {names.get(s['code'], s['code'])} is not the "
                         f"textbook one: {low} is lowest, not {want}.")
    L += ["", "These are PBE (Quantum ESPRESSO) and HSEsol-3c or PBEsol0-3c (CRYSTAL) results of a few starting "
              "patterns in small cells; they are examples of the workflow, not a study of NiO or CrI₃."]
    L += [f"\n{names.get(s['code'], s['code'])} {s['entry']}: {s['block']['note']}" for s in studies if s["block"].get("note")]
    L += [""] + notes if notes else []
    if opened:
        L += ["", "Input only (no finished run in the order asked):", ""] + opened
    below = [f"- {names.get(s['code'], s['code'])} {s['entry']}: {s['block']['below_default']}" for s in studies
             if s["block"].get("below_default")]
    if below:
        L += ["", "Below MACE's default method:", ""] + below
    if any(s["entry"] == "NiO" and s["code"] in man["sections"] for s in studies):
        L += ["", "Quantum ESPRESSO's NiO SP cell (`qe/2-dense-3d/NiO/SP/`) starts from a magnetic CIF; "
                  "`MAGNETIC/NiO/AFM-2` writes the same ordering from the plain CIF."]
    L += ["", "Rebuild with `python examples/gui/build_suite.py --magnetic /path/to/runs`."]
    return L


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default=os.environ.get("MACE_TEST_CORPUS") or str(REPO / "test"))
    ap.add_argument("--results", default=None, help="folder of finished runs: <archetype folder>/<entry>/<calc type>/*")
    ap.add_argument("--upgrade-manifest", action="store_true",
                    help="add schema 2's keys to the committed MANIFEST.json, without a rebuild")
    ap.add_argument("--sections", metavar="RESULTS", default=None,
                    help="rebuild the QE and LAMMPS sections' cells from the finished runs in RESULTS "
                         "(<section>/<archetype folder>/<entry>/<calc type>/, each with a cell.json); the archetype "
                         "cells are kept")
    ap.add_argument("--cells", metavar="RESULTS", default=None,
                    help="add the COOP and XFAC cells and the CHARGE+POTENTIAL cells' PATO and POTM files of the four full-coverage "
                         "entries from the finished runs in RESULTS (<archetype folder>/<entry>/<calc type>/); the "
                         "other cells are kept")
    ap.add_argument("--spolbp", metavar="RESULTS", default=None,
                    help="add the SPOLBP cells of the four full-coverage entries and the KNbO3 entry from the finished "
                         "runs in RESULTS (<archetype folder>/<entry>/SPOLBP/); the other cells are kept")
    ap.add_argument("--magnetic", metavar="RESULTS", default=None,
                    help="add the magnetic-order studies (NiO and CrI3, both codes) from the finished runs in RESULTS "
                         "(<entry folder>/MAGNETIC/, each with a study.json); the cells are kept")
    ap.add_argument("--only", action="append", default=[], metavar="CODE:ENTRY",
                    help="with --magnetic: only this study (crystal:CrI3); repeat for more; the others are kept")
    ap.add_argument("--redact", action="append", default=[], metavar="PREFIX",
                    help="with --sections, --cells, --spolbp or --magnetic: an absolute folder of the runs, read as "
                         "<scratch> in the shipped files")
    a = ap.parse_args()
    if a.upgrade_manifest:
        upgrade_manifest()
    elif a.sections:
        build_sections(Path(a.sections), a.redact)
    elif a.cells:
        add_property_cells(Path(a.cells), a.redact)
    elif a.spolbp:
        add_spolbp_cells(Path(a.spolbp), a.redact)
    elif a.magnetic:
        add_magnetic(Path(a.magnetic), a.redact, tuple(a.only))
    else:
        build(Path(a.corpus), Path(a.results) if a.results else None)
