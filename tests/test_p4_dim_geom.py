"""P4-C1b: one geometric detector (A3, M-1). `core.dimensionality.detect` is 1.1.6's `mace calc`/`mace preopt`
surface rule (5 Å of empty space between atom surfaces); `preopt.core.vacuum_axes`, `calculators.tasks
.periodicity` and DFTB+'s k-points call it, and the GUI hint and Setup's "which vectors carry vacuum" follow.

Parts (brief §2): 1. the CLI verdicts equal the $BASE literals (c2060029) at 3, 5 and 8 Å; 2. `detect` equals
`_gaps`' first element; 3. the hint's dim changes on exactly the 7 CIFs, and its `vacuum` numbers are the
surface gaps; 4. the flag and the record (through mace_cli); 5. Setup's acceptance changes on exactly the 8
(CIF, dim) pairs, every other box unchanged; 6. the GUI setting; 7. imports and the one constant.

Sources: "examples" (the 12 CIFs under examples/), "corpus" (test/*/*.cif, when present; floor 261) and
"hand" (P4-A0's hand cells, carbon). The $BASE tables are grouped: per verdict, (count, sha256[:16] of the
sorted paths, the paths when there are at most 12). The box digests are sha256[:16] of the JSON of the
returned cell and Cartesian positions rounded to 2^-12 Å (a binary grid: CIF coordinates printed to six
decimals sit on decimal rounding boundaries, so a last-bit difference between numpy builds would flip them).
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
CORPUS_CIF_FLOOR = 261
THRESHOLDS = (3.0, 5.0, 8.0)
SOURCES = ("examples", "corpus", "hand")

# P4-A0's hand cells (as tests/test_core_dimensionality.py), carbon atoms
HAND = {
    "cube_atom": ([[10, 0, 0], [0, 10, 0], [0, 0, 10]], [[1, 1, 1]]),
    "layer_3x3x20": ([[3, 0, 0], [0, 3, 0], [0, 0, 20]], [[1, 1, 1]]),
    "chain_3x20x20": ([[3, 0, 0], [0, 20, 0], [0, 0, 20]], [[1, 1, 1]]),
    "dense_3x3x3": ([[3, 0, 0], [0, 3, 0], [0, 0, 3]], [[1, 1, 1]]),
    "pair_16": ([[3, 0, 0], [0, 3, 0], [0, 0, 16]], [[0, 0, 0], [0, 0, 8]]),
    "pair_12": ([[3, 0, 0], [0, 3, 0], [0, 0, 12]], [[0, 0, 0], [0, 0, 6]]),
    "hex_layer": ([[2.5, 0, 0], [-1.25, 2.5 * 3 ** 0.5 / 2, 0], [0, 0, 15]], [[0, 0, 0], [0, 2.5 / 3 ** 0.5, 0]]),
}

# -- $BASE literals (c2060029, step 0, anaconda python -I on a `git archive`) ----------------------------------
# verdict key: "<vacuum_axes at 3 5 8 Å>|<periodicity at 3 5 8>|<DFTB+ k-points at 3 5 8>"; a CIF with no
# vacuum axis at any of the three and periodicity 3 is "trivial" and only counted
# The examples rows include the 47 CIFs the 1.1.7 suite adds (QL-EX, ql-ex2, CRY-PROP-b): their verdicts, hints and
# Setup boxes are equal under $BASE's code and the tip's (V1-P456), but the polyacetylene chain's 7 copies, which
# move with the listed change below. They also include the ten CIFs of the suite's magnetic-order examples (093b5857e:
# NiO and CrI3 under MAGNETIC/, with the Quantum ESPRESSO orderings' final cells), read from a run at 40805f0d9210
# (c2060029's vacuum_axes takes no threshold, so its code cannot give them): NiO's six are dense (trivial, 5x5x5 to
# 7x7x7 k-points), CrI3's four a slab with 14.1 or 17.22 Å of vacuum along c (SLAB in the hint and in Setup)
BASE_TRIVIAL = {"examples": 48, "corpus": 104, "hand": 1}
BASE_VERDICTS = {
    "examples": {
        "abc abc abc|0 0 0|1x1x1 1x1x1 1x1x1": (10, "8494214892565485", [
            "examples/suite/5-molecule-0d/EC/OPT/EC_opt.cif",
            "examples/suite/5-molecule-0d/EC/SPOLBP/EC_disp.cif",
            "examples/suite/5-molecule-0d/EC/SPOLBP/EC_ref.cif",
            "examples/suite/lammps/5-molecule-0d/EC/MD/EC.cif",
            "examples/suite/lammps/5-molecule-0d/EC/OPT/EC.cif",
            "examples/suite/lammps/5-molecule-0d/EC/SP/EC.cif",
            "examples/suite/qe/5-molecule-0d/EC/OPT-atoms-only/EC.cif",
            "examples/suite/qe/5-molecule-0d/EC/OPT-atoms-only/EC_dft_qe_opt_HSE06-D3_pdnc04.final.cif",
            "examples/suite/qe/5-molecule-0d/EC/SP/EC.cif",
            "examples/suite/qe/5-molecule-0d/EC/SP/EC_dft_qe_sp_HSE06-D3_pdnc04.final.cif"]),
        "bc bc bc|1 1 1|9x1x1 9x1x1 9x1x1": (2, "ed554c4b86cd869c", [
            "examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene_dft_qe_opt_HSE06-D3_pdnc04.final.cif",
            "examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene_dft_qe_sp_HSE06-D3_pdnc04.final.cif"]),
        "bc bc c|1 1 2|9x1x1 9x1x1 9x2x1": (8, "89b8ebe6c191ebe1", [
            "examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_disp.cif",
            "examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_ref.cif",
            "examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif",
            "examples/suite/lammps/4-polymer-1d/polyacetylene/MD/polyacetylene.cif",
            "examples/suite/lammps/4-polymer-1d/polyacetylene/OPT/polyacetylene.cif",
            "examples/suite/lammps/4-polymer-1d/polyacetylene/SP/polyacetylene.cif",
            "examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene.cif",
            "examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene.cif"]),
        "c c c|2 2 2|3x3x1 3x3x1 3x3x1": (5, "ea3d5ca2b157925e", [
            "examples/suite/3-slab-2d/4LG_AA/OPT/4LG_AA_opt.cif",
            "examples/suite/3-slab-2d/CrI3/MAGNETIC/CrI3.cif",
            "examples/suite/qe/3-slab-2d/CrI3/MAGNETIC/CrI3.cif",
            "examples/suite/qe/3-slab-2d/CrI3/MAGNETIC/CrI3/AFM-1/CrI3_dft_qe_sp_PBE_pdnc04_AFM-1.final.cif",
            "examples/suite/qe/3-slab-2d/CrI3/MAGNETIC/CrI3/FM/CrI3_dft_qe_sp_PBE_pdnc04_FM.final.cif"]),
        "c c c|2 2 2|8x8x1 8x8x1 8x8x1": (8, "e964d1f6cbb6583b", [
            "examples/suite/3-slab-2d/hBN/structure/hBN.cif",
            "examples/suite/lammps/3-slab-2d/hBN/MD/hBN.cif",
            "examples/suite/lammps/3-slab-2d/hBN/OPT/hBN.cif",
            "examples/suite/lammps/3-slab-2d/hBN/SP/hBN.cif",
            "examples/suite/qe/3-slab-2d/hBN/OPT-atoms-only/hBN.cif",
            "examples/suite/qe/3-slab-2d/hBN/OPT-atoms-only/hBN_dft_qe_opt_HSE06-D3_pdnc04.final.cif",
            "examples/suite/qe/3-slab-2d/hBN/SP/hBN.cif",
            "examples/suite/qe/3-slab-2d/hBN/SP/hBN_dft_qe_sp_HSE06-D3_pdnc04.final.cif"]),
        "c c c|2 2 2|9x9x1 9x9x1 9x9x1": (3, "bd143b0606bd0445", [
            "examples/suite/3-slab-2d/hBN/SPOLBP/hBN_disp.cif",
            "examples/suite/3-slab-2d/hBN/SPOLBP/hBN_ref.cif",
            "examples/suite/qe/3-slab-2d/graphene/SP/graphene_sp.final.cif"]),
    },
    "corpus": {
        "abc abc abc|0 0 0|1x1x1 1x1x1 1x1x1": (131, "766a13c671f9f0bc", None),
        "bc c c|1 2 2|3x1x1 3x3x1 3x3x1": (3, "9fea9250b57efa11", [
            "test/SP/4LG_FSI_2x2_AA_FSI_opt_sp.cif",
            "test/SP/4LG_FSI_2x2_ABAB_FSI_opt_sp.cif",
            "test/SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_FSI.cif"]),
        "c - -|2 3 3|3x3x1 3x3x1 3x3x1": (10, "7d14723225fdeca8", [
            "test/CIFs/4LG_FSI_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/CIFs/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized.cif",
            "test/CIFs/4LG_FSI_2x2_ABAB_opt_HSESOL3C_optimized.cif",
            "test/OPT/4LG_FSI_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/OPT/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized.cif",
            "test/OPT/4LG_FSI_2x2_ABAB_opt_HSESOL3C_optimized.cif",
            "test/SP/4LG_FSI_2x2_AA_opt_sp.cif",
            "test/SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized"
            "_sp_HSESOL3C_optimized.cif",
            "test/SP/4LG_FSI_2x2_ABAB_opt_sp.cif",
            "test/SP/4LG_FSI_TopMiddleBottom_2x2_ABAB_FSI_opt_sp.cif"]),
        "c c -|2 2 3|3x3x1 3x3x1 3x3x1": (7, "9658de7b1dbfaa96", [
            "test/SP/4LG_FSI_2x2_AA_graphene_opt_sp.cif",
            "test/SP/4LG_FSI_2x2_ABAB_graphene_opt_sp.cif",
            "test/SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_graphene.cif",
            "test/SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_FSI.cif",
            "test/SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_graphene.cif",
            "test/SP/4LG_FSI_TopMiddleBottom_2x2_ABAB_graphene_opt_sp.cif",
            "test/SP/4LG_FSI_TopMiddle_2x2_ABAB_graphene_opt_sp.cif"]),
        "c c c|2 2 2|3x3x1 3x3x1 3x3x1": (6, "1195b15466269fff", [
            "test/CIFs/4LG_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/CIFs/4LG_2x2_ABAB_opt_HSESOL3C_optimized.cif",
            "test/OPT/4LG_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/OPT/4LG_2x2_ABAB_opt_HSESOL3C_optimized.cif",
            "test/SP/4LG_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/SP/4LG_FSI_TopMiddle_2x2_ABAB_FSI_opt_sp.cif"]),
    },
    "hand": {
        "abc abc abc|0 0 0|1x1x1 1x1x1 1x1x1": (1, "c3d42cd14b35db26", ["hand:cube_atom"]),
        "bc bc bc|1 1 1|7x1x1 7x1x1 7x1x1": (1, "ebb01f86333a0037", ["hand:chain_3x20x20"]),
        "c - -|2 3 3|7x7x1 7x7x2 7x7x2": (1, "95e796b552079319", ["hand:pair_12"]),
        "c c -|2 2 3|7x7x1 7x7x1 7x7x2": (1, "0abc8e5045371030", ["hand:pair_16"]),
        "c c c|2 2 2|7x7x1 7x7x1 7x7x1": (1, "d9f2e0275f47dfd0", ["hand:layer_3x3x20"]),
        "c c c|2 2 2|8x8x1 8x8x1 8x8x1": (1, "ec839bce9bd0cf17", ["hand:hex_layer"]),
    },
}
# the GUI hint's dim at $BASE (8 Å between atom centers); CRYSTAL is every other file
BASE_HINT = {
    "examples": {
        "MOLECULE": (10, "8494214892565485", [
            "examples/suite/5-molecule-0d/EC/OPT/EC_opt.cif",
            "examples/suite/5-molecule-0d/EC/SPOLBP/EC_disp.cif",
            "examples/suite/5-molecule-0d/EC/SPOLBP/EC_ref.cif",
            "examples/suite/lammps/5-molecule-0d/EC/MD/EC.cif",
            "examples/suite/lammps/5-molecule-0d/EC/OPT/EC.cif",
            "examples/suite/lammps/5-molecule-0d/EC/SP/EC.cif",
            "examples/suite/qe/5-molecule-0d/EC/OPT-atoms-only/EC.cif",
            "examples/suite/qe/5-molecule-0d/EC/OPT-atoms-only/EC_dft_qe_opt_HSE06-D3_pdnc04.final.cif",
            "examples/suite/qe/5-molecule-0d/EC/SP/EC.cif",
            "examples/suite/qe/5-molecule-0d/EC/SP/EC_dft_qe_sp_HSE06-D3_pdnc04.final.cif"]),
        "POLYMER": (2, "ed554c4b86cd869c", [
            "examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene_dft_qe_opt_HSE06-D3_pdnc04.final.cif",
            "examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene_dft_qe_sp_HSE06-D3_pdnc04.final.cif"]),
        "SLAB": (24, "6ed2c0e705240023", None),
    },
    "corpus": {
        "MOLECULE": (131, "766a13c671f9f0bc", None),
        "SLAB": (10, "27aeca344f277adf", [
            "test/CIFs/4LG_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/CIFs/4LG_2x2_ABAB_opt_HSESOL3C_optimized.cif",
            "test/OPT/4LG_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/OPT/4LG_2x2_ABAB_opt_HSESOL3C_optimized.cif",
            "test/SP/4LG_2x2_AA_opt_HSESOL3C_optimized.cif",
            "test/SP/4LG_FSI_2x2_AA_FSI_opt_sp.cif",
            "test/SP/4LG_FSI_2x2_ABAB_FSI_opt_sp.cif",
            "test/SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_FSI.cif",
            "test/SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_FSI.cif",
            "test/SP/4LG_FSI_TopMiddle_2x2_ABAB_FSI_opt_sp.cif"]),
    },
    "hand": {
        "MOLECULE": (1, "c3d42cd14b35db26", ["hand:cube_atom"]),
        "POLYMER": (1, "ebb01f86333a0037", ["hand:chain_3x20x20"]),
        "SLAB": (3, "86eff0d2057df264", ["hand:hex_layer", "hand:layer_3x3x20", "hand:pair_16"]),
    },
}
# the listed change (P4-dim-gui): the hint's dim moves on exactly these CIFs (7 at 's file set; + the 7 copies
# of the polyacetylene chain the 1.1.7 suite adds, V1-P456)
HINT_CHANGES = {
    "test/SP/4LG_FSI_2x2_AA_graphene_opt_sp.cif": ("CRYSTAL", "SLAB"),
    "test/SP/4LG_FSI_2x2_ABAB_graphene_opt_sp.cif": ("CRYSTAL", "SLAB"),
    "test/SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_graphene.cif": ("CRYSTAL", "SLAB"),
    "test/SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_graphene.cif": ("CRYSTAL", "SLAB"),
    "test/SP/4LG_FSI_TopMiddleBottom_2x2_ABAB_graphene_opt_sp.cif": ("CRYSTAL", "SLAB"),
    "test/SP/4LG_FSI_TopMiddle_2x2_ABAB_graphene_opt_sp.cif": ("CRYSTAL", "SLAB"),
    "examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif": ("SLAB", "POLYMER"),
    # the same chain's copies in the suite (QL-EX, CRY-PROP-b; V1-P456): the same listed change
    "examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_disp.cif": ("SLAB", "POLYMER"),
    "examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_ref.cif": ("SLAB", "POLYMER"),
    "examples/suite/lammps/4-polymer-1d/polyacetylene/MD/polyacetylene.cif": ("SLAB", "POLYMER"),
    "examples/suite/lammps/4-polymer-1d/polyacetylene/OPT/polyacetylene.cif": ("SLAB", "POLYMER"),
    "examples/suite/lammps/4-polymer-1d/polyacetylene/SP/polyacetylene.cif": ("SLAB", "POLYMER"),
    "examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene.cif": ("SLAB", "POLYMER"),
    "examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene.cif": ("SLAB", "POLYMER"),
}
# Setup at $BASE: the box digest of every accepted SLAB and POLYMER pair; MOLECULE accepts every file
# (count, and sha256[:16] of the JSON of the sorted (path, box digest) pairs of the files the $BASE hint called
# MOLECULE: a crystal set up as a molecule is unwrapped through LAPACK's fractional coordinates, so an atom at
# exactly 0 lands on either face depending on the BLAS build; that branch never asks the detector)
BASE_SETUP = {
    "SLAB": {
        "examples/suite/3-slab-2d/4LG_AA/OPT/4LG_AA_opt.cif": "594e57fe6dc19140",
        "examples/suite/3-slab-2d/CrI3/MAGNETIC/CrI3.cif": "a4cdf8e3ce60280a",
        "examples/suite/3-slab-2d/hBN/SPOLBP/hBN_disp.cif": "aa3a4566daa80b63",
        "examples/suite/3-slab-2d/hBN/SPOLBP/hBN_ref.cif": "55a084ac691f310f",
        "examples/suite/3-slab-2d/hBN/structure/hBN.cif": "79e181f2567462eb",
        "examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_disp.cif": "c9835b1469e2cc81",
        "examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_ref.cif": "8fd51dc0b71b9fff",
        "examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif": "5e4b949f5778083a",
        "examples/suite/lammps/3-slab-2d/hBN/MD/hBN.cif": "79e181f2567462eb",
        "examples/suite/lammps/3-slab-2d/hBN/OPT/hBN.cif": "79e181f2567462eb",
        "examples/suite/lammps/3-slab-2d/hBN/SP/hBN.cif": "79e181f2567462eb",
        "examples/suite/lammps/4-polymer-1d/polyacetylene/MD/polyacetylene.cif": "5e4b949f5778083a",
        "examples/suite/lammps/4-polymer-1d/polyacetylene/OPT/polyacetylene.cif": "5e4b949f5778083a",
        "examples/suite/lammps/4-polymer-1d/polyacetylene/SP/polyacetylene.cif": "5e4b949f5778083a",
        "examples/suite/qe/3-slab-2d/CrI3/MAGNETIC/CrI3.cif": "a4cdf8e3ce60280a",
        "examples/suite/qe/3-slab-2d/CrI3/MAGNETIC/CrI3/AFM-1/CrI3_dft_qe_sp_PBE_pdnc04_AFM-1.final.cif": "51f5417b656ed8e5",
        "examples/suite/qe/3-slab-2d/CrI3/MAGNETIC/CrI3/FM/CrI3_dft_qe_sp_PBE_pdnc04_FM.final.cif": "51f5417b656ed8e5",
        "examples/suite/qe/3-slab-2d/graphene/SP/graphene_sp.final.cif": "fb7f3161578a8987",
        "examples/suite/qe/3-slab-2d/hBN/OPT-atoms-only/hBN.cif": "79e181f2567462eb",
        "examples/suite/qe/3-slab-2d/hBN/OPT-atoms-only/hBN_dft_qe_opt_HSE06-D3_pdnc04.final.cif": "79e181f2567462eb",
        "examples/suite/qe/3-slab-2d/hBN/SP/hBN.cif": "79e181f2567462eb",
        "examples/suite/qe/3-slab-2d/hBN/SP/hBN_dft_qe_sp_HSE06-D3_pdnc04.final.cif": "79e181f2567462eb",
        "examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene.cif": "5e4b949f5778083a",
        "examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene.cif": "5e4b949f5778083a",
        "test/CIFs/4LG_2x2_AA_opt_HSESOL3C_optimized.cif": "594e57fe6dc19140",
        "test/CIFs/4LG_2x2_ABAB_opt_HSESOL3C_optimized.cif": "2c06f40365b993a6",
        "test/OPT/4LG_2x2_AA_opt_HSESOL3C_optimized.cif": "594e57fe6dc19140",
        "test/OPT/4LG_2x2_ABAB_opt_HSESOL3C_optimized.cif": "2c06f40365b993a6",
        "test/SP/4LG_2x2_AA_opt_HSESOL3C_optimized.cif": "594e57fe6dc19140",
        "test/SP/4LG_FSI_2x2_AA_FSI_opt_sp.cif": "75dbadd15b7c3c20",
        "test/SP/4LG_FSI_2x2_ABAB_FSI_opt_sp.cif": "a74a2224f23a10a1",
        "test/SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_FSI.cif": "fc833f68a53be5db",
        "test/SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_FSI.cif": "4a4e62c0948ef559",
        "test/SP/4LG_FSI_TopMiddle_2x2_ABAB_FSI_opt_sp.cif": "49667ea6a3bde8f9",
        "hand:hex_layer": "7e63e75b0ef57ac7",
        "hand:layer_3x3x20": "f729a56d31986f7d",
        "hand:pair_16": "ac93704624fdda68",
    },
    "POLYMER": {
        "examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene_dft_qe_opt_HSE06-D3_pdnc04.final.cif": "fe0e86e6f8db3688",
        "examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene_dft_qe_sp_HSE06-D3_pdnc04.final.cif": "2b30fad4469d1b60",
        "hand:chain_3x20x20": "d0c2bfe530f17a6a",
    },
}
BASE_SETUP_MOLECULE = {"examples": (84, "65852d702bf9c828"), "corpus": (261, "9487ba69e98c704b"),
                       "hand": (7, "a28020f2e79c9e62")}
# the listed change (P4-dim-gui): Setup's acceptance moves on exactly these (CIF, dim) pairs (8 at 's file set;
# + 14 for the chain's 7 copies, V1-P456)
SETUP_CHANGES = {
    ("test/SP/4LG_FSI_2x2_AA_graphene_opt_sp.cif", "SLAB"): (False, True),
    ("test/SP/4LG_FSI_2x2_ABAB_graphene_opt_sp.cif", "SLAB"): (False, True),
    ("test/SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_graphene.cif", "SLAB"): (False, True),
    ("test/SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_graphene.cif", "SLAB"): (False, True),
    ("test/SP/4LG_FSI_TopMiddleBottom_2x2_ABAB_graphene_opt_sp.cif", "SLAB"): (False, True),
    ("test/SP/4LG_FSI_TopMiddle_2x2_ABAB_graphene_opt_sp.cif", "SLAB"): (False, True),
    ("examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif", "SLAB"): (True, False),
    ("examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif", "POLYMER"): (False, True),
    # the same chain's copies in the suite (V1-P456): the same listed change
    ("examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_disp.cif", "SLAB"): (True, False),
    ("examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_disp.cif", "POLYMER"): (False, True),
    ("examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_ref.cif", "SLAB"): (True, False),
    ("examples/suite/4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_ref.cif", "POLYMER"): (False, True),
    ("examples/suite/lammps/4-polymer-1d/polyacetylene/MD/polyacetylene.cif", "SLAB"): (True, False),
    ("examples/suite/lammps/4-polymer-1d/polyacetylene/MD/polyacetylene.cif", "POLYMER"): (False, True),
    ("examples/suite/lammps/4-polymer-1d/polyacetylene/OPT/polyacetylene.cif", "SLAB"): (True, False),
    ("examples/suite/lammps/4-polymer-1d/polyacetylene/OPT/polyacetylene.cif", "POLYMER"): (False, True),
    ("examples/suite/lammps/4-polymer-1d/polyacetylene/SP/polyacetylene.cif", "SLAB"): (True, False),
    ("examples/suite/lammps/4-polymer-1d/polyacetylene/SP/polyacetylene.cif", "POLYMER"): (False, True),
    ("examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene.cif", "SLAB"): (True, False),
    ("examples/suite/qe/4-polymer-1d/polyacetylene/OPT-atoms-only/polyacetylene.cif", "POLYMER"): (False, True),
    ("examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene.cif", "SLAB"): (True, False),
    ("examples/suite/qe/4-polymer-1d/polyacetylene/SP/polyacetylene.cif", "POLYMER"): (False, True),
}


# -- the structures ------------------------------------------------------------------------------------------

def _structures(source):
    """[(name, atoms)] of one source; the corpus skips when test/ is absent."""
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.io import read
    if source == "hand":
        return [("hand:" + k, Atoms("C%d" % len(p), positions=p, cell=c, pbc=True)) for k, (c, p) in HAND.items()]
    if source == "examples":
        files = sorted((REPO_ROOT / "examples").rglob("*.cif"))
        # 12 at F_P3; + QL-EX 36, ql-ex2 1, CRY-PROP-b 10 (V1-P456); + 15 Builder (G2-P4-EXAMPLES); + 10 magnetic (MAG-i)
        assert len(files) == 84, files
    else:
        corpus = REPO_ROOT / "test"
        files = sorted(corpus.glob("*/*.cif")) if corpus.is_dir() else []
        if not files:
            pytest.skip("test/ corpus not present")
        assert len(files) >= CORPUS_CIF_FLOOR, "only %d corpus CIFs: is test/ mounted?" % len(files)
    out = []
    for p in files:
        atoms = read(str(p))
        out.append((str(p.relative_to(REPO_ROOT)), atoms[-1] if isinstance(atoms, list) else atoms))
    return out


def _paths_digest(paths):
    return hashlib.sha256("\n".join(sorted(paths)).encode()).hexdigest()[:16]


def _grouped(pairs):
    g = defaultdict(list)
    for name, key in pairs:
        g[key].append(name)
    return {k: (len(v), _paths_digest(v), sorted(v) if len(v) <= 12 else None) for k, v in g.items()}


def _check_groups(got, want):
    """Equal groups; on a difference, name the keys and (when the table lists them) the paths."""
    if got == want:
        return
    lines = []
    for k in sorted(set(got) | set(want)):
        if got.get(k) != want.get(k):
            lines.append("%r: got %r, $BASE %r" % (k, got.get(k), want.get(k)))
    pytest.fail("\n".join(lines))


def _box_digest(r):
    import numpy as np
    a = np.round(np.asarray(r["cell"], float) * 4096) + 0.0
    b = np.round(np.asarray(r["cart"], float) * 4096) + 0.0
    return hashlib.sha256(json.dumps([a.tolist(), b.tolist()]).encode()).hexdigest()[:16]


# -- 1. the CLI verdicts are byte-identical --------------------------------------------------------------

def _verdict_key(atoms):
    from mace.calculators import base, dftb, tasks
    from mace.preopt.core import vacuum_axes
    va, per, ks = [], [], []
    for t in THRESHOLDS:
        axes = vacuum_axes(atoms, t)
        p = tasks.periodicity(atoms, t)
        k = dftb._kpts(atoms, base.CalcSpec(backend="dftb", dimensionality_vacuum_A=t), p)
        va.append("".join("abc"[i] for i in axes) or "-")
        per.append(str(p))
        ks.append("x".join(map(str, k)) if k is not None else "None")
    return "%s|%s|%s" % (" ".join(va), " ".join(per), " ".join(ks))


@pytest.mark.parametrize("source", SOURCES)
def test_cli_verdicts_equal_base(source):
    keys = [(name, _verdict_key(atoms)) for name, atoms in _structures(source)]
    trivial = [n for n, k in keys if k.startswith("- - -|3 3 3|")]
    _check_groups(_grouped([(n, k) for n, k in keys if not k.startswith("- - -|3 3 3|")]), BASE_VERDICTS[source])
    assert len(trivial) == BASE_TRIVIAL[source]


def test_periodicity_and_kpts_default_to_five():
    pytest.importorskip("ase")
    from ase import Atoms
    from mace.calculators import base, dftb, tasks
    # a 6 Å center gap between carbon atoms: 4.48 Å between surfaces, so periodic at 5 and vacuum at 4
    atoms = Atoms("C2", positions=[(0, 0, 0), (0, 0, 6.0)], cell=[3, 3, 12], pbc=True)
    assert tasks.periodicity(atoms) == tasks.periodicity(atoms, 5.0) == 3
    assert tasks.periodicity(atoms, 4.0) == 2
    spec = base.CalcSpec(backend="dftb")
    assert spec.dimensionality_vacuum_A is None
    assert dftb._kpts(atoms, spec, 2) == (7, 7, 2)
    assert dftb._kpts(atoms, base.CalcSpec(backend="dftb", dimensionality_vacuum_A=4.0), 2) == (7, 7, 1)


# -- 2. one rule, two call paths -------------------------------------------------------------------------

@pytest.mark.parametrize("source", SOURCES)
def test_detect_equals_gaps(source):
    from mace.core.dimensionality import detect
    from mace.preopt.core import _gaps
    from mace.preopt.structure_util import _covalent
    differ = []
    for name, atoms in _structures(source):
        surface = [g for g, _ in _gaps(atoms)]
        for t in THRESHOLDS:
            got = detect(atoms.cell.array, atoms.positions, _covalent(atoms.numbers), t)
            if got != tuple(not g >= t for g in surface):
                differ.append((name, t, got, surface))
    assert not differ, differ[:5]


# -- 3. the GUI hint ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", SOURCES)
def test_hint_changes_on_exactly_the_seven(source):
    from mace.gui.structures import dimensionality_hint
    from mace.preopt.core import _gaps
    dims, moved, bad_gaps = [], {}, []
    for name, atoms in _structures(source):
        h = dimensionality_hint(atoms.cell.array, atoms.positions, tuple(bool(p) for p in atoms.pbc),
                                numbers=atoms.numbers)
        assert h["from"] == "vacuum", (name, h)
        before = HINT_CHANGES[name][0] if name in HINT_CHANGES else h["dim"]
        if name in HINT_CHANGES:
            moved[name] = (before, h["dim"])
        if before != "CRYSTAL":
            dims.append((name, before))
        want = {a: round(g, 2) for a, (g, _) in zip("abc", _gaps(atoms))}
        if h["vacuum"] != want:
            bad_gaps.append((name, h["vacuum"], want))
    _check_groups(_grouped(dims), BASE_HINT[source])
    assert moved == {k: v for k, v in HINT_CHANGES.items() if k.startswith({"examples": "examples/",
                                                                            "corpus": "test/"}.get(source, "hand:"))}
    assert not bad_gaps, bad_gaps[:5]


def test_hint_keeps_its_keys_and_takes_the_value():
    pytest.importorskip("ase")
    from ase import Atoms
    from mace.gui.structures import dimensionality_hint
    atoms = Atoms("C2", positions=[(0, 0, 0), (0, 0, 6.0)], cell=[3, 3, 12], pbc=True)
    h = dimensionality_hint(atoms.cell.array, atoms.positions, numbers=atoms.numbers)
    assert list(h) == ["dim", "vacuum_axes", "vacuum", "oriented", "from"]
    assert h["dim"] == "CRYSTAL" and h["vacuum"]["c"] == 4.48
    h4 = dimensionality_hint(atoms.cell.array, atoms.positions, (True, True, True), 4.0, numbers=atoms.numbers)
    assert h4["dim"] == "SLAB" and h4["vacuum_axes"] == ["c"] and h4["oriented"]
    with pytest.raises(TypeError):
        dimensionality_hint(atoms.cell.array, atoms.positions)          # numbers is required
    assert dimensionality_hint(atoms.cell.array, atoms.positions, (True, True, False), numbers=atoms.numbers) == {
        "dim": "SLAB", "vacuum_axes": ["c"], "vacuum": {}, "oriented": True, "from": "pbc"}


# -- 5. Setup ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", SOURCES)
def test_setup_changes_on_exactly_the_eight(source):
    from mace.gui import structures as S
    accepted, molecule, moved, box_moved = {}, [], {}, []
    for name, atoms in _structures(source):
        is_molecule = S.dimensionality_hint(atoms.cell.array, atoms.positions, numbers=atoms.numbers)["dim"] \
            == "MOLECULE"
        for dim in ("MOLECULE", "POLYMER", "SLAB"):
            try:
                r = S.standardize_for_dim(atoms.numbers, atoms.positions, atoms.cell.array,
                                          [bool(p) for p in atoms.pbc], dim)
            except S.OrientError:
                r = None
            now = r is not None
            if dim == "MOLECULE":
                assert now, name
                if is_molecule:
                    molecule.append((name, _box_digest(r)))
                accepted[(name, dim)] = now
                continue
            was = (name, dim) in SETUP_CHANGES and SETUP_CHANGES[(name, dim)][0] or name in BASE_SETUP[dim]
            if (name, dim) in SETUP_CHANGES:
                assert SETUP_CHANGES[(name, dim)][0] == (name in BASE_SETUP[dim])
            if was != now:
                moved[(name, dim)] = (was, now)
            if was and now and _box_digest(r) != BASE_SETUP[dim][name]:
                box_moved.append((name, dim))
            accepted[(name, dim)] = now
    prefix = {"examples": "examples/", "corpus": "test/"}.get(source, "hand:")
    assert moved == {k: v for k, v in SETUP_CHANGES.items() if k[0].startswith(prefix)}
    assert not box_moved, box_moved
    count, digest = BASE_SETUP_MOLECULE[source]
    assert sum(1 for (_, d) in accepted if d == "MOLECULE") == count
    assert hashlib.sha256(json.dumps(sorted(molecule)).encode()).hexdigest()[:16] == digest


def test_setup_margin_is_still_the_box_and_the_value_is_passed():
    pytest.importorskip("ase")
    from mace.gui import structures as S
    import numpy as np
    cell = np.array([[3.0, 0, 0], [0, 3.0, 0], [0, 0, 12.0]])
    cart = np.array([[0, 0, 0], [0, 0, 6.0]])
    with pytest.raises(S.OrientError):
        S.standardize_for_dim([6, 6], cart, cell, [True] * 3, "SLAB")               # 4.48 Å < 5
    r = S.standardize_for_dim([6, 6], cart, cell, [True] * 3, "SLAB", vacuum_A=4.0)
    assert r["cell"][2][2] == pytest.approx(6.0 + S.DIM_GAP)                        # thickness + the margin
    r = S.standardize_for_dim([6, 6], cart, cell, [True] * 3, "SLAB", gap=10.0, vacuum_A=4.0)
    assert r["cell"][2][2] == pytest.approx(16.0)


# -- 4. the flag and the record (through mace_cli) -------------------------------------------------------

WATER_CIF = """data_water
_cell_length_a       10.0
_cell_length_b       10.0
_cell_length_c       10.0
_cell_angle_alpha    90.0
_cell_angle_beta     90.0
_cell_angle_gamma    90.0
_space_group_name_H-M_alt    "P 1"
loop_
  _atom_site_type_symbol
  _atom_site_label
  _atom_site_fract_x
  _atom_site_fract_y
  _atom_site_fract_z
  O   O1   0.5    0.5    0.5
  H   H1   0.596  0.5    0.5
  H   H2   0.476  0.593  0.5
"""

SPY = r"""
import atexit, json, runpy, sys
sys.path.insert(0, sys.argv[1])
import mace.core.dimensionality as d
calls, real, out = [], d.detect, sys.argv[2]
def spy(cell, positions, radii, vacuum_A=d.DIM_VACUUM_A):
    calls.append([float(vacuum_A), len(radii)])
    return real(cell, positions, radii, vacuum_A)
d.detect = spy
atexit.register(lambda: open(out, "w").write(json.dumps(calls)))
sys.argv = [sys.argv[1] + "/mace_cli", "--no-banner"] + sys.argv[3:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "MACE_XTB", "MACE_DFTB", "MACE_MLIP_PYTHON")}
    for k in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        env[k] = str(tmp_path / k.lower())
    return env


def _mace(tmp_path, *args, spy=False):
    calls = tmp_path / "calls.json"
    cmd = [sys.executable, "-c", SPY, str(REPO_ROOT), str(calls), *args] if spy else \
        [sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args]
    r = subprocess.run(cmd, cwd=str(tmp_path), env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    return r, (json.loads(calls.read_text()) if spy and calls.is_file() else None)


@pytest.fixture
def water(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    p = tmp_path / "w.cif"
    p.write_text(WATER_CIF)
    return p


@pytest.mark.parametrize("args", [("preopt", "{cif}", "--vacuum-threshold", "0"),
                                  ("preopt", "{cif}", "--vacuum-threshold", "inf"),
                                  ("calc", "sp", "{cif}", "-b", "uff", "--vacuum-threshold", "nan"),
                                  ("calc", "sp", "{cif}", "-b", "uff", "--vacuum-threshold", "-1")])
def test_bad_threshold_exits_2_with_detects_message(water, tmp_path, args):
    r, _ = _mace(tmp_path, *[a.replace("{cif}", str(water)) for a in args])
    assert r.returncode == 2, r.stderr
    assert "--vacuum-threshold: vacuum_A must be a finite number > 0" in r.stderr
    assert not list(tmp_path.glob("w_*")), "nothing is written on a usage error"


def test_calc_flag_reaches_detect_and_the_report(water, tmp_path):
    r, calls = _mace(tmp_path, "calc", "sp", str(water), "-b", "uff", "--json", "--vacuum-threshold", "3", spy=True)
    assert r.returncode == 0, r.stderr
    assert [3.0, 3] in calls and all(v == 3.0 for v, _ in calls)
    assert json.loads(r.stdout)["provenance"]["settings"]["dimensionality_vacuum_A"] == 3.0
    r, calls = _mace(tmp_path, "calc", "sp", str(water), "-b", "uff", "--json", "--force", spy=True)
    assert r.returncode == 0, r.stderr
    assert [5.0, 3] in calls
    rep = json.loads((tmp_path / "w_uff-uff4mof_sp.json").read_text())
    assert rep["provenance"]["settings"]["dimensionality_vacuum_A"] == 5.0


def test_preopt_flag_reaches_detect_and_the_report(water, tmp_path):
    r, calls = _mace(tmp_path, "preopt", str(water), "--json", "--relax-cell", "--vacuum-threshold", "3", spy=True)
    assert r.returncode == 0, r.stderr
    assert [3.0, 3] in calls and all(v == 3.0 for v, _ in calls)
    prov = json.loads(r.stdout)
    assert prov["dimensionality_vacuum_A"] == 3.0 and list(prov).index("dimensionality_vacuum_A") \
        == list(prov).index("pbc") + 1
    r, _ = _mace(tmp_path, "preopt", str(water), "--json", "--force")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["dimensionality_vacuum_A"] == 5.0
    assert json.loads((tmp_path / "w_preopt.json").read_text())["dimensionality_vacuum_A"] == 5.0


# -- 6. the GUI setting ------------------------------------------------------------------------------------

def test_run_job_takes_the_setting(monkeypatch):
    from mace.calculators import structio, tasks
    from mace.gui import calc_routes, settings
    seen = []

    def fake_run(atoms, spec, **_):
        seen.append(spec.dimensionality_vacuum_A)
        raise tasks.base.CalcError("stop")
    monkeypatch.setattr(structio, "atoms_from_payload", lambda p: object())
    monkeypatch.setattr(tasks, "run", fake_run)
    spec = {"backend": "uff", "method": "uff4mof", "task": "sp"}
    monkeypatch.setattr(settings, "load", lambda: {"structure.dimVacuum": 3.5})
    assert calc_routes.run_job(structure={}, spec=dict(spec))["error"] == "stop"
    calc_routes.run_job(structure={}, spec=dict(spec, dimensionality_vacuum_A=6.0))     # the panel's own value
    monkeypatch.setattr(settings, "load", lambda: {})
    calc_routes.run_job(structure={}, spec=dict(spec))
    assert seen == [3.5, 6.0, 5.0]


def test_clean_worker_passes_the_setting(monkeypatch):
    pytest.importorskip("ase")
    from mace.gui import builders, settings
    from mace.preopt import core

    class Stop(Exception):
        pass
    seen = []

    def spy(atoms, method, **kw):
        seen.append(kw.get("vacuum_A"))
        raise Stop()
    monkeypatch.setattr(core, "preoptimize", spy)
    job = dict(cell=[[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]], frac=[[0, 0, 0], [0.2, 0, 0]], numbers=[6, 6])
    for stored, want in (({"structure.dimVacuum": 4.5}, 4.5), ({}, 5.0)):
        monkeypatch.setattr(settings, "load", lambda s=stored: s)
        with pytest.raises(Stop):
            builders.clean_job(**job)
    assert seen == [4.5, 5.0]


def test_settings_validate_the_new_key():
    from mace.gui import settings
    for good in (0.5, 5, 5.0, 100):
        assert settings.check("structure.dimVacuum", good) is None
    for bad in (0, 0.4, 101, -1, True, "5", float("nan")):
        assert settings.check("structure.dimVacuum", bad), bad
    assert settings.check("structure.vacuumGap", 2) is None and settings.check("structure.vacuumGap", 100) is None
    assert settings.check("structure.vacuumGap", 1.9) and settings.check("structure.vacuumGap", 101)


def test_gui_default_and_schema():
    js = (REPO_ROOT / "mace/gui/static/js/settings.js").read_text()
    assert re.search(r'"structure\.dimVacuum": 5[,\s]', js) and re.search(r'"structure\.vacuumGap": 8[,\s]', js)
    schema = (REPO_ROOT / "mace/gui/static/js/lazy/settings_schema.js").read_text()
    row = re.search(r'\["editor", "structure\.dimVacuum", "Vacuum for dimensionality", "number", \{ min: 0\.5, '
                    r'max: 100,[^\]]*between atom surfaces', schema)
    assert row, "the Settings › Editor row"
    assert 'help: "Box margin Setup gives a molecule, slab or polymer" }' in schema


# -- 7. imports and the one constant ---------------------------------------------------------------------

IMPORTS = {
    "mace.gui.structures": ["mace", "mace.codes", "mace.codes.crystal", "mace.codes.crystal.orient", "mace.gui",
                            "mace.gui.structures", "mace.preopt", "mace.preopt.structure_util"],
    "mace.preopt.core": ["mace", "mace.preopt", "mace.preopt.core", "mace.preopt.proc"],
}


@pytest.mark.parametrize("module", ["mace.gui.structures", "mace.preopt.core", "mace.calculators.base",
                                    "mace.calculators.cli", "mace.preopt.cli"])
def test_imports(module):
    code = ("import json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "before = set(sys.modules)\n"
            "__import__(sys.argv[2])\n"
            "print(json.dumps(sorted(m for m in set(sys.modules) - before if m.split('.')[0] == 'mace')))\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-I", "-c", code, str(REPO_ROOT), module], cwd=str(REPO_ROOT), env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    loaded = json.loads(r.stdout.strip().splitlines()[-1])
    assert "mace.core.dimensionality" not in loaded
    if module in IMPORTS:
        assert loaded == IMPORTS[module]


def test_one_constant():
    from mace.core.dimensionality import DIM_VACUUM_A
    from mace.preopt import core
    assert core.VACUUM_GAP == DIM_VACUUM_A == 5.0
    with pytest.raises(AttributeError):
        core.NO_SUCH_NAME
    r = subprocess.run(["git", "grep", "-nE", r"VACUUM_GAP\s*=|DIM_VACUUM_A\s*=", "--", "mace"], cwd=str(REPO_ROOT),
                       capture_output=True, text=True)
    if r.returncode not in (0, 1) or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    assert r.stdout.splitlines() == ["mace/core/dimensionality.py:%d:DIM_VACUUM_A = 5.0" % _line_of_constant()]


def _line_of_constant():
    text = (REPO_ROOT / "mace/core/dimensionality.py").read_text().splitlines()
    return 1 + text.index("DIM_VACUUM_A = 5.0")


def test_defaults_resolve_to_the_constant():
    import inspect
    from mace.calculators import tasks
    from mace.gui import structures
    from mace.preopt import core
    for fn in (core.vacuum_axes, core.preoptimize, core.refusal, tasks.periodicity, structures.dimensionality_hint,
               structures.standardize_for_dim):
        assert inspect.signature(fn).parameters["vacuum_A"].default is None, fn.__name__
    assert not math.isnan(core.VACUUM_GAP)
