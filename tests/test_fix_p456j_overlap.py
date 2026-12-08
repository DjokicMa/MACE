"""FIX-P456j: the shared minimum-distance checks on Builder results (REV-P456 reviewer D: R456-D-1, -D-2, -D-4,
-D-5; F456-58 widened). Polymers, Build Crystal and PyXtal candidates pass F456-58's overlap rule
(``fragments.overlap``, a fraction of the sum of the two atoms' bond radii, default 0.5 = ``framework.overlap``'s,
one constant ``kinds.frameworks.OVERLAP_LIMIT``); every polymer result also passes the contact rule
(``polymers.contact``: two atoms three or more bonds apart in the chain's own bond graph closer than
``polymer.contact`` × the sum of their van der Waals radii). Round 140 Q5 = a ("refuse a framework whose atoms
overlap; adjustable limit") for the same defect class; decision 58 (every limit a setting, 0 turns it off).

Sources of the expected values (VERIFY_RULES V2); none is a number the product prints:
- the cases and their distances: REVIEW-P456-D D1 (polypropylene H…H 0.967 Å, PMMA 0.994 Å, the 5-mer 0.943-0.966
  Å), D2 (PDMS, poly(1,4-cyclohexylene)), D4 (Na-Cl 0.080 Å, 0.113 Å, Fe 0.160 Å, C 0.040 Å), D5 (PyXtal seed 11:
  layer group 64 0.14 Å, rod group 30 0.11 Å, Mo2S4 layer group 72 0.14 Å); every distance here is computed by a
  plain loop over the nearest images from the built coordinates (the checks off), never by the product's search;
- the bond graph of these tests: two atoms are bonded when closer than 1.15 × the sum of their covalent radii
  (B. Cordero et al., Dalton Trans. 2008, 2832, Table 2: H 0.31, C sp3 0.76, N 0.71, O 0.66, F 0.57, Si 1.11,
  S 1.05, Cl 1.02 Å; 1.15 is reviewer D's factor on the same radii, ``clash2.py``);
- the van der Waals radii: A. Bondi, J. Phys. Chem. 68, 441 (1964) (C 1.70, N 1.55, O 1.52, F 1.47, Si 2.10,
  S 1.80, Cl 1.75 Å) with the CCDC's H 1.09 Å (R. S. Rowland, R. Taylor, J. Phys. Chem. 100, 7384 (1996)), the
  table the product names (``mace.analysis._radii_data.CCDC``);
- the contact default 0.6 (FIX-P456j step 0, RDKit 2026.09.1, seed 7): the smallest ratio d / (sum of the van der
  Waals radii) over pairs three or more bonds apart, images included:

    refused (R456-D-1)                         | sound controls
    PP isotactic r1-r4, atactic r2   0.443-0.445 | PVC isotactic (Cl…Cl one period on)  0.755
    PP 5-mer, seeds 1, 2, 3, 7       0.433-0.443 | PS isotactic, atactic r2 (C…C)       0.775-0.776
    PMMA isotactic r2                0.456       | PET 0.822, PTFE 0.852, nylon-6 0.871, polyacetylene 0.958,
                                                 | PE 0.987; PP syndiotactic 0.879; PE, nylon-6 oligomers 0.838+

  so the nearest refused case is 0.456 and the nearest sound control 0.755; 0.6 is the middle of that gap. The
  example suite and PB-T1's Builder section (122 structure files at `e0bd7ca45`) have no pair under 0.6 (closest
  0.658, water on MgO O…O 2.0 Å).
"""
import itertools
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from helpers import MACE_CLI, REPO_ROOT

PP = "[*:1]CC(C)[*:2]"
PMMA = "[*:1]CC(C)(C(=O)OC)[*:2]"
PDMS = "[*:1]O[Si](C)(C)[*:2]"
CYCLOHEXYLENE = "[*:1]C1CCC([*:2])CC1"
PPS = "[*:1]c1ccc(S[*:2])cc1"
CONTROLS = {"PE": "[*:1]CC[*:2]", "PVC": "[*:1]CC(Cl)[*:2]", "PS": "[*:1]CC(c1ccccc1)[*:2]",
            "nylon-6": "[*:1]NCCCCCC(=O)[*:2]", "PET": "[*:1]OCCOC(=O)c1ccc(cc1)C(=O)[*:2]",
            "polyacetylene": "[*:1]C=C[*:2]", "PTFE": "[*:1]C(F)(F)C(F)(F)[*:2]"}
#: Cordero et al. 2008, Table 2 (Å)
COVALENT = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 14: 1.11, 16: 1.05, 17: 1.02}
#: Bondi 1964, H from Rowland and Taylor 1996 (Å)
VDW = {1: 1.09, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 14: 2.10, 16: 1.80, 17: 1.75}
#: step 0's table, the two numbers that pin the default from both sides
NEAREST_REFUSED, NEAREST_SOUND = 0.456, 0.755
CONTACT_TEXT = (r"Atoms (\d+) \((\w+)\) and (\d+) \((\w+)\) are (\d+\.\d\d) Å apart, (\d\.\d\d) × the sum of their "
                r"van der Waals radii, under the contact limit ([\d.]+)")
D1_CASES = [("polymer.chain", {"polymer.monomer": PP}, 7, 0.967),
            ("polymer.chain", {"polymer.monomer": PP, "polymer.repeats": 2}, 7, 0.968),
            ("polymer.chain", {"polymer.monomer": PP, "polymer.repeats": 3}, 7, 0.968),
            ("polymer.chain", {"polymer.monomer": PP, "polymer.repeats": 4}, 7, 0.968),
            ("polymer.chain", {"polymer.monomer": PP, "polymer.repeats": 2, "polymer.tacticity": "atactic"}, 7, 0.968),
            ("polymer.chain", {"polymer.monomer": PMMA, "polymer.repeats": 2}, 7, 0.994)]
D1_CASES += [("polymer.oligomer", {"polymer.monomer": PP, "polymer.length": 5}, s, 0.966) for s in (1, 2, 3, 7)]
OFF = {"polymer.contact": 0, "polymer.overlap": 0}


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


def _run(kind_id, values, seed=7):
    from mace import builder
    vals = dict(values)
    if seed is not None:
        vals["seed"] = seed
    return builder.run(builder.get(kind_id), values=vals)


def _refused(kind_id, values, seed=7):
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as exc:
        _run(kind_id, values, seed)
    return exc.value.refusals[0]


def _arrays(s):
    pos = np.array(s.positions, float)
    cell = np.array([v if v is not None else (0.0, 0.0, 0.0) for v in s.lattice], float)
    return [int(z) for z in s.numbers], pos, cell, tuple(bool(p) for p in s.pbc)


def _images(pbc, n=2):
    return list(itertools.product(*(range(-n, n + 1) if p else range(1) for p in pbc)))


def _distance(s, i, j):
    """Atoms i and j (0-based): the shortest distance over the nearest images, a plain loop."""
    _, pos, cell, pbc = _arrays(s)
    return min(float(np.linalg.norm(pos[j] + np.array(img, float) @ cell - pos[i])) for img in _images(pbc)
               if i != j or any(img))


def _graph(s):
    """The bond graph by Cordero radii × 1.15, plain loop: {i: {(j, image)}}."""
    nums, pos, cell, pbc = _arrays(s)
    out = {i: set() for i in range(len(nums))}
    for img in _images(pbc, 1):
        shift = np.array(img, float) @ cell
        for i in range(len(nums)):
            for j in range(len(nums)):
                if i == j and not any(img):
                    continue
                if np.linalg.norm(pos[j] + shift - pos[i]) < 1.15 * (COVALENT[nums[i]] + COVALENT[nums[j]]):
                    out[i].add((j, img))
    return out


def _contacts(s):
    """Every pair three or more bonds apart (images included): (d / sum of vdW radii, d, i, j), smallest first."""
    nums, pos, cell, pbc = _arrays(s)
    g = _graph(s)
    found = []
    for i in range(len(nums)):
        near = {(i, (0, 0, 0))}
        front = [(i, (0, 0, 0))]
        for _ in range(2):
            nxt = []
            for x, im in front:
                for y, step in g[x]:
                    k = (y, tuple(a + b for a, b in zip(im, step)))
                    if k not in near:
                        near.add(k)
                        nxt.append(k)
            front = nxt
        for img in _images(pbc):
            for j in range(len(nums)):
                if (j, img) in near:
                    continue
                d = float(np.linalg.norm(pos[j] + np.array(img, float) @ cell - pos[i]))
                found.append((d / (VDW[nums[i]] + VDW[nums[j]]), d, i, j))
    return sorted(found)


# --- the settings: one constant, every kind, the three routes from the one spec --------------------------------

def test_every_kind_has_its_limits_from_one_constant():
    from mace import builder
    from mace.builder.kinds import frameworks, polymers as KP
    assert frameworks.OVERLAP_LIMIT == 0.5 and KP.CONTACT_LIMIT == 0.6
    want = {"polymer.chain": ("polymer.overlap", "polymer.contact"),
            "polymer.oligomer": ("polymer.overlap", "polymer.contact"),
            "polymer.copolymer": ("polymer.overlap", "polymer.contact"),
            "crystal.build": ("crystal.overlap",), "generate.pyxtal": ("pyxtal.overlap",),
            "generate.pyxtal_molecular": ("molxtal.overlap",)}
    for kid, keys in want.items():
        specs = {s.key: s for s in builder.get(kid).params}
        for key in keys:
            s = specs[key]
            assert s.type == "float" and (s.constraints.min, s.constraints.max) == (0.0, 1.0), (kid, key)
            assert "(0 turns the check off)" in s.help and s.label in ("Overlap limit", "Contact limit")
            if key.endswith(".overlap"):
                assert s.default == frameworks.OVERLAP_LIMIT and "the sum of their bond radii" in s.help
            else:
                assert s.default == KP.CONTACT_LIMIT and "the sum of their van der Waals radii" in s.help
                assert "three or more bonds apart" in s.help


def test_the_radii_are_bondis_with_the_ccdcs_hydrogen():
    from mace.builder.polymers import vdw_radii
    assert vdw_radii(sorted(VDW)).tolist() == [VDW[z] for z in sorted(VDW)]


# --- R456-D-1: the polymer contact rule ----------------------------------------------------------------------

@pytest.mark.parametrize("kind_id,values,seed,reviewer_d", D1_CASES)
def test_d1_chains_are_refused_with_the_pair_the_distance_and_the_ratio(kind_id, values, seed, reviewer_d):
    _rdkit()
    r = _refused(kind_id, values, seed)
    built = _run(kind_id, {**values, **OFF}, seed).structure
    worst = _contacts(built)[0]
    assert abs(worst[1] - reviewer_d) < 0.03 and worst[0] < NEAREST_REFUSED + 0.005, worst
    m = re.fullmatch(CONTACT_TEXT + r"; try syndiotactic, or lower the limit \(0 turns the check off\)", r.reason)
    assert m and r.axis == "polymer.contact" and r.value == 0.6, r.reason
    i, j = int(m.group(1)) - 1, int(m.group(3)) - 1
    d = _distance(built, i, j)
    nums = [int(z) for z in built.numbers]
    assert abs(float(m.group(5)) - d) < 0.006 and abs(d - worst[1]) < 0.006
    assert abs(float(m.group(6)) - d / (VDW[nums[i]] + VDW[nums[j]])) < 0.006


def test_e1s_rule_alone_passes_d1s_chain():
    # the two rules stay distinct: the overlap rule at 0.5 (H…H cut 0.31 Å) lets the 0.97 Å pair through
    _rdkit()
    from mace.builder.fragments import overlap
    s = _run("polymer.chain", {"polymer.monomer": PP, **OFF}).structure
    assert overlap(s, 0.5) is None and _contacts(s)[0][1] < 1.0
    assert _run("polymer.chain", {"polymer.monomer": PP, "polymer.contact": 0}).structure.n_sites == 9


def test_the_default_sits_between_the_nearest_refused_case_and_the_nearest_sound_control():
    _rdkit()
    from mace.builder.kinds.polymers import CONTACT_LIMIT
    refused = max(_contacts(_run(k, {**v, **OFF}, s).structure)[0][0] for k, v, s, _ in D1_CASES)
    sound = min(_contacts(_run("polymer.chain", {"polymer.monomer": m, **OFF}).structure)[0][0]
                for m in CONTROLS.values())
    assert abs(refused - NEAREST_REFUSED) < 0.01 and abs(sound - NEAREST_SOUND) < 0.01, (refused, sound)
    assert refused < CONTACT_LIMIT < sound and abs(CONTACT_LIMIT - (refused + sound) / 2) < 0.01


@pytest.mark.parametrize("name", sorted(CONTROLS) + ["PP syndiotactic"])
def test_the_controls_build_and_the_checks_move_no_atom(name):
    _rdkit()
    values = {"polymer.monomer": CONTROLS.get(name, PP)}
    if name == "PP syndiotactic":
        values["polymer.tacticity"] = "syndiotactic"
    on = _run("polymer.chain", values).structure
    off = _run("polymer.chain", {**values, **OFF}).structure
    assert on.numbers == off.numbers and np.array_equal(np.array(on.positions), np.array(off.positions))
    assert _contacts(on)[0][0] > 0.6


def test_the_product_bond_graph_is_the_chains_own(monkeypatch):
    # the bonds the contact rule walks (the RDKit chain's bonds mapped into the cell) are the bonds of the result
    _rdkit()
    from mace.builder import polymers
    seen = []
    real = polymers._check_result
    monkeypatch.setattr(polymers, "_check_result", lambda s, b, *a: (seen.append((s, b)), real(s, b, *a))[1])
    for m in (CONTROLS["PE"], CONTROLS["PS"], PP):
        _run("polymer.chain", {"polymer.monomer": m, "polymer.tacticity": "syndiotactic" if m == PP else "isotactic"})
    _run("polymer.oligomer", {"polymer.monomer": CONTROLS["nylon-6"], "polymer.length": 3})
    assert len(seen) == 4
    for s, bonds in seen:
        g = _graph(s)
        want = {(i, j, img) for i in g for j, img in g[i] if (i, j) < (j, i) or (i == j and img > (0, 0, 0))}
        got = set()
        for i, j, img in bonds:
            img = tuple(img)
            got.add((i, j, img) if (i, j) < (j, i) or (i == j and img > (0, 0, 0)) else (j, i, tuple(-x for x in img)))
        assert got == want


def test_the_copolymer_takes_the_same_check():
    _rdkit()
    r = _refused("polymer.copolymer", {"polymer.monomer_a": PP, "polymer.monomer_b": PP, "polymer.length": 5})
    assert r.axis == "polymer.contact" and re.match(CONTACT_TEXT, r.reason)


def _cli(tmp, *args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(REPO_ROOT), HOME=str(tmp), XDG_CONFIG_HOME=str(tmp / ".config"),
               XDG_DATA_HOME=str(tmp / ".local" / "share"), MACE_CONFIG_DIR=str(tmp / ".config" / "mace"))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", *args, "--no-input"],
                          cwd=str(tmp), env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def test_the_cli_refuses_the_chain_and_takes_the_limit(tmp_path):
    _rdkit()
    r = _cli(tmp_path, "polymer.chain", "--polymer-monomer", PP, "--seed", "7", "--out", "a.extxyz")
    out = r.stdout + r.stderr
    assert r.returncode != 0 and re.search(CONTACT_TEXT, out) and "try syndiotactic" in out, out
    assert not (tmp_path / "a.extxyz").exists()
    pytest.importorskip("ase", reason="the CLI writes the built file with ase")
    r = _cli(tmp_path, "polymer.chain", "--polymer-monomer", PP, "--seed", "7", "--polymer-contact", "0",
             "--out", "b.extxyz")
    assert r.returncode == 0 and (tmp_path / "b.extxyz").is_file(), r.stdout + r.stderr


def _mcp(tmp, kind_id, args):
    from mace import builder
    from mace.builder import mcp
    from mace.gui import history
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    before = history.root()
    history.configure(None)
    try:
        top = mcp.SHARED + ("confirm",)
        return Dispatcher(ServerConfig(root=tmp)).call_tool("builder_run", {
            "kind": builder.get(kind_id).id, "settings": {k: v for k, v in args.items() if k not in top},
            **{k: v for k, v in args.items() if k in top}})
    finally:
        history.configure(before)


def test_mcp_refuses_the_chain_and_takes_the_limit(tmp_path):
    _rdkit()
    pytest.importorskip("ase", reason="MCP writes the built file with ase")
    bad = _mcp(tmp_path, "polymer.chain", {"polymer_monomer": PP, "seed": 7, "output": "a.extxyz"})
    good = _mcp(tmp_path, "polymer.chain", {"polymer_monomer": PP, "seed": 7, "polymer_contact": 0,
                                            "output": "b.extxyz"})
    assert bad.get("isError") is True and re.search(CONTACT_TEXT, json.dumps(bad, ensure_ascii=False)), bad
    assert not good.get("isError"), good
    assert (tmp_path / "b.extxyz").is_file() and not (tmp_path / "a.extxyz").exists()


# --- R456-D-2: R-poly-4's advice ------------------------------------------------------------------------------

@pytest.mark.parametrize("repeats", (1, 2, 3, 4, 6, 8))
def test_pdms_is_told_no_repeats_close_it(repeats):
    _rdkit()
    from mace.builder import polymers
    r = _refused("polymer.chain", {"polymer.monomer": PDMS, "polymer.repeats": repeats})
    m = re.fullmatch(re.escape(polymers.R_POLY_5).replace(r"\{t\}", r"(\d+)"), r.reason)
    assert m and "raise the repeats" not in r.reason and r.axis == "polymer.repeats", r.reason


def test_a_ring_that_winds_keeps_raise_the_repeats_and_closes_when_raised():
    # poly(1,4-cyclohexylene) all-trans is a helix of about 163° per monomer: eleven of them close within
    # ANGLE_TOL, so "raise the repeats" holds for it (reviewer D read it as refused at any count)
    _rdkit()
    from mace.builder import polymers
    r = _refused("polymer.chain", {"polymer.monomer": CYCLOHEXYLENE, "polymer.repeats": 2})
    assert r.reason.endswith("raise the repeats") and r.reason.startswith("The chain closes across the cell only")
    s = _run("polymer.chain", {"polymer.monomer": CYCLOHEXYLENE, "polymer.repeats": 11}).structure
    assert s.n_sites == 11 * 16 and polymers.R_POLY_4.endswith("raise the repeats")


def test_a_winding_backbone_no_cell_closes_gets_r_poly_6(monkeypatch):
    _rdkit()
    from mace.builder import polymers
    monkeypatch.setattr(polymers, "CLOSE_MAX", 8)
    r = _refused("polymer.chain", {"polymer.monomer": CYCLOHEXYLENE, "polymer.repeats": 2})
    m = re.fullmatch(re.escape(polymers.R_POLY_6).replace(r"\{t\}", r"(\d+)").replace(r"\{n\}", "8"), r.reason)
    assert m and 155 <= int(m.group(1)) <= 170, r.reason


def test_a_phenylene_sulfide_curls_too():
    _rdkit()
    from mace.builder import polymers
    r = _refused("polymer.chain", {"polymer.monomer": PPS})
    assert re.fullmatch(re.escape(polymers.R_POLY_5).replace(r"\{t\}", r"(\d+)"), r.reason), r.reason


def test_the_new_texts_are_one_sentence():
    from mace.codes.base import lint_reason
    from mace.builder import crystal, generate, polymers
    fills = dict(i=1234, a="Cl", j=1235, b="Na", d="0.08", r="0.44", limit="0.6", cut="1.34", t="35", n=100,
                 si=12, sj=13)
    for text in (polymers.R_POLY_5, polymers.R_POLY_6, polymers.CONTACT + polymers.CONTACT_HINT,
                 polymers.CONTACT + polymers.CONTACT_OFF, crystal.R_CRY_OVERLAP,
                 generate.R_GEN_1.format(dim=2, g=64, n=10) + generate.R_GEN_1_OVERLAP,
                 generate.SKIPPED.format(n=1000, m=2000, k=10) + generate.SKIPPED_OVERLAP.format(o=1000, limit=0.5)):
        assert lint_reason(text.format(**fills)) == [], text


# --- R456-D-4: Build Crystal --------------------------------------------------------------------------------

D4_CASES = [(225, 5.64, "Na 0.01 0 0; Cl 0.5 0.5 0.5", 0.080, ("Na", 1), ("Na", 1)),
            (225, 5.64, "Na 0 0 0; Cl 0 0 0.02", 0.113, ("Na", 1), ("Cl", 2)),
            (221, 4.0, "Fe 0.02 0.02 0.02", 0.160, ("Fe", 1), ("Fe", 1)),
            (1, 4.0, "C 0 0 0; C 0.01 0 0", 0.040, ("C", 1), ("C", 2))]
CRY_TEXT = (r"Atoms (\d+) \((\w+), site (\d+)\) and (\d+) \((\w+), site (\d+)\) are (\d+\.\d\d) Å apart, under the "
            r"overlap limit 0\.5 × the sum of their bond radii \((\d+\.\d\d) Å\); use a special position, a larger "
            r"merge distance or a lower limit")


def _crystal(group, a, sites, **more):
    v = {"crystal.group": group, "crystal.a": a, "crystal.sites": sites}
    if group == 1:
        v.update({"crystal.b": a, "crystal.c": a, "crystal.alpha": 90.0, "crystal.beta": 90.0, "crystal.gamma": 90.0})
    v.update(more)
    return v


@pytest.mark.parametrize("group,a,sites,reviewer_d,first,second", D4_CASES)
def test_d4_crystals_are_refused_with_the_atoms_their_sites_and_the_distance(group, a, sites, reviewer_d, first,
                                                                             second):
    pytest.importorskip("ase")
    r = _refused("crystal.build", _crystal(group, a, sites), None)
    built = _run("crystal.build", _crystal(group, a, sites, **{"crystal.overlap": 0}), None).structure
    m = re.fullmatch(CRY_TEXT, r.reason)
    assert m and r.axis == "crystal.overlap" and r.value == 0.5, r.reason
    i, j = int(m.group(1)) - 1, int(m.group(4)) - 1
    d = _distance(built, i, j)
    assert abs(d - reviewer_d) < 0.0015 and abs(float(m.group(7)) - d) < 0.006
    assert ((m.group(2), int(m.group(3))), (m.group(5), int(m.group(6)))) == (first, second)


def test_rock_salt_still_builds_and_a_larger_merge_distance_merges_the_site():
    pytest.importorskip("ase")
    s = _run("crystal.build", _crystal(225, 5.64, "Na 0 0 0; Cl 0.5 0.5 0.5"), None).structure
    assert s.n_sites == 8 and abs(min(_distance(s, 0, j) for j in range(1, 8)) - 5.64 / 2) < 1e-6
    off = _run("crystal.build", _crystal(225, 5.64, "Na 0 0 0; Cl 0.5 0.5 0.5", **{"crystal.overlap": 0}), None)
    assert np.array_equal(np.array(s.positions), np.array(off.structure.positions))
    merged = _run("crystal.build", _crystal(225, 5.64, "Na 0.01 0 0; Cl 0.5 0.5 0.5", **{"crystal.symprec": 0.2}),
                  None).structure
    assert merged.n_sites == 8
    assert _run("crystal.build", _crystal(225, 5.64, "Na 0.01 0 0; Cl 0.5 0.5 0.5", **{"crystal.overlap": 0}),
                None).structure.n_sites == 28


def test_the_cli_and_mcp_refuse_the_crystal_and_take_the_limit(tmp_path):
    pytest.importorskip("ase")
    args = ["crystal.build", "--crystal-group", "225", "--crystal-a", "5.64", "--crystal-sites",
            "Na 0.01 0 0; Cl 0.5 0.5 0.5"]
    r = _cli(tmp_path, *args, "--out", "a.cif")
    assert r.returncode != 0 and re.search(CRY_TEXT, r.stdout + r.stderr), r.stdout + r.stderr
    r = _cli(tmp_path, *args, "--crystal-overlap", "0", "--out", "b.cif")
    assert r.returncode == 0 and (tmp_path / "b.cif").is_file(), r.stdout + r.stderr
    v = {"crystal_group": 225, "crystal_a": 5.64, "crystal_sites": "Na 0.01 0 0; Cl 0.5 0.5 0.5"}
    bad = _mcp(tmp_path, "crystal.build", {**v, "output": "c.cif"})
    good = _mcp(tmp_path, "crystal.build", {**v, "crystal_overlap": 0, "output": "d.cif"})
    assert bad.get("isError") is True and re.search(CRY_TEXT, json.dumps(bad, ensure_ascii=False)), bad
    assert not good.get("isError") and (tmp_path / "d.cif").is_file() and not (tmp_path / "c.cif").exists()


# --- R456-D-5: PyXtal candidates ------------------------------------------------------------------------------

D5_CASES = [(2, 64, {"C": 8}, 0.14), (1, 30, {"C": 8}, 0.11), (2, 72, {"Mo": 2, "S": 4}, 0.14)]


def _pyxtal(dim, group, species, **more):
    pytest.importorskip("pyxtal")
    from mace.builder import generate
    v = {"pyxtal.dim": dim, "pyxtal.group": group, "pyxtal.species": species, "pyxtal.count": 5, **more}
    return [s for s, _ in generate.pyxtal(None, v, seed=11)]


def _dmin(s):
    return min(_distance(s, i, j) for i in range(s.n_sites) for j in range(i, s.n_sites))


@pytest.mark.parametrize("dim,group,species,reviewer_d", D5_CASES)
def test_d5_candidates_under_the_limit_are_drawn_again_and_the_others_kept(dim, group, species, reviewer_d):
    off = _pyxtal(dim, group, species, **{"pyxtal.overlap": 0})
    on = _pyxtal(dim, group, species)
    before = [_dmin(s) for s in off]
    assert abs(min(before) - reviewer_d) < 0.01, before
    from mace.builder.fragments import overlap
    for a, b, d in zip(off, on, before):
        assert overlap(b, 0.5) is None and _dmin(b) > 0.5
        if overlap(a, 0.5) is None:                     # a candidate that passes is unchanged
            assert np.array_equal(np.array(a.positions), np.array(b.positions)) and a.numbers == b.numbers
        else:                                           # one under the limit was drawn again
            assert not np.array_equal(np.array(a.positions), np.array(b.positions))


def test_a_3d_group_225_run_is_unchanged():
    off = _pyxtal(3, 225, {"C": 8}, **{"pyxtal.overlap": 0})
    on = _pyxtal(3, 225, {"C": 8})
    assert all(np.array_equal(np.array(a.positions), np.array(b.positions)) for a, b in zip(off, on))


def test_r_gen_1_names_the_closest_atoms_when_no_attempt_passes():
    pytest.importorskip("pyxtal")
    from mace.builder import generate
    from mace.core.refusal import RefusedError
    # a limit no attempt meets: P1 C8 in half the estimated volume, every atom held a whole bond length apart
    v = {"pyxtal.dim": 3, "pyxtal.group": 1, "pyxtal.species": {"C": 8}, "pyxtal.count": 2, "pyxtal.overlap": 1.0,
         "pyxtal.volume_factor": 0.5}
    with pytest.raises(RefusedError) as exc:
        list(generate.pyxtal(None, v, seed=11))
    r = exc.value.refusals[0]
    assert re.fullmatch(r"PyXtal found no 3D structure in group 1 with these atoms after 10 attempts; the closest "
                        r"atoms of its attempts were \d+\.\d\d Å apart, under the overlap limit 1 × the sum of their "
                        r"bond radii \(\d+\.\d\d Å\)", r.reason), r.reason
    assert r.axis == "pyxtal.overlap"


# --- what was built before (CRT-FIX-P456-rev M4, decision 6): a record without the new settings -------------------

def _old_record(tmp, name):
    """The PP chain's record as a build before FIX-P456j wrote it: the same recipe without the two limits (built here
    with the contact check off, then the keys taken out of the recipe's params)."""
    r = _cli(tmp, "polymer.chain", "--polymer-monomer", PP, "--seed", "7", "--polymer-contact", "0", "--out",
             name + ".extxyz")
    assert r.returncode == 0, r.stdout + r.stderr
    side = tmp / (name + ".build.json")
    doc = json.loads(side.read_text(encoding="utf-8"))
    recipe = json.loads(doc["record"]["recipe"])
    for key in ("polymer.contact", "polymer.overlap"):
        recipe["params"].pop(key)
    doc["record"]["recipe"] = json.dumps(recipe, separators=(",", ":"), sort_keys=True)
    side.write_text(json.dumps(doc), encoding="utf-8")
    return side, doc, recipe


def _rebuild(tmp, side):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(REPO_ROOT), HOME=str(tmp), XDG_CONFIG_HOME=str(tmp / ".config"),
               XDG_DATA_HOME=str(tmp / ".local" / "share"), MACE_CONFIG_DIR=str(tmp / ".config" / "mace"))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "rebuild", str(side)], cwd=str(tmp),
                          env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def test_a_record_made_before_the_check_is_refused_with_the_new_setting_named_and_the_way_back(tmp_path):
    _rdkit()
    pytest.importorskip("ase", reason="the CLI writes the built file with ase")
    side, doc, recipe = _old_record(tmp_path, "old")
    r = _rebuild(tmp_path, side)
    out = r.stdout + r.stderr
    assert r.returncode == 2 and "Rebuild: refused" in out and re.search(CONTACT_TEXT, out), out
    assert "Contact limit (polymer.contact) is new since this record; rebuilt at its default 0.6" in out
    assert "Overlap limit (polymer.overlap) is new since this record; rebuilt at its default 0.5" in out
    assert "Add \"polymer.contact\": 0 to this record's recipe to rebuild it as it was" in out
    # that way back works: the recorded structure again (the fingerprint the record holds; a tolerance kind's
    # verdict for an equal fingerprint is within_tolerance, BK38)
    recipe["params"]["polymer.contact"] = 0
    doc["record"]["recipe"] = json.dumps(recipe, separators=(",", ":"), sort_keys=True)
    side.write_text(json.dumps(doc), encoding="utf-8")
    r = _rebuild(tmp_path, side)
    assert r.returncode == 0 and "Rebuild: within_tolerance" in r.stdout, r.stdout + r.stderr
    assert "Contact limit (polymer.contact) is new" not in r.stdout


def test_a_record_with_every_setting_rebuilds_with_no_note(tmp_path):
    _rdkit()
    pytest.importorskip("ase", reason="the CLI writes the built file with ase")
    r = _cli(tmp_path, "polymer.chain", "--polymer-monomer", CONTROLS["PE"], "--seed", "7", "--out", "pe.extxyz")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _rebuild(tmp_path, tmp_path / "pe.build.json")
    assert r.returncode == 0 and r.stdout.strip() == "Rebuild: within_tolerance", r.stdout + r.stderr


# --- F456-180, F456-181 (PB-T3b's T3B-1, T3B-2): a refusal names the package that is missing or broken --------------

#: PB-T3b's blocker (tests/test_bld_optional_deps.py on refactor/117-pb-t3b, the hand-off's reproduction): a
#: sitecustomize that hides (MACE_TEST_HIDE) or breaks (MACE_TEST_BREAK) a package for the child process
BLOCKER = '''import importlib.machinery
import os
import sys

_HIDE = frozenset(n for n in os.environ.get("MACE_TEST_HIDE", "").split(",") if n)
_BREAK = frozenset(n for n in os.environ.get("MACE_TEST_BREAK", "").split(",") if n)


class _BrokenLoader:
    def create_module(self, spec):
        raise ImportError("broken wheel")

    def exec_module(self, module):
        pass


class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.partition(".")[0]
        if top in _HIDE:
            raise ModuleNotFoundError("No module named %r" % fullname, name=fullname)
        if top in _BREAK:
            return importlib.machinery.ModuleSpec(fullname, _BrokenLoader(), is_package=True)
        return None


sys.meta_path.insert(0, _Blocker())
'''
PYXTAL_ARGS = ("generate.pyxtal", "--pyxtal-group", "225", "--pyxtal-species", "Na=4", "--pyxtal-species", "Cl=4",
               "--out", "G")
MOLXTAL_ARGS = ("generate.pyxtal_molecular", "--molxtal-smiles", "O", "--molxtal-z", "4", "--molxtal-group", "14",
                "--out", "M")


@pytest.mark.parametrize("how", ["broken", "missing"])
@pytest.mark.parametrize("package,args", [("pyxtal", MOLXTAL_ARGS), ("pymatgen", MOLXTAL_ARGS),
                                          ("pymatgen", PYXTAL_ARGS)],
                         ids=["pyxtal-molecular", "pymatgen-molecular", "pymatgen-pyxtal"])
def test_the_refusal_names_the_package_that_is_missing_or_broken(tmp_path, package, args, how):
    pytest.importorskip("pyxtal")
    pytest.importorskip("rdkit")
    from mace import builder
    from mace.builder import deps
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "sitecustomize.py").write_text(BLOCKER, encoding="utf-8")
    probe = deps.COMPONENTS[package]
    want = deps.MISSING_PACKAGE.format(kind=builder.get(args[0]).title, package=probe.target, hint=probe.hint)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=os.pathsep.join([str(blocker), str(REPO_ROOT)]), HOME=str(tmp_path),
               XDG_CONFIG_HOME=str(tmp_path / ".config"), XDG_DATA_HOME=str(tmp_path / ".local" / "share"),
               MACE_CONFIG_DIR=str(tmp_path / ".config" / "mace"), MACE_SITE_CONFIG=str(tmp_path / "site.toml"),
               **{("MACE_TEST_BREAK" if how == "broken" else "MACE_TEST_HIDE"): probe.target})
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", *args, "--no-input"],
                       cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=600,
                       stdin=subprocess.DEVNULL)
    lines = [x for x in r.stderr.splitlines() if x.startswith("mace build run: ")]
    assert r.returncode == 2 and "Traceback" not in r.stderr, (r.returncode, r.stderr[-2000:])
    assert lines == [f"mace build run: {want}"], r.stderr[-2000:]
