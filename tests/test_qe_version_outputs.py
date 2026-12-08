"""Quantum ESPRESSO 7.3.1, 7.3 and 7.2 feature checks against the 7.4.1 reference (decision 50), replayed.

``tests/data/qe/versions/`` holds, per build and case, the input MACE wrote once with the reference site and the
outputs of the same input run on that build (README.md says how). ``VERDICTS.json`` gives one row per (feature,
case, build); this file derives every row again from the committed outputs alone: pw.x's own lines by the regular
expressions below, the reader comparison through ``mace.codes.qe.read.extract``, and the version through
``detect_version``. The rules (``VERDICTS.json`` ``about``): the energy within 10 x conv_thr (a relaxation whose
BFGS counts differ: within etot_conv_thr), final positions within 1e-4 Angstrom, final lattice lengths within the
case's bound, the magnetizations as printed, the feature's marker lines, and every value MACE reads equal or a
float within the bound of its quantity (``BOUNDS``)."""
import gzip
import json
import lzma
import math
import re
import shutil
from pathlib import Path

import pytest

from conftest import REPO_ROOT

DATA = REPO_ROOT / "tests" / "data" / "qe" / "versions"
REFERENCE = "7.4.1"
CHECKED = ("7.2", "7.3", "7.3.1")
RY_EV = 13.605693122994
RY_BOHR_EV_A = 25.71104309541616          # 1 Ry/bohr in eV/Angstrom
BOHR = 0.529177210903
POS_TOL = 1e-4
#: case -> (feature, material, axes, kind, marker regular expressions, lattice bound in Angstrom or None)
CASES = {
    "d_sp": ("SP", "diamond, PBE-D3BJ", ["dimensionality:3", "method:PBE-D3BJ", "spin_mode:collinear"], "sp",
             [r"^!\s+total energy", r"DFT-D3 Dispersion"], None),
    "d_relax": ("OPT", "diamond, relax", ["dimensionality:3", "method:PBE-D3BJ", "opt:atoms"], "relax",
                [r"bfgs converged", r"Final energy"], None),
    "d_vcrelax": ("OPT", "diamond, vc-relax", ["dimensionality:3", "method:PBE-D3BJ", "opt:cell"], "vcrelax",
                  [r"bfgs converged", r"Final enthalpy", r"Begin final coordinates"], 1e-3),
    "d_hse": ("SP", "diamond, HSE06-D3BJ", ["dimensionality:3", "method:HSE06-D3BJ"], "sp",
              [r"^!!\s+total energy", r"EXX self-consistency reached"], None),
    "hbn_vc": ("OPT", "hBN monolayer, vc-relax 2Dxy", ["dimensionality:2", "method:PBE-D3BJ", "opt:cell"], "vcrelax",
               [r"The code is running with the 2D cutoff", r"bfgs converged", r"Final enthalpy"], 2e-3),
    "pa_sp": ("SP", "trans-polyacetylene, 1D", ["dimensionality:1", "method:PBE-D3BJ"], "sp",
              [r"^!\s+total energy"], None),
    "ec_0d": ("SP", "ethylene carbonate, 0D", ["dimensionality:0", "method:PBE"], "sp",
              [r"[Mm]artyna-[Tt]uckerman", r"^!\s+total energy"], None),
    "fe_sp": ("SP", "bcc Fe, ferromagnetic", ["dimensionality:3", "method:PBE", "spin_mode:collinear"], "sp",
              [r"^!\s+total energy", r"total magnetization", r"absolute magnetization"], None),
    "nio_follow": ("SP", "NiO, antiferromagnetic", ["dimensionality:3", "method:PBE", "spin_mode:collinear"], "sp",
                   [r"^!\s+total energy", r"absolute magnetization", r"Magnetic moment per site"], None),
}
#: keys of the reader that depend on the run, not on what pw.x computed
COMMON = ("wall_time_s",)


# ---------------------------------------------------------------- the committed files
def _files(build, case):
    d = DATA / build / case
    pwi = next(d.glob("*.pwi"))
    pwo = pwi.with_suffix(".pwo.xz")
    xml = pwi.with_suffix(".xml.gz")
    return pwi, pwo, (xml if xml.exists() else None)


def output_text(path):
    data = path.read_bytes()
    return (lzma.decompress(data) if path.suffix == ".xz" else data).decode("utf-8", "replace")


def _nl_float(text, key):
    m = re.search(r"^\s*%s\s*=\s*([-+0-9.eEdD]+)" % key, text, re.M)
    return float(m.group(1).replace("d", "e").replace("D", "e")) if m else None


def _energy(text, kind, hybrid):
    pat = {"relax": r"Final energy\s*=\s*([-0-9.]+)\s*Ry", "vcrelax": r"Final enthalpy\s*=\s*([-0-9.]+)\s*Ry"}.get(
        kind, r"^!!\s*total energy\s*=\s*([-0-9.]+)\s*Ry" if hybrid else r"^!\s*total energy\s*=\s*([-0-9.]+)\s*Ry")
    m = re.findall(pat, text, re.M)
    return float(m[-1]) if m else None


def _bfgs(text):
    m = re.findall(r"bfgs converged in\s+(\d+) scf cycles and\s+(\d+) bfgs steps", text)
    return [int(x) for x in m[-1]] if m else None


def _input_cell(pwi_text):
    return [[float(x) for x in l.split()] for l in pwi_text.split("CELL_PARAMETERS angstrom\n")[1].splitlines()[:3]]


def _final(text, pwi_text):
    """(cell rows in Angstrom, [(label, Cartesian position in Angstrom)]) of 'Begin final coordinates', or None."""
    if "Begin final coordinates" not in text:
        return None
    blk = text.split("Begin final coordinates")[1].split("End final coordinates")[0]
    cell = _input_cell(pwi_text)
    m = re.search(r"CELL_PARAMETERS \((alat=\s*([0-9.]+)|angstrom|bohr)\)\n((?:.*\n){3})", blk)
    if m:
        f = float(m.group(2)) * BOHR if m.group(2) else (BOHR if m.group(1) == "bohr" else 1.0)
        cell = [[float(x) * f for x in l.split()] for l in m.group(3).strip().splitlines()]
    m = re.search(r"ATOMIC_POSITIONS \((\w+)\)\n((?:\s*[A-Z][A-Za-z0-9_]*(?:\s+[-0-9.eE]+){3}.*\n)+)", blk)
    pos = []
    for l in m.group(2).strip().splitlines():
        p = l.split()
        v = [float(x) for x in p[1:4]]
        if m.group(1) == "crystal":
            v = [sum(v[i] * cell[i][j] for i in range(3)) for j in range(3)]
        elif m.group(1) == "bohr":
            v = [x * BOHR for x in v]
        pos.append((p[0], v))
    return cell, pos


def _mags(text):
    t = re.findall(r"total magnetization\s*=\s*([-0-9.]+)", text)
    a = re.findall(r"absolute magnetization\s*=\s*([-0-9.]+)", text)
    return [t[-1] if t else None, a[-1] if a else None]


def _flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flat(v, (p + "." if p else "") + str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _flat(v, "%s[%d]" % (p, i))
    else:
        yield p, o


def readings(build, case, work):
    """``extract`` of one committed run, from a copy of its input, output and (when committed) XML in ``work``."""
    from mace.codes.qe import read
    pwi, pwo, xml = _files(build, case)
    work.mkdir(parents=True)
    shutil.copy(pwi, work / pwi.name)
    out = work / pwi.with_suffix(".pwo").name
    out.write_bytes(lzma.decompress(pwo.read_bytes()))
    if xml is not None:
        (work / pwi.with_suffix(".xml").name).write_bytes(gzip.decompress(xml.read_bytes()))
    return dict(_flat(read.extract(out, "m", "c")))


def bounds(pwi_text, case):
    """The bound of each quantity MACE reads (key pattern -> absolute bound, or a relative bound as ("rel", x)),
    from the input's own thresholds: an energy 10 x conv_thr, an eigenvalue sqrt(conv_thr) (the error of a
    level is first order in the density error, the energy's second order), a force forc_conv_thr, a stress
    press_conv_thr (0.5 kbar), a magnetization half its printed digit, a position 1e-4 Angstrom, a length the
    case's lattice bound."""
    conv = _nl_float(pwi_text, "conv_thr")
    e_ry = 10 * conv
    lev_ry = math.sqrt(conv)
    lat = CASES[case][5] or POS_TOL
    force = (_nl_float(pwi_text, "forc_conv_thr") or 1e-3) * RY_BOHR_EV_A
    return [(r"(total_energy\w*|d3_dispersion_energy)_au", e_ry / 2), (r"(total_energy\w*|d3_dispersion_energy)_ev",
             e_ry * RY_EV), (r"qe_basis_drift_mev_per_atom", e_ry * RY_EV * 1000), (r"fermi_energy_au", lev_ry / 2),
            (r"(alpha_|beta_)?band_gap", lev_ry * RY_EV), (r"qe_(total|absolute)_magnetization_mub", 0.005),
            (r"qe_site_magnetic_moments\[\d+\]", 0.005), (r"qe_final_max_force_ev_per_a", force),
            (r"qe_final_(pressure|stress)_gpa(\[\d+\])*", 0.05), (r"atomic_positions\[\d+\]\.[xyz]", POS_TOL),
            (r"primitive_[abc]", lat), (r"primitive_(alpha|beta|gamma)", math.degrees(lat / 2.5)),
            (r"primitive_cell_(volume|area)|density", ("rel", 3 * lat / 2.5))]


def _bound_of(key, table):
    for pat, b in table:
        if re.fullmatch(pat, key):
            return b
    return None


def derive(build, case, work):
    """One row's measured lines, checks, reader differences and verdict, from the committed files alone."""
    feature, material, axes, kind, markers, lat_tol = CASES[case]
    pwi, pwo, _ = _files(build, case)
    tpwi, tpwo, _ = _files(REFERENCE, case)
    itext = pwi.read_text(encoding="utf-8")
    text, ttext = output_text(pwo), output_text(tpwo)
    from mace import codes
    hybrid = "input_dft = 'HSE'" in itext
    conv, etot = _nl_float(itext, "conv_thr"), _nl_float(itext, "etot_conv_thr") or 1e-4
    m = {"energy_ry": _energy(text, kind, hybrid), "twin_energy_ry": _energy(ttext, kind, hybrid),
         "bfgs": _bfgs(text), "twin_bfgs": _bfgs(ttext), "magnetization": _mags(text), "twin_magnetization": _mags(ttext)}
    m["energy_bound_ry"] = 10 * conv if kind == "sp" or m["bfgs"] == m["twin_bfgs"] else etot
    checks = {"input": pwi.read_bytes() == tpwi.read_bytes(), "job_done": "JOB DONE." in text,
              "energy": None not in (m["energy_ry"], m["twin_energy_ry"])
              and abs(m["energy_ry"] - m["twin_energy_ry"]) <= m["energy_bound_ry"]}
    if kind != "sp":
        f, tf = _final(text, itext), _final(ttext, itext)
        checks["positions"] = f is not None and tf is not None and [a for a, _ in f[1]] == [a for a, _ in tf[1]]
        if checks["positions"]:
            m["positions_max_A"] = max(math.dist(a, b) for (_, a), (_, b) in zip(f[1], tf[1]))
            checks["positions"] = m["positions_max_A"] <= POS_TOL
        if kind == "vcrelax" and f is not None and tf is not None:
            m["lattice_A"] = [math.sqrt(sum(x * x for x in r)) for r in f[0]]
            m["twin_lattice_A"] = [math.sqrt(sum(x * x for x in r)) for r in tf[0]]
            m["lattice_bound_A"] = lat_tol
            ok = max(abs(a - b) for a, b in zip(m["lattice_A"], m["twin_lattice_A"])) <= lat_tol
            if "dimensionality:2" in axes:                      # 2Dxy: the vacuum length is not relaxed
                ok = ok and abs(m["lattice_A"][2] - math.sqrt(sum(x * x for x in _input_cell(itext)[2]))) < 1e-9
            checks["lattice"] = ok
    checks["magnetization"] = all(None not in (a, b) and float(a) == float(b)  # "-0.00" is 0.00
                                  for a, b in zip(m["magnetization"], m["twin_magnetization"]))
    m["markers_missing"] = [p for p in markers if not re.search(p, text, re.M)]
    checks["markers"] = not m["markers_missing"]
    ex, tex = readings(build, case, work / "build"), readings(REFERENCE, case, work / "twin")
    table, numerical, differences = bounds(itext, case), {}, []
    for k in sorted(set(ex) | set(tex)):
        a, b = ex.get(k, "<absent>"), tex.get(k, "<absent>")
        if a == b or k in COMMON:
            continue
        bound = _bound_of(k, table)
        if isinstance(a, float) and isinstance(b, float) and bound is not None:
            delta = abs(a - b) / max(abs(b), 1e-300) if isinstance(bound, tuple) else abs(a - b)
            limit = bound[1] if isinstance(bound, tuple) else bound
            if delta <= limit:
                fam = re.sub(r"\[\d+\]", "[]", k)
                n, worst, _ = numerical.get(fam, (0, 0.0, limit))
                numerical[fam] = (n + 1, max(worst, delta), limit)
                continue
            differences.append({"path": "extract." + k, "kind": "value", "class": "numerical",
                                "build": a, "twin": b})
        elif "<absent>" in (a, b):
            differences.append({"path": "extract." + k, "kind": "only_twin" if a == "<absent>" else "only_build",
                                "class": "not_printed", "build": a, "twin": b})
        else:
            differences.append({"path": "extract." + k, "kind": "value", "class": "misread", "build": a, "twin": b})
    return {"feature": feature, "material": material, "case": case, "version": codes.get("qe").detect_version(text),
            "twin_version": codes.get("qe").detect_version(ttext), "axes": axes,
            "verdict": "supported" if all(checks.values()) and not differences else "difference",
            "checks": checks, "measured": m, "differences": differences,
            "numerical": {k: list(v) for k, v in sorted(numerical.items())}}


# ---------------------------------------------------------------- the tests
def _verdicts():
    return json.loads((DATA / "VERDICTS.json").read_text(encoding="utf-8"))


def _rows():
    return _verdicts()["rows"]


def _id(row):
    return "%s-%s" % (row["case"], row["version"])


def test_every_case_ran_on_every_checked_build_and_nothing_else():
    rows = _rows()
    assert sorted((r["case"], r["version"]) for r in rows) == sorted((c, v) for c in CASES for v in CHECKED)
    assert {r["verdict"] for r in rows} <= {"supported", "difference"}
    for r in rows:
        feature, material, axes, *_ = CASES[r["case"]]
        assert (r["feature"], r["material"], r["axes"]) == (feature, material, axes), _id(r)
        assert r["output"] == "%s/%s/%s" % (r["version"], r["case"], _files(r["version"], r["case"])[1].name)
        assert r["twin"] == "%s/%s/%s" % (REFERENCE, r["case"], _files(REFERENCE, r["case"])[1].name)


@pytest.mark.parametrize("row", _rows(), ids=_id)
def test_the_version_is_the_banners(row):
    from mace import codes
    qe = codes.get("qe")
    assert qe.detect_version(output_text(DATA / row["output"])) == row["version"]
    assert qe.detect_version(output_text(DATA / row["twin"])) == REFERENCE


@pytest.mark.parametrize("row", _rows(), ids=_id)
def test_the_verdict_follows_from_the_committed_outputs(row, tmp_path):
    got = derive(row["version"], row["case"], tmp_path)
    assert got["checks"] == row["checks"], _id(row)
    assert got["measured"] == row["measured"], _id(row)
    assert got["differences"] == row["differences"], _id(row)
    # within-bound floats: which ones differ in the last digits depends on the platform's numpy and spglib, so the
    # recorded summary is information; every one found here is inside its bound (else it is a difference above)
    assert all(worst <= limit for _, worst, limit in got["numerical"].values()), _id(row)
    assert got["verdict"] == row["verdict"]
    if row["verdict"] == "difference":
        assert row["reason"].startswith("QE %s " % row["version"]), _id(row)
    assert all(d["class"] != "misread" for d in row["differences"]), _id(row)


def test_the_manifest_lists_every_file_with_its_digest():
    import hashlib
    man = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    on_disk = sorted(str(p.relative_to(DATA)).replace("\\", "/") for p in DATA.rglob("*")
                     if p.is_file() and p.parent != DATA)
    assert sorted(man["files"]) == on_disk
    total = 0
    for rel, f in man["files"].items():
        data = (DATA / rel).read_bytes()
        assert len(data) == f["bytes"] <= 64 * 1024 and hashlib.sha256(data).hexdigest() == f["sha256"], rel
        total += len(data)
    assert total + sum(p.stat().st_size for p in DATA.iterdir() if p.is_file()) <= 1024 * 1024
