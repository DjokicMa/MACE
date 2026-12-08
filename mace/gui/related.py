"""The structure a document without one of its own came from (1.1.6).

A band or DOS plot, a volume, an IR/Raman spectrum, a properties deck or a
job log has no atoms of its own, but it was made from a CRYSTAL run that has.
The GUI's side panels (Atoms, Coordination, the Inspector's Structure and
Cell) show that run's structure, read-only and labeled with where it came
from, instead of whatever structure was focused before.

The run is found by name, as the rest of MACE links a run's files
(``Crystal_d3/d3_bz.output_for``, ``results.partner``):

0. ``<stem>.out`` beside the file when it holds a geometry (the FREQ run of
   ``<stem>_IRSPEC.DAT``, the run of a job log ``<stem>-<jobid>.o``);
1. the material's SCF run (``<material>_sp.out``, ``_opt.out``, ``.out``) in
   the same folder, the folder above, or a folder beside it;
2. the properties run itself (``<stem>.out`` with no SCF geometry: CRYSTAL's
   properties program prints the cell and the atoms in Angstrom);
3. the material's deck (``<material>.d12``, ``_sp.d12``, ``_opt.d12``);
4. the one CRYSTAL output with a geometry in the file's folder;
5. a cube's own atoms (its header).

Two or more candidates at the first tier that has any is ambiguous: the
answer lists them and picks none (the page offers a choice) unless ``pick``
names one of them. Nothing here writes a file."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from mace.codes.crystal.numbers import fortran_float

# a data file's name minus what the run's stem does not carry (BOLTZTRA's files in both cases: CRYSTAL writes .dat,
# the example suite and a renamed copy hold .DAT)
_SUFFIXES = (".BAND.DAT", ".band.band.dat", "_band.dat", ".DOSS.DAT", "_doss.dat", "_IRSPEC.DAT", "_RAMSPEC.DAT",
             ".SEEBECK.dat", ".SIGMAS.dat", ".SIGMA.dat", ".KAPPA.dat", ".TDF.dat",
             ".SEEBECK.DAT", ".SIGMAS.DAT", ".SIGMA.DAT", ".KAPPA.DAT", ".TDF.DAT",
             "_DENS.CUBE", "_POT.CUBE", "_SPIN.CUBE", "_WAN.CUBE", "_DENS_CUBE.DAT", "_POT_CUBE.DAT", "_SPIN_CUBE.DAT",
             "_CUBE.DAT", ".CUBE", ".cube", ".f25", ".d3", ".DAT", ".dat", ".out", ".log", ".txt")
_JOBLOG = re.compile(r"^(?P<stem>.+)-\d+\.(?:o|e|out|err|log)$")
# a properties run's tag: <material>_<tag> (the first that fits: "_charge_pato" and "_xfac_pato" before "_pato")
_TAGS = ("_charge_pato", "_xfac_pato", "_band", "_doss", "_dos", "_dens", "_pot", "_spin", "_echg", "_ech3", "_pot3", "_pato", "_wan", "_freq",
         "_transport", "_boltz", "_charge+potential", "_charge", "_potential", "_bands", "_ir", "_raman", "_sp", "_opt",
         "_orbitals", "_coop", "_xfac", "_spolbp_ref", "_spolbp_pol", "_spolbp")
_SCF = ("{m}_sp.out", "{m}_opt.out", "{m}_SP.out", "{m}_OPT.out", "{m}.out", "{m}_freq.out", "{m}_FREQ.out")
_DECKS = ("{m}.d12", "{m}_sp.d12", "{m}_opt.d12", "{m}_SP.d12", "{m}_OPT.d12")
_SIBLING_DIRS_MAX = 200
_CUBE_NAMES = re.compile(r"(\.cube|_CUBE\.DAT|\.CUBE)$", re.I)


def stems(path: Path) -> List[str]:
    """The run stems a file's name (and, for a generic name, its folder's) can carry, most specific first."""
    name = path.name
    out: List[str] = []
    m = _JOBLOG.match(name)
    if m:
        out.append(m.group("stem"))
    for suf in _SUFFIXES:
        if name.endswith(suf) and len(name) > len(suf):
            out.append(name[: -len(suf)])
            break
    # CRYSTAL's own generic names (DENS_CUBE.DAT, 1_WAN.CUBE, fort.25): the folder is the run
    out.append(path.parent.name)
    seen, uniq = set(), []
    for s in out:
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def material_of(stem: str) -> str:
    for tag in _TAGS:
        if stem.lower().endswith(tag) and len(stem) > len(tag):
            return stem[: -len(tag)]
    return stem


def _dirs(path: Path) -> List[Path]:
    """The file's folder, the one above, and the folders beside the file's folder (a workflow's steps)."""
    d = path.parent
    out = [d]
    if d.parent != d:
        out.append(d.parent)
        try:
            sib = sorted(x for x in d.parent.iterdir() if x.is_dir() and x != d and not x.name.startswith("."))
        except OSError:
            sib = []
        out.extend(sib[:_SIBLING_DIRS_MAX])
    return out


def _uniq(paths):
    seen, out = set(), []
    for p in paths:
        try:
            k = p.resolve()
        except OSError:
            continue
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


_PROPS_OUT_MAX = 48 * 1024 * 1024     # bytes (the 400 000-line guard, at ~120 bytes a line)


def _props_geometry(path: Path) -> Optional[Dict[str, Any]]:
    """(cell Å, cart Å, numbers, dim) from a CRYSTAL properties output: its last
    DIRECT LATTICE VECTOR COMPONENTS block and the atom table under it."""
    from .structures import _out_dimensionality
    # a properties output is small; a huge .out beside the data (a long SCF
    # log, 2 GB) is not read whole for the panel context (it took minutes)
    try:
        if path.stat().st_size > _PROPS_OUT_MAX:
            return None
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    if len(lines) > 400000:
        return None
    at = [k for k, ln in enumerate(lines) if "DIRECT LATTICE VECTOR COMPONENTS (ANGSTROM)" in ln]
    if not at:
        return None
    k = at[-1]
    try:
        cell = np.array([[float(x) for x in lines[k + 1 + i].split()[:3]] for i in range(3)])
    except (ValueError, IndexError):
        return None
    head = next((j for j in range(k, min(len(lines), k + 80)) if re.match(r"^\s*ATOM\s+N\.AT\.\s+SHELL\s+X\(A\)", lines[j])), None)
    if head is None:
        return None
    numbers, cart = [], []
    for ln in lines[head + 2:]:
        p = ln.split()
        if not p or ln.lstrip().startswith("*"):
            break
        try:
            numbers.append(int(p[1]) % 100)
            # CRYSTAL prints a three-digit exponent without the E (-1.21-100)
            cart.append([fortran_float(p[4]), fortran_float(p[5]), fortran_float(p[6])])
        except (ValueError, IndexError):
            break
    if not numbers or abs(np.linalg.det(cell)) < 1e-6:
        return None
    dim = _out_dimensionality(lines)
    return {"cell": cell, "cart": np.array(cart), "numbers": numbers, "pbc": [i < dim for i in range(3)]}


def _cube_geometry(path: Path) -> Optional[Dict[str, Any]]:
    """A Gaussian cube's own atoms and cell (Bohr in the file), read from its header only."""
    from mace.constants import BOHR_TO_ANGSTROM as bohr
    try:
        with open(path, errors="replace") as fh:
            head = [fh.readline() for _ in range(6)]
            n = abs(int(head[2].split()[0]))
            if n > 100000:
                return None
            vox = [[float(x) for x in head[3 + i].split()[:4]] for i in range(3)]
            rows = [fh.readline().split() for _ in range(n)]
    except (OSError, ValueError, IndexError):
        return None
    try:
        cell = np.array([[abs(v[0]) * v[1] * bohr, abs(v[0]) * v[2] * bohr, abs(v[0]) * v[3] * bohr] for v in vox])
        numbers = [int(float(r[0])) % 100 for r in rows]
        cart = np.array([[float(r[2]) * bohr, float(r[3]) * bohr, float(r[4]) * bohr] for r in rows])
    except (ValueError, IndexError):
        return None
    if not numbers or abs(np.linalg.det(cell)) < 1e-9:
        return None
    return {"cell": cell, "cart": cart, "numbers": numbers, "pbc": [True, True, True]}


def _geometry_payload(g: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    from .structures import _payload
    return _payload(g["cell"], None, g["cart"], g["numbers"], g["pbc"], source)


def projections(path: Path, symbols: List[str]) -> Optional[List[Dict[str, Any]]]:
    """A DOSS plot's projections and the atoms each covers: the .d3's ``#EL orbital``
    labels, by element (the atoms of that element). None when there is no DOSS deck."""
    name = path.name
    if not (name.endswith((".DOSS.DAT", "_doss.dat", ".d3", ".f25")) or "doss" in name.lower()):
        return None
    cands = []
    for s in stems(path):
        cands += [path.parent / f"{s}.d3", path.parent / f"{material_of(s)}_doss.d3"]
    deck = next((c for c in cands if c.is_file()), None)
    if deck is None:
        return None
    try:
        text = deck.read_text(errors="replace").splitlines()
    except OSError:
        return None
    k = next((i for i, ln in enumerate(text) if ln.strip().upper().startswith("DOSS")), None)
    if k is None:
        return None
    out = []
    lower = [s.lower() for s in symbols]
    for ln in text[k + 2:]:
        if ln.strip().upper().startswith("END"):
            break
        if "#" not in ln:
            continue
        label = ln[ln.find("#") + 1:].strip()
        if not label:
            continue
        parts = label.split()
        el = parts[0].capitalize()
        orb = " ".join(parts[1:]).lower() or "all"
        atoms = [i for i, s in enumerate(lower) if s == el.lower()]
        out.append({"label": f"{el} ({orb})", "element": el, "orbital": orb, "atoms": atoms})
    return out or None


def find(path: Path, *, inside: Callable[[Path], Optional[str]], has_geometry: Callable[[Path], bool],
         payload: Callable[[Path], Optional[Dict[str, Any]]], pick: Optional[str] = None) -> Dict[str, Any]:
    """What the side panels show for ``path``: ``{"state": "found"|"ambiguous"|"none",
    "source": rel, "via": why, "candidates": [{"path", "via"}], "structure": payload,
    "projections": [...]}``. ``inside(p)`` is p's served-relative path or None;
    ``has_geometry(p)`` whether a CRYSTAL output holds a geometry; ``payload(p)`` the
    GUI's structure payload of an output or deck (None when it has none)."""
    path = Path(path)
    tiers: List[List[Tuple[Path, str]]] = []
    st = stems(path)
    dirs = _dirs(path)

    def existing(names, where):
        out = []
        for d in where:
            for n in names:
                p = d / n
                if p.is_file() and p != path and inside(p) is not None:
                    out.append(p)
        return _uniq(out)

    # 0. the run of the same stem, beside the file
    t0 = [p for p in existing([f"{s}.out" for s in st], dirs[:2]) if has_geometry(p)]
    if path.suffix.lower() in (".out", ".log") and has_geometry(path):
        t0 = [path]
    tiers.append([(p, "its own run" if p == path else "the run of the same name") for p in t0])
    # 1. the material's SCF run
    mats = []
    for s in st:
        m = material_of(s)
        if m not in mats:
            mats.append(m)
    # (the nearest first: the file's folder, the one above, then the folders beside it)
    for where, why in ((dirs[:1], "the SCF run of the same material"), (dirs[1:2], "the SCF run of the same material, a folder up"),
                       (dirs[2:], "the SCF run of the same material, in a folder beside it")):
        t1 = [p for p in existing([n.format(m=m) for m in mats for n in _SCF], where) if has_geometry(p) and p not in t0]
        tiers.append([(p, why) for p in t1])
    # 2. the properties run itself: its cell and atoms
    t2 = [p for p in existing([f"{s}.out" for s in st], dirs[:2]) if not has_geometry(p)]
    t2 += [p for p in existing([n for n in (f"{path.parent.name}.out",)], [path.parent]) if not has_geometry(p) and p not in t2]
    if path.suffix.lower() == ".out" and not has_geometry(path):
        t2 = [path]                                     # a properties output: its own cell and atoms
    tiers.append([(p, "its own cell and atoms" if p == path else "the properties run that wrote it") for p in _uniq(t2)])
    writer = tiers[-1]                                  # tier 2: settles a tier above it that finds several runs
    # 3. the material's deck
    t3 = existing([n.format(m=m) for m in mats for n in _DECKS], dirs[:2])
    tiers.append([(p, "the deck of the same material") for p in t3])
    # 4. the one output in the folder (for CRYSTAL's own file names only: a README beside three runs is no run's)
    crystal_named = path.name.startswith("fort.") or path.suffix.lower() in (".dat", ".cube", ".f25", ".d3", ".o", ".e")
    outs: List[Path] = []
    if crystal_named:
        try:
            outs = sorted(p for p in path.parent.glob("*.out") if p != path and inside(p) is not None)[:20]
        except OSError:
            outs = []
    tiers.append([(p, "the output in the same folder") for p in outs if has_geometry(p)])

    def rel(p):
        return inside(p)

    def load(p: Path) -> Optional[Dict[str, Any]]:
        s = None
        if p.suffix.lower() == ".out" and not has_geometry(p):
            g = _props_geometry(p)
            if g:
                s = _geometry_payload(g, {"kind": "out", "path": str(p), "properties": True})
        else:
            try:
                s = payload(p)
            except Exception:  # noqa: BLE001 - an unreadable candidate is skipped, never an error here
                s = None
        if s is not None:
            s = dict(s)
            s["path"] = rel(p)
        return s

    def answer(state, p=None, via=None, cands=(), structure=None):
        out = {"path": inside(path), "state": state, "source": rel(p) if p is not None else None, "via": via,
               "candidates": [{"path": rel(c), "via": w} for c, w in cands], "structure": structure, "projections": None}
        if structure:
            out["projections"] = projections(path, structure.get("symbols") or [])
        return out

    if pick:
        for tier in tiers:
            for p, why in tier:
                if rel(p) == pick:
                    s = load(p)
                    if s:
                        return answer("found", p, why + " (picked)", [c for t in tiers for c in t], s)
    for tier in tiers:
        good = [(p, why) for p, why in tier]
        if not good:
            continue
        if len(good) > 1:
            # several SCF runs of the material, and exactly one properties run that wrote the file: that run
            s = load(writer[0][0]) if len(writer) == 1 and tier is not writer else None
            if s:
                return answer("found", writer[0][0], writer[0][1], good + writer, s)
            return answer("ambiguous", cands=good)
        p, why = good[0]
        s = load(p)
        if s:
            return answer("found", p, why, good, s)
    # 5. a cube's own atoms
    if _CUBE_NAMES.search(path.name):
        g = _cube_geometry(path)
        if g:
            return answer("found", path, "the atoms in its header", [], _geometry_payload(g, {"kind": "cube", "path": str(path)}))
    return answer("none")


def _last_spin_text(p: Path) -> Optional[str]:
    """The text from the last "ALPHA-BETA ELECTRONS" line of an output to its end (memory-mapped:
    a large output is never read whole), or None when it has none."""
    import mmap
    try:
        with open(p, "rb") as fh:
            if p.stat().st_size == 0:
                return None
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                # the block's own header: the line before "MULLIKEN POPULATION ANALYSIS" (SPINLOCK's
                # "ALPHA-BETA ELECTRONS LOCKED TO ..." is not one)
                end = len(mm)
                for _ in range(10_000):
                    i = mm.rfind(b"ALPHA-BETA ELECTRONS", 0, end)
                    if i < 0:
                        return None
                    if re.match(rb"ALPHA-BETA ELECTRONS[ \t]*\r?\n[ \t]*MULLIKEN POPULATION ANALYSIS", mm[i:i + 200]):
                        text = mm[i:i + 4_000_000].decode("utf-8", "replace")
                        nxt = text.find("ALPHA-BETA ELECTRONS", 20)
                        return text if nxt < 0 else text[:nxt]
                    end = i
                return None
    except (OSError, ValueError):
        return None


def _closed_shell(p: Path) -> bool:
    """Whether a CRYSTAL output says its run is closed-shell: its first "TYPE OF CALCULATION" line
    reads RESTRICTED CLOSED SHELL (memory-mapped; False when it has none or cannot be read)."""
    import mmap
    try:
        with open(p, "rb") as fh:
            if p.stat().st_size == 0:
                return False
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                i = mm.find(b"TYPE OF CALCULATION :")
                return i >= 0 and re.match(rb"TYPE OF CALCULATION :\s*RESTRICTED CLOSED SHELL", mm[i:i + 80]) is not None
    except (OSError, ValueError):
        return False


def spins(path: Path, *, inside: Callable[[Path], Optional[str]]) -> Dict[str, Any]:
    """/api/spins: the Mulliken spin moment of every atom (the Magnetic style), from the final
    ALPHA-BETA Mulliken block of the run: ``path`` itself when it is an output, else the output
    of the same stem beside it (as find's first tier); a magnetic CIF: its own moments (μB). ``{"state": "ok", "source", "values",
    "symbols", "closed"}`` or ``{"state": "none", "reason"}`` (with ``"closed": True`` when the
    output has no block because its run is RESTRICTED CLOSED SHELL)."""
    from mace.phonopy_bridge.parent import final_mulliken_spins
    path = Path(path)
    if path.suffix.lower() == ".mcif":
        # a magnetic CIF carries its own moments (moments(): the spin arrows draw the same values): the Magnetic style
        # colors its atoms by them, not by a CRYSTAL run's Mulliken spins
        m = moments(path, inside=inside)
        if m.get("state") != "ok":
            return {"state": "none", "reason": f"{path.name} has no collinear moment on its atoms"}
        return {"state": "ok", "source": m["source"], "values": m["values"], "symbols": m["symbols"], "closed": False}
    if path.suffix.lower() == ".out":
        cands = [path]
    else:
        names = [f"{s}.out" for s in stems(path)] + [f"{path.stem}.out"]
        cands = _uniq([path.parent / n for n in names if (path.parent / n).is_file() and inside(path.parent / n) is not None])
    if not cands:
        return {"state": "none", "reason": f"No CRYSTAL output named like {path.name} beside it: Magnetic needs the run's Mulliken spins"}
    src = cands[0]
    text = _last_spin_text(src)
    rows = final_mulliken_spins(text) if text else None
    if not rows:
        if _closed_shell(src):
            return {"state": "none", "source": inside(src), "closed": True,
                    "reason": f"{src.name} is a closed-shell run: it has no spin moments"}
        return {"state": "none", "source": inside(src),
                "reason": f"{src.name} has no ALPHA-BETA Mulliken analysis (a closed-shell run, or one that did not print it)"}
    rows = sorted(rows, key=lambda r: r[0])
    values = [round(r[2], 4) for r in rows]
    return {"state": "ok", "source": inside(src), "values": values, "symbols": [r[1].capitalize() for r in rows],
            "closed": all(abs(v) < 1e-3 for v in values)}


# ------------------------------------------------------------------ a file's own spins and a run's moments
#: the note of a symmetric deck whose atoms the GUI's deck reader may not number as CRYSTAL does
UNMAPPED_NOTE = ("This deck sets starting spins on atoms {list} in CRYSTAL's numbering; open its output to see them "
                 "on the atoms.")
#: a deck atom and an atom of its output are one site when their fractional coordinates differ by a lattice
#: translation of the cell CRYSTAL generated to this
_SAME_SITE = 1e-4
_CRYSTALLOGRAPHIC = "COORDINATES IN THE CRYSTALLOGRAPHIC CELL"


def _answer(state: str = "none", **kw) -> Dict[str, Any]:
    out = {"state": state, "kind": None, "source": None, "symbols": [], "values": [], "unit": None,
           "intended": None, "changed": None, "note": None}
    out.update(kw)
    return out


def _crystallographic_atoms(out: Path) -> Optional[List[Tuple[int, List[float]]]]:
    """The first "COORDINATES IN THE CRYSTALLOGRAPHIC CELL" table of a CRYSTAL output: (atomic number, fractional
    coordinates in the deck's conventional cell) of every atom of the cell CRYSTAL generated, in CRYSTAL's numbering
    (the ATOMSPIN labels; the rule of ``d12_output_parser``'s table), or None without one."""
    try:
        lines = out.read_text(errors="replace").splitlines()
    except OSError:
        return None
    start = next((i for i, line in enumerate(lines) if _CRYSTALLOGRAPHIC in line), None)
    if start is None:
        return None
    i = start + 1
    while i < len(lines) and "***" not in lines[i]:
        i += 1
    atoms = []
    for line in lines[i + 1:]:
        parts = line.split()
        if len(parts) < 7 or parts[1] not in ("T", "F") or not parts[2].isdigit():
            break
        try:
            atoms.append((int(parts[2]) % 100, [fortran_float(x) for x in parts[4:7]]))
        except ValueError:
            return None
    return atoms or None


def _primitive_atoms(out: Path, doc: Dict[str, Any]) -> Optional[List[Tuple[int, List[float]]]]:
    """For a 3D deck of a primitive space group, whose output prints no crystallographic-cell table (CRYSTAL prints it
    for a centered group only): the cell CRYSTAL works in is the deck's own, so the output's own atom list (its first
    geometry, in CRYSTAL's numbering) in fractional coordinates of that cell, in the table's form; None for a centered
    group, an output that does not read, or an output whose cell lengths are not the deck's."""
    try:
        from ase.spacegroup import Spacegroup
        if len(Spacegroup(int(doc["source"].get("deck_spacegroup") or 1)).subtrans) != 1:
            return None
    except Exception:  # boundary: a group ASE does not know: its centering is not assumed
        return None
    from .structures import read_out_frames
    try:
        frames = read_out_frames(out)["frames"]
    except Exception:  # boundary: an output that does not read names no atom
        return None
    if not frames:
        return None
    s = frames[0]["structure"]
    mine = np.linalg.norm(np.asarray(doc["cell"], float), axis=1)
    theirs = np.linalg.norm(np.asarray(s["cell"], float), axis=1)
    if mine.shape != theirs.shape or float(np.abs(mine - theirs).max()) > 1e-3:
        return None
    return [(int(z) % 100, [float(x) for x in f]) for z, f in zip(s["numbers"], s["frac"])] or None


def _deck_signs(path: Path, text: str, doc: Dict[str, Any]) -> Optional[List[int]]:
    """The ATOMSPIN signs of a deck per atom of the document the GUI draws for it (``read_d12``), or None when the
    atoms cannot be named. With the output of the same stem beside a 3D deck: its first crystallographic-cell table
    numbers the atoms CRYSTAL generated, in the deck's own conventional cell, so each atom of the document is the
    output's atom whose fractional coordinates differ from its own by a lattice vector plus one of the space group's
    centering translations, and every atom of the output is met equally often. A primitive group's output prints
    no such table: its own atom list, in the deck's cell, stands in for it (``_primitive_atoms``). Otherwise only
    a deck without symmetry and without geometry edits, whose atoms CRYSTAL numbers as the deck lists them (its
    output, when beside it, has the same atoms)."""
    from mace.magnetic import states
    numbers = [int(z) for z in doc["numbers"]]
    src = doc["source"]
    out = path.with_suffix(".out")
    table = _crystallographic_atoms(out) if out.is_file() and all(doc["pbc"]) else None
    if table is None and out.is_file() and all(doc["pbc"]):
        table = _primitive_atoms(out, doc)
    if table:
        signs = states.intended_from_crystal_deck(text, len(table))
        if signs is None or len(numbers) % len(table):
            return None
        try:
            from ase.spacegroup import Spacegroup
            shifts = np.asarray(Spacegroup(int(src.get("deck_spacegroup") or 1)).subtrans, float)
        except Exception:  # boundary: a group ASE does not know: no centering assumed
            shifts = np.zeros((1, 3))
        frac = np.asarray(doc["frac"], float)
        hits, got = [0] * len(table), []
        for i, z in enumerate(numbers):
            match = []
            for j, (zj, fj) in enumerate(table):
                if zj != z:
                    continue
                d = frac[i] - np.asarray(fj) - shifts
                if float(np.abs(d - np.round(d)).max(axis=1).min()) < _SAME_SITE:
                    match.append(j)
            if len(match) != 1:
                return None
            hits[match[0]] += 1
            got.append(signs[match[0]])
        return got if all(h == len(numbers) // len(table) for h in hits) else None
    if src.get("deck_spacegroup") != 1 or src.get("geometry_edits"):
        return None
    if out.is_file():
        from .structures import read_out_frames
        try:
            frames = read_out_frames(out)["frames"]
        except Exception:  # boundary: an output that does not read names no atom
            return None
        if frames and [int(z) for z in frames[0]["structure"]["numbers"]] != numbers:
            return None
    return states.intended_from_crystal_deck(text, len(numbers))


def _stored_order(stored: Optional[Callable[[Path], Optional[Dict[str, Any]]]], run: Path) -> Dict[str, Any]:
    """``intended`` and ``changed`` of a finished run from its stored ``magnetic_order_details`` (``stored``: the
    Properties tab's own lookup of the run's database row): null for a run in no database and for a run that belongs
    to no magnetic study."""
    found = stored(run) if stored is not None else None
    details = (found or {}).get("details")
    if not isinstance(details, dict) or details.get("intended") is None:
        return {"intended": None, "changed": None}
    return {"intended": [int(x) for x in details["intended"]],
            "changed": [int(x) for x in details.get("changed_sites") or []]}


#: "Save Structure as Magnetic CIF…" (MAG-SPEC §4.9 (c)): a document whose spins are not a starting pattern, and
#: what the magnetic CIF does not hold
NO_STARTING_SPINS = "This input sets no starting spins."
NOT_CARRIED = "The input's other settings are not saved in a magnetic CIF."


def magnetic_cif(path: Path, *, name: str, inside: Callable[[Path], Optional[str]]) -> str:
    """The text of the magnetic CIF ``name`` of a document whose ``moments`` answer is a starting pattern (MAG-SPEC
    §4.9 (c)): its structure and that pattern through ``mcif.write_mcif`` (P1, the moments along c). An input of a
    registered code gives what ``mace convert`` reads from it (``cli._input_source``: its starting magnetization
    times each pseudopotential's valence charge when its record names them, else MACE's table sizes with its signs);
    a magnetic CIF its own moments; a CRYSTAL deck its signs with MACE's table sizes. Raises ``ValueError`` with
    ``NO_STARTING_SPINS`` for any other document."""
    from mace.magnetic import study
    from mace.utils.mcif import write_mcif
    path = Path(path)
    got = moments(path, inside=inside)
    structure = _starting_structure(path, got) if got["state"] == "ok" and got["kind"] == "starting" else None
    if structure is None or not any(structure.magmoms or ()):
        raise ValueError(NO_STARTING_SPINS)
    text = write_mcif(None, *study.mcif_cell(structure),
                      header=("Starting spins of %s; its other settings are not in this file" % path.name,))
    lines = text.split("\n")
    k = next(i for i, line in enumerate(lines) if line.startswith("data_"))
    lines[k] = "data_" + (re.sub(r"[^A-Za-z0-9_.-]", "_", Path(name).stem) or "magnetic")
    return "\n".join(lines)


def _starting_structure(path: Path, got: Dict[str, Any]):
    """The ``Structure`` of a document with a starting pattern, its moments in μB (``magnetic_cif``), else None."""
    import dataclasses
    from mace.core.structure import Structure
    from mace.magnetic import sites
    suffix = path.suffix.lower()
    if suffix == ".mcif":
        from mace.magnetic import cli as magnetic_cli
        return magnetic_cli.read_structure(path)
    if suffix == ".d12":
        from .structures import d12_atoms
        atoms, _ = d12_atoms(path)
        signs = list(got.get("values") or ())
        if len(signs) != len(atoms):
            return None
        s = Structure.from_ase(atoms, pbc=tuple(bool(x) for x in atoms.pbc))
        size = [float(sites.DEFAULT_MOMENT_MUB.get(el, sites.TURNED_ON_MUB)) for el in atoms.get_chemical_symbols()]
        return dataclasses.replace(s, magmoms=tuple(m * g if g else 0.0 for m, g in zip(size, signs)))
    from mace.codes import cli
    from .code_setup import claimed_input
    backend = claimed_input(path)
    found = None if backend is None else cli._input_source(path, backend.name, backend)
    return None if found is None or found.refusal is not None else found.structure


def moments(path: Path, *, inside: Callable[[Path], Optional[str]],
            stored: Optional[Callable[[Path], Optional[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """/api/moments: the spins a document carries, one value per atom of the document (MAG-SPEC §4.8): ``{"state":
    "ok" | "none" | "unmapped", "kind": "starting" | "computed", "source", "symbols", "values", "unit": "μB" | "sign"
    | "fraction", "intended", "changed", "note"}``.

    A magnetic CIF: its moments (μB). A CRYSTAL deck with ATOMSPIN: the record's signs, on the atoms when its output
    is beside it or the deck has no symmetry, else ``unmapped`` with the note and no value. A pw.x input: each atom's
    species' ``starting_magnetization`` (a fraction of the valence charge), ``none`` for MACE's default (the same
    small moment on every species). A finished run (a CRYSTAL output's final Mulliken spins, the ones /api/spins
    reads; a pw.x output's site moments): ``computed``, with ``intended`` and ``changed`` from the run's stored
    ``magnetic_order_details`` (``stored(run)``: ``{"details": ...}``, or None for a run in no database); ``none``
    when no atom reaches the magnetic threshold. Anything else: ``none``. Reads files only."""
    from mace.phonopy_bridge.parent import MAGNETIC_SPIN_THRESHOLD
    path = Path(path)
    suffix = path.suffix.lower()
    src = inside(path)
    if suffix == ".mcif":
        from mace.codes import cli
        try:
            atoms = cli._read_cif(path)
        except cli._Refused:
            return _answer()
        m = [round(float(x), 4) for x in atoms.get_initial_magnetic_moments()]
        if not any(m):
            return _answer()
        return _answer("ok", kind="starting", source=src, symbols=list(atoms.get_chemical_symbols()), values=m,
                       unit="μB")
    if suffix == ".d12":
        from mace.codes.crystal.d12.CRYSTALOptToD12 import parent_atomspin
        from .structures import read_d12
        text = path.read_text(errors="replace")
        record = parent_atomspin(text)
        if record is None:
            return _answer()
        doc = read_d12(path)
        signs = _deck_signs(path, text, doc)
        if signs is None:
            nums = " ".join(line.split("#", 1)[0] for line in record[1:]).split()
            labels = [nums[1 + 2 * k] for k in range(int(nums[0]))]
            return _answer("unmapped", kind="starting", source=src, symbols=list(doc["symbols"]), unit="sign",
                           note=UNMAPPED_NOTE.format(list=", ".join(labels)))
        if not any(signs):
            return _answer()
        return _answer("ok", kind="starting", source=src, symbols=list(doc["symbols"]), values=signs, unit="sign")
    if suffix == ".pwi":
        from mace.codes.qe import read as qe_read
        from mace.magnetic import states
        from .structures import _symbols
        try:
            signs = states.intended_from_pwi(path.read_text(errors="replace"))
            p = qe_read.parse_input(path)
            s = qe_read.input_structure(path)
        except Exception:  # boundary: an input that does not read sets no pattern
            return _answer()
        if signs is None or len(signs) != len(p.labels):
            return _answer()
        system = p.namelists.get("system", {})
        species = [ln.split()[0] for ln in (p.cards.get("ATOMIC_SPECIES") or {}).get("lines", ()) if ln.split()]
        size = {}
        for i, name in enumerate(species, 1):
            v = system.get("starting_magnetization(%d)" % i)
            size[name] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0
        return _answer("ok", kind="starting", source=src, symbols=[_symbols()[z] for z in s.numbers],
                       values=[round(size.get(label, 0.0), 4) for label in p.labels], unit="fraction")
    if suffix == ".pwo":
        from mace.codes.qe import read as qe_read
        from .structures import _symbols
        s = qe_read.final_structure(path)
        m = [round(float(x), 4) for x in (s.magmoms if s is not None else ())]
        if not m or all(abs(x) < MAGNETIC_SPIN_THRESHOLD for x in m):
            return _answer()
        return _answer("ok", kind="computed", source=src, symbols=[_symbols()[z] for z in s.numbers], values=m,
                       unit="μB", **_stored_order(stored, path))
    if suffix == ".out":
        r = spins(path, inside=inside)
        if r.get("state") != "ok" or all(abs(x) < MAGNETIC_SPIN_THRESHOLD for x in r["values"]):
            return _answer()
        return _answer("ok", kind="computed", source=r["source"], symbols=r["symbols"], values=r["values"],
                       unit="μB", **_stored_order(stored, path))
    return _answer()


# ------------------------------------------------------------------ the difference density's pair
_PATO_CUBE = re.compile(r"^(?P<base>.+)_charge_pato_DENS\.CUBE$", re.I)
_SCF_CUBE = re.compile(r"^(?P<base>.+)_(?:charge|charge\+potential)_DENS\.CUBE$", re.I)


def pato_pair(path) -> Optional[Tuple[Path, Path]]:
    """(the SCF density's cube, the atomic superposition's cube) of a difference density, from either file:
    opt2d3's Density 2 writes ``<base>_charge_pato.d3`` beside ``<base>_charge.d3`` (or
    ``<base>_charge+potential.d3``), whose runs leave ``<base>_charge_pato_DENS.CUBE`` and
    ``<base>_charge_DENS.CUBE`` (``<base>_charge+potential_DENS.CUBE``). The Volume document's Difference…
    and mace plotting --cube take the pair from here; None when the other file is not beside it."""
    path = Path(path)
    m = _PATO_CUBE.match(path.name)
    if m:
        for tag in ("charge", "charge+potential"):
            scf = path.with_name(f"{m.group('base')}_{tag}_DENS.CUBE")
            if scf.is_file():
                return scf, path
        return None
    m = _SCF_CUBE.match(path.name)
    if m:
        pato = path.with_name(f"{m.group('base')}_charge_pato_DENS.CUBE")
        if pato.is_file():
            return path, pato
    return None
