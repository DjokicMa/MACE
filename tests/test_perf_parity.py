"""PF-2a: the BAND.DAT readers parse faster and give the same values, bit for bit.

Two readers were rewritten for speed only: the GUI's Plotting/ipBANDS_V2.read_band_data and
AdvancedElectronicAnalyzer.read_band_data (the extractor's band edges and the effective masses
of mace.transport.mass); DatFileProcessor's band parse was not changed and is pinned with them.
Their values feed materials.db and the GUI's Bands tab, where a change in the last bit would be
invisible and permanent.

The readers as they were before PF-2a are kept below as private reference copies, verbatim
(never loaded from git history: CI's clone is shallow). Each reader must give what its copy
gives: arrays of the same dtype, shape and bytes (np.array_equal would take -0.0 for 0.0 and
fail on nan), floats with the same float.hex, the same Python types, the same printed lines and
warnings, or the same exception type and message. Synthetic files cover the edge cases (wrapped
rows, a missing beta block, POTC, CRYSTAL's placeholder Fermi level, malformed rows); the repo's
example suite and, when it is bound, the test/ corpus cover real output. Timings are printed,
never asserted.
"""
import contextlib
import io
import lzma
import os
import random
import statistics
import struct
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from conftest import REPO_ROOT
from helpers import CORPUS
from mace.constants import HARTREE_TO_EV
from mace.gui import results
from mace.utils.advanced_electronic_analyzer import AdvancedElectronicAnalyzer
from mace.utils.dat_file_processor import DatFileProcessor
from mace.utils.dat_text import read_text

SUITE = REPO_ROOT / "examples" / "suite"
SPIN_FE = REPO_ROOT / "tests" / "data" / "spin_fe"
BIG = "4LG_FSI_TopMiddleBottom_2x2_ABAB_band.BAND.DAT"      # the corpus's largest BAND.DAT (48.6 MB)


def _ipb():
    """Plotting/ipBANDS_V2, loaded as the GUI loads it."""
    return results._plotters()[0]


# the unchanged helpers of the reference copies, from the product
def _fermi_level():
    return _ipb()._fermi_level()


def _next_fields(fb, band_file, N, nspin):
    return _ipb()._next_fields(fb, band_file, N, nspin)


# ---------------------------------------------------------------- reference copies (before PF-2a)
def _legacy_ipbands_read_band_data(band_file, potc_dat=None, potc_out=None):
    """Read band structure data from CRYSTAL output files. The energies are E - E_F with the Fermi
    level mace.utils.fermi_level gives (CRYSTAL's "no Fermi level" -1.0 replaced by the top of the
    occupied bands, which the vacuum scale then uses as well)."""
    maxV = 0
    fl = _fermi_level().band_fermi(band_file)
    shift_ev = fl.shift_au * HARTREE_TO_EV          # (27.2114 before D18; the copies follow the factor)
    if potc_dat and potc_out and os.path.exists(potc_dat) and os.path.exists(potc_out):
        z = []
        V = []
        EF = 0
        with open(potc_out) as f5:
            for line in f5:
                if "FERMI ENERGY" in line:
                    EF = float(line.split()[-1])
        if _fermi_level().is_placeholder(EF) and fl.known:
            EF = fl.value_au
        with open(potc_dat) as f:
            for line in f:
                if line.startswith("#") or line.startswith("@"):
                    continue
                else:
                    z.append(float(line.split()[0]))
                    V.append(float(line.split()[1]))
        maxV = -(V[0] - EF) * HARTREE_TO_EV

    x_labels = []
    kpoint_indices = []
    n_panels = 0

    with open(band_file) as fb:
        header = fb.readline()
        N = int(header.split()[2])
        M = int(header.split()[4])
        try:
            nspin = int(header.split()[6])
        except (IndexError, ValueError):
            nspin = None
        E = np.zeros(N)
        Ebeta = np.zeros(N)
        BANDS = np.zeros((N, M))
        BANDSbeta = np.zeros((N, M))
        i = 0
        ib = 0
        alpha_beta_counter = 0

        l_labels = 999
        l_label = 999

        for l, line in enumerate(fb):
            if line.startswith("# NPANEL"):
                n_panels = int(line.split()[-1])
            elif line.startswith("#") and "(" in line and ")" in line:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        kpt_idx = int(parts[1])
                        kpt_label = parts[2] if len(parts) > 2 else ""
                        kpoint_indices.append((kpt_idx, kpt_label))
                    except ValueError:
                        pass
            if line.startswith("@ XAXIS TICK SPEC"):
                n_labels = int(line.split()[-1])
                l_label = l
                l_labels = l + 1
            if l == l_labels:
                x_labels.append(float(line.split()[-1]))
                l_labels += 2
                if l_labels > l_label + 2 * n_labels - 1:
                    l_labels = 1e30
            if line.startswith("# EFERMI (HARTREE)"):
                alpha_beta_counter += 1
            if line.startswith("#") or line.startswith("@"):
                continue
            if alpha_beta_counter == 0:
                data = line.split()
                # CRYSTAL writes at most 1000 fields per line (k + 999 bands)
                # and continues the k-point on the next line, so a row with
                # NBND >= 1000 is short until stitched.
                while len(data) < M + 1:
                    data = np.concatenate([data, _next_fields(fb, band_file, N, nspin)])
                E[i] = float(data[0])
                for j in range(0, M):
                    BANDS[i, j] = (float(data[j + 1]) * HARTREE_TO_EV) + shift_ev + maxV
                i = i + 1
            if alpha_beta_counter == 1:
                data = line.split()
                # CRYSTAL writes at most 1000 fields per line (k + 999 bands)
                # and continues the k-point on the next line, so a row with
                # NBND >= 1000 is short until stitched.
                while len(data) < M + 1:
                    data = np.concatenate([data, _next_fields(fb, band_file, N, nspin)])
                Ebeta[ib] = float(data[0])
                for j in range(0, M):
                    BANDSbeta[ib, j] = (float(data[j + 1]) * HARTREE_TO_EV) + shift_ev + maxV
                ib = ib + 1
            if alpha_beta_counter == 2:
                break

    # a short file (a copy still in progress, a full quota) is refused: the
    # arrays are sized from the header, so the missing k points would be drawn
    # at k = 0, E = 0 and a missing beta block as a closed-shell run
    want = N * (nspin or 1)
    got = i + (ib if nspin == 2 else 0)
    if i < N or (nspin == 2 and ib < N):
        raise ValueError(
            f"{os.path.basename(band_file)} is truncated: {got} of {want} k points "
            f"(NKPT {N}, NSPIN {nspin or 1} in its header); copy the whole file again")

    return (
        E,
        BANDS,
        Ebeta,
        BANDSbeta,
        np.array(x_labels),
        maxV,
        kpoint_indices,
        n_panels,
    )


def _legacy_aea_read_band_data(self, band_file: Path) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Read BAND.DAT file and return band edge information.

    Returns:
        Ev_max: Valence band maximum in Hartree
        Ec_min: Conduction band minimum in Hartree  
        k_points: k-point coordinates
        energies: Energy bands at each k-point

    The edges are by band, not by the sign of each eigenvalue: CRYSTAL
    puts E_F at the valence-band top, which can sit a few micro-Hartree
    above 0 (taking every E > 0 as a conduction state gave a molecule's
    7.8 eV gap as 0.16 eV). Per spin block, a band whose maximum is at
    most OCCUPIED_TOL above E_F is occupied: VBM is the highest occupied
    level, CBM the lowest level of the other bands (below VBM for a band
    crossing E_F, a metal).
    """
    Ev_max = -np.inf
    Ec_min = np.inf
    k_points = []
    all_energies = []
    nkpt = nspin = 0
    panel_ends = []
    self._band_layout = None

    try:
        import io
        from mace.utils.dat_text import read_text
        # one read of the file per extraction (dat_text)
        with io.StringIO(read_text(band_file)) as fh:
            nbnd = 0
            npanel = 0
            pending = []
            for line in fh:
                if line.startswith('#'):
                    tok = line.lstrip('#').split()
                    # '# NPANEL n' is followed by the n+1 segment ends
                    # (1-based k index and label)
                    if 'NPANEL' in tok and not panel_ends:
                        try:
                            npanel = int(tok[tok.index('NPANEL') + 1])
                        except (ValueError, IndexError):
                            npanel = 0
                        continue
                    if npanel and len(panel_ends) < npanel + 1 and tok and tok[0].isdigit():
                        panel_ends.append(int(tok[0]))
                        continue
                    if 'NBND' in tok:
                        try:
                            nbnd = int(tok[tok.index('NBND') + 1])
                        except (ValueError, IndexError):
                            pass
                    for key in ('NKPT', 'NSPIN'):
                        if key in tok:
                            try:
                                val = int(tok[tok.index(key) + 1])
                            except (ValueError, IndexError):
                                continue
                            if key == 'NKPT':
                                nkpt = nkpt or val
                            else:
                                nspin = nspin or val
                    continue
                # Skip comments and empty lines
                if line.startswith('@') or not line.strip():
                    continue

                try:
                    vals = pending + list(map(float, line.split()))
                    # CRYSTAL wraps a k-point row after 1000 fields
                    # (NBND >= 1000): keep reading until the row is whole
                    if nbnd and len(vals) < nbnd + 1:
                        pending = vals
                        continue
                    pending = []
                    if len(vals) >= 2:
                        k_coord = vals[0]  # k-point coordinate
                        energies = vals[1:]  # Energy bands in Hartree

                        k_points.append(k_coord)
                        all_energies.append(energies)

                except ValueError:
                    continue

    except FileNotFoundError:
        print(f"Warning: BAND file not found: {band_file}")
        return -np.inf, np.inf, np.array([]), np.array([])
    except Exception as e:
        print(f"Warning: Error reading BAND file {band_file}: {e}")
        return -np.inf, np.inf, np.array([]), np.array([])

    # Band edges per spin block (the k path is written once per spin)
    widths = {len(row) for row in all_energies}
    if all_energies and len(widths) == 1:
        arr = np.asarray(all_energies, float)
        # E - E_F with the Fermi level fermi_level trusts (CRYSTAL's placeholder -1.0 replaced)
        from mace.utils import fermi_level
        fl = fermi_level.band_fermi(band_file)
        if not fl.known and fermi_level.is_placeholder(fl.file_au):
            print(f"Warning: {Path(band_file).name}: {fl.note}")
            return -np.inf, np.inf, np.array([]), np.array([])
        arr = arr + fl.shift_au
        all_energies = arr
        blocks = (np.split(arr, nspin) if nspin > 1 and nkpt and len(arr) == nkpt * nspin
                  else [arr])
        from mace.transport import mass    # the reader's occupation (the electron count, else the tolerance)
        for block, occupied in zip(blocks, mass.occupied_masks(blocks, mass.occupied_counts(band_file), self.OCCUPIED_TOL)):
            if occupied.any():
                Ev_max = max(Ev_max, float(block[:, occupied].max()))
            if (~occupied).any():
                Ec_min = min(Ec_min, float(block[:, ~occupied].min()))
        # where the spin blocks and path segments are, for the
        # effective-mass fit (calculate_effective_mass)
        self._band_layout = {'nkpt': nkpt, 'nspin': nspin, 'panel_ends': panel_ends,
                             'nrows': len(arr)}

    return Ev_max, Ec_min, np.array(k_points), np.array(all_energies)


def _legacy_parse_band_dat_content(self, content: str) -> Dict[str, Any]:
    """Parse CRYSTAL BAND.DAT content.

    Real (xmgrace-style) format::

        # NKPT <n> NBND <m> NSPIN <s>
        # NPANEL <p>
        #   <kindex>   <label>          (high-symmetry panel labels)
        @ ... xmgrace directives (incl. @ TITLE "ALPHA"/"BETA") ...
        <abscissa>  E1  E2 ... E_NBND   (one row per k-point, per spin block)

    Band energies are Fermi-REFERENCED Hartree (E - E_Fermi, Fermi at 0) —
    verified against the .out: BAND.DAT range == (.out absolute range) minus
    EFERMI. The first value on a data row is the k-path abscissa, not a
    3-component k-point, so the old "first three columns are a k-point"
    assumption silently corrupted both the eigenvalues and the band count.
    """
    results = {
        'num_k_points': 0,
        'num_bands': 0,
        'num_spins': 1,
        'num_panels': 0,
        'k_points': [],
        'eigenvalues': [],
        'k_path_labels': []
    }

    k_abscissa: List[float] = []
    eigenvalues: List[List[float]] = []
    pending: List[float] = []

    for raw in content.split('\n'):
        line = raw.strip()
        if not line:
            continue

        if line.startswith('#'):
            tokens = line.lstrip('#').split()
            for key, dest in (('NKPT', 'num_k_points'), ('NBND', 'num_bands'),
                              ('NSPIN', 'num_spins'), ('NPANEL', 'num_panels')):
                if key in tokens:
                    try:
                        results[dest] = int(tokens[tokens.index(key) + 1])
                    except (ValueError, IndexError):
                        pass
            # Panel/high-symmetry label line: "<int> <label>"
            if len(tokens) == 2 and tokens[0].isdigit() and not tokens[1].isdigit():
                results['k_path_labels'].append(tokens[1])
            continue

        if line.startswith('@'):
            continue  # xmgrace directive

        parts = line.split()
        try:
            values = list(map(float, parts))
        except ValueError:
            continue
        # CRYSTAL wraps a k-point row after 1000 fields (NBND >= 1000):
        # a short row continues on the next data line(s).
        nb = results['num_bands']
        if pending:
            pending.extend(values)
            values = pending
        if nb and len(values) < nb + 1:
            pending = values
            continue
        pending = []
        if len(values) < 2:
            continue
        k_abscissa.append(values[0])
        eigenvalues.append(values[1:])

    results['k_points'] = k_abscissa
    results['eigenvalues'] = eigenvalues
    if eigenvalues and not results['num_bands']:
        results['num_bands'] = len(eigenvalues[0])
    if not results['num_k_points']:
        spins = results.get('num_spins') or 1
        results['num_k_points'] = len(eigenvalues) // max(spins, 1)
    return results


def _legacy_process_band_dat_file(self, file_path: Path,
                          fermi_energy: Optional[float] = None,
                          num_occupied_bands: Optional[int] = None) -> Dict[str, Any]:
    """
    Process BAND.DAT file to extract band structure information.

    Args:
        file_path: Path to BAND.DAT file
        fermi_energy: Fermi level, kept for callers/back-compat. NOTE:
            CRYSTAL BAND.DAT eigenvalues are Fermi-REFERENCED (E - E_Fermi,
            Fermi at 0), not absolute, so the gap is computed by band index
            rather than by splitting at this value.
        num_occupied_bands: Number of occupied bands (the HOMO index, e.g.
            "TOP OF VALENCE BANDS - BAND N" in the .out). The fundamental
            gap is min_k(E[N]) - max_k(E[N-1]); this is referencing-
            independent. When omitted the gap/VBM/CBM are returned as None
            (never guessed) since they can't be located reliably.

    Returns:
        Dictionary with band structure data
    """
    file_path = Path(file_path)  # tolerate str callers (matches formula_extractor)
    if not file_path.exists():
        return {"error": f"File not found: {file_path}"}

    try:
        content = read_text(file_path)  # shared with the other readers

        results = {
            'file_type': 'BAND.DAT',
            'file_path': str(file_path),
            'k_points': [],
            'eigenvalues': [],
            'band_structure_data': {},
            'electronic_properties': {}
        }

        # Parse the band structure data
        results.update(self._parse_band_dat_content(content))
        # E - E_F with the Fermi level fermi_level trusts (CRYSTAL's placeholder -1.0 replaced)
        from mace.utils import fermi_level
        fl = fermi_level.band_fermi(file_path)
        if not fl.known and fermi_level.is_placeholder(fl.file_au):
            return {"error": f"{file_path.name}: {fl.note}"}
        if fl.shift_au:
            results['eigenvalues'] = [[e + fl.shift_au for e in row] for row in results['eigenvalues']]

        # Extract electronic properties
        results['electronic_properties'] = self._analyze_band_structure(
            results, fermi_energy=fermi_energy,
            num_occupied_bands=num_occupied_bands)

        return results

    except Exception as e:
        return {"error": f"Error processing BAND.DAT file: {e}"}


class _LegacyDFP(DatFileProcessor):
    _parse_band_dat_content = _legacy_parse_band_dat_content
    process_band_dat_file = _legacy_process_band_dat_file


# ---------------------------------------------------------------- comparison
def _hex(x):
    try:
        return float(x).hex()
    except (TypeError, ValueError):
        return repr(x)


def _same(a, b, where="result"):
    """a and b are the same value: the same types, ndarray dtype, shape and bytes, float.hex,
    recursively through lists, tuples and dicts (keys in the same order)."""
    assert type(a) is type(b), f"{where}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, f"{where}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{where}: shape {a.shape} != {b.shape}"
        if a.tobytes() != b.tobytes():
            fa, fb = a.reshape(-1), b.reshape(-1)
            i = next(i for i in range(fa.size) if fa[i:i + 1].tobytes() != fb[i:i + 1].tobytes())
            idx = [int(n) for n in np.unravel_index(i, a.shape)]
            raise AssertionError(f"{where}{idx}: legacy {_hex(fa[i])}, new {_hex(fb[i])}")
    elif isinstance(a, float):
        assert a.hex() == b.hex(), f"{where}: legacy {a.hex()}, new {b.hex()}"
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{where}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    elif isinstance(a, dict):
        assert list(a) == list(b), f"{where}: keys {list(a)} != {list(b)}"
        for k in a:
            _same(a[k], b[k], f"{where}[{k!r}]")
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _run(fn, *args):
    """("ok", result, stdout, warnings) or ("raise", type, message, stdout, warnings)."""
    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with contextlib.redirect_stdout(out):
                res = fn(*args)
        except Exception as e:
            outcome = ("raise", type(e), str(e))
        else:
            outcome = ("ok", res)
    return outcome + (out.getvalue(), [(w.category, str(w.message)) for w in caught])


def _agree(old, new, where):
    """The legacy and the new outcome are the same (result or exception, output, warnings)."""
    assert old[0] == new[0], (f"{where}: legacy {old[0]} {old[1:3] if old[0] == 'raise' else ''}, "
                              f"new {new[0]} {new[1:3] if new[0] == 'raise' else ''}")
    if old[0] == "raise":
        assert (old[1], old[2]) == (new[1], new[2]), \
            f"{where}: legacy {old[1].__name__}: {old[2]}, new {new[1].__name__}: {new[2]}"
    else:
        _same(old[1], new[1], where)
    assert old[-2] == new[-2], f"{where}: printed {old[-2]!r}, new {new[-2]!r}"
    assert old[-1] == new[-1], f"{where}: warnings {old[-1]}, new {new[-1]}"


def _clear_memo():
    """Empty the analyzer's parse memo (PF-2a §1 step 3), if it has one."""
    import mace.utils.advanced_electronic_analyzer as aea
    memo = getattr(aea, "_BAND_MEMO", None)
    if memo is not None:
        with aea._BAND_MEMO_LOCK:
            memo.clear()


def _aea_legacy(path):
    an = AdvancedElectronicAnalyzer()
    return _legacy_aea_read_band_data(an, path), an._band_layout


def _aea_new(path):
    an = AdvancedElectronicAnalyzer()
    return an.read_band_data(path), an._band_layout


def _check(path, potc=None, where=None):
    """Every changed reader on ``path``, legacy against new; the analyzer cold (memo cleared)
    and warm. Returns {reader: (legacy outcome, new outcome)}."""
    where = where or Path(path).name
    seen = {}
    args = (str(path),) + tuple(potc or ())
    seen["ipb"] = (_run(_legacy_ipbands_read_band_data, *args), _run(_ipb().read_band_data, *args))
    old = _run(_aea_legacy, Path(path))
    _clear_memo()
    seen["aea"] = (old, _run(_aea_new, Path(path)))
    seen["aea_warm"] = (old, _run(_aea_new, Path(path)))
    text = read_text(path)
    seen["parse"] = (_run(_legacy_parse_band_dat_content, DatFileProcessor(), text),
                     _run(DatFileProcessor()._parse_band_dat_content, text))
    seen["process"] = (_run(_LegacyDFP().process_band_dat_file, Path(path)),
                       _run(DatFileProcessor().process_band_dat_file, Path(path)))
    for reader, (a, b) in seen.items():
        _agree(a, b, f"{where} {reader}")
    return seen


# ---------------------------------------------------------------- synthetic BAND.DAT files
def _value(rng, j, special):
    v = -0.6 + 0.05 * j + rng.uniform(-1e-3, 1e-3)
    if special:
        r = rng.random()
        if r < 0.05:
            return "-0.0000"
        if r < 0.10:
            return "0.0000"
        if r < 0.15:
            return f"{rng.uniform(-1, 1) * 10.0 ** rng.randint(3, 300):.6E}"
        if r < 0.20:
            return repr(rng.uniform(-1e5, 1e5))
    return f"{v:.5f}"


def _band_lines(nkpt, nbnd, nspin=1, header_nspin=True, efermi="-0.12345", special=True, seed=0,
                nbnd_key="NBND", header_nkpt=None):
    """The lines of a BAND.DAT as CRYSTAL writes it (rows wrapped after 1000 fields)."""
    rng = random.Random(seed)
    head = f"# NKPT {header_nkpt or nkpt:5d} {nbnd_key} {nbnd:5d}" + (f" NSPIN {nspin:5d}" if header_nspin else "")
    lines = [head, "# NPANEL     1", "#      1   (0,0,0)/8", f"#  {nkpt:5d}   (4,0,4)/8"]
    for s in range(nspin):
        lines += [f"@ WITH G{s}", f'@ TITLE "{("ALPHA", "BETA")[s]}"', "@ XAXIS TICK SPEC     2",
                  "@ XAXIS TICK     0,     0.00000", '@ XAXIS TICKLABEL    0,"(0,0,0)/8"',
                  f"@ XAXIS TICK     1,     {0.01 * (nkpt - 1):.5f}", '@ XAXIS TICKLABEL    1,"(4,0,4)/8"']
        for i in range(nkpt):
            fields = [f"{0.01 * i:.5f}"] + [_value(rng, j, special) for j in range(nbnd)]
            lines += [" ".join(fields[a:a + 1000]) for a in range(0, len(fields), 1000)]
        lines.append(f"# EFERMI (HARTREE)   {efermi}")
    return lines


def _data(lines):
    return [i for i, line in enumerate(lines) if line and line[0] not in "#@"]


def _sub(lines, n, col, token):
    """``lines`` with field ``col`` of the n-th data line replaced by ``token``."""
    i = _data(lines)[n]
    fields = lines[i].split()
    fields[col] = token
    lines[i] = " ".join(fields)
    return lines


def _text(lines):
    return "\n".join(lines) + "\n"


def _cut(lines, n, keep):
    """The text up to the n-th data line, that line cut to its first ``keep`` characters."""
    i = _data(lines)[n]
    return "\n".join(lines[:i] + [lines[i][:keep]])


def _insert(lines, n, line):
    i = _data(lines)[n]
    return lines[:i] + [line] + lines[i:]


def _short(nkpt, nbnd, nspin=1):
    """A file whose header promises one k point more than it holds: fermi_level.read_band_dat then
    converts nothing, so a bad token reaches the readers' own conversion (else band_fermi raises
    first, in every reader)."""
    return _band_lines(nkpt, nbnd, nspin, header_nkpt=nkpt + 1)


def _special_tokens():
    lines = _band_lines(4, 6, 2)
    for n, tok in enumerate(("nan", "inf", "-inf", "9.0E+307", "-9.0E+307", "1E-320", "-0.0")):
        _sub(lines, n, 1 + n % 6, tok)
    return lines


CASES = {
    "nspin1": lambda: _text(_band_lines(7, 5)),
    "nspin2": lambda: _text(_band_lines(7, 5, 2)),
    "no_nspin_with_beta": lambda: _text(_band_lines(7, 5, 2, header_nspin=False)),
    "nbnd999": lambda: _text(_band_lines(3, 999, 2)),
    "nbnd1000": lambda: _text(_band_lines(3, 1000, 2)),
    "nbnd1001": lambda: _text(_band_lines(3, 1001, 2)),
    "nbnd2001": lambda: _text(_band_lines(3, 2001)),
    "nan_inf_overflow": lambda: _text(_special_tokens()),
    "placeholder_no_out": lambda: _text(_band_lines(7, 5, efermi="-1.00000", special=False)),
    "truncated_row": lambda: _cut(_band_lines(7, 5), 6, 20),
    "truncated_wrapped_row": lambda: _cut(_band_lines(3, 1001), 5, 0),
    "truncated_beta": lambda: _cut(_band_lines(7, 5, 2), 8, 200),
    "bad_token_fermi_first": lambda: _text(_sub(_band_lines(7, 5), 2, 3, "*******")),
    "bad_token": lambda: _text(_sub(_short(7, 5), 2, 3, "*******")),
    "bad_token_k": lambda: _text(_sub(_short(7, 5), 2, 0, "*******")),
    "bad_token_beta": lambda: _text(_sub(_short(7, 5, 2), 9, 2, "*******")),
    "bad_token_wrapped": lambda: _text(_sub(_short(3, 1001), 2, 5, "*******")),
    "bad_token_wrapped_continuation": lambda: _text(_sub(_short(3, 1001), 3, 0, "*******")),
    "overflow_token": lambda: _text(_sub(_short(7, 5), 1, 2, "-3.272223981519-101")),
    "overflow_token_wrapped": lambda: _text(_sub(_short(3, 1001), 3, 1, "-3.272223981519-101")),
    "overflow_token_beta": lambda: _text(_sub(_short(7, 5, 2), 10, 4, "-3.272223981519-101")),
    "extra_row": lambda: _text(_insert(_band_lines(7, 5), 3, "0.03500 -0.1 -0.2 -0.3 -0.4 -0.5")),
    "extra_row_beta": lambda: _text(_insert(_band_lines(7, 5, 2), 10, "0.03500 -0.1 -0.2 -0.3 -0.4 -0.5")),
    "extra_field": lambda: _text(_sub(_band_lines(7, 5), 2, 5, "-0.40000 0.77777")),
    "short_row": lambda: _text(_sub(_band_lines(7, 5), 2, 5, "")),
    "ragged_no_nbnd": lambda: _text(_sub(_band_lines(7, 5, nbnd_key="NB"), 2, 5, "-0.40000 0.77777")),
    "no_header": lambda: _text(_band_lines(7, 5)[1:]),
    "data_only": lambda: _text([_band_lines(7, 5)[i] for i in _data(_band_lines(7, 5))]),
    "empty": lambda: "",
}

# what the reference copies do with these (so each case tests what it is named for)
EXPECT = {
    "truncated_row": ("ipb", ValueError, "ends inside a k point"),
    "truncated_wrapped_row": ("ipb", ValueError, "ends inside a k point"),
    "truncated_beta": ("ipb", ValueError, "is truncated: 9 of 14 k points"),
    "bad_token_fermi_first": ("aea", ValueError, "could not convert string to float: '*******'"),
    "bad_token": ("ipb", ValueError, "could not convert string to float: '*******'"),
    "bad_token_k": ("ipb", ValueError, "could not convert string to float: '*******'"),
    "bad_token_beta": ("ipb", ValueError, "could not convert string to float: '*******'"),
    "bad_token_wrapped": ("ipb", ValueError, "could not convert string to float"),
    "bad_token_wrapped_continuation": ("ipb", ValueError, "could not convert string to float"),
    "overflow_token": ("ipb", ValueError, "-3.272223981519-101"),
    "overflow_token_wrapped": ("ipb", ValueError, "-3.272223981519-101"),
    "overflow_token_beta": ("ipb", ValueError, "-3.272223981519-101"),
    "extra_row": ("ipb", IndexError, "out of bounds"),
    "extra_row_beta": ("ipb", IndexError, "out of bounds"),
    "extra_field": ("aea", ValueError, "inhomogeneous"),
    "ragged_no_nbnd": ("aea", ValueError, "inhomogeneous"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_synthetic_band_files_agree(isolated_dir, name):
    path = isolated_dir / "x_band.BAND.DAT"
    path.write_text(CASES[name]())
    seen = _check(path, where=name)
    if name in EXPECT:
        reader, exc, text = EXPECT[name]
        old = seen[reader][0]
        assert old[0] == "raise" and old[1] is exc and text in old[2], (name, old[:3])
    if "wrapped" in name and "token" in name and int(np.__version__.split(".")[0]) >= 2:
        # the stitched row is a numpy str_ array: float() names np.str_('...') on numpy 2
        assert "np.str_(" in seen["ipb"][0][2], seen["ipb"][0][2]
    if name in ("bad_token", "bad_token_k", "bad_token_beta", "overflow_token", "overflow_token_beta"):
        # the analyzer and DatFileProcessor skip the line; the rows they keep agree
        assert seen["aea"][0][0] == "ok" and seen["parse"][0][0] == "ok"
    if name == "placeholder_no_out":
        assert "Warning:" in seen["aea"][0][2] and "error" in seen["process"][0][1]


@pytest.mark.parametrize("nspin", [1, 2])
@pytest.mark.parametrize("fermi", ["file", "derived"])
def test_potc_and_fermi_shift_agree(isolated_dir, nspin, fermi):
    """A POTC pair makes maxV a float (without one it is the int 0); a placeholder EFERMI with
    the run's .out beside it shifts every band. With NSPIN 1 the beta arrays stay +0.0. Enough
    values that ((E * H) + shift_ev) + maxV and E * H + (shift_ev + maxV) differ (H = HARTREE_TO_EV)."""
    from mace.utils import fermi_level
    path = isolated_dir / "x_band.BAND.DAT"
    path.write_text(_text(_band_lines(40, 30, nspin, efermi="-1.00000" if fermi == "derived" else "-0.12345",
                                      special=False)))
    if fermi == "derived":
        (isolated_dir / "x_band.out").write_text(" N. OF ELECTRONS PER CELL     4\n")
        fl = fermi_level.band_fermi(path)
        assert fl.derived and fl.shift_au != 0.0
    dat, out = isolated_dir / "x_POTC.POTC.DAT", isolated_dir / "x_POTC.out"
    dat.write_text("# z V\n@ s0\n  0.00000   0.123456789\n  1.00000   0.22000\n")
    out.write_text(" FERMI ENERGY   -0.100E+01\n" if fermi == "derived" else " FERMI ENERGY   -0.2345678\n")
    plain = _check(path, where=f"{fermi} nspin {nspin}")["ipb"][1]
    potc = _check(path, potc=(str(dat), str(out)), where=f"{fermi} nspin {nspin} POTC")["ipb"][1]
    assert plain[0] == potc[0] == "ok"
    assert type(plain[1][5]) is int and plain[1][5] == 0
    assert type(potc[1][5]) is float and potc[1][5] != 0.0
    if nspin == 1:
        for res in (plain[1], potc[1]):
            assert res[3].tobytes() == np.zeros_like(res[3]).tobytes()


# ---------------------------------------------------------------- the string -> float conversions
def _fuzz_tokens(n, seed=20261029):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        r = rng.randrange(8)
        bits = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if r == 0:
            out.append(repr(bits))                                   # any double (nan, inf too)
        elif r == 1:
            out.append(f"{rng.uniform(-50, 50):.4f}")
        elif r == 2:
            out.append(f"{rng.uniform(-1, 1) * 10.0 ** rng.randint(-300, 300):.6E}")
        elif r == 3:
            out.append(f"{bits:.17g}")
        elif r == 4:
            out.append(rng.choice(("-0.0000", "0.0000", "-0.00000", "nan", "inf", "-inf", "-0.0")))
        elif r == 5:                                                  # subnormals
            out.append(repr(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(52)))[0]))
        elif r == 6:
            out.append(f"{rng.uniform(-1, 1):.5f}")
        else:
            out.append(f"{rng.gauss(0, 1e3):.6f}")
    return out


def test_conversions_equal_float_bit_for_bit():
    """The conversions the readers use store exactly float() of each token (a future numpy whose
    string handling drifted would fail here first)."""
    tokens = _fuzz_tokens(200_000)
    want = struct.pack(f"<{len(tokens)}d", *map(float, tokens))
    stitched = np.concatenate([tokens[:1000], tokens[1000:]])    # a wrapped row: numpy str_ fields
    assert stitched.dtype.kind == "U"
    # AdvancedElectronicAnalyzer: one row per line
    assert np.fromiter(map(float, tokens), float).astype("<f8").tobytes() == want
    # ipBANDS_V2: a row of the raw array, from a split line or from the stitched str_ array
    for src in (tokens, stitched):
        row = np.zeros(len(tokens))
        row[:] = list(map(float, src))
        assert row.astype("<f8").tobytes() == want
    # the error text names the token as float() does (np.str_('x') on numpy 2 for a stitched row)
    for src in (["1.0", "x"], np.concatenate([["1.0"], ["x"]])):
        with pytest.raises(ValueError) as a:
            [float(t) for t in src]
        with pytest.raises(ValueError) as b:
            np.zeros(2)[:] = list(map(float, src))
        with pytest.raises(ValueError) as c:
            np.fromiter(map(float, src), float)
        assert str(a.value) == str(b.value) == str(c.value)


# ---------------------------------------------------------------- repo files
@pytest.fixture(scope="module")
def suite_files(tmp_path_factory):
    """The example suite's BAND and DOSS folders, decompressed (lzma) with their siblings into a
    private folder (never into examples/)."""
    from helpers import new_isolated_dir
    root = new_isolated_dir(tmp_path_factory.mktemp("pf2a"))
    folders = {p.parent for kind in ("BAND", "DOSS") for p in SUITE.glob(f"*/*/{kind}/*")}
    for folder in sorted(folders):
        dest = root / folder.relative_to(SUITE)
        dest.mkdir(parents=True)
        for src in sorted(folder.iterdir()):
            if src.is_file():
                name = src.name[:-3] if src.suffix == ".xz" else src.name
                data = src.read_bytes()
                (dest / name).write_bytes(lzma.decompress(data) if src.suffix == ".xz" else data)
    bands = sorted(root.glob("*/*/BAND/*.BAND.DAT"))
    doss = sorted(root.glob("*/*/DOSS/*.DOSS.DAT"))
    assert len(bands) == len(list(SUITE.glob("*/*/BAND/*.BAND.DAT*"))) >= 5
    assert len(doss) == len(list(SUITE.glob("*/*/DOSS/*.DOSS.DAT*"))) >= 5
    return bands, doss


def test_repo_band_files_agree(suite_files):
    for path in suite_files[0] + [SPIN_FE / "fe_band.BAND.DAT"]:
        seen = _check(path)
        assert seen["ipb"][0][0] == "ok" and seen["aea"][0][0] == "ok", path.name


def test_repo_doss_readers_unchanged(suite_files):
    """The DOSS readers are not changed; reading the band files in between (the analyzer's memo,
    the shared text cache) leaves their results as they were."""
    doss = suite_files[1] + [SPIN_FE / "fe_doss.DOSS.DAT"]

    def both(p):
        return (_run(AdvancedElectronicAnalyzer().read_dos_data, p),
                _run(DatFileProcessor().process_doss_dat_file, p))

    before = [both(p) for p in doss]
    for path in suite_files[0]:
        AdvancedElectronicAnalyzer().read_band_data(path)
    for p, (aea, dfp) in zip(doss, before):
        assert aea[0] == dfp[0] == "ok" and len(aea[1][0]) and "error" not in dfp[1], p.name
        again = both(p)
        _agree(aea, again[0], f"{p.name} read_dos_data")
        _agree(dfp, again[1], f"{p.name} process_doss_dat_file")


# ---------------------------------------------------------------- the analyzer's parse memo
def _memo():
    import mace.utils.advanced_electronic_analyzer as aea
    return aea


def test_memo_returns_fresh_objects(isolated_dir):
    path = isolated_dir / "x_band.BAND.DAT"
    path.write_text(_text(_band_lines(7, 5, 2)))
    _clear_memo()
    first = _run(_aea_new, path)
    assert len(_memo()._BAND_MEMO) == 1
    second = _run(_aea_new, path)
    _agree(first, second, "second call")
    (_, _, k1, e1), lay1 = first[1]
    (_, _, k2, e2), lay2 = second[1]
    assert k1 is not k2 and e1 is not e2 and lay1["panel_ends"] is not lay2["panel_ends"]
    assert k2.flags.writeable and e2.flags.writeable
    # a caller's in-place edit never reaches the next call
    k2 += 1.0
    e2[:] = 0.0
    lay2["panel_ends"].append(99)
    _agree(first, _run(_aea_new, path), "after in-place edits")
    for entry in _memo()._BAND_MEMO.values():
        assert not entry[0].flags.writeable and not entry[1].flags.writeable


def test_memo_rereads_a_changed_file(isolated_dir):
    path = isolated_dir / "x_band.BAND.DAT"
    lines = _band_lines(7, 5, special=False)
    path.write_text(_text(lines))
    _clear_memo()
    before = _run(_aea_new, path)
    st = path.stat()
    i = _data(lines)[3]
    lines[i] = lines[i].replace("-0.", "-1.", 1)          # same size, other value
    path.write_text(_text(lines))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert path.stat().st_size == st.st_size
    after = _run(_aea_new, path)
    _agree(_run(_aea_legacy, path), after, "rewritten file")
    assert before[1][0][3].tobytes() != after[1][0][3].tobytes()


def test_memo_skips_failed_and_ragged_parses(isolated_dir):
    _clear_memo()
    folder = isolated_dir / "y_band.BAND.DAT"                 # a folder: read_text raises, a warning is printed
    folder.mkdir()
    out = _run(_aea_new, folder)
    assert out[0] == "ok" and "Warning: Error reading BAND file" in out[2]
    ragged = isolated_dir / "x_band.BAND.DAT"
    ragged.write_text(CASES["ragged_no_nbnd"]())
    assert _run(_aea_new, ragged)[0] == "raise"
    missing = isolated_dir / "z_band.BAND.DAT"
    assert "BAND file not found" in _run(_aea_new, missing)[2]
    assert not _memo()._BAND_MEMO


def test_memo_bounds_evict_oldest(isolated_dir, monkeypatch):
    _clear_memo()
    paths = []
    for n in range(6):
        p = isolated_dir / f"m{n}_band.BAND.DAT"
        p.write_text(_text(_band_lines(7, 5, seed=n)))
        paths.append(p)
        _run(_aea_new, p)
    aea = _memo()
    assert len(aea._BAND_MEMO) == aea._BAND_MEMO_MAX == 4
    assert [key[0] for key in aea._BAND_MEMO] == [os.path.realpath(p) for p in paths[2:]]
    _run(_aea_new, paths[2])                                  # a hit moves it to the end
    assert list(aea._BAND_MEMO)[-1][0] == os.path.realpath(paths[2])
    # the byte bound: one entry is 7 k points + 7 x 5 bands
    monkeypatch.setattr(aea, "_BAND_MEMO_BYTES", 8 * (7 + 35))
    _clear_memo()
    for p in paths[:3]:
        _agree(_run(_aea_legacy, p), _run(_aea_new, p), p.name)
    assert [key[0] for key in aea._BAND_MEMO] == [os.path.realpath(paths[2])]
    monkeypatch.setattr(aea, "_BAND_MEMO_BYTES", 8 * (7 + 35) - 1)
    _clear_memo()
    _agree(_run(_aea_legacy, paths[0]), _run(_aea_new, paths[0]), "too large to keep")
    assert not aea._BAND_MEMO


def test_memo_threads(isolated_dir):
    paths = []
    for n in range(3):
        p = isolated_dir / f"t{n}_band.BAND.DAT"
        p.write_text(_text(_band_lines(9, 1001 if n == 0 else 7, 2, seed=n)))
        paths.append(p)
    want = [_run(_aea_legacy, p) for p in paths]
    _clear_memo()
    got, start = [], threading.Barrier(6)

    def work(n):
        start.wait()
        for _ in range(5):
            for i in (n % 3, (n + 1) % 3):
                got.append((i, _aea_new(paths[i])))           # no _run: redirect_stdout is process-wide

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == 60
    for i, result in got:
        assert want[i][0] == "ok"
        _same(want[i][1], result, paths[i].name)


# ---------------------------------------------------------------- the test/ corpus (bound read-only)
def test_corpus_band_files_agree(capsys):
    from helpers import require_corpus
    files = sorted(require_corpus().glob("BAND/*.BAND.DAT"))
    if not files:
        pytest.skip("test/BAND holds no BAND.DAT (the corpus is not bound)")
    for path in files:
        _check(path)
    with capsys.disabled():
        print(f"\nPF-2a parity: {len(files)} corpus BAND.DAT files, legacy == new for every reader")
    assert len(files) >= 70


# ---------------------------------------------------------------- timings (printed, never asserted)
def _median(fn, n=5):
    fn()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def _timings(path):
    ipb = _ipb()
    text = read_text(path)

    def aea_cold():
        _clear_memo()
        AdvancedElectronicAnalyzer().read_band_data(path)

    rows = [
        ("ipBANDS_V2.read_band_data", _median(lambda: _legacy_ipbands_read_band_data(str(path))),
         _median(lambda: ipb.read_band_data(str(path)))),
        ("AdvancedElectronicAnalyzer.read_band_data, memo cleared",
         _median(lambda: _legacy_aea_read_band_data(AdvancedElectronicAnalyzer(), path)), _median(aea_cold)),
        ("AdvancedElectronicAnalyzer.read_band_data, second call",
         _median(lambda: _legacy_aea_read_band_data(AdvancedElectronicAnalyzer(), path)),
         _median(lambda: AdvancedElectronicAnalyzer().read_band_data(path))),
        ("DatFileProcessor._parse_band_dat_content",
         _median(lambda: _legacy_parse_band_dat_content(DatFileProcessor(), text)),
         _median(lambda: DatFileProcessor()._parse_band_dat_content(text))),
    ]
    return "\n".join(f"  {name}: legacy {a:.3f} s, new {b:.3f} s" for name, a, b in rows)


@pytest.mark.skipif(os.environ.get("MACE_PERF_TIMINGS") != "1", reason="timings only print with MACE_PERF_TIMINGS=1")
def test_print_timings(suite_files, capsys):
    paths = suite_files[0] + [SPIN_FE / "fe_band.BAND.DAT"]
    big = max(paths, key=lambda p: p.stat().st_size)
    report = [f"\nPF-2a timings, median of 5 ({big.name}, {big.stat().st_size / 1e6:.1f} MB):", _timings(big)]
    corpus = CORPUS / "BAND" / BIG
    if corpus.is_file():
        report += [f"PF-2a timings, median of 5 ({corpus.name}, {corpus.stat().st_size / 1e6:.1f} MB):",
                   _timings(corpus)]
    with capsys.disabled():
        print("\n".join(report))
