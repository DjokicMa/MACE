"""PF-3: a live job's progress poll scans only what its .out gained, and the FREQ parser
compiles its row patterns once; both give the same answers as before, exactly.

progress._mode_cached keeps, per file (path and inode), whether each of mode_of's existence tests
has held over the text seen so far, and scans only the characters added since. mode_of itself is
unchanged and stays the reference: every result here is compared with it, on whole files (the test/
corpus when it is bound, the example suite, tests/data), on files grown line by line past every
line that flips a test, on files rewritten in place, and from several threads. A CPHF run reads
scf until its CPKS banner and an EOS run becomes qha when its FREQ lines arrive, so the mode
itself is never cached.

Crystal23FreqParser now matches its rows with precompiled patterns of the same text. The parser
as it was before PF-3 is kept below as a private reference copy, verbatim (never loaded from git
history: CI's clone is shallow), and both must give the same atoms, modes and displacement
arrays (dtype, shape and bytes; floats by float.hex), or the same exception. Timings are printed
with MACE_PERF_TIMINGS=1, never asserted.
"""
import inspect
import lzma
import os
import re
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from helpers import CORPUS
from mace.cluster import progress
from mace.cluster.progress import mode_of, read_text
from mace.plotting.engines import vibmode_viewer
from mace.plotting.engines.vibmode_viewer import ATOMIC_NUM_TO_ELEMENT, Crystal23FreqParser, _NUM
from mace.utils import calc_detection as cd

SUITE = REPO_ROOT / "examples" / "suite"
DATA = REPO_ROOT / "tests" / "data"
SP_BIG = "SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_graphene.out"     # PROFILE §2's 4.0 MB SP


# ---------------------------------------------------------------- reference copies (before PF-3)
# mode_of is kept unchanged by PF-3; a later edit of it must be noticed here.
_MODE_OF_SOURCE = r'''def mode_of(text: str) -> str:
    from mace.utils import calc_detection as cd
    mechanics = cd.mechanics_output_type(text)
    if mechanics:
        return MECHANICS_MODES[mechanics]
    if cd.is_frequency_output(text):
        return "freq"
    if cd.is_optimization_output(text):
        return "opt"
    if cd.is_cphf_output(text):         # its SCF ended; the CPHF/CPKS block runs (its progress is the SCF's)
        return "cphf"
    if cd.is_band_output(text) or cd.is_doss_output(text) or cd.is_transport_output(text) or \
            cd.is_charge_potential_output(text) or "CRYSTAL - PROPERTIES - TYPE OF CALCULATION" in text[:400_000]:
        return "properties"             # (the header: a properties run before its first block finishes)
    if "CYC " in text or "TOTAL ENERGY" in text or "SCF" in text:
        return "scf"
    return "unknown"
'''

# The detectors _MODE_ATOMS calls on a region (and the transport test's line helper): each holds only
# line-local checks, so a region scan agrees with a whole-text scan; a later edit must be noticed here.
_ATOM_DETECTOR_SOURCES = {
    "is_frequency_output": r'''def is_frequency_output(content: str) -> bool:
    """True when a CRYSTAL .out is from a FREQCALC run."""
    return _FREQ_OUTPUT_LINE.search(content) is not None
''',
    "is_band_output": r'''def is_band_output(content: str) -> bool:
    """True when a properties .out is from a BAND (band structure) run."""
    return _BAND_OUTPUT_LINE.search(content) is not None
''',
    "is_doss_output": r'''def is_doss_output(content: str) -> bool:
    """True when a properties .out is from a DOSS (density of states) run."""
    return _DOSS_OUTPUT_LINE.search(content) is not None
''',
    "is_transport_output": r'''def is_transport_output(content: str) -> bool:
    """True when a properties .out is from a BOLTZTRA (transport) run."""
    # _TRANSPORT_OUTPUT_LINE, without a MULTILINE scan of the whole file: the
    # two phrases are plain substrings, and the timing-line alternative can
    # only match on a line holding ten T's (checked line by line from there)
    if 'THERMOELECTRIC AND ELECTRONIC TRANSPORT' in content or 'SEEBECK COEFFICIENT DATA WRITTEN' in content:
        return True
    if 'BOLTZTRA' not in content:
        return False
    return _line_with_match(content, 'TTTTTTTTTT', _TRANSPORT_TIMING_LINE)
''',
    "is_charge_potential_output": r'''def is_charge_potential_output(content: str) -> bool:
    """True when a properties .out is from an ECH3/POT3 (or ECHG/POTC) run."""
    return _CHARGE_POTENTIAL_OUTPUT_LINE.search(content) is not None
''',
    "_line_with_match": r'''def _line_with_match(content: str, needle: str, line_re) -> bool:
    """Whether ``line_re`` (anchored at a line start) matches a line of
    ``content`` that holds ``needle``: the lines without it are skipped."""
    pos = content.find(needle)
    while pos >= 0:
        start = content.rfind('\n', 0, pos) + 1
        if line_re.match(content, start):
            return True
        end = content.find('\n', pos)
        if end < 0:
            return False
        pos = content.find(needle, end)
    return False
''',
}


class _LegacyFreqParser(Crystal23FreqParser):
    """Crystal23FreqParser with its row parsers as they were before PF-3 (inline patterns)."""

    def _parse_coordinates(self, lines):
        in_coord_section = False
        for i, line in enumerate(lines):
            if 'COORDINATES OF THE EQUIVALENT ATOMS' in line:
                in_coord_section = True
                continue
            if in_coord_section:
                if 'N. ATOM EQUIV' in line or line.strip() == '':
                    continue
                match = re.match(r'\s*(\d+)\s+\d+\s+\d+\s+(\d+)\s+(\w+)\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)', line)
                if match:
                    element = match.group(3).upper()
                    x, y, z = float(match.group(4)), float(match.group(5)), float(match.group(6))
                    self.atoms.append((element, x, y, z))
                elif len(self.atoms) > 0 and not line.strip().startswith(str(len(self.atoms) + 1)):
                    break
        self.n_atoms = len(self.atoms)

        if self.n_atoms == 0:
            in_input_section = False
            for i, line in enumerate(lines):
                if 'INPUT COORDINATES' in line:
                    in_input_section = True
                    continue
                if in_input_section and 'ATOM AT. N.' in line:
                    continue
                if in_input_section:
                    match = re.match(r'\s*(\d+)\s+(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)', line)
                    if match:
                        atomic_num = int(match.group(2))
                        element = ATOMIC_NUM_TO_ELEMENT.get(atomic_num, 'X')
                        x, y, z = float(match.group(3)), float(match.group(4)), float(match.group(5))
                        self.atoms.append((element, x, y, z))
                    elif len(self.atoms) > 0 and line.strip() == '':
                        break
            self.n_atoms = len(self.atoms)

    def _parse_raman_intensities(self, lines):
        """Parse Raman intensities from AVERAGED ISOTROPIC INTENSITIES section."""
        in_raman_section = False
        raman_data = {}

        for line in lines:
            if 'AVERAGED ISOTROPIC INTENSITIES' in line:
                in_raman_section = True
                continue
            if in_raman_section:
                if '-----' in line:
                    continue
                # Match: "   27-  27      330.7921 (A  )     30.21     22.63      7.58"
                match = re.match(r'\s*(\d+)-\s*\d+\s+([\d.]+)\s+\(\w+\s*\)\s+([\d.]+)', line)
                if match:
                    mode_num = int(match.group(1))
                    raman_intens = float(match.group(3))
                    raman_data[mode_num] = raman_intens
                elif raman_data and line.strip() == '':
                    # End of section
                    break

        # Update modes with Raman intensities
        for mode in self.modes:
            if mode['mode'] in raman_data:
                mode['raman_intens'] = raman_data[mode['mode']]

    def _parse_normal_modes(self, lines):
        in_normal_modes = False
        current_modes = []
        current_displacements = []
        # Eigenvector columns are emitted in the same mode order as the modes
        # table, so map column -> mode by a positional cursor. This is immune to
        # degeneracy (equal frequencies) and near-degenerate freq collisions,
        # unlike the old abs(Δfreq)<0.1 first-match lookup which overwrote
        # degenerate partners onto one mode.
        cursor = 0

        for line in lines:
            if 'NORMAL MODES NORMALIZED TO CLASSICAL AMPLITUDES' in line:
                in_normal_modes = True
                continue
            if not in_normal_modes:
                continue

            if line.strip().startswith('FREQ(CM**-1)'):
                if current_modes and current_displacements:
                    self._save_displacement_block(current_modes, current_displacements)
                tail = line.split('FREQ(CM**-1)', 1)[-1]
                freqs = [float(f) for f in re.findall(_NUM, tail)]
                n = len(freqs)
                current_modes = []
                for k in range(n):
                    idx = cursor + k
                    if idx < len(self.modes):
                        current_modes.append(self.modes[idx]['mode'])
                    else:
                        current_modes.append(idx + 1)  # fallback synthetic index
                cursor += n
                current_displacements = [[] for _ in range(n)]
                continue

            # X row carries the atom prefix ("AT.  n EL  X  v1 v2 ...");
            # Y/Z continuation rows do not. Tokenize 1-6 values dynamically so
            # the trailing block (fewer than 6 modes) is no longer dropped, and
            # E-notation is accepted.
            x_match = re.match(r'\s*AT\.\s*\d+\s+\w+\s+X\s+(.*)', line)
            if x_match:
                x_vals = [float(v) for v in re.findall(_NUM, x_match.group(1))]
                for k in range(min(len(x_vals), len(current_displacements))):
                    current_displacements[k].append([x_vals[k], 0.0, 0.0])
                continue

            y_match = re.match(r'\s+Y\s+(' + _NUM + r'.*)', line)
            if y_match:
                y_vals = [float(v) for v in re.findall(_NUM, y_match.group(1))]
                for k in range(min(len(y_vals), len(current_displacements))):
                    if current_displacements[k]:
                        current_displacements[k][-1][1] = y_vals[k]
                continue

            z_match = re.match(r'\s+Z\s+(' + _NUM + r'.*)', line)
            if z_match:
                z_vals = [float(v) for v in re.findall(_NUM, z_match.group(1))]
                for k in range(min(len(z_vals), len(current_displacements))):
                    if current_displacements[k]:
                        current_displacements[k][-1][2] = z_vals[k]
                continue

            if 'VIBRATIONAL TEMPERATURES' in line or 'THERMODYNAMIC' in line:
                if current_modes and current_displacements:
                    self._save_displacement_block(current_modes, current_displacements)
                break

        if current_modes and current_displacements:
            self._save_displacement_block(current_modes, current_displacements)


# ---------------------------------------------------------------- comparison (as tests/test_perf_parity.py)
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


# ---------------------------------------------------------------- the outputs
def _corpus_outs():
    return sorted(CORPUS.glob("**/*.out")) if CORPUS.is_dir() else []


@pytest.fixture(scope="module")
def suite_outs(tmp_path_factory):
    """The example suite's outputs, decompressed into a private folder."""
    from helpers import new_isolated_dir
    root = new_isolated_dir(tmp_path_factory.mktemp("pf3"))
    out = []
    for xz in sorted(SUITE.glob("**/*.out.xz")):
        rel = xz.relative_to(SUITE)
        dst = root / rel.parent / rel.name[:-len(".xz")]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(lzma.decompress(xz.read_bytes()))
        out.append(dst)
    assert out
    return out


_PROPS = (("band", "is_band_output"), ("doss", "is_doss_output"), ("transport", "is_transport_output"),
          ("chgpot", "is_charge_potential_output"))


def _kinds(text, mode):
    """The mode, or for a properties run the kinds of block it holds (or its header only)."""
    if mode != "properties":
        return (mode,)
    return tuple(k for k, f in _PROPS if getattr(cd, f)(text)) or ("props_header",)


@pytest.fixture(scope="module")
def catalog(suite_outs):
    """Every output read once: its group, length, kinds, mode_of and _mode_cached on a fresh memo
    and again on a hit."""
    rows = []
    for group, paths in (("corpus", _corpus_outs()), ("suite", suite_outs), ("data", sorted(DATA.glob("**/*.out")))):
        for path in paths:
            text, snap = read_text(path)
            want = mode_of(text)
            progress._MODE_CACHE.clear()
            cold = progress._mode_cached(path, text, snap["token"])
            hit = progress._mode_cached(path, text, snap["token"])
            rows.append({"group": group, "path": path, "len": len(text), "kinds": _kinds(text, want),
                         "want": want, "cold": cold, "hit": hit})
    progress._MODE_CACHE.clear()
    return rows


def _pick(catalog, kind, n=2, groups=("corpus", "suite", "data"), min_len=0):
    rows = sorted((r for r in catalog if kind in r["kinds"] and r["group"] in groups and r["len"] > min_len),
                  key=lambda r: (r["len"], str(r["path"])))
    return [r["path"] for r in rows[:n]]


@pytest.fixture(autouse=True)
def _fresh_memos():
    progress._MEMO.clear()
    progress._MODE_CACHE.clear()
    yield
    progress._MEMO.clear()
    progress._MODE_CACHE.clear()


def _poll(path):
    text, snap = read_text(path)
    return text, progress._mode_cached(path, text, snap["token"])


# ---------------------------------------------------------------- mode: whole files
def test_mode_of_unchanged():
    assert inspect.getsource(progress.mode_of) == _MODE_OF_SOURCE


def test_atom_detectors_unchanged():
    """The region rule holds for the detector bodies too: every check is line-local, and a guard
    (``'BOLTZTRA' not in content``) is implied by the line match it guards (the timing line holds
    BOLTZTRA). An edit of one must be reviewed against the rule, then repinned."""
    for name, source in _ATOM_DETECTOR_SOURCES.items():
        assert inspect.getsource(getattr(cd, name)) == source, name


def test_no_atom_pattern_spans_a_newline():
    """The region rule: a test that held over a prefix ending at a line end holds over every
    longer text, and the rest is scanned from there. True only while no pattern can match a
    newline (no DOTALL, no \\s, \\S, \\W, \\D or \\n outside a negated class that holds \\n)."""
    names = ("_ELASTIC_OUTPUT_LINE", "_EOS_OUTPUT_LINE", "_FREQ_OUTPUT_LINE", "_OPT_OUTPUT_LINE", "_CPHF_OUTPUT_LINE",
             "_BAND_OUTPUT_LINE", "_DOSS_OUTPUT_LINE", "_CHARGE_POTENTIAL_OUTPUT_LINE", "_TRANSPORT_TIMING_LINE")
    for name in names:
        rx = getattr(cd, name)
        assert not rx.flags & re.DOTALL, name
        classes = re.findall(r"\[\^((?:\\.|[^\]])*)\]", rx.pattern)
        assert all("\\n" in c for c in classes), (name, classes)
        rest = re.sub(r"\[\^(?:\\.|[^\]])*\]", "", rx.pattern)
        assert not re.search(r"\\[sSWDn]", rest), name
        assert not re.search(r"(?<!\\)\.", rest), name
    atoms = [name for name, _test, _limit in progress._MODE_ATOMS]
    assert atoms == ["elastic", "eos", "freq", "opt", "cphf", "band", "doss", "transport", "chgpot", "props_header",
                     "scf_words"]
    # the band test's prefilter: a substring every alternative of its regex holds literally
    assert all("BAND" in alt for alt in cd._BAND_OUTPUT_LINE.pattern.split("|"))


def _check_group(catalog, group, capsys, minimum):
    rows = [r for r in catalog if r["group"] == group]
    if group == "corpus" and not rows:
        pytest.skip("the test/ corpus is not bound")
    bad = [(str(r["path"]), r["want"], r["cold"], r["hit"]) for r in rows if not r["want"] == r["cold"] == r["hit"]]
    assert not bad, bad[:5]
    with capsys.disabled():
        counts = {}
        for r in rows:
            counts[r["want"]] = counts.get(r["want"], 0) + 1
        print(f"\nPF-3 mode parity ({group}): {len(rows)} outputs, _mode_cached == mode_of cold and on a hit; {counts}")
    assert len(rows) >= minimum


def test_mode_whole_corpus(catalog, capsys):
    _check_group(catalog, "corpus", capsys, 600)


def test_mode_whole_suite_and_data(catalog, capsys):
    _check_group(catalog, "suite", capsys, 40)
    _check_group(catalog, "data", capsys, 40)


# ---------------------------------------------------------------- mode: growing files
def _lines(text):
    lines = text.splitlines(keepends=True)
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    return lines, offs


def _first_line_holding(text, offs, test, limit):
    """The smallest line count k for which the atom test holds over the first k lines (the tests
    only grow with k), or None."""
    def holds(k):
        s = text[:offs[k]]
        return bool(test(cd, s if limit is None else s[:limit]))
    n = len(offs) - 1
    if not holds(n):
        return None
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if holds(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _cuts(text, offs):
    """Line counts to grow to: 20 even steps, one-line steps around every line that flips an atom
    test, and around the 400,000-character limit of the properties header."""
    n = len(offs) - 1
    cuts = {max(1, round(n * i / 20)) for i in range(1, 21)}
    for _name, test, limit in progress._MODE_ATOMS:
        k = _first_line_holding(text, offs, test, limit)
        if k is not None:
            cuts.update((k - 1, k, k + 1))
    if len(text) > 400_000:
        k0 = max(k for k in range(n + 1) if offs[k] <= 400_000)
        cuts.update((k0 - 1, k0, k0 + 1, k0 + 2))
    return sorted(c for c in cuts if 1 <= c <= n)


def _grow(src, dst):
    """Grow dst from src's first line to the whole text at line ends; the modes after each step."""
    text, _ = read_text(src)
    lines, offs = _lines(text)
    cuts = _cuts(text, offs)
    assert len(cuts) >= 20, (src, len(cuts))
    with open(dst, "wb") as fh:
        fh.write(text[:offs[1]].encode("utf-8"))
    ino = os.stat(dst).st_ino
    done, seen = 1, []
    for k in [1] + [c for c in cuts if c > 1]:
        if k > done:
            with open(dst, "ab") as fh:
                fh.write(text[offs[done]:offs[k]].encode("utf-8"))
            done = k
        now, got = _poll(dst)
        assert os.stat(dst).st_ino == ino
        want = mode_of(now)
        assert got == want, f"{src}: after {len(now)} characters (line {k}) mode_of {want}, _mode_cached {got}"
        seen.append(want)
    assert seen[-1] == mode_of(text)
    return seen


_GROW_KINDS = ("elastcon", "eos", "qha", "freq", "opt", "cphf", "band", "doss", "transport", "chgpot",
               "props_header", "scf")


def test_mode_growth(catalog, isolated_dir, capsys):
    corpus = any(r["group"] == "corpus" for r in catalog)
    report, seqs = [], {}
    for kind in _GROW_KINDS:
        picks = _pick(catalog, kind)
        if kind == "doss":
            picks += _pick(catalog, kind, n=1, min_len=420_000)       # past the header's 400,000 limit
        need = 2 if corpus or kind not in ("chgpot",) else 1        # one charge+potential output outside test/
        assert len(set(picks)) >= need, (kind, picks)
        # and the first one with its lines' leading blanks removed: a marker then starts its region
        # at the region's first character, so a scan that starts late misses it
        flush = isolated_dir / f"flush_{kind}.out"
        flush.write_text("".join(ln.lstrip(" \t") for ln in read_text(picks[0])[0].splitlines(keepends=True)))
        for n, src in enumerate(list(dict.fromkeys(picks)) + [flush]):
            progress._MODE_CACHE.clear()
            seq = _grow(src, isolated_dir / f"grow_{kind}_{n}.out")
            seqs.setdefault(kind, []).append(seq)
            report.append(f"{kind}: {Path(src).name} {len(seq)} steps, {' -> '.join(dict.fromkeys(seq))}")
    # a CPHF run reads scf before its CPKS banner and cphf after; an EOS run becomes qha with its FREQ lines
    assert any("scf" in s and s[-1] == "cphf" and s.index("cphf") > s.index("scf") for s in seqs["cphf"]), seqs["cphf"]
    assert any("eos" in s and s[-1] == "qha" and s.index("qha") > s.index("eos") for s in seqs["qha"]), seqs["qha"]
    with capsys.disabled():
        print("\nPF-3 growth:\n  " + "\n  ".join(report))


def test_properties_header_limit(isolated_dir):
    """The properties header counts only within the first 400,000 characters, as in mode_of:
    before that limit, straddling it and past it, written in one piece or line by line."""
    filler = " SCF FILLER LINE 0123456789\n"
    head = " CRYSTAL - PROPERTIES - TYPE OF CALCULATION\n"
    seen = set()
    for n, start in enumerate((399_000, 399_950, 400_000 - len(head) + 1, 400_000 - len(head) + 2, 399_990,
                               400_010)):
        body = filler * (start // len(filler)) + " " * (start % len(filler)) + "\n"
        for steps in ((body + head + filler,), (body, head, filler)):
            p = isolated_dir / f"head_{n}_{len(steps)}.out"
            p.write_text("")
            progress._MODE_CACHE.clear()
            for part in steps:
                with open(p, "a") as fh:
                    fh.write(part)
                text, got = _poll(p)
                assert got == mode_of(text), (start, len(text))
                seen.add(got)
    assert seen == {"scf", "properties"}


# ---------------------------------------------------------------- mode: rewritten and replaced files
_PAD = "".join(f" PAD LINE {i:04d} {'.' * 60}\n" for i in range(80))      # > 4096 characters, no test holds


def _blank(text, rx):
    """text with every line rx matches replaced by spaces of the same length."""
    return "".join((" " * (len(ln) - 1) + "\n") if rx.match(ln) else ln for ln in text.splitlines(keepends=True))


def _rewrite(path, text):
    with open(path, "r+b") as fh:                 # the same inode, as the job script's fallback overwrites the .out
        fh.seek(0)
        fh.write(text.encode("utf-8"))
        fh.truncate()


def _small(catalog, kind):
    picks = _pick(catalog, kind, n=1, groups=("suite", "data"))
    assert picks, kind
    return read_text(picks[0])[0]


@pytest.mark.parametrize("kind,rx", [("opt", "_OPT_OUTPUT_LINE"), ("cphf", "_CPHF_OUTPUT_LINE")])
def test_rewrite_in_place_drops_hits(catalog, isolated_dir, kind, rx):
    """The same head, the same edge and the same length, a different middle: an opt or cphf run
    rewritten in place into an scf run reads scf (a hit never survives a rewrite)."""
    src = _small(catalog, kind)
    a = _PAD + src + _PAD
    s = _PAD + _blank(src, getattr(cd, rx)) + _PAD
    assert len(a) == len(s) and a[:4096] == s[:4096] and a[-4096:] == s[-4096:] and a != s
    assert mode_of(a) == kind and mode_of(s) == "scf"
    p = isolated_dir / "job.out"
    p.write_text(a)
    ino = os.stat(p).st_ino
    assert _poll(p)[1] == kind
    _rewrite(p, s)
    assert os.stat(p).st_ino == ino
    assert _poll(p)[1] == "scf"
    with open(p, "a") as fh:                       # and longer
        fh.write(_PAD)
    assert _poll(p)[1] == "scf"


def test_invalidation(catalog, isolated_dir):
    src = _small(catalog, "opt")
    a = _PAD + src + _PAD
    s = _PAD + _blank(src, cd._OPT_OUTPUT_LINE) + _PAD
    p = isolated_dir / "job.out"
    lines, offs = _lines(a)

    def check(text_written):
        text, got = _poll(p)
        assert text == text_written
        assert got == mode_of(text)
        return got

    p.write_text(a)
    ino = os.stat(p).st_ino
    assert check(a) == "opt"
    cases = [
        a[:offs[len(lines) // 2]],                                  # the same inode, shorter
        " ANOTHER RUN\n" + s + _PAD,                                 # longer, a different head
        a[:offs[-2]] + " AN EDGE THAT DIFFERS\n" + _PAD,             # the same head, a different edge
        a[:offs[len(lines) // 2]] + s[offs[len(lines) // 2]:] + _PAD,    # the same head, longer, the rest an scf run's
        a,
    ]
    for text in cases:
        _rewrite(p, text)
        assert os.stat(p).st_ino == ino
        check(text)
    # deleted and created again (a new inode, or the old one reused)
    p.unlink()
    p.write_text(s)
    assert check(s) == "scf"
    # a reused inode with other content: the old token, another text
    p.write_text(a)
    text, snap = read_text(p)
    assert progress._mode_cached(p, text, snap["token"]) == "opt"
    assert progress._mode_cached(p, s, snap["token"]) == "scf"
    assert progress._mode_cached(p, a + _PAD, snap["token"]) == mode_of(a + _PAD)
    # a token it cannot parse, empty text, a text without its final newline: mode_of, nothing stored
    progress._MODE_CACHE.clear()
    for tok in ("", "x:1", None, "abc"):
        assert progress._mode_cached(p, a, tok) == "opt"
    assert progress._mode_cached(p, "", snap["token"]) == mode_of("") == "unknown"
    assert progress._mode_cached(p, a[:-1], snap["token"]) == mode_of(a[:-1])
    assert not progress._MODE_CACHE


# ---------------------------------------------------------------- mode: laziness
class _CountingPattern:
    def __init__(self, rx, name, log):
        self.rx, self.name, self.log = rx, name, log
        self.pattern, self.flags = rx.pattern, rx.flags

    def search(self, *a, **k):
        self.log[self.name] = self.log.get(self.name, 0) + 1
        return self.rx.search(*a, **k)

    def match(self, *a, **k):
        self.log[self.name] = self.log.get(self.name, 0) + 1
        return self.rx.match(*a, **k)


_PATTERNS = ("_ELASTIC_OUTPUT_LINE", "_EOS_OUTPUT_LINE", "_FREQ_OUTPUT_LINE", "_OPT_OUTPUT_LINE", "_CPHF_OUTPUT_LINE",
             "_BAND_OUTPUT_LINE", "_DOSS_OUTPUT_LINE", "_CHARGE_POTENTIAL_OUTPUT_LINE", "_TRANSPORT_TIMING_LINE")


@pytest.mark.parametrize("kind,asked", [
    ("opt", ["elastic", "eos", "freq", "opt"]),
    ("freq", ["elastic", "eos", "freq"]),
    ("cphf", ["elastic", "eos", "freq", "opt", "cphf"]),
    ("qha", ["elastic", "eos", "freq"]),
    ("scf", ["elastic", "eos", "freq", "opt", "cphf", "band", "doss", "transport", "chgpot", "props_header", "scf_words"]),
])
def test_cold_scan_is_lazy(catalog, monkeypatch, capsys, kind, asked):
    """A cold _mode_cached asks only the tests mode_of evaluates, in its order, and runs a regex
    only where mode_of runs it (a false guard substring stops it)."""
    path = (_pick(catalog, kind, n=1, groups=("corpus",)) or _pick(catalog, kind, n=1))[0]
    text, snap = read_text(path)
    calls = []
    wrapped = tuple((name, (lambda t, name=name: lambda c, s: (calls.append(name), t(c, s))[1])(test), limit)
                    for name, test, limit in progress._MODE_ATOMS)
    monkeypatch.setattr(progress, "_MODE_ATOMS", wrapped)
    logs = {"mode_of": {}, "cached": {}}
    for which in ("mode_of", "cached"):
        for name in _PATTERNS:
            monkeypatch.setattr(cd, name, _CountingPattern(getattr(cd, name) if which == "mode_of" else
                                                           getattr(cd, name).rx, name, logs[which]))
        if which == "mode_of":
            want = mode_of(text)
        else:
            got = progress._mode_cached(path, text, snap["token"])
    assert got == want
    assert calls == asked, calls
    assert set(logs["cached"]) <= set(logs["mode_of"]), logs
    skipped = set(logs["mode_of"]) - set(logs["cached"])        # only the band regex, by its "BAND" prefilter
    assert skipped <= {"_BAND_OUTPUT_LINE"} and (not skipped or "BAND" not in text), logs
    assert all(logs["cached"][n] <= logs["mode_of"][n] for n in logs["cached"]), logs
    with capsys.disabled():
        print(f"\nPF-3 lazy ({kind}, {Path(path).name}): atoms {calls}; regex calls mode_of {logs['mode_of']}, "
              f"_mode_cached {logs['cached']}")


# ---------------------------------------------------------------- progress() unchanged
def test_progress_unchanged(catalog, monkeypatch, capsys):
    by_mode = {}
    for group in ("corpus", "suite", "data"):     # corpus outputs first; the modes test/ lacks from the repo's
        mine = {}
        for r in sorted((r for r in catalog if r["group"] == group), key=lambda r: (r["len"], str(r["path"]))):
            mine.setdefault(r["want"], []).append(r["path"])
        for m, paths in mine.items():
            by_mode.setdefault(m, paths)
    picks = []
    while len(picks) < 30 and any(by_mode.values()):
        for m in sorted(by_mode):
            if by_mode[m] and len(picks) < 30:
                lst = by_mode[m]
                picks.append(lst.pop(len(lst) // 2))                  # spread over the sizes
    new = []
    for p in picks:
        progress._MEMO.clear()
        progress._MODE_CACHE.clear()
        new.append(progress.progress(p))
    monkeypatch.setattr(progress, "_mode_cached", lambda p, t, tok: progress.mode_of(t))
    for p, res in zip(picks, new):
        progress._MEMO.clear()
        _same(progress.progress(p), res, str(p))
    with capsys.disabled():
        print(f"\nPF-3 progress() parity: {len(picks)} outputs, modes {sorted({r['mode'] for r in new})}")
    assert len(picks) >= 20


# ---------------------------------------------------------------- concurrency and the bound
def test_threads_polling_growing_files(catalog, isolated_dir):
    files = []
    for n, kind in enumerate(("cphf", "qha", "opt", "transport")):
        text = read_text(_pick(catalog, kind, n=1, groups=("suite", "data"))[0])[0]
        lines, offs = _lines(text)
        steps = [offs[max(1, round(len(lines) * i / 30))] for i in range(1, 31)]
        p = isolated_dir / f"thread_{n}.out"
        p.write_text(text[:offs[1]])
        files.append({"path": p, "text": text, "steps": steps, "done": offs[1], "lock": threading.Lock()})
    errors, start = [], threading.Barrier(8)

    def work(f):
        start.wait()
        try:
            for _ in range(40):
                with f["lock"]:
                    nxt = next((s for s in f["steps"] if s > f["done"]), None)
                    if nxt is not None:
                        with open(f["path"], "ab") as fh:
                            fh.write(f["text"][f["done"]:nxt].encode("utf-8"))
                        f["done"] = nxt
                text, got = _poll(f["path"])
                want = mode_of(text)
                if got != want:
                    errors.append((f["path"].name, len(text), want, got))
        except Exception as e:                    # pragma: no cover - reported below
            errors.append(repr(e))

    threads = [threading.Thread(target=work, args=(files[i % 4],)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:5]
    assert all(f["done"] == len(f["text"]) for f in files)
    assert len(progress._MODE_CACHE) <= progress.MODE_CACHE_SIZE


def test_memo_bound_evicts_least_recently_used(isolated_dir):
    assert progress.MODE_CACHE_SIZE == 64
    p = isolated_dir / "x.out"
    text = " SCF ENDED\n"
    p.write_text(text)
    for i in range(70):
        assert progress._mode_cached(p, text, f"{10 ** 9 + i}:{len(text)}") == "scf"
        assert len(progress._MODE_CACHE) <= 64
    keys = list(progress._MODE_CACHE)
    assert len(keys) == 64 and keys[0] == (str(p), 10 ** 9 + 6) and keys[-1] == (str(p), 10 ** 9 + 69)
    progress._mode_cached(p, text, f"{10 ** 9 + 6}:{len(text)}")          # used again: now the newest
    progress._mode_cached(p, text, f"{10 ** 9 + 70}:{len(text)}")
    keys = list(progress._MODE_CACHE)
    assert (str(p), 10 ** 9 + 6) in keys and (str(p), 10 ** 9 + 7) not in keys and len(keys) == 64


# ---------------------------------------------------------------- FREQ parser
def _parse(cls, path):
    try:
        p = cls(str(path))
    except Exception as e:
        return ("raise", type(e), str(e))
    return ("ok", p.atoms, p.n_atoms, p.modes, p.displacements)


def _freq_agree(path):
    old, new = _parse(_LegacyFreqParser, path), _parse(Crystal23FreqParser, path)
    assert old[0] == new[0], (str(path), old[:3], new[:3])
    if old[0] == "raise":
        assert old[1:] == new[1:], str(path)
        return old[0]
    for label, a, b in zip(("atoms", "n_atoms", "modes", "displacements"), old[1:], new[1:]):
        _same(a, b, f"{path}: {label}")
    return old[0]


def test_freq_corpus(capsys):
    files = sorted((CORPUS / "FREQ").glob("*.out")) if (CORPUS / "FREQ").is_dir() else []
    if not files:
        pytest.skip("the test/ corpus is not bound")
    outcomes = [_freq_agree(p) for p in files]
    with capsys.disabled():
        print(f"\nPF-3 FREQ parity (corpus): {len(files)} outputs, legacy == new "
              f"({outcomes.count('raise')} raise the same exception)")
    assert len(files) >= 150


def _freq_outside_corpus(suite_outs):
    return [p for p in list(suite_outs) + sorted(DATA.glob("**/*.out")) if cd.is_frequency_output(read_text(p)[0])]


def test_freq_suite_and_data(suite_outs, capsys):
    files = _freq_outside_corpus(suite_outs)
    for p in files:
        _freq_agree(p)
    with capsys.disabled():
        print(f"\nPF-3 FREQ parity (suite and tests/data): {len(files)} outputs, legacy == new")
    assert len(files) >= 10


def _largest_freq(suite_outs):
    files = sorted((CORPUS / "FREQ").glob("*.out")) if (CORPUS / "FREQ").is_dir() else []
    files = files or _freq_outside_corpus(suite_outs)
    return max(files, key=lambda p: (p.stat().st_size, str(p)))


def test_freq_parse_job(suite_outs, isolated_dir, monkeypatch):
    from mace.gui import freq as gui_freq
    big = _largest_freq(suite_outs)
    size = big.stat().st_size
    new = gui_freq.parse_job(path=str(big), start=0, end=size, tmpdir=str(isolated_dir))
    monkeypatch.setattr(vibmode_viewer, "Crystal23FreqParser", _LegacyFreqParser)
    old = gui_freq.parse_job(path=str(big), start=0, end=size, tmpdir=str(isolated_dir))
    _same(old, new, big.name)
    assert new["modes"] and new["displacements"]


# ---------------------------------------------------------------- timings (printed, never asserted)
def _median(fn, n=5, setup=None):
    if setup:
        setup()
    fn()
    times = []
    for _ in range(n):
        if setup:
            setup()
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def _legacy_mode(monkeypatch):
    monkeypatch.setattr(progress, "_mode_cached", lambda p, t, tok: progress.mode_of(t))


def _clear():
    progress._MEMO.clear()
    progress._MODE_CACHE.clear()


@pytest.mark.skipif(os.environ.get("MACE_PERF_TIMINGS") != "1", reason="timings only print with MACE_PERF_TIMINGS=1")
def test_print_timings(catalog, suite_outs, isolated_dir, capsys):
    import hashlib
    from mace.gui import freq as gui_freq
    from mace.gui import outindex
    rows = []
    sp = CORPUS / SP_BIG
    if not sp.is_file():
        sp = max((r["path"] for r in catalog if r["want"] == "scf"), key=lambda p: p.stat().st_size)
    opts = sorted((CORPUS / "OPT").glob("*.out")) if (CORPUS / "OPT").is_dir() else []
    opts = opts or [r["path"] for r in catalog if r["want"] == "opt"]
    opt = max(opts, key=lambda p: (p.stat().st_size, str(p)))
    frq = _largest_freq(suite_outs)
    mp = pytest.MonkeyPatch()
    try:
        # progress() cold, and after one appended line (the memo misses; the mode cache holds the rest)
        for label, path in (("SP", sp), ("OPT", opt), ("FREQ", frq)):
            new = _median(lambda: progress.progress(path), setup=_clear)
            _legacy_mode(mp)
            old = _median(lambda: progress.progress(path), setup=_clear)
            mp.undo()
            rows.append((f"progress() cold, {label} {path.stat().st_size / 1e6:.1f} MB", old, new))
        work = isolated_dir / "live.out"
        work.write_bytes(sp.read_bytes())
        line = " CYC   1 ETOT(AU) -1.0 DETOT -1.0E-06 tst  1.0E-08 PX  1.0E-02\n"

        def grow():
            with open(work, "a") as fh:
                fh.write(line)
        new = _median(lambda: progress.progress(work), setup=grow)
        _legacy_mode(mp)
        old = _median(lambda: progress.progress(work), setup=grow)
        mp.undo()
        rows.append(("progress() growth poll (one line appended), SP", old, new))
        # the mode alone, cold (the B2 bound) and on growth
        for label, path in (("SP", sp), ("OPT", opt), ("FREQ", frq)):
            text, snap = read_text(path)
            old = _median(lambda: mode_of(text))
            new = _median(lambda: progress._mode_cached(path, text, snap["token"]), setup=progress._MODE_CACHE.clear)
            dig = _median(lambda: hashlib.blake2b(text.encode("utf-8", "surrogatepass")).digest())
            rows.append((f"mode cold, {label} (bound 1.1 x mode_of + 5 ms = {1.1 * old * 1e3 + 5:.1f} ms; "
                         f"digest {dig * 1e3:.1f} ms)", old, new))
        text, snap = read_text(work)
        progress._mode_cached(work, text, snap["token"])
        grown = text + line
        rows.append(("mode growth (one line), SP", _median(lambda: mode_of(grown)),
                     _median(lambda: progress._mode_cached(work, grown, snap["token"]))))
        # the GUI's FREQ parse: the FREQ section, as the GUI reads it
        start, end = outindex.build(frq).freq
        new = _median(lambda: gui_freq.parse_job(path=str(frq), start=start, end=end, tmpdir=str(isolated_dir)))
        mp.setattr(vibmode_viewer, "Crystal23FreqParser", _LegacyFreqParser)
        old = _median(lambda: gui_freq.parse_job(path=str(frq), start=start, end=end, tmpdir=str(isolated_dir)))
        mp.undo()
        rows.append((f"freq.parse_job, section {start:,}..{end:,} of {frq.name[:40]}", old, new))
    finally:
        mp.undo()
    with capsys.disabled():
        print("\nPF-3 timings, median of 5:\n" + "\n".join(f"  {name}: legacy {a * 1e3:.1f} ms, new {b * 1e3:.1f} ms"
                                                          for name, a, b in rows))


def test_freq_patterns_same_text():
    """The precompiled row patterns hold the inline patterns' text, with flags 0 (str patterns: re.UNICODE)."""
    legacy = {
        "_COORD_ROW_RE": r'\s*(\d+)\s+\d+\s+\d+\s+(\d+)\s+(\w+)\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)',
        "_INPUT_ROW_RE": r'\s*(\d+)\s+(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)',
        "_RAMAN_ROW_RE": r'\s*(\d+)-\s*\d+\s+([\d.]+)\s+\(\w+\s*\)\s+([\d.]+)',
        "_NUM_RE": _NUM,
        "_X_ROW_RE": r'\s*AT\.\s*\d+\s+\w+\s+X\s+(.*)',
        "_Y_ROW_RE": r'\s+Y\s+(' + _NUM + r'.*)',
        "_Z_ROW_RE": r'\s+Z\s+(' + _NUM + r'.*)',
    }
    for name, text in legacy.items():
        rx = getattr(vibmode_viewer, name)
        assert rx.pattern == text and rx.flags == re.compile(text).flags == re.UNICODE, name
