"""
CrystalInputParser: parses CRYSTAL17/23 input files (.d12).
Moved here unchanged from d12_parsers.py, which re-exports it.
"""

import re
from typing import Dict, List, Any, Optional
from .d12_constants import (
    OPTGEOM_TYPE_KEYWORDS,
    RHOMBOHEDRAL_SPACEGROUPS,
    crystal23_functional_keyword,
    mace_functional_name,
    CUSTOM_FUNCTIONAL,
)
from .soc_ecp import is_spin_orbit_deck, is_two_component_deck
from .d12_deck_text import LOW_DIM_GROUPS, STANDALONE_XC_TO_FUNCTIONAL, XC_PAIR_TO_FUNCTIONAL


class CrystalInputParser:
    """Enhanced parser for CRYSTAL17/23 input files"""

    def __init__(self, input_file: str):
        self.input_file = input_file
        self.data = {
            "spacegroup": None,
            "dimensionality": "CRYSTAL",
            "basis_set_type": "INTERNAL",
            "basis_set": None,
            "basis_set_path": None,
            "scf_method": "DIIS",
            "scf_maxcycle": 800,
            "fmixing": 30,
            "k_points": None,
            "origin_setting": "0 0 0",
            # Default to closed-shell; set True only when a SPIN keyword is found
            # (mirrors CrystalOutputParser). Without this the key was absent for
            # closed-shell inputs, so downstream `.get("spin_polarized", True)`
            # re-injected SPIN into closed-shell re-runs.
            "spin_polarized": False,
            "optimization_settings": {},
            "freq_settings": {},
            "external_basis_info": [],
            "external_basis_data": [],  # Store the actual basis set data
        }

    def parse(self) -> Dict[str, Any]:
        """Parse the input file"""
        with open(self.input_file, "r") as f:
            lines = f.readlines()

        # The title record, as written (the deck writer names it after the file)
        if lines:
            self.data["title"] = lines[0].rstrip("\r\n")

        # Extract dimensionality and space group
        # Line 1 is the free-text title, never a keyword (see
        # _extract_optimization_settings).
        for i, line in enumerate(lines):
            if i > 0 and line.strip() in ["CRYSTAL", "SLAB", "POLYMER", "MOLECULE"]:
                self.data["dimensionality"] = line.strip()
                # Next lines should have origin and space group for CRYSTAL
                if self.data["dimensionality"] == "CRYSTAL" and i + 2 < len(lines):
                    self.data["origin_setting"] = lines[i + 1].strip()
                    try:
                        self.data["spacegroup"] = int(lines[i + 2].strip())
                    except:
                        pass
                elif self.data["dimensionality"] in ["SLAB", "POLYMER"] and i + 1 < len(
                    lines
                ):
                    try:
                        self.data["spacegroup"] = int(lines[i + 1].strip())
                    except:
                        pass
                # The rest of the geometry input: group records, the cell
                # record and the atoms. New keys only; the ones above keep
                # their long-standing values.
                try:
                    self._extract_geometry(lines, i)
                except (ValueError, IndexError) as exc:
                    # Say so, rather than leave the geometry keys silently
                    # absent: the deck's geometry input was not understood.
                    self.data["geometry_unparsed"] = str(exc) or type(exc).__name__
                break

        # Extract basis set
        self._extract_basis_set(lines)

        # Extract optimization settings
        self._extract_optimization_settings(lines)

        # The module block of an ELASTIC/EOS/QHA/CPHF deck
        self._extract_elastic_settings(lines)

        # Extract DFT settings
        self._extract_dft_settings(lines)

        # Extract SCF settings
        for i, line in enumerate(lines):
            if i == 0:
                continue  # the title
            if line.strip() == "MAXCYCLE" and "OPTGEOM" not in lines[max(0, i - 5) : i]:
                if i + 1 < len(lines):
                    try:
                        self.data["scf_maxcycle"] = int(lines[i + 1].strip())
                    except:
                        pass
            elif line.strip() == "FMIXING":
                if i + 1 < len(lines):
                    try:
                        self.data["fmixing"] = int(lines[i + 1].strip())
                    except:
                        pass
            elif line.strip() in ["DIIS", "ANDERSON", "BROYDEN"]:
                self.data["scf_method"] = line.strip()

        # Extract k-points
        for i, line in enumerate(lines):
            if i > 0 and line.strip() == "SHRINK":
                if i + 1 < len(lines):
                    # The k-point values are on the line immediately after SHRINK
                    # Format can be either "k n_shrink" or "0 n_shrink" (followed by ka kb kc on next line)
                    shrink_line = lines[i + 1].strip()
                    if i + 2 < len(lines) and shrink_line.startswith("0 "):
                        # Directional format: next line has ka kb kc
                        self.data["k_points"] = lines[i + 2].strip()
                    else:
                        # Simple format: this line has the k-point info
                        self.data["k_points"] = shrink_line
                break

        # The SCF controls in the form the writer reads (settings["scf_settings"]).
        # The top-level keys above were never read back by the writer, so every
        # regenerated deck reverted to DIIS / MAXCYCLE 800 / FMIXING 30.
        scf_settings = self._extract_scf_block_settings(lines)
        if scf_settings:
            self.data["scf_settings"] = scf_settings

        # A two-component deck (TWOCOMPON block), with SOC in it: a deck
        # derived from it is written as a SOC deck too, unless the template
        # says "soc": false. Set only for such a deck.
        content = "".join(lines)
        if is_two_component_deck(content):
            self.data["two_component"] = True
            if is_spin_orbit_deck(content):
                self.data["soc"] = True

        return self.data

    def _extract_geometry(self, lines: List[str], dim_idx: int) -> None:
        """Read the geometry records that follow the dimensionality keyword.

        Adds (never replaces) these keys, each only when its record parses:

        - ``layer_group`` (SLAB), ``rod_group`` (POLYMER), ``point_group``
          (MOLECULE): the deck's own group record. For SLAB and POLYMER this is
          the number CRYSTAL reads there (1-80 / 1-99), never a 3D space group.
        - ``rhombohedral_axes``: CRYSTAL's IFHR flag (CRYSTAL decks), and
          ``origin_shift`` when IFSO > 1 makes the deck carry one.
        - ``cell_record``: the cell record's values as floats, i.e. only the
          free parameters the group leaves (cubic ``a``; SLAB ``a[,b][,gamma]``
          by the layer group's 2D lattice; POLYMER ``a``).
        - ``cell_parameters``: those values expanded to the full cell,
          ``{a, b, c, alpha, beta, gamma}``. SLAB has no c (None) and POLYMER
          only a (b, c, gamma None); the angles a SLAB/POLYMER record fixes are 90.
        - ``n_atoms`` and ``atoms``: one dict per atom record with the
          conventional ``atom_number`` as written (e.g. 206 for an ECP C), the
          ``atomic_number`` (that modulo 100) and ``x``, ``y``, ``z`` as floats
          in the deck's own units.
        - ``atom_coordinate_text``: each atom's ``[x, y, z]`` as the deck
          spells them. The deck writer prints fractional coordinates as the
          text it is given, so these are what reproduce the records exactly.
        - ``atom_labels``: the last word of each atom record when it has more
          than the four values CRYSTAL reads (MACE ends it with the element
          symbol, or X when it was handed an ECP number such as 247), else None.

        Raises ValueError/IndexError on a record it cannot read (including a
        space group symbol it cannot map); the caller leaves the keys it has
        not set yet absent and records why in ``geometry_unparsed``.
        """
        from .d12_constants import spacegroup_number_from_symbol

        dim = self.data["dimensionality"]
        records = [line.split("#", 1)[0].split() for line in lines]
        j = dim_idx + 1

        def _floats(n: int) -> List[float]:
            values = [float(v) for v in records[j][:n]]
            if len(values) != n:
                raise ValueError("short record")
            return values

        rhombohedral = False
        if dim == "CRYSTAL":
            iflag, ifhr, ifso = (int(v) for v in records[j][:3])
            rhombohedral = ifhr == 1
            self.data["rhombohedral_axes"] = rhombohedral
            j += 1
            if iflag == 1:
                # Hermann-Mauguin symbol instead of the number.
                symbol = lines[j].split("#", 1)[0].strip()
                group = spacegroup_number_from_symbol(symbol)
                if group is None:
                    raise ValueError(f"unknown space group symbol {symbol!r}")
            else:
                group = int(records[j][0])
            j += 1
            if ifso > 1:
                self.data["origin_shift"] = [float(v) for v in records[j][:3]]
                j += 1
            if 1 <= group <= 2:
                a, b, c, alpha, beta, gamma = values = _floats(6)
            elif group <= 15:
                values = _floats(4)
                a, b, c, beta = values
                alpha = gamma = 90.0
            elif group <= 74:
                values = _floats(3)
                a, b, c = values
                alpha = beta = gamma = 90.0
            elif group <= 142:
                values = _floats(2)
                a, c = values
                b, alpha, beta, gamma = a, 90.0, 90.0, 90.0
            elif group <= 194:
                if rhombohedral and group in RHOMBOHEDRAL_SPACEGROUPS:
                    values = _floats(2)
                    a, alpha = values
                    b = c = a
                    beta = gamma = alpha
                else:
                    values = _floats(2)
                    a, c = values
                    b, alpha, beta, gamma = a, 90.0, 90.0, 120.0
            elif group <= 230:
                values = _floats(1)
                a = b = c = values[0]
                alpha = beta = gamma = 90.0
            else:
                raise ValueError(f"space group {group} out of range")
        elif dim == "SLAB":
            group = int(records[j][0])
            if not 1 <= group <= LOW_DIM_GROUPS["SLAB"][1]:
                raise ValueError(f"layer group {group} out of range 1-80")
            self.data["layer_group"] = group
            j += 1
            c = None
            alpha = beta = 90.0
            if group <= 7:        # oblique: a, b, gamma
                values = _floats(3)
                a, b, gamma = values
            elif group <= 48:     # rectangular: a, b
                values = _floats(2)
                a, b = values
                gamma = 90.0
            else:                 # square 49-64, hexagonal 65-80: a
                values = _floats(1)
                a = b = values[0]
                gamma = 90.0 if group <= 64 else 120.0
        elif dim == "POLYMER":
            group = int(records[j][0])
            if not 1 <= group <= LOW_DIM_GROUPS["POLYMER"][1]:
                raise ValueError(f"rod group {group} out of range 1-99")
            self.data["rod_group"] = group
            j += 1
            values = _floats(1)
            a = values[0]
            b = c = gamma = None
            alpha = beta = 90.0
        elif dim == "MOLECULE":
            self.data["point_group"] = int(records[j][0])
            j += 1
            values = None
        else:
            return

        if values is not None:
            self.data["cell_record"] = values
            self.data["cell_parameters"] = {
                "a": a, "b": b, "c": c, "alpha": alpha, "beta": beta, "gamma": gamma,
            }
            j += 1

        n_atoms = int(records[j][0])
        atoms = []
        text = []
        labels = []
        for k in range(n_atoms):
            rec = records[j + 1 + k]
            number = int(rec[0])
            atoms.append({
                "atom_number": number,
                "atomic_number": number % 100,
                "x": float(rec[1]), "y": float(rec[2]), "z": float(rec[3]),
            })
            text.append(rec[1:4])
            labels.append(rec[-1] if len(rec) > 4 else None)
        self.data["n_atoms"] = n_atoms
        self.data["atoms"] = atoms
        self.data["atom_coordinate_text"] = text
        self.data["atom_labels"] = labels

    @staticmethod
    def _scf_block_start(lines: List[str]) -> Optional[int]:
        """Index of the first line after the Hamiltonian input, or None.

        That is the line after the DFT block closes (ENDDFT, or a plain END as
        some decks write it) or, for an HF deck, after the basis-set input.
        Everything before it is geometry input, where OPTGEOM and FREQCALC
        carry MAXCYCLE and similar records of their own.
        """
        stripped = [line.strip() for line in lines]
        # Line 0 is the title; skip it.
        for i in range(1, len(stripped)):
            if stripped[i] == "DFT":
                for j in range(i + 1, len(stripped)):
                    if stripped[j] in ("ENDDFT", "END"):
                        return j + 1
                return None
        for i in range(1, len(stripped)):
            if re.match(r"^99\s+0$", stripped[i]):
                for j in range(i + 1, len(stripped)):
                    if stripped[j] == "END":
                        return j + 1
                    if stripped[j]:
                        return j
                return None
            if stripped[i] == "BASISSET":
                return i + 2
        return None

    def _extract_scf_block_settings(self, lines: List[str]) -> Dict[str, Any]:
        """Read the SCF controls the deck actually sets, from the SCF block only.

        Only keywords present in the deck are returned, so an absent one keeps
        the writer's default. BROYDEN's W0 is kept as the deck's own token, so
        e.g. ``1.0E-4`` is written back as it was.
        """
        start = self._scf_block_start(lines)
        if start is None:
            return {}
        scf: Dict[str, Any] = {}
        block = lines[start:]

        def _next_tokens(i: int) -> List[str]:
            return block[i + 1].split() if i + 1 < len(block) else []

        for i, line in enumerate(block):
            stripped = line.strip()
            try:
                if stripped in ("DIIS", "ANDERSON", "BROYDEN"):
                    scf["method"] = stripped
                    if stripped == "BROYDEN":
                        parts = _next_tokens(i)
                        if len(parts) >= 3:
                            float(parts[0])  # validate W0, keep the raw token
                            scf["broyden"] = (parts[0], int(parts[1]), int(parts[2]))
                elif stripped == "MAXCYCLE":
                    scf["maxcycle"] = int(_next_tokens(i)[0])
                elif stripped == "FMIXING":
                    scf["fmixing"] = int(_next_tokens(i)[0])
                elif stripped == "LEVSHIFT":
                    parts = _next_tokens(i)
                    scf["levshift"] = (int(parts[0]), int(parts[1]))
                elif stripped == "BIPOSIZE":
                    scf["biposize"] = int(_next_tokens(i)[0])
                elif stripped == "EXCHSIZE":
                    scf["exchsize"] = int(_next_tokens(i)[0])
                elif stripped == "HISTDIIS":
                    scf["histdiis"] = int(_next_tokens(i)[0])
                elif stripped == "GUESSP":
                    scf["guessp"] = True
                elif stripped == "NODIRECT":
                    # direct SCF off (manual p. 123): a follow-up keeps it; SCFDIR, CRYSTAL23's default, is the
                    # writer's default and stays unread here
                    scf["scf_direct"] = False
            except (ValueError, IndexError):
                continue
        # No HISTDIIS record is a setting too (CRYSTAL's own history length):
        # None tells the deck writer not to add one.
        scf.setdefault("histdiis", None)
        return scf

    # The keywords d12_calc_elastic writes as the last block of the geometry input
    _MODULE_KEYWORDS = ("ELASTCON", "ELAPIEZO", "PIEZOCON", "PIEZOCP", "PHOTOELA", "EOS", "QHA", "CPHF")

    def _extract_elastic_settings(self, lines: List[str]) -> None:
        """``elastic_settings``: the deck's ELASTCON/.../CPHF block
        (d12_calc_elastic.parse_block), which a follow-up of the same module
        keeps. Set only for such a deck. RESTART/RESTART2 is left out: it
        continues that deck's own run, and a follow-up restarts only when asked."""
        for i, line in enumerate(lines):
            if i > 0 and line.strip().upper() in self._MODULE_KEYWORDS:
                try:
                    from .d12_calc_elastic import parse_block
                    block, _ = parse_block([l.rstrip("\r\n") for l in lines], i)
                    block.pop("restart", None)
                    self.data["elastic_settings"] = block
                except Exception:
                    pass
                return

    def _extract_basis_set(self, lines: List[str]) -> None:
        """Extract basis set information"""
        # An EXTERNAL basis block is terminated by its own record, "99 0" -
        # the conventional atomic number 99 with zero shells.
        #
        # This must match the WHOLE record, not a substring. Basis and ECP data
        # are columns of numbers, and "99 0" occurs inside them constantly: the
        # Pb ECP line "12.296303 281.285499 0" contains it, and taking that as
        # the terminator truncated the basis in the middle of lead's ECP,
        # dropping Pb and every element after it. CRYSTAL then refuses the deck
        # it gets back with "ERROR **** INPBAS **** FORMAT ERROR IN INPUT DECK".
        # Measured on the corpus: 13 of 106 EXTERNAL decks truncated this way,
        # every one of them Pb-bearing.
        external_basis_end = None
        for i, line in enumerate(lines):
            if re.match(r"^\s*99\s+0\s*$", line):
                external_basis_end = i
                break

        if external_basis_end is not None:
            # External basis set found - "99 0" marks end of ALL basis sets
            self.data["basis_set_type"] = "EXTERNAL"

            # Find the geometry END - the "END" that comes right before basis set data
            # Search backwards from "99 0" to find the END that precedes basis headers
            geometry_end = None
            for j in range(external_basis_end - 1, -1, -1):
                if lines[j].strip() == "END":
                    geometry_end = j
                    break

            # Extract all basis set data from after geometry_end to 99 0
            if geometry_end is not None:
                for j in range(geometry_end + 1, external_basis_end):
                    line_content = lines[j].strip()
                    if line_content:
                        self.data["external_basis_data"].append(line_content)
                # The same records as written (a basis file's own spacing),
                # which is what writes the deck back byte for byte.
                self.data["external_basis_text"] = [
                    line.rstrip("\r\n") for line in lines[geometry_end + 1:external_basis_end]
                ]
            return

        # If no "99 0" found, look for BASISSET keyword (internal basis).
        # Line 1 is the free-text title, never the keyword.
        for i, line in enumerate(lines):
            if i > 0 and line.strip() == "BASISSET":
                self.data["basis_set_type"] = "INTERNAL"
                if i + 1 < len(lines):
                    self.data["basis_set"] = lines[i + 1].strip()
                return

        # If neither found, default to internal (parser couldn't determine)

    def _extract_optimization_settings(self, lines: List[str]) -> None:
        """Extract optimization settings if present"""
        in_optgeom = False
        opt_settings = {}
        cvolopt = False
        kept: List[str] = []
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            # Keywords are whole records. Line 1 is the free-text title, which
            # is often a file name ("..._BULK_OPTGEOM_TZ_..."): a substring
            # match there made single-point parents OPT decks and read their
            # SCF MAXCYCLE/TOLDEE as OPTGEOM values.
            if i == 0:
                continue

            if stripped == "OPTGEOM":
                in_optgeom = True
                self.data["calculation_type"] = "OPT"
            elif stripped == "ENDOPT":
                in_optgeom = False
            elif in_optgeom:
                # The optimization type (CRYSTAL23 manual sec. 7.3.1). CVOLOPT
                # is not a type but a modifier of one (manual sec. 7.3, "Only
                # active with CELLONLY, FULLOPTG or INTREDUN"); on its own it is
                # MACE's "CVOLOPT" type, as the menu offers it.
                if stripped == "CVOLOPT":
                    cvolopt = True
                elif stripped in OPTGEOM_TYPE_KEYWORDS:
                    opt_settings["type"] = stripped
                    
                # Optimization tolerances
                elif stripped == "MAXCYCLE" and i + 1 < len(lines):
                    try:
                        opt_settings["MAXCYCLE"] = int(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        pass
                elif stripped == "TOLDEG" and i + 1 < len(lines):
                    try:
                        opt_settings["TOLDEG"] = float(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        pass
                elif stripped == "TOLDEX" and i + 1 < len(lines):
                    try:
                        opt_settings["TOLDEX"] = float(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        pass
                elif stripped == "TOLDEE" and i + 1 < len(lines):
                    try:
                        opt_settings["TOLDEE"] = int(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        pass
                elif stripped == "MAXTRADIUS" and i + 1 < len(lines):
                    try:
                        opt_settings["MAXTRADIUS"] = float(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        pass
                elif stripped == "EXTPRESS" and i + 1 < len(lines):
                    # the external pressure (manual p. 207, hartree/bohr³) in GPa, with the
                    # value as written so a follow-up keeps the parent's record
                    from .d12_constants import extpress_gpa
                    written = lines[i + 1].strip()
                    try:
                        opt_settings["external_pressure"] = {"pressure": extpress_gpa(written),
                                                             "written": written}
                    except ValueError:
                        pass
                elif stripped.upper() in ("FRAGMENT", "ATOMFREE", "FIXCOOR", "FRACTCOOR"):
                    # CRY-KW1 (decision M6): a partial optimization (FRAGMENT, synonym
                    # ATOMFREE: NL, then NL labels, manual p. 205) and linear constraints (FIXCOOR:
                    # NFIX, then NFIX records "LA,LB CA,CB", p. 204, on the symmetrized coordinates
                    # FRACTCOOR makes fractional, as in its p. 204 example) are kept as written, to
                    # be written back while the optimization type is still the parent's
                    kept.extend(self._optgeom_records(lines, i))
                        
        if any(r.strip().upper() in ("FRAGMENT", "ATOMFREE", "FIXCOOR") for r in kept):
            if not any(r.strip().upper() == "FIXCOOR" for r in kept):
                kept = [r for r in kept if r.strip().upper() != "FRACTCOOR"]
            opt_settings["kept_records"] = kept
            opt_settings["kept_records_type"] = opt_settings.get("type")

        if cvolopt:
            if opt_settings.get("type"):
                # Written back after the type it modifies, while the type is
                # still the parent's (d12_calc_basic.write_optimization_section).
                opt_settings["cvolopt_type"] = opt_settings["type"]
            else:
                opt_settings["type"] = "CVOLOPT"

        # Also check for frequency calculations
        for i, line in enumerate(lines):
            stripped = line.strip()
            if i > 0 and stripped == "FREQCALC":
                self.data["calculation_type"] = "FREQ"
                freq_settings = self._extract_freqcalc_block(lines, i)
                if freq_settings:
                    self.data["freq_settings"] = freq_settings
                break
                
        # Store optimization settings if any were found
        if opt_settings:
            self.data["optimization_settings"] = opt_settings

    @staticmethod
    def _optgeom_records(lines: List[str], i: int) -> List[str]:
        """The record at line i with its data lines: FRAGMENT/ATOMFREE NL and NL labels (free
        format, over as many lines as they take), FIXCOOR NFIX and NFIX lines, FRACTCOOR alone."""
        word = lines[i].strip().upper()
        if word == "FRACTCOOR":
            return [lines[i].strip()]
        out = [lines[i].strip()]
        try:
            n = int(lines[i + 1].split()[0])
        except (IndexError, ValueError):
            return out
        out.append(lines[i + 1].strip())
        j = i + 2
        if word == "FIXCOOR":
            out += [line.strip() for line in lines[j:j + n]]
            return out
        got = 0
        while got < n and j < len(lines):
            tokens = lines[j].split()
            if not tokens or not tokens[0].lstrip("-").isdigit():
                break
            out.append(lines[j].strip())
            got += len(tokens)
            j += 1
        return out

    # FREQCALC sub-blocks closed by their own END (manual ch. 8): the END that
    # closes one of these is not the END of FREQCALC.
    _FREQ_SUBBLOCKS = ("PREOPTGEOM", "IRSPEC", "RAMSPEC", "DIPOMOME", "COMBMODE")

    @staticmethod
    def _number(token: str):
        """A record value as the writer printed it: int when written as one."""
        try:
            return int(token)
        except ValueError:
            return float(token)

    def _extract_freqcalc_block(self, lines: List[str], start: int) -> Dict[str, Any]:
        """Read a FREQCALC block into the settings the FREQ writer takes.

        FREQCALC is the last keyword of the geometry input and is closed by
        END or ENDFREQ (manual sec. 8.1, pp. 212-214). The block is read into
        the keys ``d12_calc_freq.write_frequency_section`` writes from, so a
        deck written by MACE is written back the same. Only settings that
        differ from the writer's defaults are returned (a plain
        ``FREQCALC / NOINTENS / ENDFREQ`` gives ``{}``), and a record this
        reader does not know is listed in ``freq_unparsed`` instead of being
        dropped silently. ``numderiv`` keeps its long-standing meaning.

        RESTART is read as ``restart``: it restarts THIS deck's frequency run
        from its own FREQINFO.DAT (manual sec. 8.2, p. 219).
        """
        records = []
        for line in lines[start + 1:]:
            rec = line.split("#", 1)[0].strip()
            if rec:
                records.append(rec)
        fs: Dict[str, Any] = {}
        unparsed: List[str] = []
        cphf: Dict[str, Any] = {}
        num = self._number

        def values(k: int, n: int):
            """n numbers following record k, which may span records."""
            out: List[Any] = []
            j = k
            while len(out) < n:
                j += 1
                out += [num(t) for t in records[j].split()]
            return out[:n], j

        # SCELPHONO sits in the geometry block before FREQCALC (manual sec.
        # 4.21); its expansion matrix is read by rows, one row of as many
        # numbers as the system has periodic directions (manual p.73): 3x3 for
        # a crystal, 2x2 for a slab, one integer for a polymer, as
        # d12_calc_freq._write_scelphono writes it.
        rank = {"SLAB": 2, "POLYMER": 1}.get(self.data.get("dimensionality"), 3)
        for j in range(1, start):
            if lines[j].strip() == "SCELPHONO":
                rows = [lines[j + 1 + r].split() for r in range(rank)]
                fs["scelphono"] = [num(t) for row in rows for t in row[:rank]]
                break

        in_raman = False
        k = 0
        try:
            while k < len(records):
                rec = records[k]
                word = rec.upper()
                if word in ("END", "ENDFREQ"):
                    break
                if word == "RESTART":
                    fs["restart"] = True
                elif word == "PREOPTGEOM":
                    fs["preoptgeom"] = True
                    opt: Dict[str, Any] = {}
                    k += 1
                    while records[k].upper() != "END":
                        sub = records[k].upper()
                        if sub == "FULLOPTG":
                            opt["fulloptg"] = True
                        elif sub in ("TOLDEG", "TOLDEX"):
                            k += 1
                            opt[sub.lower()] = float(records[k].split()[0])
                        elif sub == "FINALRUN":
                            k += 1
                            opt["finalrun"] = num(records[k].split()[0])
                        else:
                            unparsed.append(records[k])
                        k += 1
                    fs["optgeom_settings"] = opt
                elif word == "ANALYSIS":
                    fs["analysis"] = True
                elif word == "NOANALYSIS":
                    fs["noanalysis"] = True
                elif word == "NOECKART":
                    fs["eckart"] = False
                elif word in ("IR", "RAMAN", "ALL"):
                    pass  # MACE 1.2.0-preview and older wrote it; CRYSTAL23 refuses it
                elif word == "THERMO":
                    # A block of MACE 1.2.0-preview and older; CRYSTAL23 has none. Its one
                    # temperature or pressure becomes the range the writer writes.
                    k += 1
                    while records[k].upper() != "END":
                        if records[k].upper() in ("TEMP", "PRES"):
                            key = "temprange" if records[k].upper() == "TEMP" else "pressrange"
                            (value,), k = values(k, 1)
                            fs.setdefault(key, (1, value, value))
                        k += 1
                elif word == "FRAGMENT":
                    (n,), k = values(k, 1)
                    fs["fragment"], k = values(k, n)
                elif word == "ISOTOPES":
                    (n,), k = values(k, 1)
                    iso = {}
                    for _ in range(n):
                        k += 1
                        label, mass = records[k].split()[:2]
                        iso[num(label)] = num(mass)
                    fs["isotopes"] = iso
                elif word == "NUMDERIV":
                    (fs["numderiv"],), k = values(k, 1)
                elif word in ("STEPSIZE", "FREQSCAL", "DIELISO"):
                    (value,), k = values(k, 1)
                    key = {"STEPSIZE": "stepsize", "FREQSCAL": "freqscale",
                           "DIELISO": "dielectric_constant"}[word]
                    fs[key] = float(value)
                elif word in ("TEMPERAT", "PRESSURE"):
                    trio, k = values(k, 3)
                    fs["temprange" if word == "TEMPERAT" else "pressrange"] = tuple(trio)
                elif word == "NEGLEFRE":
                    (fs["neglectfreq"],), k = values(k, 1)
                elif word == "MULTITASK":
                    (fs["multitask"],), k = values(k, 1)
                elif word == "NOMODES":
                    fs["print_modes"] = False
                elif word == "CHI2TENS":
                    tensor, k = values(k, 27)
                    fs["chi2tensor"] = [float(v) for v in tensor]
                elif word == "INTENS":
                    fs["intensities"] = True
                elif word == "NOINTENS":
                    pass  # the writer's default
                elif word == "INTLOC":
                    fs["ir_method"] = "WANNIER"
                elif word == "DIPOMOME":
                    k += 1
                    while records[k].upper() != "END":
                        if records[k].upper() == "RELOCAL":
                            fs["relocalize_wannier"] = True
                        else:
                            unparsed.append(records[k])
                        k += 1
                elif word == "INTCPHF":
                    if not in_raman:
                        fs["ir_method"] = "CPHF"
                    k += 1
                    while records[k].upper() != "ENDCPHF":
                        sub = records[k].upper()
                        if sub in ("FMIXING", "FMIXING2", "TOLALPHA", "TOLGAMMA",
                                   "MAXCYCLE", "MAXCYCLE2"):
                            (cphf[sub.lower()],), k = values(k, 1)
                        else:
                            unparsed.append(records[k])
                        k += 1
                elif word == "NORMBORN":
                    fs["born_tensor_norm"] = True
                elif word == "DIELTENS":
                    tensor, k = values(k, 9)
                    fs["dielectric_tensor"] = [float(v) for v in tensor]
                elif word == "INTRAMAN":
                    fs["raman"] = True
                    in_raman = True
                elif word == "RAMANEXP":
                    pair, k = values(k, 2)
                    fs["ramanexp"] = tuple(pair)
                elif word == "NORENORM":
                    fs["norenorm"] = True
                elif word == "TENSONLY":
                    fs["tensonly"] = True
                elif word == "DISPERSION":
                    fs["dispersion"] = True
                elif word == "INTERPHESS":
                    expand, k = values(k, 3)
                    (prt,), k = values(k, 1)
                    fs["interphess"] = {"expand": expand, "print": prt}
                elif word == "WANG":
                    tensor, k = values(k, 9)
                    fs["wang"] = [float(v) for v in tensor]
                elif word == "BANDS":
                    (shrink, npoints), k = values(k, 2)
                    (nline,), k = values(k, 1)
                    path = []
                    for _ in range(nline):
                        k += 1
                        if shrink == 0:
                            path.append(records[k])
                        else:
                            path.append([num(t) for t in records[k].split()[:6]])
                    fs["bands"] = {"shrink": shrink, "npoints": npoints, "path": path}
                elif word == "ANHAPES":
                    (n,), k = values(k, 1)
                    modes, k = values(k, n)
                    # the scheme and the step, on one record or two (older MACE: the step may be missing)
                    pair = [num(t) for t in records[k + 1].split()]
                    k += 1
                    if len(pair) == 1 and k + 1 < len(records) and re.match(r"[\d.]", records[k + 1]):
                        k += 1
                        pair.append(num(records[k].split()[0]))
                    fs["anhapes"] = dict(zip(("modes", "scheme", "step"), [modes] + pair))
                elif word == "VSCF":
                    # TOLSCF, MIXING and an END of its own: MACE 1.2.0-preview and older
                    vscf: Dict[str, Any] = {}
                    old = False
                    while records[k + 1].upper() in ("VSCFTOL", "VSCFMIX", "TOLSCF", "MIXING"):
                        sub = records[k + 1].upper()
                        old = old or not sub.startswith("VSCF")
                        (value,), k = values(k + 1, 1)
                        vscf["mixing" if "MIX" in sub else "tolerance"] = value
                    if records[k + 1].upper() == "END" and (
                            old or records[k + 2:k + 3] and records[k + 2].upper() in ("VCI", "NOMODES", "ENDFREQ")):
                        k += 1
                    fs["vscf"] = vscf
                elif word == "VCI":
                    (quanta, modes, guess), k = values(k, 3)
                    fs["vci"] = {"quanta": quanta, "modes": modes, "guess": guess}
                elif word in ("PDOS", "INS"):
                    (top, nbins), k = values(k, 2)
                    (flag,), k = values(k, 1)
                    if word == "PDOS":
                        fs["pdos"] = {"max_freq": top, "nbins": nbins, "projected": flag != 0}
                    else:
                        fs["ins"] = {"max_freq": top, "nbins": nbins, "neutron_type": flag}
                elif word in ("IRSPEC", "RAMSPEC"):
                    fs[word.lower()] = True
                    k += 1
                    while records[k].upper() != "END":
                        sub = records[k].upper()
                        if sub == "RANGE":
                            fs["spec_range"], k = values(k, 2)
                        elif sub == "LENSTEP":
                            (fs["spec_step"],), k = values(k, 1)
                            fs["spec_step"] = float(fs["spec_step"])
                        elif sub == "DAMPFAC":
                            # RAMSPEC repeats IRSPEC's value unless it has its own
                            (value,), k = values(k, 1)
                            if word == "IRSPEC":
                                fs["spec_dampfac"] = float(value)
                            elif float(value) != fs.get("spec_dampfac"):
                                fs["raman_dampfac"] = float(value)
                        elif sub == "VOIGT" and word == "RAMSPEC":
                            (value,), k = values(k, 1)
                            fs["raman_voigt"] = float(value)
                        elif sub == "ANGLE" and word == "IRSPEC":
                            (value,), k = values(k, 1)
                            fs["spec_angle"] = float(value)
                        elif sub in ("GAUSS", "REFRIND", "DIELFUN") and word == "IRSPEC":
                            fs[{"GAUSS": "spec_gaussian", "REFRIND": "spec_refrind",
                                "DIELFUN": "spec_dielfun"}[sub]] = True
                        else:
                            unparsed.append(records[k])
                        k += 1
                else:
                    # A record the writer never emits (e.g. NOUSESYMM), or a
                    # block this reader does not take apart (COMBMODE,
                    # SCANMODE, ADP).
                    unparsed.append(rec)
                    if word in self._FREQ_SUBBLOCKS:
                        while records[k].upper() != "END":
                            k += 1
                k += 1
        except (IndexError, ValueError):
            unparsed.append("<incomplete record>")
        if cphf:
            fs["cphf_settings"] = cphf
        if unparsed:
            self.data["freq_unparsed"] = unparsed
        return fs

    def _extract_dft_settings(self, lines: List[str]) -> None:
        """Extract DFT functional and settings from input file"""
        in_dft_block = False
        pending_xc = {}
        skip_to = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            # Line 1 is the free-text title: a title "DFT" or "UHF" is not
            # the keyword.
            if i == 0 or i < skip_to:
                continue

            # Check for DFT block
            if stripped == "DFT" and not in_dft_block:
                in_dft_block = True
                self.data["method"] = "DFT"
                continue
            elif in_dft_block and stripped in ("ENDDFT", "END"):
                # The DFT block closes with ENDDFT or END (manual chapter 4).
                in_dft_block = False
                continue
            elif in_dft_block and stripped == "DFTD3":
                # A D3 input block inside the DFT block, closed by its own END:
                # its records are not DFT keywords (kept whole by
                # _extract_dispersion_input).
                self.data["dispersion"] = True
                skip_to = i + 1
                while skip_to < len(lines) and lines[skip_to].strip().upper() != "END":
                    skip_to += 1
                skip_to += 1
                continue
            elif stripped in ["UHF", "RHF"] and not in_dft_block:
                # Hartree-Fock methods outside DFT block. UHF next to an
                # HF-3c block is that run's open-shell form: the functional
                # stays the 3c method, spin-polarized.
                if self.data.get("functional") in ("HF3C", "HFSOL3C"):
                    if stripped == "UHF":
                        self.data["spin_polarized"] = True
                    continue
                self.data["functional"] = stripped
                self.data["method"] = "HF"
                continue
            elif stripped == "ROHF" and not in_dft_block:
                # restricted open-shell Hartree-Fock and its record, nalpha - nbeta (CRYSTAL23 v1.0.1 runs it:
                # "RESTRICTED OPEN SHELL", the spin locked to the record to the end of the SCF; F456-201)
                self.data["functional"] = "ROHF"
                self.data["method"] = "HF"
                if i + 1 < len(lines) and lines[i + 1].strip().lstrip("+-").isdigit():
                    self.data["rohf_spin"] = int(lines[i + 1].strip())
                    skip_to = i + 2
                continue
            elif stripped in ("HF3C", "HFSOL3C") and not in_dft_block:
                # The HF composite methods are Hamiltonian keywords of their
                # own after the basis set, with no DFT block (manual sec.
                # 5.3.1, p. 158: HF3C; p. 162: HFSOL3C).
                if self.data.get("functional") == "UHF":
                    self.data["spin_polarized"] = True
                self.data["functional"] = stripped
                self.data["method"] = "HF"
                self.data["is_3c_method"] = True
                continue
                
            if in_dft_block:
                # Check for all functional categories from d12creation.py

                # EXCHANGE/CORRELAT pair: the writer emits these for functionals
                # CRYSTAL has no standalone keyword for. Read the pair back to
                # the single name the rest of MACE uses, so a deck round-trips.
                if stripped in ("EXCHANGE", "CORRELAT"):
                    pending_xc[stripped] = (
                        lines[i + 1].strip() if i + 1 < len(lines) else None
                    )
                    if pending_xc.get("EXCHANGE") and pending_xc.get("CORRELAT"):
                        pair = (pending_xc["EXCHANGE"], pending_xc["CORRELAT"])
                        self.data["functional"] = XC_PAIR_TO_FUNCTIONAL.get(
                            pair, pending_xc["EXCHANGE"]
                        )
                    continue
                # The value line belonging to a just-seen EXCHANGE/CORRELAT
                # keyword is consumed above; don't re-read it as a functional.
                if i > 0 and lines[i - 1].strip() in ("EXCHANGE", "CORRELAT"):
                    continue

                # Standalone exchange+correlation keywords. These are what the
                # writer actually emits for PBESOL/SOGGA, so recognizing only the
                # bare names meant those decks never round-tripped.
                if stripped in STANDALONE_XC_TO_FUNCTIONAL:
                    self.data["functional"] = STANDALONE_XC_TO_FUNCTIONAL[stripped]

                # LDA functionals
                elif stripped in ["SVWN", "LDA", "VBH"]:
                    self.data["functional"] = stripped

                # GGA functionals
                elif stripped in ["BLYP", "PBE", "PBESOL", "PWGGA", "SOGGA", "WCGGA", "B97"]:
                    self.data["functional"] = stripped
                    
                # Hybrid functionals
                elif stripped in ["B3LYP", "B3PW", "CAM-B3LYP", "PBE0", "PBESOL0", "PBE0-13", 
                                "HSE06", "HSEsol", "mPW1PW91", "mPW1K", "B1WC", "WC1LYP", 
                                "B97H", "wB97", "wB97X", "SOGGA11X", "SC-BLYP", "HISS", 
                                "RSHXLDA", "LC-wPBE", "LC-wPBEsol", "LC-wBLYP", "LC-BLYP", "LC-PBE"]:
                    self.data["functional"] = stripped
                    
                # meta-GGA functionals
                elif stripped in ["SCAN", "r2SCAN", "SCAN0", "r2SCANh", "r2SCAN0", "r2SCAN50",
                                "M05", "M052X", "M06", "M062X", "M06HF", "M06L", "revM06", 
                                "revM06L", "MN15", "MN15L", "B1B95", "mPW1B95", "mPW1B1K", 
                                "PW6B95", "PWB6K"]:
                    self.data["functional"] = stripped
                    
                # 3C composite methods (remove hyphens for CRYSTAL format)
                elif stripped in ["PBEh3C", "HSE3C", "B973C", "PBEsol03C", "HSEsol3C"]:
                    # Convert back to standard naming with hyphens
                    if stripped == "PBEh3C":
                        self.data["functional"] = "PBEH3C"
                    elif stripped == "HSE3C":
                        self.data["functional"] = "HSE3C"  
                    elif stripped == "B973C":
                        self.data["functional"] = "B973C"
                    elif stripped == "PBEsol03C":
                        self.data["functional"] = "PBESOL03C"
                    elif stripped == "HSEsol3C":
                        self.data["functional"] = "HSESOL3C"
                    self.data["is_3c_method"] = True
                    
                # Check for D3 dispersion (both explicit and in functional name)
                elif stripped.endswith("-D3") or "-D3" in stripped:
                    self.data["dispersion"] = True
                    if crystal23_functional_keyword(stripped):
                        self.data["functional"] = stripped  # Keep the full name with -D3
                    else:
                        # Not a CRYSTAL23 keyword: B2PLYP-D3, and also a -D3
                        # form of a functional the manual has no D3
                        # parameters for (SCAN-D3, PBESOL-D3, PBESOL0-D3;
                        # CRYSTAL23 stops with "KEYWORD ... NOT RECOGNIZED").
                        # Record it so the user can be told what the parent
                        # asked for and choose.
                        self.data["unrecognised_functional"] = stripped
                        self.data["unrecognised_functional_source"] = "input"
                    
                # Grid settings
                elif stripped in ["OLDGRID", "DEFAULT", "LGRID", "XLGRID", "XXLGRID", "XXXLGRID", "HUGEGRID"]:
                    self.data["dft_grid"] = stripped
                    
                # Spin polarization
                elif stripped == "SPIN":
                    self.data["spin_polarized"] = True
                    
                # A GRIMME record here is dispersion input, kept whole by
                # _extract_dispersion_input. It used to rename the functional
                # "<name>-D3", which is a different correction.
                elif stripped == "GRIMME":
                    self.data["dispersion"] = True

        # No DFT block and no UHF / HF-3c keyword after the basis set: the
        # Hamiltonian is CRYSTAL's default, closed-shell Hartree-Fock ("RHF
        # [default]", manual p. 123). The deck writer spells that as the
        # functional "RHF" (no keyword).
        if not self.data.get("method") and (
                self.data.get("basis_set") or self.data.get("external_basis_data")):
            self.data["functional"] = "RHF"
            self.data["method"] = "HF"

        # A functional the deck defines with EXCHANGE/CORRELAT/HYBRID/NONLOCAL
        if self.data.get("method") == "DFT":
            self._extract_custom_functional(lines)

        # A DFT block whose functional line matched none of the names above
        if self.data.get("method") == "DFT" and not self.data.get("functional"):
            self._extract_unlisted_functional(lines)

        # The parent's DFTD3 / GRIMME input, for any functional
        if self.data.get("method") == "DFT":
            self._extract_dispersion_input(lines)

        # No grid keyword is a setting too: CRYSTAL's default grid. Recorded
        # so the child writes none either (the output only names the grid
        # CRYSTAL chose, which a child would then write explicitly).
        if self.data.get("method") == "DFT" and not self.data.get("dft_grid"):
            self.data["dft_grid"] = "DEFAULT"

        # Extract smearing settings
        self._extract_smearing_settings(lines)
        
        # Extract tolerance settings  
        self._extract_tolerance_settings(lines)
        
        # Extract k-point settings
        self._extract_kpoint_settings(lines)
        
        # Extract SCF settings
        self._extract_scf_settings(lines)

        # Extract a fixed-spin SPINLOCK so it survives a parse->regenerate
        # round-trip (e.g. OPT continuation)
        self._extract_spinlock_settings(lines)

    # DFT-block keywords that are not a functional (CRYSTAL23 manual,
    # chapter 4 keyword summary). Their value records are numbers, which the
    # scan below skips anyway.
    _DFT_NON_FUNCTIONAL_KEYWORDS = {
        "SPIN", "EXCHANGE", "CORRELAT", "HYBRID", "NONLOCAL", "SR-OMEGA",
        "MR-OMEGA", "LR-OMEGA", "SR-HYB", "ANGULAR", "RADIAL", "BECKE",
        "SAVIN", "OLDGRID", "DEFAULT", "LGRID", "XLGRID", "XXLGRID",
        "XXXLGRID", "HUGEGRID", "RADSAFE", "TOLLDENS", "TOLLGRID",
        "BATCHPNT", "CHUNKS", "DISTGRID", "LIMBEK", "RADIUS", "FCHARGE",
        "PRINTEXC", "GRIMME", "DFTD3",
    }

    # Records that define or modify a functional, each followed by one value
    # record (manual sec. 4.1): EXCHANGE/CORRELAT/HYBRID/NONLOCAL, the range-
    # separation settings SR-OMEGA/MR-OMEGA/LR-OMEGA and SR-HYB, and
    # LSRSH-PBE, whose omega/cSR/cLR record is required.
    _XC_RECORD_KEYWORDS = ("EXCHANGE", "CORRELAT", "HYBRID", "NONLOCAL",
                           "SR-OMEGA", "MR-OMEGA", "LR-OMEGA", "SR-HYB",
                           "LSRSH-PBE")

    @staticmethod
    def _dftd3_block_end(lines: List[str], i: int) -> int:
        """Index of the END closing the DFTD3 block opened at line i."""
        j = i + 1
        while j < len(lines) and lines[j].strip().upper() != "END":
            j += 1
        return j

    def _extract_custom_functional(self, lines: List[str]) -> None:
        """Keep a functional the DFT block defines record by record.

        EXCHANGE/CORRELAT (each with its value record), HYBRID and NONLOCAL
        define a functional of the user's own (manual sec. 4.1), e.g. PBE0
        written as EXCHANGE PBE / CORRELAT PBE / HYBRID 25. Reading only the
        exchange name turned that hybrid into the GGA "PBE". The records, and
        any functional keyword they modify (HYBRID on B3LYP, SR-OMEGA on
        HSE06, SR-HYB on WB97X), are stored in "custom_functional" in deck
        order, to be written back verbatim, and the functional becomes
        CUSTOM_FUNCTIONAL. So is LSRSH-PBE with its required value record.

        A bare EXCHANGE/CORRELAT pair MACE's writer emits for one of its menu
        names (PWGGA, VBH, WCGGA) still reads back as that name.
        """
        records: List[str] = []
        has_xc = False
        in_block = False
        done = False
        i = 1  # line 1 is the free-text title, never a keyword
        while i < len(lines):
            stripped = lines[i].strip()
            upper = stripped.upper()
            if upper == "DFTD3":
                # The D3 input block (kept by _extract_dispersion_input)
                i = self._dftd3_block_end(lines, i) + 1
                continue
            if not in_block:
                if not done and upper == "DFT":
                    in_block = True
                i += 1
                continue
            if upper in ("END", "ENDDFT"):
                in_block, done = False, True
                i += 1
                continue
            if upper.split() and upper.split()[0] in self._XC_RECORD_KEYWORDS:
                value = lines[i + 1].strip() if i + 1 < len(lines) else ""
                records += [stripped, value]
                has_xc = True
                i += 2
                continue
            tokens = stripped.split()
            if (len(tokens) == 1 and tokens[0][0].isalpha()
                    and upper not in self._DFT_NON_FUNCTIONAL_KEYWORDS):
                if not (mace_functional_name(stripped)
                        or crystal23_functional_keyword(stripped)
                        or upper in STANDALONE_XC_TO_FUNCTIONAL):
                    return  # an unknown functional line: asked about elsewhere
                records.append(stripped)
            i += 1
        if not has_xc:
            return
        xc = {records[k].upper(): records[k + 1] for k in range(0, len(records) - 1)
              if records[k].upper() in self._XC_RECORD_KEYWORDS}
        if (len(records) == 4 and set(xc) == {"EXCHANGE", "CORRELAT"}
                and (xc["EXCHANGE"], xc["CORRELAT"]) in XC_PAIR_TO_FUNCTIONAL):
            return  # the writer's own expansion of a menu name
        self.data["functional"] = CUSTOM_FUNCTIONAL
        self.data["custom_functional"] = records
        self.data.pop("unrecognised_functional", None)
        self.data.pop("unrecognised_functional_source", None)

    def _extract_dispersion_input(self, lines: List[str]) -> None:
        """Keep the parent's DFTD3 block and GRIMME records, whatever the functional.

        DFTD3 opens a D3 input block closed by its own END (manual sec. 5.1);
        GRIMME takes a parameter record, NATS, and NATS atom records (manual
        sec. 3.3). Either one switches dispersion on for the functional
        keyword as written - "PBE0 / END / DFTD3 ... END" is the manual's own
        example - so they are stored in "custom_dftd3" to be written back
        verbatim with the parent's functional ("custom_dftd3_functional"),
        not turned into a "<name>-D3" keyword. "custom_dftd3_in_dft" says a
        DFTD3 block sat inside the DFT block.
        """
        found: List[str] = []
        gcp: List[str] = []
        in_dft_first = False
        in_block = False
        done = False
        i = 1  # line 1 is the free-text title, never a keyword
        while i < len(lines):
            upper = lines[i].strip().upper()
            if done and upper in ("GCPAUTO", "GCP"):
                # CRY-KW1 (decision M6): the gCP correction, GCPAUTO alone or a GCP block closed
                # by END (manual p. 156), kept as written beside the parent's functional and basis
                j = i if upper == "GCPAUTO" else self._dftd3_block_end(lines, i)
                gcp += [line.strip() for line in lines[i:j + 1]]
                i = j + 1
                continue
            if upper == "DFTD3":
                j = self._dftd3_block_end(lines, i)
                if not found:
                    in_dft_first = in_block
                found += [line.strip() for line in lines[i:j + 1]]
                i = j + 1
                continue
            if upper == "GRIMME" and (done or in_block):
                # GRIMME / s6 d Rcut / NATS / NATS x (NAT C6 Rvdw)
                try:
                    nats = int(lines[i + 2].split()[0])
                except (IndexError, ValueError):
                    nats = 0
                j = min(i + 2 + nats, len(lines) - 1)
                if not found:
                    in_dft_first = in_block
                found += [line.strip() for line in lines[i:j + 1]]
                i = j + 1
                continue
            if not in_block and not done and upper == "DFT":
                in_block = True
            elif in_block and upper in ("END", "ENDDFT"):
                in_block, done = False, True
            i += 1
        if gcp:
            self.data["custom_gcp"] = gcp
            self.data["custom_gcp_with"] = [self.data.get("functional"), self.data.get("basis_set")]
        if not found:
            return
        from .d12_constants import dispersion_form_of
        form = dispersion_form_of(found)
        if form:
            # the form the records write (CRY-KW1): the dispersion form question's default on a follow-up
            self.data["dispersion_form"] = form
        self.data["custom_dftd3"] = found
        self.data["custom_dftd3_in_dft"] = in_dft_first
        self.data["custom_dftd3_functional"] = self.data.get("functional")
        self.data["dispersion"] = True

    def _extract_unlisted_functional(self, lines: List[str]) -> None:
        """Identify a functional line none of the known names matched.

        Only the DFT block itself is read (DFT up to its END/ENDDFT). The
        first line that is a single word and not another DFT keyword is the
        functional:
          - a different spelling of a functional MACE lists (CRYSTAL input is
            not case sensitive, e.g. "HSESOL") -> MACE's name;
          - any other CRYSTAL23 functional keyword (e.g. SOGGA11) -> kept
            exactly as written, so the child deck repeats it;
          - anything else (e.g. B2PLYP, not a CRYSTAL23 keyword) -> left
            unset and recorded as "unrecognised_functional", so the user can
            be told what the parent asked for and choose a replacement.
        """
        in_block = False
        skip_to = 0
        for i, line in enumerate(lines):
            if i == 0 or i < skip_to:
                continue  # the title; a DFTD3 block's records
            stripped = line.strip()
            if not in_block:
                in_block = stripped == "DFT"
                continue
            if stripped in ("END", "ENDDFT"):
                return
            if stripped.upper() == "DFTD3":
                skip_to = self._dftd3_block_end(lines, i) + 1
                continue
            tokens = stripped.split()
            if len(tokens) != 1 or not tokens[0][0].isalpha():
                continue  # value records, blank lines
            word = tokens[0]
            if word.upper() in self._DFT_NON_FUNCTIONAL_KEYWORDS:
                continue
            if i > 0 and lines[i - 1].strip().upper() in ("EXCHANGE", "CORRELAT"):
                continue
            mace_name = mace_functional_name(word)
            if word.upper().endswith("-D3") and not crystal23_functional_keyword(word):
                # SCAN-D3, PBESOL-D3, ...: no D3 parameters in CRYSTAL23,
                # which does not accept the name (see _extract_dft_settings)
                mace_name = None
            if mace_name:
                self.data["functional"] = mace_name
                if mace_name.endswith("-D3"):
                    self.data["dispersion"] = True
                if mace_name.upper().endswith("3C"):
                    self.data["is_3c_method"] = True
            elif crystal23_functional_keyword(word):
                self.data["functional"] = word
                if word.upper().endswith("-D3"):
                    self.data["dispersion"] = True
                if word.upper().endswith("3C"):
                    self.data["is_3c_method"] = True
            else:
                self.data["unrecognised_functional"] = word
                self.data["unrecognised_functional_source"] = "input"
            return

    def _extract_spinlock_settings(self, lines: List[str]) -> None:
        """Extract a fixed-spin SPINLOCK so it is preserved across a
        parse -> regenerate round-trip (OPT continuation, JSON config reuse).

        CRYSTAL syntax is two lines::

            SPINLOCK
            <n_unpaired> [<n_cycles>]

        The current writer emits both values; an older form emits only
        <n_unpaired>. Without this the keyword was never read, so a configured
        non-zero lock silently reverted to automatic spin optimization.
        """
        for i, line in enumerate(lines):
            if i == 0:
                continue  # the title, never a keyword
            if line.strip() == "SPINLOCK" and i + 1 < len(lines):
                parts = lines[i + 1].split()
                try:
                    self.data["spinlock"] = int(parts[0])
                except (ValueError, IndexError):
                    continue
                # The deck wrote SPINLOCK itself. 'SPINLOCK / 0 N' is a real
                # setting (hold nalpha-nbeta = 0 for N cycles), not "off", so
                # the writer must emit it even though the value is 0. Only a
                # zero lock is flagged: a user who types 0 over a parent's
                # non-zero lock means "automatic", which writes no record.
                if self.data["spinlock"] == 0:
                    self.data["spinlock_explicit"] = True
                if len(parts) > 1:
                    try:
                        self.data["spinlock_cycles"] = int(parts[1])
                    except ValueError:
                        pass
                # A non-zero lock only makes sense for a spin-polarized run; make
                # sure the writer's spin_polarized gate won't drop it on re-run.
                if self.data.get("spinlock"):
                    self.data["spin_polarized"] = True
                break

    def _extract_smearing_settings(self, lines: List[str]) -> None:
        """Extract Fermi smearing settings"""
        for i, line in enumerate(lines):
            if i == 0:
                continue  # the title, never a keyword
            stripped = line.strip()
            if stripped == "SMEAR":
                self.data["use_smearing"] = True
                # ...under the key the deck writer reads (as the .out parser
                # sets it); "use_smearing" alone wrote the deck back without SMEAR.
                self.data["smearing"] = True
                # Check next line for smearing width
                if i + 1 < len(lines):
                    try:
                        self.data["smearing_width"] = float(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        self.data["smearing_width"] = 0.005  # Default
                        
    def _extract_tolerance_settings(self, lines: List[str]) -> None:
        """Extract computational tolerance settings"""
        tolerances = {}
        for i, line in enumerate(lines):
            if i == 0:
                continue  # the title, never a keyword
            stripped = line.strip()
            if stripped == "TOLINTEG":
                # Next line contains tolerance values
                if i + 1 < len(lines):
                    tolerances["TOLINTEG"] = lines[i + 1].strip()
            elif stripped == "TOLDEE":
                # Next line contains tolerance value
                if i + 1 < len(lines):
                    try:
                        tolerances["TOLDEE"] = int(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        tolerances["TOLDEE"] = 7  # Default
                        
        if tolerances:
            self.data["tolerances"] = tolerances
            
    def _extract_kpoint_settings(self, lines: List[str]) -> None:
        """Extract k-point grid settings"""
        for i, line in enumerate(lines):
            if i == 0:
                continue  # the title, never a keyword
            stripped = line.strip()
            if stripped == "SHRINK":
                # Next lines contain k-point specification
                if i + 2 < len(lines):
                    # Check if it's simplified format (k n_shrink) or directional (0 n_shrink, then ka kb kc)
                    shrink_line = lines[i + 1].strip().split()
                    if len(shrink_line) == 2 and shrink_line[0] != "0":
                        # Simplified format: SHRINK k n_shrink
                        self.data["k_points"] = (int(shrink_line[0]), int(shrink_line[0]), int(shrink_line[0]))
                    elif len(shrink_line) == 2 and shrink_line[0] == "0":
                        # Directional format: SHRINK 0 n_shrink, then ka kb kc
                        kpoint_line = lines[i + 2].strip().split()
                        if len(kpoint_line) >= 3:
                            self.data["k_points"] = (int(kpoint_line[0]), int(kpoint_line[1]), int(kpoint_line[2]))
                        elif len(kpoint_line) == 1:
                            # Single k-point value for all directions
                            k = int(kpoint_line[0])
                            self.data["k_points"] = (k, k, k)
                            
    def _extract_scf_settings(self, lines: List[str]) -> None:
        """Extract SCF convergence settings"""
        for i, line in enumerate(lines):
            if i == 0:
                continue  # the title, never a keyword
            stripped = line.strip()
            
            # SCF method
            if stripped in ["DIIS", "ANDERSON", "BROYDEN"]:
                self.data["scf_method"] = stripped
                
            # SCF max cycles
            elif stripped == "MAXCYCLE" and "OPTGEOM" not in " ".join(lines[max(0, i-5):i]):
                if i + 1 < len(lines):
                    try:
                        self.data["scf_maxcycle"] = int(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        self.data["scf_maxcycle"] = 800  # Default
                        
            # FMIXING percentage
            elif stripped == "FMIXING":
                if i + 1 < len(lines):
                    try:
                        self.data["fmixing"] = int(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        self.data["fmixing"] = 30  # Default
                        
            # Additional SCF options
            elif stripped == "SCFDIR":
                self.data["scf_direct"] = True
            elif stripped == "NODIRECT":
                self.data["scf_direct"] = False
            elif stripped == "PPAN":
                self.data["mulliken_analysis"] = True
            elif stripped == "MULPOPAN":        # PPAN's other name (manual p. 122, "PPAN/MULPOPAN")
                self.data["mulliken_analysis"] = True
            elif stripped == "HISTDIIS":
                if i + 1 < len(lines):
                    try:
                        self.data["diis_history"] = int(lines[i + 1].strip())
                    except (ValueError, IndexError):
                        self.data["diis_history"] = 20  # Default