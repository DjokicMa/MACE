"""UFF and UFF4MOF for LAMMPS: the typing precheck, the topology and the model policy (LAMMPS.md LK8, LK9; PL-A).

The module is ``uff_types``, not the plan's ``typing`` (LAMMPS.md PLX-29: a ``typing.py`` shadows the standard
library whenever its folder is on ``sys.path``).

**Typing (LK8).** ``uff_typing.build`` raises one ``ValueError`` at the first atom it cannot type, and its only
raise path is ``_generic_type``'s ``KeyError`` for an element no table type starts with (LAMMPS.md X4). So the
precheck ``untyped_atoms`` (every atom whose element is not a prefix of the mode's table) refuses exactly the
structures ``build`` raises on, and names every such atom in one pass (CODES §5 M5): ``refusals`` gives one RT1 per
atom. ``topology`` runs ``build`` once on the input cell (the writer replicates it, L6), on ``atoms_for_typing``:
the structure as ASE atoms with a box on the non-periodic axes (the neighbor search ignores those axes, so the box
does not change the types). ``mace/calculators/uff_typing.py`` is unchanged.

**Model policy (LK9).** ``LammpsModel``: ``kind="forcefield"``; UFF4MOF (the default) then UFF, the order and
default of ``mace/methods/forcefields.py`` ``BACKEND_METHODS["uff"]``; both built into MACE (commercial-safe,
nothing to acknowledge), cited with the DOIs of ``mace/calculators/uff.py``; one parameter file,
``mace/calculators/uff_params.py``, identified by its sha256.

Imports: the standard library, ``mace.core``, ``mace.codes.base`` and this package's ``capabilities`` at module
level; ``mace.calculators.uff_typing`` (numpy) and ASE only inside the functions that type (LAMMPS.md L14 imports
fix; ``tests/test_codes_import_order.py`` allows ``lammps`` function-local ``mace.calculators`` imports).
"""
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mace.codes.base import LicenseRecord, ModelChoice, ModelFile, license_choice
from mace.codes.lammps import capabilities as caps
from mace.core.refusal import Refusal

CODE = "lammps"
#: force field -> uff_typing mode
MODES = {"UFF4MOF": "uff4mof", "UFF": "uff"}
#: the parameter table, as ``ModelFile.name`` and on disk
TABLE = "mace/calculators/uff_params.py"
_TABLE_PATH = Path(__file__).resolve().parents[2] / "calculators" / "uff_params.py"
#: any box on the non-periodic axes for typing (the neighbor search ignores them)
TYPING_BOX_A = 20.0

# mace/calculators/uff.py:49-58: Rappé et al. 1992 (UFF); Addicoat et al. 2014 and Coupry et al. 2016 (UFF4MOF)
UFF_DOI = "10.1021/ja00051a040"
UFF4MOF_DOIS = (UFF_DOI, "10.1021/ct400952t", "10.1021/acs.jctc.6b00664")
UFF_LICENSE = LicenseRecord(component="uff-builtin", license="built into MACE", commercial=True,
                            ack_required=False, source="builtin", citation=(UFF_DOI,))
UFF4MOF_LICENSE = LicenseRecord(component="uff4mof-builtin", license="built into MACE", commercial=True,
                                ack_required=False, source="builtin", citation=UFF4MOF_DOIS)
LICENSES = {"UFF4MOF": UFF4MOF_LICENSE, "UFF": UFF_LICENSE}
#: (id, label, default), labels as CON-FIX-1 corrected them (AL-18: Rappé 1992 counts 126 types, the table 127)
CHOICES = (("UFF4MOF", "UFF4MOF (UFF plus MOF metal, lanthanide and extra O/S types)", True),
           ("UFF", "UFF (Rappé 1992)", False))

# element symbols past mace.utils.formula.ELEMENTS (which ends at Lr, Z = 103); Structure allows Z up to 118
_SUPERHEAVY = tuple("Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split())
_KNOWN: Dict[str, frozenset] = {}
_SHA: List[str] = []


def forcefield_of(name: Any) -> Optional[str]:
    """The force field's own spelling (``"UFF4MOF"``, ``"UFF"``) of ``name``, case-insensitive, or ``None``."""
    if isinstance(name, str):
        for ff in MODES:
            if ff.lower() == name.strip().lower():
                return ff
    return None


def symbol(z: int) -> str:
    from mace.utils.formula import ELEMENTS
    table = ELEMENTS + _SUPERHEAVY
    return table[z - 1] if 1 <= z <= len(table) else str(z)


def known_elements(mode: str) -> frozenset:
    """The elements the mode's table types: the prefix of every type (LK8 step 2)."""
    if mode not in _KNOWN:
        from mace.calculators import uff_typing
        _KNOWN[mode] = frozenset(uff_typing._prefix(t) for t in uff_typing.table(mode))
    return _KNOWN[mode]


def untyped_atoms(structure, mode: str) -> List[Tuple[int, str]]:
    """``(0-based index, element)`` of every atom the mode cannot type, in atom order."""
    known = known_elements(mode)
    out = []
    for i, z in enumerate(structure.numbers):
        el = symbol(z)
        if el not in known:
            out.append((i, el))
    return out


def refusals(structure, forcefield: str) -> List[Refusal]:
    """One RT1 per untyped atom (LK8 step 2); ``[]`` for a force field LAMMPS does not run (the method checks
    refuse it)."""
    ff = forcefield_of(forcefield)
    if ff is None or structure is None:
        return []
    return [Refusal(caps.rt1(ff, i + 1, el), axis="method", value=i + 1, code=CODE, category="model")
            for i, el in untyped_atoms(structure, MODES[ff])]


def atoms_for_typing(structure):
    """The structure as ASE atoms, pbc from the structure, a box on the non-periodic axes (LK8 step 1)."""
    return structure.to_ase(vacuum=TYPING_BOX_A)


def topology(structure, forcefield: str):
    """``uff_typing.build`` once on the input cell (LK8 step 3): the types, the bonded terms and the typing
    warnings the writer records. Raises ``ValueError`` for a structure ``refusals`` refuses."""
    from mace.calculators import uff_typing
    return uff_typing.build(atoms_for_typing(structure), MODES[forcefield_of(forcefield) or forcefield])


def table_sha256() -> str:
    """sha256 of ``mace/calculators/uff_params.py`` (LK5 ``table_sha256``)."""
    if not _SHA:
        _SHA.append(hashlib.sha256(_TABLE_PATH.read_bytes()).hexdigest())
    return _SHA[0]


def table_files(forcefield: str) -> List[ModelFile]:
    ff = forcefield_of(forcefield)
    if ff is None:
        return []
    return [ModelFile(name=TABLE, sha256=table_sha256(), license=LICENSES[ff])]


class LammpsModel:
    """The model input of LAMMPS: UFF4MOF or UFF, built into MACE (CODES §5 M2, M5, M7)."""
    kind = "forcefield"

    def describe(self, calc) -> Dict[str, Any]:
        """``{forcefield, mode, table_sha256, citations}`` and the vdW cutoffs the calculation holds; the style
        lines are the writer's (PL-B)."""
        ff = forcefield_of(calc.method.name)
        if ff is None:
            return {}
        out = {"forcefield": ff, "mode": MODES[ff], "table_sha256": table_sha256(),
               "citations": list(LICENSES[ff].citation)}
        for key in ("lammps.vdw_cutoff", "lammps.vdw_switch_width"):
            if calc.settings.get(key) is not None:
                out[key.split(".", 1)[1]] = calc.settings[key]
        return out

    def refusals(self, structure, calc) -> List[Refusal]:
        return refusals(structure, calc.method.name)

    def licenses(self) -> List[LicenseRecord]:
        return [UFF4MOF_LICENSE, UFF_LICENSE]

    def choices(self, selection, ctx) -> List[Any]:
        return [license_choice(ModelChoice(ff, label, LICENSES[ff], default=default), ctx, how="")
                for ff, label, default in CHOICES]
