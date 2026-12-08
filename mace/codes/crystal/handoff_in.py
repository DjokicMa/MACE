"""A structure from another code into CRYSTAL through the CIF route ``mace convert`` takes (PX-B; MIXED §2.1, §2.6).

``prepare`` turns a ``Structure`` (a QE or LAMMPS final structure, or an MD frame) and a CRYSTAL
``CalculationSpec`` into a CIF, the cif2d12 options and the ATOMSPIN pairs; ``write_deck`` writes the options
file in the format ``mace convert --save-options`` saves and runs the moved ``NewCifToD12`` on the CIF and that
file as ``mace convert --batch`` does, so the deck is the one ``mace convert`` writes from the same CIF and
options file. There is no second deck path.

- **Dimensionality** is the structure's own (``pbc``; I1, never detected again): CRYSTAL, SLAB, POLYMER or
  MOLECULE.
- **Symmetry**: spglib at the step's ``symmetry_tolerance`` (NewCifToD12's batch default 1e-5 Å), with the type
  (Z, sign of the moment) for each site when ATOMSPIN will be written: CRYSTAL stops on a spin pattern its
  symmetry does not keep (manual p. 99), and a by-element group would put two opposite spins on one site. A
  probe at 1e-3 Å finds a group the tolerance dropped (``SYMMETRY_DROPPED``, never silent).
- **The CIF** is written by ``mace.preopt.cifout.write`` (one CIF writer for the deck path): a 3D structure as
  spglib's standardized conventional cell in its space group (``ase.spacegroup.Spacegroup(number, setting=1)``,
  the asymmetric unit from spglib's ``equivalent_atoms``), checked by cifout's read-back. A 2D structure takes
  the same form when spglib's standard setting keeps the slab's normal as the c axis, else P1 (``FRAME_P1``);
  a slab whose layer group fixes the z origin has that ``layer_group`` named when it sits on the group's
  elements (``LAYER_NAMED``), else is refused with what to set (``LAYER_REFUSED``). The deck's CIF is
  ``<job>.cif``, so the converter titles the deck by its material.
  1D and 0D structures are written in P1 on their own frame (NewCifToD12 finds the rod group of a chain and the
  point group of a molecule itself). A non-periodic axis gets the length ``extent + 2 × BOX_PAD_A`` with the
  positions not moved, so NewCifToD12's Cartesian z (POLYMER y and z; MOLECULE x, y, z) is the structure's own
  value and no vacuum reaches the deck (I3).
- **Options**: the step's cif2d12 options (``settings["overrides"]``) over CRYSTAL's preset
  (``d12_constants.DEFAULT_SETTINGS``), with the carried dimensionality, CIF symmetry written as the asymmetric
  unit, the calculation type of the spec and the method of the spec (the ladder's) unless the step set it
  (``settings["method_set"]``/``["dispersion_set"]``, MIXED §2.2a). Spin-polarized unless the step says not;
  the basis set is CRYSTAL's preset or the step's, never the parent's.
- **ATOMSPIN** (``mace.codes.crystal.atomspin``) on a spin-polarized child of a non-CRYSTAL parent with some
  ``|m| >= MOMENT_KNOWN_MUB`` μB (``mace.core.structure``); atom labels by the order CRYSTAL generates, each generated atom matched to a site of
  the structure by position. A 2D structure with moments is written in P1 (``ATOMSPIN_P1``), whose generated cell
  is the listed atoms; 1D and 0D structures are in P1 already, and say so (``CIF_P1``, ``LOW_DIM_P1``) when the
  probe finds a larger group.

Imports: the standard library at module level; spglib, numpy, ASE, ``mace.preopt.cifout`` and the moved
``mace.codes.crystal.d12`` scripts inside the functions.
"""
import contextlib
import copy
import dataclasses
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

#: the default symmetry tolerance (Å): NewCifToD12's batch default ``symmetry_tolerance``
SYMPREC = 1e-5
#: the loose probe (Å) that tells a symmetry the tolerance dropped; a constant of the warning, not of the deck
SYMMETRY_PROBE = 1e-3
#: vacuum on each side of a non-periodic axis in the CIF (Å); NewCifToD12 writes no vacuum into the deck
BOX_PAD_A = 15.0
#: the options file, in ``mace convert --save-options``'s format and under its default name
OPTIONS_FILE = "cif2d12_options.json"
#: what NewCifToD12 printed while writing the deck, kept beside the CIF
LOG_FILE = "cif2d12.log"

SYMMETRY_DROPPED = ("the {child} deck uses space group {got} at the symmetry tolerance {tol} Å; at 1e-3 Å the "
                    "structure has {loose}: set symmetry_tolerance to keep it")
#: a slab whose probe group maps to a layer group that fixes z (not in ``LAYER_GROUPS_POLAR_IN_Z``): cif2d12 refuses
#: to map it automatically, so the layer group must be named too
SYMMETRY_DROPPED_LAYER = ("the {child} deck uses space group {got} at the symmetry tolerance {tol} Å; at 1e-3 Å the "
                          "structure has {loose}: set symmetry_tolerance and layer_group {layer} to keep it")
FRAME_P1 = ("the {child} deck of this 2D structure is written in P1: the standard setting of {group} does not keep "
            "the slab's normal as its c axis")
ATOMSPIN_P1 = ("the {child} deck of this {d}D structure is written in P1, so that ATOMSPIN numbers its atoms in the "
               "order they are listed")
CIF_P1 = "the {child} deck is written in P1: {reason}"
#: a 3D structure on other axes than the standard setting of its group (P b n m for P n m a, another unique axis)
SETTING_AXES = ("the {child} deck is written in the standard setting of {group}: {change}; Miller indices, "
                "k-point labels and tensor axes follow the new cell")
#: ``CIF_P1``'s reason for a chain or a molecule with starting spins whose probe group is larger than P1 (NewCifToD12
#: writes them in rod or point group 1, as it does any deck with settings on single atoms)
LOW_DIM_P1 = {1: "a chain with starting spins is written in rod group 1, as mace convert does",
              0: "a molecule with starting spins is written in point group 1, as mace convert does"}
NO_DECK = "cif2d12 wrote no deck for this structure"
KIND_REFUSED = "a CRYSTAL deck from a structure is an SP, OPT or FREQ calculation, not {kind}"
ORDER_CHANGED = "the deck's atoms are not the CIF's asymmetric unit in its order, so ATOMSPIN cannot be numbered"
#: the converter's symmetry options a CRYSTAL deck from another code's structure takes, with the converter's names and
#: choices (``mace next --code crystal`` and a workflow's CRYSTAL step after another code's step: R456-A-4)
SYMMETRY_KEYS = ("low_dim_symmetry", "point_group", "rod_group", "layer_group", "symmetry_tolerance", "freq_rod_group")
#: where the user of those two routes sets one of them (every refusal of these routes names it)
SYMMETRY_WHERE = "mace next: --{flag} {value}; a workflow's CRYSTAL step: steps.<step>.overrides.{key}"
#: a slab already on the symmetry elements of its non-polar layer group: the group is named for the converter
LAYER_NAMED = ("the {child} deck is written in layer group {layer} ({symbol}), the layer group of {group}: the slab "
               "sits on its symmetry elements (checked as a named layer_group is)")
LAYER_REFUSED = ("the {child} deck: {group} maps to {what} (manual Appendix A.2){why}; set layer_group once the slab "
                 "sits on the group's symmetry elements, or 1 for every atom without symmetry ("
                 + SYMMETRY_WHERE.format(flag="layer-group", value="N", key="layer_group") + ")")

#: a CRYSTAL plan step's keys the deck from another code's structure reads besides ``SYMMETRY_KEYS`` (the spec's
#: ``OVERRIDE_KEYS`` for SP, OPT and FREQ as ``apply_spec`` merges them flat, and the planner's ``method_settings``),
#: each with the meaning the CRYSTAL-after-CRYSTAL route gives it (``step_settings``; F456-171)
STEP_KEYS = ("method_modifications", "method_settings", "basis_modifications", "tolerance_modifications",
             "scf_modifications", "grid_modifications", "kpoint_modifications", "dispersion_form", "gcp",
             "optimization_type", "optimization_settings", "frequency_settings", "freq_settings",
             "soc", "soc_ecp", "soc_basis", "soc_guess", "smear", "soc_fmixing")
#: an opt2d12 configuration file's own keys (``d12_config``'s names; a spec's ``settings_file``, the planner's
#: Expert level, ``mace opt2d12 --config-file``) and the cif2d12 names ``config_to_cif_options`` keeps as written
SETTINGS_FILE_KEYS = STEP_KEYS + (
    "calculation_type", "method", "method_type", "functional", "dft_functional", "hf_method", "dispersion",
    "use_dispersion", "basis_set", "basis_set_type", "basis_set_path", "dft_grid", "tolerances", "scf_settings",
    "scf_maxcycle", "fmixing", "scf_method", "spin_polarized", "is_spin_polarized", "use_smearing", "smearing_width",
    "spinlock", "spinlock_cycles", "k_points_for_all_files") + SYMMETRY_KEYS
#: what a configuration file says about itself or about the structure it was saved from: the deck's own values are
#: used for these, as opt2d12 keeps its target's (dimensionality, symmetry, mesh)
SETTINGS_FILE_ABOUT = ("name", "description", "version", "inherit_settings", "inherit_base_settings", "is_3c_method",
                       "dimensionality", "symmetry_handling", "write_only_unique", "k_points", "spacegroup",
                       "space_group", "origin_setting", "trigonal_axes")
STEP_KIND_ONLY = {"optimization_type": "OPT", "optimization_settings": "OPT", "frequency_settings": "FREQ",
                  "freq_settings": "FREQ"}
SOC_GUESS_FOREIGN = ("soc_guess restarts from a CRYSTAL parent's density matrix (manual p. 173), and this step's "
                     "parent ran in {parent}; leave it out (the SOC run starts from its own guess)")
FILE_KIND = "the settings file is for {a} deck, but this step is {kind}"
KEY_KIND = "{a} step's setting, and this step is {kind}"
UNKNOWN_FILE_KEY = "not a setting of an opt2d12 configuration file that a deck from another code's structure reads"
DISPERSION_FORM_OFF = ("{form} is the form of a D3 correction, and use_dispersion is false; set use_dispersion "
                       "true, or leave dispersion_form out")

_DIMENSIONALITY = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}
_CANONICAL_PBC = {(True, True, True), (True, True, False), (True, False, False), (False, False, False)}
_KINDS = ("SP", "OPT", "FREQ")
_HF_NAMES = ("RHF", "UHF", "HF3C", "HFSOL3C")
_METHOD_KEYS = ("method", "method_type", "dft_functional", "functional", "hf_method", "dft_grid")
_DISPERSION_KEYS = ("use_dispersion", "dispersion", "dispersion_form")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ERROR_MARKERS = ("✗ ", "[ERROR] ")                        # mace.utils.ui.err, rich and plain
_OTHER_MARKERS = ("✓ ", "[OK] ", "! ", "[WARN] ", "i ", "[i] ")


@dataclasses.dataclass(frozen=True)
class Prepared:
    """What ``prepare`` gives: the CIF text (also written in the folder), the cif2d12 options, the ATOMSPIN
    pairs (``(LA, LS)``, empty when none is written), the notes for the handoff record (PX-D stores them in
    ``settings_json.handoff.notes``) and the symmetry used (``number``, ``symbol``, ``tolerance``, ``types``,
    ``cif``)."""
    cif_text: str
    options: Dict[str, Any]
    atomspin: Tuple[Tuple[int, int], ...]
    notes: Tuple[str, ...]
    space_group: Dict[str, Any]
    cif_path: Optional[Path] = None
    asymmetric_unit: Tuple[Tuple[int, Tuple[float, float, float]], ...] = ()


# --- small helpers ---------------------------------------------------------------------------------------------

def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(v) for v in value]
    return value


def _child_label() -> str:
    from mace import codes
    return codes.entry("crystal").label


def _tol_text(tol: float) -> str:
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", "%g" % tol)


def _value(ds: Any, name: str) -> Any:
    """A field of spglib's dataset: an attribute (spglib >= 2.0) or a key (older)."""
    try:
        return getattr(ds, name)
    except AttributeError:
        return ds[name]


def _parent_code(structure) -> Optional[str]:
    for key, value in reversed(structure.provenance):
        if key == "code":
            return value
    return None


def _signs(structure) -> List[int]:
    """1, -1 or 0 per site: the sign of the moment, 0 below ``MOMENT_KNOWN_MUB`` μB (or without moments)."""
    from mace.core.structure import MOMENT_KNOWN_MUB as MOMENT_KNOWN
    if not structure.magmoms:
        return [0] * structure.n_sites
    return [0 if abs(m) < MOMENT_KNOWN else (1 if m > 0 else -1) for m in structure.magmoms]


def _types(numbers: Sequence[int], signs: Sequence[int]) -> Tuple[List[int], List[Tuple[int, int]]]:
    keys: List[Tuple[int, int]] = []
    out = []
    for z, s in zip(numbers, signs):
        key = (int(z), int(s))
        if key not in keys:
            keys.append(key)
        out.append(keys.index(key) + 1)
    return out, keys


def _boxed(structure) -> Tuple[List[List[float]], List[List[float]]]:
    """(cell rows, Cartesian positions): the periodic vectors as given and, on each non-periodic axis, the axis
    vector of length extent + 2 × ``BOX_PAD_A``; the positions are the structure's own, moved on such an axis by
    ``BOX_PAD_A`` − min when one would fall outside [0, 1) of that vector (the CIF's fractions are taken modulo 1,
    which would cut the molecule there)."""
    positions = [list(map(float, p)) for p in structure.positions]
    rows = []
    for i, vector in enumerate(structure.lattice):
        if vector is not None:
            rows.append([float(x) for x in vector])
            continue
        coords = [p[i] for p in positions] or [0.0]
        row = [0.0, 0.0, 0.0]
        row[i] = (max(coords) - min(coords)) + 2.0 * BOX_PAD_A
        rows.append(row)
        if min(coords) < 0.0 or max(coords) >= row[i]:
            shift = BOX_PAD_A - min(coords)
            for p in positions:
                p[i] += shift
    return rows, positions


def _fractions(rows, positions):
    import numpy as np
    return (np.asarray(positions, float) @ np.linalg.inv(np.asarray(rows, float))).tolist()


def _dataset(rows, fractions, types, symprec: float):
    import spglib
    return spglib.get_symmetry_dataset((rows, fractions, types), symprec=symprec)


def _group_text(ds) -> str:
    return "%s (%d)" % (str(_value(ds, "international")).strip(), int(_value(ds, "number")))


def _layer_group_to_name(ds) -> Optional[int]:
    """The layer group of a slab's space group (CRYSTAL23 manual Appendix A.2, ``LAYER_GROUP_FROM_SPACEGROUP``) when
    it fixes the z origin, so cif2d12 maps it only when it is named (``layer_group``); None otherwise."""
    from mace.codes.crystal.d12.d12_constants import LAYER_GROUP_FROM_SPACEGROUP, LAYER_GROUPS_POLAR_IN_Z
    layer = LAYER_GROUP_FROM_SPACEGROUP.get(int(_value(ds, "number")))
    return layer if layer is not None and layer not in LAYER_GROUPS_POLAR_IN_Z else None


def symmetry_refusal(values: Mapping[str, Any], where: str) -> Optional[str]:
    """Why a value of the converter's symmetry options (``SYMMETRY_KEYS``) is not one of its choices (NewCifToD12's:
    ``low_dim_symmetry`` AUTO or NONE, ``point_group`` 1-47, ``rod_group`` 1-99, ``layer_group`` 1-80 (manual
    Appendices A.4, A.3, A.2), ``symmetry_tolerance`` a length above 0 in Å, ``freq_rod_group`` NONE or KEEP), or
    None; ``where`` prefixes the key."""
    ranges = {"point_group": 47, "rod_group": 99, "layer_group": 80}
    for key in SYMMETRY_KEYS:
        if key not in values:
            continue
        value = values[key]
        if key in ("low_dim_symmetry", "freq_rod_group"):
            pair = ("AUTO", "NONE") if key == "low_dim_symmetry" else ("NONE", "KEEP")
            if str(value).upper() not in pair:
                return "%s.%s: %r is not %s or %s" % (where, key, value, pair[0], pair[1])
        elif key in ranges:
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ranges[key]:
                return "%s.%s: %r is not a group number (1-%d)" % (where, key, value, ranges[key])
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            return "%s.%s: %r is not a tolerance in Å above 0" % (where, key, value)
    return None


def _layer_unproved(cif_path: Path, layer: int, tol: float, options: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Why the slab of the hand-off CIF is not shown on CRYSTAL's axes of layer group ``layer`` by the converter's
    check of a named group (``NewCifToD12.layer_deck_check``, on every atom the CIF holds; a group whose axes are
    not in ``setting.LAYER_SETTING_PROVED`` is not shown), or None when it is. A slab only shifted in the plane
    against the group's origin is shown too: ``options["layer_origin_move"]`` asks the converter to move it there
    (``NewCifToD12.layer_origin_move``, a rigid move it prints)."""
    import ase.io
    from mace.codes.crystal.d12 import NewCifToD12 as cif2d12
    from mace.utils import setting
    if layer not in setting.LAYER_SETTING_PROVED:
        return "CRYSTAL's axes for that group are not in MACE's table"
    atoms = ase.io.read(str(cif_path))
    cif_data = dict(zip(("a", "b", "c", "alpha", "beta", "gamma"), (float(x) for x in atoms.cell.cellpar())))
    cif_data["cell_atoms"] = ([int(z) for z in atoms.numbers], atoms.get_scaled_positions(wrap=True).tolist())
    refusal, warning = cif2d12.layer_deck_check(cif_data, layer, tol, named=True)
    if refusal and options is not None and cif2d12.layer_origin_move(cif_data, layer, tol) is not None:
        moved = cif2d12.layer_deck_check(cif2d12.layer_origin_move(cif_data, layer, tol)[0], layer, tol, named=True)
        if not any(moved):
            options["layer_origin_move"] = True
            return None
    return refusal or warning


def _name_layer_group(cell, options: Dict[str, Any], child: str) -> Optional[str]:
    """A slab whose CIF is written in its space group and whose layer group fixes the z origin (the converter maps
    such a group only when it is named): ``options["layer_group"]`` set when the slab sits on the group's elements,
    with the note that says so; ``RefusedError`` (``LAYER_REFUSED``) when that cannot be shown. None for a group the
    converter maps itself (polar in z)."""
    from mace.codes.crystal.d12.d12_constants import (LAYER_GROUP_CANDIDATES, LAYER_GROUP_FROM_SPACEGROUP,
                                                      LAYER_GROUP_ROWS, LAYER_GROUPS_POLAR_IN_Z)
    from mace.core.refusal import Refusal, RefusedError
    number = int(cell.space_group["number"])
    layer = LAYER_GROUP_FROM_SPACEGROUP.get(number)
    if layer in LAYER_GROUPS_POLAR_IN_Z:
        return None
    group = "space group %s (%d)" % (str(cell.space_group["symbol"]).replace(" ", ""), number)
    if layer is None:
        candidates = LAYER_GROUP_CANDIDATES.get(number, ())
        what = "no single layer group"
        why = (": its number names layer groups %s, which differ in the orientation of their operators"
               % ", ".join(str(g) for g in candidates) if len(candidates) > 1
               else ": the appendix gives no unambiguous one")
    else:
        what = "layer group %d" % layer
        why = _layer_unproved(cell.cif_path, layer, float(options["symmetry_tolerance"]), options)
        if why is None:
            options["layer_group"] = layer
            return LAYER_NAMED.format(child=child, layer=layer, symbol=LAYER_GROUP_ROWS[layer - 1][1], group=group)
        why = ", which fixes the origin of z, and MACE cannot show the slab on its axes: " + why.rstrip(".")
    raise RefusedError([Refusal(LAYER_REFUSED.format(child=child, group=group, what=what, why=why),
                                axis="structure", code="crystal", category="structure")])


def _keeps_normal(ds) -> bool:
    """Whether spglib's standard setting keeps the c axis (the slab's normal) as c, unrotated."""
    import numpy as np
    p = np.asarray(_value(ds, "transformation_matrix"), float)
    r = np.asarray(_value(ds, "std_rotation_matrix"), float)
    axis = np.array([0.0, 0.0, 1.0])
    return all(np.allclose(m[2], axis, atol=1e-8) and np.allclose(m[:, 2], axis, atol=1e-8) for m in (p, r))


def _centering(ds) -> List[List[float]]:
    """The pure lattice translations of a dataset's group in its own cell (one for P, two for I or C, three for
    R in hexagonal axes, four for F): their number is the conventional cell's atoms per atom of the cell CRYSTAL
    generates."""
    import numpy as np
    eye = np.eye(3)
    return [[float(x) % 1.0 for x in t] for r, t in zip(_value(ds, "rotations"), _value(ds, "translations"))
            if np.allclose(r, eye)]


# --- the options ----------------------------------------------------------------------------------------------

def _method_options(method) -> Dict[str, Any]:
    """The cif2d12 option keys of a CRYSTAL method descriptor (as ``create_d12_file`` reads them): HF methods
    ``method "HF"`` with ``hf_method`` (RHF, UHF, HF3C, HFSOL3C; a plain HF names none, so cif2d12 applies its own
    default); DFT ``method "DFT"`` with ``dft_functional`` (= ``functional``), ``use_dispersion`` for a D3 variant
    (a 3c composite carries its own dispersion), ``dispersion_form`` for a form other than D3(BJ) (CRYSTAL23
    manual p. 152: the DFTD3 block; D3(BJ) stays the ``-D3`` keyword) and the grid MACE uses when nobody chose one."""
    from mace.codes.crystal.d12.d12_constants import DISPERSION_FORMS, DEFAULT_DISPERSION_FORM, default_grid_for
    name = getattr(method, "name", None)
    cls = getattr(method, "method_class", None)
    if cls == "hf":
        out: Dict[str, Any] = {"method": "HF", "method_type": "HF"}
        if str(name).upper() in _HF_NAMES:
            out["hf_method"] = str(name).upper()
        return out
    if cls != "dft" or not name:
        raise ValueError("CRYSTAL writes HF or DFT decks, not a %s method (%s)" % (cls, name))
    d3 = method.dispersion is not None and method.composite is None and not str(name).upper().endswith("-D3")
    out = {"method": "DFT", "method_type": "DFT", "dft_functional": name, "functional": name,
           "use_dispersion": d3, "dispersion": d3, "dft_grid": default_grid_for(name)}
    if d3 and method.dispersion in DISPERSION_FORMS and method.dispersion != DEFAULT_DISPERSION_FORM:
        out["dispersion_form"] = method.dispersion
    return out


class StepSettingError(ValueError):
    """A setting of a CRYSTAL step after another code's step the deck cannot take: ``key`` (the step's key, or the
    settings file's, dotted into its sub-key where it has one; the caller says which) and the sentence."""

    def __init__(self, key: str, reason: str):
        super().__init__("%s: %s" % (key, reason))
        self.key, self.reason = key, reason


class StepSettings(NamedTuple):
    """``step_settings``: the cif2d12 options the step sets (over CRYSTAL's preset: ``settings["overrides"]``), the
    step's method (CRYSTAL's default with the parts the step sets) and which parts it sets (``method_set``,
    ``dispersion_set``: those win over the ladder, MIXED §2.2a)."""
    overrides: Dict[str, Any]
    method: Any
    method_set: bool
    dispersion_set: bool


def default_method():
    """CRYSTAL's own default method (cif2d12's preset: HSE06 with D3); the ladder's method replaces it."""
    import mace.methods
    from mace.codes.crystal.d12.d12_constants import DEFAULT_SETTINGS
    name = str(DEFAULT_SETTINGS.get("dft_functional") or DEFAULT_SETTINGS.get("functional"))
    if DEFAULT_SETTINGS.get("use_dispersion") and not name.upper().endswith("-D3"):
        name += "-D3"
    return mace.methods.descriptor(name)


def _a(kind: str) -> str:
    return ("an %s" if str(kind)[:1] in "AEFHILMNORSX" else "a %s") % kind


def _named_method(name: Any, key: str):
    import mace.methods
    d = mace.methods.descriptor(str(name))
    if d is None:
        raise StepSettingError(key, "%r is not a CRYSTAL23 functional or Hartree-Fock method MACE knows" % (name,))
    return d


def _file_method(config: Mapping[str, Any]) -> Tuple[Optional[str], Optional[bool]]:
    """(the method name, whether D3 is on or None) an opt2d12 configuration file names, as ``config_to_cif_options``
    reads it: a DFT ``functional``/``dft_functional`` with ``dispersion``/``use_dispersion``, a Hartree-Fock
    ``hf_method`` or ``functional`` (neither named: ``hf_without_method`` by the file's spin)."""
    method = str(config.get("method") or config.get("method_type") or "").upper()
    disp = config.get("dispersion", config.get("use_dispersion"))
    disp = None if disp is None else bool(disp)
    if method == "HF":
        name = config.get("hf_method") or config.get("functional")
        if not name:
            from mace.codes.crystal.d12.d12_config import hf_without_method
            name, _ = hf_without_method(bool(config.get("spin_polarized", config.get("is_spin_polarized", True))))
        return str(name).upper(), None
    name = config.get("dft_functional") or config.get("functional")
    if name and disp is None:                   # a file's functional is used as written: -D3 says it carries D3
        disp = str(name).upper().endswith("-D3")
    return (None if not name else str(name)), disp


def _translated_file(data: Any, kind: str, file_kind: Optional[str] = None) -> Dict[str, Any]:
    """An opt2d12 configuration file's settings as a plan step's keys (``STEP_KEYS``) plus its own keys the deck reads
    (``SETTINGS_FILE_KEYS``); ``StepSettingError`` for another kind's file and for a key the deck does not read. A file
    of ``file_kind`` (the FREQ's, read by the OPT put before it: decision 4) gives its SCF settings, not its kind's."""
    from mace.codes.crystal.d12.d12_config import unwrap_d12_config
    config = unwrap_d12_config(data)
    if not isinstance(config, dict):
        raise StepSettingError("settings_file", "the file holds no settings object")
    unknown = sorted(k for k in config if k not in SETTINGS_FILE_KEYS and k not in SETTINGS_FILE_ABOUT)
    if unknown:
        raise StepSettingError(unknown[0], UNKNOWN_FILE_KEY)
    ct = config.get("calculation_type")
    if ct not in (None, "") and str(ct).upper() != (file_kind or kind):
        raise StepSettingError("calculation_type", FILE_KIND.format(a=_a(str(ct).upper()), kind=file_kind or kind))
    return {k: copy.deepcopy(v) for k, v in config.items() if k in SETTINGS_FILE_KEYS and k != "calculation_type"
            and not (file_kind and STEP_KIND_ONLY.get(k) == file_kind != kind)}


def step_settings(step: Mapping[str, Any], kind: str, settings_file: Any = None, *,
                  parent_label: Optional[str] = None, file_kind: Optional[str] = None) -> StepSettings:
    """The one mapping of a CRYSTAL step after another code's step (F456-171, F456-176): its keys (``STEP_KEYS`` and
    ``SYMMETRY_KEYS``, as the plan holds them flat and the spec's ``overrides`` name them; a plan's own ``overrides``
    of cif2d12 options first) and its settings file (an opt2d12 configuration file, loaded: the spec's
    ``settings_file``, the planner's Expert level; ``settings_file`` here is its JSON content, and the step is then
    generated from it alone, as opt2d12's ``--config-file`` route does) become cif2d12 options
    with the meaning the CRYSTAL-after-CRYSTAL route gives each key, through the helpers that route and the converter
    share: ``check_scf_modifications``/``apply_scf_modifications``, ``check_kpoint_modifications`` (the mesh as
    ``k_points_for_all_files``), ``required_basis_for``, ``CRYSTALOptToD12.merge_optimization_settings``. The method
    (``method_modifications.new_functional`` or ``custom_functional``, the planner's ``method_settings``, a file's
    ``functional``) is the step's own; without ``use_dispersion`` it keeps the D3 the ladder carries ("D3 as the
    parent's"), a name with -D3 says it itself, ``dispersion_form`` is the form of its D3. A key left out keeps the
    cross-code default (the ladder's method; CRYSTAL's preset basis, grid and SCF values). ``StepSettingError`` for a
    setting the deck cannot take (``settings_refusal`` checks what needs the deck's own method and basis)."""
    import dataclasses as dc
    from mace.codes.crystal.d12 import d12_constants as K
    kind = str(kind).upper()
    if settings_file is not None:               # the step is generated from its settings file alone (as opt2d12's
        keys = _translated_file(settings_file, kind, file_kind)     # --config-file; a spec refuses overrides
                                                                    # beside it), the symmetry flags over it
        keys.update({k: copy.deepcopy(step[k]) for k in SYMMETRY_KEYS if k in step})
    else:
        keys = {k: copy.deepcopy(step[k]) for k in STEP_KEYS + SYMMETRY_KEYS if k in step}
    for key, only in STEP_KIND_ONLY.items():
        if key in keys and only != kind:
            raise StepSettingError(key, KEY_KIND.format(a=_a(only), kind=kind))
    why = symmetry_refusal(keys, "") if any(k in keys for k in SYMMETRY_KEYS) else None
    if why:                                      # the converter's symmetry choices (k1's check), by its key
        key, reason = why.lstrip(".").split(": ", 1)
        raise StepSettingError(key, reason)
    work = copy.deepcopy(K.DEFAULT_SETTINGS)

    # the method: the step's own name, its D3 and the D3's form
    name, disp = _file_method(keys)
    mm = dict(keys.get("method_modifications") or {})
    ms = dict(keys.get("method_settings") or {})
    for block in (ms, mm):
        given = block.get("new_functional") or block.get("custom_functional")
        if given:
            name = str(given)
            if "use_dispersion" in block:
                disp = bool(block["use_dispersion"])
    method, method_set, dispersion_set = default_method(), False, False
    if name:
        method = _named_method(name, "method_modifications.new_functional" if mm or ms else "functional")
        method_set = True
        if method.composite is None and method.dispersion is not None and disp is None:
            disp = True                                  # a name with -D3 carries it (opt2d12: "used exactly as written")
        required = K.required_basis_for(method.name)
        if required and not (keys.get("basis_modifications") or keys.get("basis_set")):
            work["basis_set"], work["basis_set_type"] = required, "INTERNAL"     # a 3c method's own basis set
    form = keys.get("dispersion_form")
    if form is not None:
        if form not in K.DISPERSION_FORMS:
            raise StepSettingError("dispersion_form", "%r is not one of %s" % (form, ", ".join(K.DISPERSION_FORMS)))
        if disp is False and settings_file is not None:     # a file's functional written without D3, or D3 off:
            from mace.codes.crystal.d12.CRYSTALOptToD12 import dispersion_form_refusal      # opt2d12's rule (D9)
            why = dispersion_form_refusal(keys, str(name or ""))
            if why:
                raise StepSettingError("dispersion_form", why)
        elif disp is False:
            raise StepSettingError("dispersion_form", DISPERSION_FORM_OFF.format(form=form))
        disp = True
    if disp is not None and method.composite is None:
        method = dc.replace(method, dispersion=(form or K.DEFAULT_DISPERSION_FORM) if disp else None)
        dispersion_set = True

    # the basis set, the grid, the tolerances, the SCF records, the mesh (the converter's option names)
    bm = keys.get("basis_modifications")
    if isinstance(bm, Mapping) and bm.get("new_basis"):
        work["basis_set"] = str(bm["new_basis"])
        work["basis_set_type"] = str(bm.get("basis_set_type") or "INTERNAL").upper()
    for k in ("basis_set", "basis_set_type"):
        if k in keys:
            work[k] = keys[k]
    if keys.get("basis_set_path") and str(keys.get("basis_set_type", "")).upper() == "EXTERNAL":
        work["basis_set"] = keys["basis_set_path"]
    if isinstance(keys.get("tolerances"), Mapping):
        work["tolerances"] = {**work["tolerances"], **keys["tolerances"]}
    ct = (keys.get("tolerance_modifications") or {}).get("custom_tolerances") \
        if isinstance(keys.get("tolerance_modifications"), Mapping) else None
    if ct:
        work["tolerances"] = {**work["tolerances"], **ct}
        if "TOLDEE" in ct:
            work["toldee_explicit"] = True              # written as given (decision 58), as opt2d12 marks it
    scf = keys.get("scf_settings")
    if isinstance(scf, Mapping):
        from mace.codes.crystal.d12.d12_config import _SCF_TO_CIF_KEYS
        work["scf_settings"] = {**(work.get("scf_settings") or {}), **scf}
        work.update({dst: scf[src] for src, dst in _SCF_TO_CIF_KEYS.items() if src in scf})
    for k in ("scf_maxcycle", "fmixing", "scf_method", "use_smearing", "smearing_width", "spinlock",
              "spinlock_cycles"):
        if k in keys:
            work[k] = keys[k]
    spin = keys.get("spin_polarized", keys.get("is_spin_polarized"))
    if spin is not None:
        K.set_spin_polarized(work, bool(spin))
    if keys.get("scf_modifications") is not None:
        try:
            mods = K.check_scf_modifications(keys["scf_modifications"])
        except ValueError as e:                        # its own words, after the key it names
            raise StepSettingError("scf_modifications", str(e)[len("scf_modifications"):].lstrip(".: "))
        K.apply_scf_modifications(work, mods)
    gm = keys.get("grid_modifications")
    if isinstance(gm, Mapping) and gm.get("new_grid"):
        work["dft_grid"] = gm["new_grid"]
    elif keys.get("dft_grid"):
        work["dft_grid"] = keys["dft_grid"]
    else:
        work.pop("dft_grid", None)                      # the method's own grid (_method_options)
    mesh = keys.get("k_points_for_all_files")
    if keys.get("kpoint_modifications") is not None:
        try:
            mesh = K.check_kpoint_modifications(keys["kpoint_modifications"])["new_k_points"]
        except ValueError as e:
            raise StepSettingError("kpoint_modifications", str(e)[len("kpoint_modifications"):].lstrip(".: "))
    if mesh is not None:
        work["k_points_for_all_files"] = mesh

    # the step's kind: the optimization and the frequencies
    if kind == "OPT" and ("optimization_type" in keys or "optimization_settings" in keys):
        from mace.codes.crystal.d12.CRYSTALOptToD12 import merge_optimization_settings
        if keys.get("optimization_type"):
            work["optimization_type"] = keys["optimization_type"]
        work["optimization_settings"] = merge_optimization_settings(
            work.get("optimization_settings"), keys.get("optimization_settings") or {},
            replace_type="optimization_type" in keys)
    freq = keys.get("frequency_settings", keys.get("freq_settings"))
    if kind == "FREQ" and isinstance(freq, Mapping):
        work["frequency_settings"] = dict(freq)

    # gCP, SOC, the converter's symmetry options: the converter's own names
    for k in ("gcp", "soc", "soc_ecp", "soc_basis", "smear", "soc_fmixing") + SYMMETRY_KEYS:
        if k in keys and keys[k] is not None:
            work[k] = keys[k]
    if keys.get("soc_guess") is not None:
        raise StepSettingError("soc_guess", SOC_GUESS_FOREIGN.format(parent=parent_label or "another code"))

    overrides = {k: v for k, v in work.items() if k not in K.DEFAULT_SETTINGS or K.DEFAULT_SETTINGS[k] != v}
    for k in _METHOD_KEYS + _DISPERSION_KEYS:          # the method is the descriptor's (the ladder's parts too)
        if k != "dft_grid":
            overrides.pop(k, None)
    if "dft_grid" not in work:
        overrides.pop("dft_grid", None)
    elif work["dft_grid"] == K.DEFAULT_SETTINGS.get("dft_grid"):
        overrides["dft_grid"] = work["dft_grid"]        # chosen for this step: kept over the method's own grid
    own = step.get("overrides")                          # a plan's own cif2d12 options (their method keys: set)
    if isinstance(own, Mapping) and own:
        overrides = {**copy.deepcopy(dict(own)), **overrides}
        named = any(k in own for k in _METHOD_KEYS if k != "dft_grid")      # a grid alone keeps the method
        own_name, own_disp = _file_method(own) if named or any(k in own for k in _DISPERSION_KEYS) else (None, None)
        if named and not method_set and own_name:        # the method the deck writes (options_for) is the step's
            method = _named_method(own_name, "overrides.dft_functional")
            if method.composite is None and method.dispersion is not None and own_disp is None:
                own_disp = True
        if own_disp is not None and not dispersion_set and method.composite is None:
            method = dc.replace(method, dispersion=(own.get("dispersion_form") or K.DEFAULT_DISPERSION_FORM)
                                if own_disp else None)
        method_set = method_set or named
        dispersion_set = dispersion_set or any(k in own for k in _DISPERSION_KEYS)
    return StepSettings(overrides, method, method_set, dispersion_set)


def settings_refusal(options: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """(the step's key, why) for a setting the deck's own options cannot take, or None: what needs the method and the
    basis set the deck is written with (the ladder's or the step's): a D3 form CRYSTAL23 does not run with the
    functional (``dispersion_form_refusals``), D3 on plain wB97X (``NewCifToD12.d3_refusal``), GCPAUTO with that
    functional and basis set (``gcp_refusal``). The check calls it on the options of the deck the run writes."""
    from mace.codes.crystal.d12 import d12_constants as K
    form = options.get("dispersion_form")
    if form and options.get("use_dispersion"):
        why = K.dispersion_form_refusals(dict(options, functional=options.get("dft_functional"))).get(form)
        if why:
            return "dispersion_form", why
    from mace.codes.crystal.d12 import NewCifToD12 as cif2d12
    why = cif2d12.d3_refusal(options)
    if why:
        return "method_modifications", why
    if options.get("gcp") == "GCPAUTO" and options.get("method") == "DFT":
        why = K.gcp_refusal(dict(options, method_type="DFT", functional=options.get("dft_functional")))
        if why:
            return "gcp", why
    return None


def options_for(calc, dimensionality: str) -> Dict[str, Any]:
    """The cif2d12 options of the deck (see the module docstring)."""
    from mace.codes.crystal.d12.d12_constants import DEFAULT_SETTINGS
    settings = _thaw(calc.settings)
    overrides = settings.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError("settings['overrides'] must be a mapping of cif2d12 options")
    kind = str(calc.calc_type).upper()
    if overrides.get("cif_setting") not in (None, ""):  # Read as…: the hand-off CIF is MACE's own, from a run
        from mace.core.refusal import Refusal, RefusedError
        from mace.utils.read_as import FROM_A_RUN
        raise RefusedError([Refusal(FROM_A_RUN.format(what="this structure"), axis="structure", code="crystal",
                                    category="setting")])
    if kind not in _KINDS:                      # CODES B3: refused before anything touches disk
        from mace.core.refusal import Refusal, RefusedError
        raise RefusedError([Refusal(KIND_REFUSED.format(kind=calc.calc_type), axis="calc_type", value=calc.calc_type,
                                    code="crystal", category="unsupported")])
    from mace.codes.crystal.d12.d12_constants import default_grid_for
    options = copy.deepcopy(DEFAULT_SETTINGS)
    options.update(copy.deepcopy(overrides))
    mapped = _method_options(calc.method)
    for key in _METHOD_KEYS:                    # the preset's method never mixes with the step's or the ladder's
        options.pop(key, None)
    if settings.get("method_set") is True and any(k in overrides for k in _METHOD_KEYS if k != "dft_grid"):
        options.update({k: copy.deepcopy(overrides[k]) for k in _METHOD_KEYS if k in overrides})
        options.setdefault("method", "HF" if "hf_method" in overrides else "DFT")
        if options["method"] == "DFT":
            name = options.get("dft_functional") or options.get("functional")
            options.setdefault("dft_functional", name)
            options.setdefault("functional", name)
            options.setdefault("dft_grid", default_grid_for(name))
    else:
        options.update({k: v for k, v in mapped.items() if k not in _DISPERSION_KEYS})
        if "dft_grid" in overrides:             # a grid the step chose (step_settings) over the method's own
            options["dft_grid"] = overrides["dft_grid"]
    if settings.get("dispersion_set") is not True or not any(k in overrides for k in _DISPERSION_KEYS):
        for key in _DISPERSION_KEYS:
            options.pop(key, None)
        if "use_dispersion" in mapped:
            options["use_dispersion"] = options["dispersion"] = mapped["use_dispersion"]
        if "dispersion_form" in mapped:
            options["dispersion_form"] = mapped["dispersion_form"]
    spin = overrides.get("is_spin_polarized", overrides.get("spin_polarized", True))
    options["is_spin_polarized"] = options["spin_polarized"] = bool(spin)
    options["calculation_type"] = kind
    if kind == "OPT":
        options.setdefault("optimization_type", "FULLOPTG")
    options["dimensionality"] = dimensionality
    options["symmetry_handling"] = "CIF"
    options["write_only_unique"] = True
    options["symmetry_tolerance"] = float(options.get("symmetry_tolerance", SYMPREC))
    refused = settings_refusal(options)          # what needs the deck's own method and basis (the check's too)
    if refused:
        from mace.core.refusal import Refusal, RefusedError
        raise RefusedError([Refusal("%s: %s" % refused, axis="method", code="crystal", category="setting")])
    return options


# --- the CIF --------------------------------------------------------------------------------------------------

def _write_cif(path: Path, rows, fractions, numbers, kinds, number: int, *, name: str, header: List[str]):
    import ase
    from ase.spacegroup import Spacegroup
    from mace.preopt import cifout
    atoms = ase.Atoms(numbers=list(numbers), cell=rows, scaled_positions=fractions, pbc=True)
    group = Spacegroup(int(number), setting=1)
    return cifout.write(path, atoms, name=name, header=header, spacegroup=group, kinds=list(kinds)), atoms, group


def _orbits(group, atoms, first: Sequence[int]) -> List[List[List[float]]]:
    """The positions (fractions of the CIF cell) of each listed atom's copies under the CIF's group."""
    import numpy as np
    frac = atoms.get_scaled_positions(wrap=True)
    out = []
    for i in first:
        seen: List[np.ndarray] = []
        for rot, trans in group.get_symop():
            p = (np.dot(rot, frac[i]) + trans) % 1.0
            if not any(np.allclose(((p - q + 0.5) % 1.0) - 0.5, 0.0, atol=1e-6) for q in seen):
                seen.append(p)
        out.append([list(map(float, p)) for p in seen])
    return out


def _match_sites(orbit_frac, rows, site_frac, site_types, want: int, tol: float) -> None:
    """Every position of ``orbit_frac`` has a site of type ``want`` within ``tol`` Å (minimum image), compared in
    the CIF cell's fractional coordinates; else ``ValueError``."""
    import numpy as np
    cell = np.asarray(rows, float)
    sites = np.asarray(site_frac, float)
    for p in orbit_frac:
        d = sites - np.asarray(p, float)
        d -= np.round(d)
        dist = np.linalg.norm(d @ cell, axis=1)
        dist[np.asarray(site_types) != want] = np.inf
        if not len(dist) or float(dist.min()) > tol:
            raise ValueError("ATOMSPIN: a generated atom at %s has no site of the structure with its spin" % (p,))


def _rod_group_choice(structure, options):
    """NewCifToD12's decision for the chain's POLYMER deck (its ``_chain_choice``, on the cell the CIF holds:
    ``_boxed``, x taken modulo the cell as the CIF writer takes it), or None when the rod group is named or the
    options are refused there."""
    if options.get("rod_group") is not None:
        return None
    from ase.data import chemical_symbols
    from mace.codes.crystal.d12 import NewCifToD12 as cif2d12
    from mace.utils.folder_settings import rejoin_setting
    import numpy as np
    try:
        rejoin, margin = rejoin_setting(options.get("rejoin"), options.get("rejoin_margin"))
    except ValueError:
        return None
    rows, positions = _boxed(structure)
    fractions = np.asarray(_fractions(rows, positions), float)
    fractions[:, 0] %= 1.0
    numbers = [int(z) for z in structure.numbers]
    cif_data = {"cell_atoms": (numbers, fractions.tolist()), "cell_symbols": [chemical_symbols[z] for z in numbers],
                "spacegroup": 1}
    choice, _whole = cif2d12._chain_choice(cif_data, options, numbers, cif_data["cell_symbols"], fractions.tolist(),
                                           tuple(float(np.linalg.norm(r)) for r in rows),
                                           options.get("basis_set_type") == "EXTERNAL", rejoin, margin)
    return None if choice is None or choice.refusal else choice


def _point_group_notes(structure, options) -> Tuple[str, ...]:
    """The converter's own lines about the point group of a molecule's deck (NewCifToD12.molecule_point_group,
    the function the deck is written with), or about the rod group of a chain's (NewCifToD12.chain_rod_group):
    the group found and the rigid move onto CRYSTAL's axes, or why the deck stays in group 1. Nothing for a
    structure periodic in two or three directions or a refused group (the deck's refusal says it)."""
    pbc = tuple(bool(p) for p in structure.pbc)
    if pbc == (True, False, False):
        choice = _rod_group_choice(structure, options)
        if choice is None:
            return ()
        lines = list(choice.lines)
        from mace.codes.crystal.d12 import NewCifToD12 as cif2d12
        if (choice.number > 1 and str(options.get("calculation_type", "")).upper() in cif2d12.ROD_FREQ_TYPES
                and cif2d12.freq_rod_group_of(options)[0] == "KEEP"):
            lines.append(cif2d12.rod_freq_kept(choice.number))
        elif choice.number > 1 and str(options.get("calculation_type", "")).upper() in cif2d12.ROD_FREQ_TYPES:
            # the converter's line: a chain's frequency deck is written in rod group 1 with every atom
            unique = choice.unique[2]
            lines.append(cif2d12.ROD_FREQ_GROUP1.format(n=choice.number, unique=len(unique),
                                                        s="" if len(unique) == 1 else "s",
                                                        atoms=len(choice.unique[0])))
        return tuple(lines)
    if any(pbc):
        return ()
    from ase.data import chemical_symbols
    from mace.codes.crystal.d12 import NewCifToD12 as cif2d12
    from mace.codes.crystal.d12.d12_constants import ECP_ELEMENTS_EXTERNAL
    numbers = [int(z) for z in structure.numbers]
    external = options.get("basis_set_type") == "EXTERNAL"
    labels = [z + 200 if external and z in ECP_ELEMENTS_EXTERNAL else z for z in numbers]
    choice = cif2d12.molecule_point_group(labels, [chemical_symbols[z] for z in numbers],
                                          [list(map(float, p)) for p in structure.positions], options,
                                          per_atom=tuple(options.get("single_atom_settings") or ()))
    if choice.refusal:
        return ()
    lines = list(choice.lines)
    if str(options.get("calculation_type", "")).upper() == "FREQ":
        # the converter's line about the derivative of a frequency deck in a point group
        from mace.codes.crystal.d12.d12_calc_freq import point_group_derivative
        said = point_group_derivative(options.get("frequency_settings", options.get("freq_settings", {})),
                                      "MOLECULE", choice.number)[1]
        if said:
            lines.append(said)
    return tuple(lines)


def prepare(calc, structure, folder, name: str = "structure") -> Prepared:
    """The CIF (``<folder>/<name>.cif``, nothing else; the converter titles the deck by its name), the options, the
    ATOMSPIN pairs, the notes and the symmetry of the CRYSTAL deck of ``calc`` on ``structure``. A slab in a layer
    group that fixes the z origin gets that group named when it sits on its elements (``_name_layer_group``)."""
    pbc = tuple(bool(p) for p in structure.pbc)
    if pbc not in _CANONICAL_PBC:
        raise ValueError("the structure's periodic axes must come first (canonical frame, I2), got pbc %s" % (pbc,))
    options = options_for(calc, _DIMENSIONALITY[sum(pbc)])
    child = _child_label()
    spins = (options["is_spin_polarized"] and _parent_code(structure) != "crystal" and any(_signs(structure)))
    header = ["# MACE: a %s structure for a %s deck (PX-B)" % (_parent_code(structure) or "foreign", child)]
    cell = spin_cell(structure, folder, tol=options["symmetry_tolerance"], spins=spins, child=child, header=header,
                     name=name)
    named = None
    if sum(pbc) == 2 and options.get("layer_group") is None and int(cell.space_group["number"]) > 1:
        named = _name_layer_group(cell, options, child)
    if cell.atomspin:
        # ATOMSPIN is numbered on every atom: the converter keeps a molecule or chain in group 1 and says why
        options["single_atom_settings"] = ["starting spins"]
    notes = tuple(cell.notes) + ((named,) if named else ()) + _point_group_notes(structure, options)
    return Prepared(cif_text=cell.cif_path.read_text(), options=options, atomspin=cell.atomspin, notes=notes,
                    space_group=cell.space_group, cif_path=cell.cif_path, asymmetric_unit=cell.asymmetric_unit)


class SpinCell(NamedTuple):
    """``spin_cell``'s answer: the CIF written, the ATOMSPIN pairs, the notes, the symmetry used and the CIF's
    asymmetric unit (the deck's atoms, in order)."""
    cif_path: Path
    atomspin: Tuple[Tuple[int, int], ...]
    notes: Tuple[str, ...]
    space_group: Dict[str, Any]
    asymmetric_unit: Tuple[Tuple[int, Tuple[float, float, float]], ...]


def spin_cell(structure, folder, *, tol: float, spins: bool, child: str, header: List[str],
              name: str = "structure", p1: bool = False) -> SpinCell:
    """The CIF of ``structure`` in the symmetry its starting spins allow (one code path for the hand-off and
    ``mace convert``'s ``--atomspin`` and ``.mcif``): spglib on (Z, sign of the moment) types when ``spins`` (else Z
    alone) at ``tol``, the CIF written in that group (``mace.preopt.cifout``, ``<folder>/<name>.cif``), and the
    ATOMSPIN pairs numbered in the order CRYSTAL generates the cell (``atomspin.labels``). A slab with spins and a
    chain or molecule are written in P1, each with its note; ``p1`` writes every atom in P1 (cif2d12's P1
    symmetry handling)."""
    import numpy as np
    pbc = tuple(bool(p) for p in structure.pbc)
    if pbc not in _CANONICAL_PBC:
        raise ValueError("the structure's periodic axes must come first (canonical frame, I2), got pbc %s" % (pbc,))
    d = sum(pbc)
    signs = _signs(structure)
    types, keys = _types(structure.numbers, signs if spins else [0] * structure.n_sites)
    rows, positions = _boxed(structure)
    fractions = _fractions(rows, positions)
    notes: List[str] = []
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".cif")

    ds = loose = None
    if d >= 2:
        ds = _dataset(rows, fractions, types, tol)
        loose = _dataset(rows, fractions, types, SYMMETRY_PROBE)
        if ds is not None and loose is not None and len(_value(loose, "rotations")) > len(_value(ds, "rotations")):
            layer = _layer_group_to_name(loose) if d == 2 else None
            notes.append((SYMMETRY_DROPPED_LAYER if layer else SYMMETRY_DROPPED).format(
                child=child, got=_group_text(ds), tol=_tol_text(tol), loose=_group_text(loose), layer=layer))
    else:
        loose = _dataset(rows, fractions, types, SYMMETRY_PROBE)
        # a chain's or a molecule's deck is in the rod or point group the converter finds (``prepare`` adds the
        # converter's own lines), in group 1 only with starting spins
        if loose is not None and int(_value(loose, "number")) > 1 and spins:
            notes.append(CIF_P1.format(child=child, reason=LOW_DIM_P1[d]))
    use_group = ds is not None and int(_value(ds, "number")) > 1 and not p1
    if use_group and d == 2 and spins:
        use_group = False
        notes.append(ATOMSPIN_P1.format(child=child, d=d))
    elif use_group and d == 2 and not _keeps_normal(ds):
        use_group = False
        notes.append(FRAME_P1.format(child=child, group=_group_text(ds)))

    if use_group:
        import spglib
        std = spglib.standardize_cell((rows, fractions, types), to_primitive=False, no_idealize=False, symprec=tol)
        std_rows, std_frac, std_types = (np.asarray(x) for x in std)
        std_ds = _dataset(std_rows.tolist(), std_frac.tolist(), std_types.tolist(), tol)
        kinds = [int(x) for x in _value(std_ds, "equivalent_atoms")]
        number = int(_value(ds, "number"))
        cell_rows, cell_frac, cell_types = std_rows.tolist(), std_frac.tolist(), [int(t) for t in std_types]
        centering = _centering(std_ds)
        # the structure's sites in the standardized cell, x_s = P x + p (spglib's convention), and their
        # copies by the cell's lattice translations
        p_mat = np.asarray(_value(ds, "transformation_matrix"), float)
        shift = np.asarray(_value(ds, "origin_shift"), float)
        mapped = (np.asarray(fractions, float) @ p_mat.T) + shift
        if d == 3 and abs(float(np.linalg.det(p_mat)) - 1.0) < 1e-6 and not np.allclose(p_mat, np.eye(3), atol=1e-6):
            # the same cell on other axes (P b n m for P n m a, another unique axis): say what the deck's axes are
            from mace.utils import setting
            notes.append(SETTING_AXES.format(child=child, group=_group_text(ds),
                                             change=setting.change_text(p_mat, np.zeros(3))))
        site_frac = np.concatenate([(mapped + np.asarray(t)) % 1.0 for t in centering])
        site_types = list(types) * len(centering)
    else:
        kinds = list(range(len(types)))
        number = 1
        cell_rows, cell_frac, cell_types = rows, (np.asarray(fractions, float) % 1.0).tolist(), list(types)
        centering = [[0.0, 0.0, 0.0]]
        site_frac = np.asarray(cell_frac, float)
        site_types = list(types)
    numbers = [keys[t - 1][0] for t in cell_types]
    answer, atoms, group = _write_cif(path, cell_rows, cell_frac, numbers, kinds, number, name=name, header=header)
    if answer["mode"] != "input_group":
        if number > 1:
            notes.append(CIF_P1.format(child=child, reason=answer["reason"]))
        number, centering = 1, [[0.0, 0.0, 0.0]]
        kinds = list(range(len(cell_types)))
        from ase.spacegroup import Spacegroup
        group = Spacegroup(1)
    first = [int(np.flatnonzero(np.asarray(kinds) == k)[0]) for k in sorted(set(kinds))]
    asym = tuple((int(numbers[i]), tuple(float(x) for x in atoms.get_scaled_positions(wrap=True)[i])) for i in first)
    pairs: Tuple[Tuple[int, int], ...] = ()
    if spins:
        from mace.codes.crystal import atomspin
        orbits = _orbits(group, atoms, first)
        mults = []
        for i, orbit in zip(first, orbits):
            if len(orbit) % len(centering):
                raise ValueError("ATOMSPIN: %d copies of atom %d do not divide by the %d lattice points"
                                 % (len(orbit), i + 1, len(centering)))
            _match_sites(orbit, cell_rows, site_frac, site_types, cell_types[i], max(tol, 1e-4))
            mults.append(len(orbit) // len(centering))
        pairs = tuple(atomspin.labels(mults, [keys[cell_types[i] - 1][1] for i in first]))
    space_group = {"number": number, "symbol": str(group.symbol), "tolerance": tol,
                   "types": "Z and moment sign" if spins else "Z", "cif": answer["mode"]}
    return SpinCell(path, pairs, tuple(notes), space_group, asym)


# --- the deck -------------------------------------------------------------------------------------------------

def _deck_atoms(deck: Path) -> List[Tuple[int, Tuple[float, float, float]]]:
    from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser
    data = CrystalInputParser(str(deck)).parse()
    return [(int(a["atomic_number"]), (a["x"], a["y"], a["z"])) for a in data.get("atoms") or ()]


def _same_order(deck_atoms, prepared: Prepared, dimensionality: str) -> bool:
    if len(deck_atoms) != len(prepared.asymmetric_unit):
        return False
    for (z, _), (zc, _) in zip(deck_atoms, prepared.asymmetric_unit):
        if z != zc:
            return False
    if dimensionality != "CRYSTAL":
        return True
    for (_, p), (_, q) in zip(deck_atoms, prepared.asymmetric_unit):
        if any(abs(((a - b + 0.5) % 1.0) - 0.5) > 1e-6 for a, b in zip(p, q)):
            return False
    return True


def with_atomspin(deck: Path, cell, dimensionality: str) -> str:
    """The text of ``deck`` with ``cell``'s ATOMSPIN pairs (a ``Prepared`` or ``SpinCell``) before its last END, once
    its atoms are the CIF's asymmetric unit in order (else ``ValueError(ORDER_CHANGED)``); the text as it is when
    there are no pairs. ``write_deck`` and ``mace convert`` (``--atomspin``, ``.mcif``) both add the record here."""
    from mace.codes.crystal import atomspin
    text = deck.read_text()
    if not cell.atomspin:
        return text
    if not _same_order(_deck_atoms(deck), cell, dimensionality):
        raise ValueError(ORDER_CHANGED)
    return atomspin.add_atomspin(text, cell.atomspin)


def _last_error(stderr: str) -> str:
    """NewCifToD12's last error line (``ui.err``: "✗ " or "[ERROR] "), with any lines a console wrapped it onto,
    without its marker: the reason ``mace convert`` prints for the deck it did not write."""
    lines = [ln.rstrip() for ln in _ANSI.sub("", stderr).splitlines()]
    starts = [i for i, ln in enumerate(lines) if ln.startswith(_ERROR_MARKERS)]
    if not starts:
        return ""
    first = lines[starts[-1]]
    words = [first.split(" ", 1)[1] if " " in first else ""]
    for ln in lines[starts[-1] + 1:]:
        if not ln.strip() or ln.startswith(_OTHER_MARKERS):
            break
        words.append(ln.strip())
    return " ".join(w for w in words if w)


#: the planner's Expert sample for a CRYSTAL step with no CRYSTAL deck before it (after a QE or LAMMPS step, F456-210)
PLAN_SAMPLE = ("Expert sample: the deck written from {cif} with {method} (CRYSTAL's default method); once the step "
               "before it has run, that run's geometry replaces the input structure's")
#: the same when the plan's CIF conversion names another method (F456-V2F-2)
PLAN_SAMPLE_CONVERSION = ("Expert sample: the deck written from {cif} with {method} (the plan's CIF conversion "
                          "method); once the step before it has run, that run's geometry replaces the input "
                          "structure's")


def _method_label(method) -> str:
    return method.name + ("-D3" if method.dispersion is not None and not method.name.upper().endswith("-D3") else "")


def conversion_method(conversion: Optional[Mapping[str, Any]]):
    """The method a plan's CIF conversion settings name (the planner's ``cif_conversion_config``: a DFT
    ``dft_functional`` with ``use_dispersion``, or a Hartree-Fock ``hf_method``, as ``_file_method`` reads an opt2d12
    file; a name with -D3 carries it, ``dispersion_form`` is its form), else CRYSTAL's default method.
    ``StepSettingError`` for a name MACE does not know."""
    import dataclasses as dc
    from mace.codes.crystal.d12 import d12_constants as K
    name, disp = _file_method(conversion or {})
    if not name:
        return default_method()
    method = _named_method(name, "functional")
    if method.composite is None and method.dispersion is not None and disp is None:
        disp = True
    if disp is not None and method.composite is None:
        form = (conversion or {}).get("dispersion_form")
        method = dc.replace(method, dispersion=(form if form in K.DISPERSION_FORMS else K.DEFAULT_DISPERSION_FORM)
                            if disp else None)
    return method


def plan_sample(cif, kind: str, work_dir, job_name: str = "sample",
                conversion: Optional[Mapping[str, Any]] = None) -> Tuple[Path, str]:
    """(the deck ``write_deck`` writes from the CIF ``cif`` for a CRYSTAL ``kind`` step with the method the plan's
    CIF conversion settings ``conversion`` name, CRYSTAL's own default method when they name none; the line saying
    which): the planner's Expert sample when the step's parent has not run yet, so the session starts from the
    structure and method the hand-off writes, not a template (a follow-up defaults to its parent's values,
    F456-V2F-2). ``RefusedError``/``ValueError`` as ``write_deck``'s."""
    from mace.codes import cli
    from mace.core.calculation import CalculationSpec
    atoms = cli._read_cif(Path(cif))
    structure = cli._structure(atoms, cli.detected_pbc(atoms), name=Path(cif).name)
    method = conversion_method(conversion)
    calc = CalculationSpec(method=method, calc_type=kind if kind in _KINDS else "SP", code="crystal", settings={})
    deck = write_deck(calc, structure, work_dir, job_name)
    name = _method_label(method)
    said = PLAN_SAMPLE if name == _method_label(default_method()) else PLAN_SAMPLE_CONVERSION
    return deck, said.format(cif=Path(cif).name, method=name)


def write_deck(calc, structure, work_dir, job_name: str) -> Path:
    """``<work_dir>/<job_name>.d12``: the deck ``mace convert --batch`` writes from ``prepare``'s CIF and options
    file (both kept in ``<work_dir>/<job_name>.handoff/`` with NewCifToD12's log: the deck's provenance), with the
    ATOMSPIN record added. A deck NewCifToD12 refuses is ``RefusedError`` with its own reason."""
    from mace.codes.crystal.d12 import NewCifToD12 as cif2d12
    from mace.codes.crystal.d12.basis_library import portable_options
    from mace.codes.crystal.d12.d12_config import config_to_cif_options
    from mace.core.refusal import Refusal, RefusedError
    work_dir = Path(work_dir)
    folder = work_dir / ("%s.handoff" % job_name)
    target = work_dir / ("%s.d12" % job_name)
    if folder.exists():
        stale = sorted(p.name for p in folder.iterdir() if p.suffix in (".cif", ".d12"))
        for name in stale:
            (folder / name).unlink()
    prepared = prepare(calc, structure, folder, name=job_name)      # the deck is titled by the CIF's name (R456-E-2)
    options_path = folder / OPTIONS_FILE
    with open(options_path, "w") as f:
        json.dump(portable_options(prepared.options), f, indent=2)
    with open(options_path) as f:
        options = config_to_cif_options(json.load(f))
    refusal = cif2d12.d3_refusal(options)
    if refusal:
        raise RefusedError([Refusal(refusal, axis="method", value=options.get("dft_functional"), code="crystal",
                                    category="setting")])
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            written, _ = cif2d12.process_cifs(str(folder), options, str(folder), interactive=False)
    except SystemExit:
        # a stop of the piped answers of the run this conversion is part of (Rule B: the planner's Expert sample):
        # its lines went into the capture, so they are said where the user reads them
        import sys
        sys.stderr.write(err.getvalue())
        raise
    log = _ANSI.sub("", out.getvalue() + err.getvalue())
    (folder / LOG_FILE).write_text(log)
    decks = sorted(folder.glob("*.d12"))
    if written != 1 or len(decks) != 1:
        raise RefusedError([Refusal(_last_error(err.getvalue()) or NO_DECK, axis="structure", code="crystal",
                                    category="structure")])
    text = with_atomspin(decks[0], prepared, prepared.options["dimensionality"])
    os.replace(decks[0], target)
    if prepared.atomspin:
        target.write_text(text)
    return target
