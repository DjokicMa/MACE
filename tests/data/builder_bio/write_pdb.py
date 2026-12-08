"""Write 1P9I.pdb (this folder) from the recorded mmCIF entry tests/data/builder_fetch/rcsb/1P9I.cif.

Standard library only, and independent of MACE's readers: the ``_atom_site`` rows are split by the rule below and
written in the PDB format version 3.3 (wwPDB, "Atomic Coordinate Entry Format Version 3.3", sections CRYST1,
ATOM, HETATM, TER, END): every row of model 1 is kept, alternate locations and waters included, so the file
reads as the entry does. ``CRYST1`` carries the entry's ``_cell`` and space group. A row is split by the CIF 1.1
rule (a value is a bare word, or quoted with ' or " closed by the same quote before white space).

Usage: python tests/data/builder_bio/write_pdb.py [OUT]   (default: 1P9I.pdb beside this script)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CIF = HERE.parent / "builder_fetch" / "rcsb" / "1P9I.cif"
_WORD = re.compile(r"""'(.*?)'(?=\s|$)|"(.*?)"(?=\s|$)|(\S+)""")


def _split(line):
    return [a or b or c for a, b, c in _WORD.findall(line)]


def _items_and_rows(text):
    """The single ``_cell``/``_symmetry`` items and the ``_atom_site`` loop's rows as dicts."""
    items, tags, rows = {}, [], []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith("_atom_site."):
            i += 1
            while i < len(lines) and lines[i].startswith("_atom_site."):
                tags.append(lines[i].strip().split(".", 1)[1])
                i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "_", "loop_")):
                rows.append(dict(zip(tags, _split(lines[i]))))
                i += 1
            continue
        if line.startswith(("_cell.", "_symmetry.")):
            parts = _split(line)
            if len(parts) == 2:
                items[parts[0]] = parts[1]
        i += 1
    return items, rows


def _name(atom, element):
    """Columns 13-16: a name of up to three characters with a one-letter element starts in column 14."""
    return f" {atom:<3}" if len(atom) < 4 and len(element) == 1 else f"{atom:<4}"


def pdb_text(cif_text):
    items, rows = _items_and_rows(cif_text)
    cell = [float(items[f"_cell.{k}"]) for k in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta",
                                                 "angle_gamma")]
    out = ["REMARK   1 PDB ENTRY 1P9I (WWPDB, CC0 1.0), WRITTEN FROM ITS MMCIF FILE BY WRITE_PDB.PY",
           "CRYST1%9.3f%9.3f%9.3f%7.2f%7.2f%7.2f %-11s%4d" % (*cell, items["_symmetry.space_group_name_H-M"],
                                                             int(items["_cell.Z_PDB"]))]
    serial, last = 0, None
    for r in rows:
        if int(r["pdbx_PDB_model_num"]) != 1:
            continue
        if last is not None and last["group_PDB"] == "ATOM" and r["group_PDB"] != "ATOM":
            serial += 1
            out.append("TER   %5d      %3s %1s%4s" % (serial, last["auth_comp_id"], last["auth_asym_id"],
                                                     last["auth_seq_id"]))
        serial += 1
        alt = "" if r["label_alt_id"] in (".", "?") else r["label_alt_id"]
        ins = "" if r["pdbx_PDB_ins_code"] in (".", "?") else r["pdbx_PDB_ins_code"]
        element = r["type_symbol"]
        out.append("%-6s%5d %4s%1s%3s %1s%4s%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s" % (
            r["group_PDB"], serial, _name(r["auth_atom_id"], element), alt, r["auth_comp_id"], r["auth_asym_id"],
            r["auth_seq_id"], ins, float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"]),
            float(r["occupancy"]), float(r["B_iso_or_equiv"]), element.rjust(2)))
        last = r
    out.append("END")
    return "\n".join(out) + "\n"


def main(argv):
    target = Path(argv[1]) if len(argv) > 1 else HERE / "1P9I.pdb"
    target.write_text(pdb_text(CIF.read_text(encoding="utf-8")), encoding="ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
