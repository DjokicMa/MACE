"""Adapters for tests/data/listed_changes/CODE-FOLLOW-md-seed.json and CODE-FOLLOW-parent-record.json.

`md_seed_kept(text)`: the real record of PL-HP1's h5-diamond-md run (tests/data/lammps, its md.seed 777 with origin
``policy``), with md.seed's origin set to ``text``; whether a LAMMPS child's parent values carry the seed
(``lammps/write.parent_values``, what ``mace convert --code lammps <run>`` resolves the child with).

`parent_record(text)`: the parent record a child written into a sibling folder of PL-HP1's run ``text`` keeps
(``parent_run.entry`` of the handle ``mace convert`` passes): the path relative to the child, whether the sha256 is
that of the run's output as read, and the calc id (null: no database knows the run). No ASE is needed.
"""
import hashlib
import json
import tempfile
from pathlib import Path

from test_codes_lammps_read import assemble


def md_seed_kept(text):
    from mace.codes.lammps import write
    with tempfile.TemporaryDirectory() as tmp:
        out = assemble("h5-diamond-md", Path(tmp) / "parent")
        options = json.loads(out.with_suffix(".mace.json").read_text(encoding="utf-8"))["run"]["options"]
    options["md.seed"] = dict(options["md.seed"], origin=text)
    values = write.parent_values(options)
    return {"kept": "md.seed" in values, "seed": values.get("md.seed")}


def parent_record(text):
    from mace import codes
    from mace.codes import parent_run
    with tempfile.TemporaryDirectory() as tmp:
        out = assemble(text, Path(tmp) / "parent")
        child = Path(tmp) / "child"
        child.mkdir()
        handle = parent_run.handle(out, "m", "lammps")
        entry, calc_id = parent_run.entry(handle, codes.get("lammps"), ".lmp", child)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
    return {"path": entry["path"], "sha256_is_the_output": entry["sha256"] == digest, "calc_id": entry["calc_id"],
            "geometry_source_calc_id": calc_id}
