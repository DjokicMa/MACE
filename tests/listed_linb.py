"""Adapter for tests/data/listed_changes/LIN-B-parent-record.json.

`record_beside(text)`: a CRYSTAL deck written into a sibling folder of the finished run whose output is named
``text`` (``parent_run.write_record``, what `mace opt2d12`, `mace opt2d3` and `mace next` call after writing a
deck from a run): the files beside the deck, the record's parent path from the deck's folder, whether its sha256
is that of the output as read, and its calc id (null: no database knows the run). No CRYSTAL run is needed.
"""
import hashlib
import json
import tempfile
from pathlib import Path


def record_beside(text):
    from mace.codes import parent_run
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "parent" / text
        out.parent.mkdir()
        out.write_text(" EEEEEEEEEE TERMINATION  DATE 22 10 2026 TIME 18:53:09.2\n")
        deck = Path(tmp) / "child" / "hBN_opt_freq.d12"
        deck.parent.mkdir()
        deck.write_text("FREQ\n")
        parent_run.write_record(deck, out)
        beside = sorted(p.relative_to(deck.parent).as_posix() for p in deck.parent.rglob("*") if p.is_file())
        record = json.loads(parent_run.record_path(deck).read_text(encoding="utf-8"))
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
    return {"beside": beside, "path": record["parent"]["path"],
            "sha256_is_the_output": record["parent"]["sha256"] == digest, "calc_id": record["parent"]["calc_id"]}
