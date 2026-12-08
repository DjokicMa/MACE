"""Adapters for FIX-W12-DOS's listed-change pin (tests/data/listed_changes/W12-dos-298k.json).

    carrier_key     text = a suite DOSS output (a repo path, compressed or not: it is staged with its
                    run's files into a temporary folder); args = a key of the carrier_concentration
                    property. Returns the stored value: a scalar to 6 significant digits, a carrier
                    curve as {"temperature_k", "points", "intrinsic_mu_ev"} (the intrinsic level to 6
                    significant digits), None when the extraction stores no such key.
"""
import contextlib
import io
import lzma
import re
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _plain(name):
    return re.sub(r"\.xz$", "", name)


def stage(src, dest):
    """Copy ``src`` and the files of its run beside it (same stem) into ``dest``, decompressed; returns
    the staged copy of ``src``."""
    src, dest = Path(src), Path(dest)
    stem = _plain(src.name).split(".")[0]
    for f in src.parent.iterdir():
        if f.is_file() and f.name.split(".")[0] == stem:
            data = f.read_bytes()
            if f.name.endswith(".xz"):
                data = lzma.decompress(data)
            (dest / _plain(f.name)).write_bytes(data)
    return dest / _plain(src.name)


def extract(text, dest):
    """Every key the extraction (with the derived properties) stores for the staged run ``text``."""
    from mace.utils.property_extractor import CrystalPropertyExtractor
    out = stage(REPO_ROOT / text, dest)
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    with contextlib.redirect_stdout(io.StringIO()):
        return x.extract_all_properties(out)


def _sig(v):
    return float(f"{v:.6g}")


def carrier_key(text, key):
    with tempfile.TemporaryDirectory(prefix="fixw12dos-") as d:
        v = extract(text, Path(d)).get(key)
    if isinstance(v, dict):
        return {"temperature_k": v["temperature_k"], "points": len(v["mu_ev"]),
                "intrinsic_mu_ev": _sig(v["intrinsic"]["mu_ev"]) if v.get("intrinsic") else None}
    return None if v is None else _sig(v)
