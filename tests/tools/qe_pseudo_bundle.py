#!/usr/bin/env python3
"""Generate MACE's bundled PseudoDojo pseudopotential tables for Quantum ESPRESSO (contracts/QE.md QC16; PQ-D):
``mace/codes/qe/data/pseudo/<family>.tar.xz`` and ``mace/codes/qe/data/<family>.json`` (the manifest). Development
tool, not shipped, not collected by pytest, never run by a test.

    python tests/tools/qe_pseudo_bundle.py --fetch      # fetch every family below, write archives and manifests
    python tests/tools/qe_pseudo_bundle.py --fetch --v05-tarball FILE   # PBE v0.5 from a downloaded tarball
    python tests/tools/qe_pseudo_bundle.py --check      # offline: the committed archives against their manifests

Sources (each file's sha256 is recorded in the manifest; a pinned sha256 below that differs stops the tool with
exit code 2):

- PBE v0.4.1: ``PseudoDojo/ONCVPSP-PBE-SR`` at commit ``823b18f7701b6303e0e69114eaa645173f706600``;
- PBEsol v0.4.1: ``PseudoDojo/ONCVPSP-PBEsol-SR`` at commit ``a548e87ee70237ee42caa602abef395edead1d8b``;
  each the 72 ``<El>/<El>_std.upf`` files and ``standard.djson`` (the cutoff hints, Ha), raw files from GitHub.
  The file names come from the repository, never from the djson ``basename`` (a psp8 name for 54 elements);
- PBE v0.5: ``https://www.pseudo-dojo.org/pseudos/nc-sr-05_pbe_standard_upf.tgz`` (72 ``<El>.upf`` members).
  No v0.5 hints table was found on the site, so a v0.5 file takes the v0.4.1 hints only when its bytes equal the
  v0.4.1 file's; the others have no hints (the writer then needs ``qe.ecutwfc``).

The archive holds the member files flat, sorted by name, every tar header fixed (mtime 0, uid/gid 0, empty owner
names, mode 0o444, ustar), so the uncompressed tar stream depends only on the file contents (its sha256 is the
manifest's ``tar_sha256``); xz through the standard library's ``lzma`` at preset 9. The ``.tar.xz`` bytes depend on
the liblzma build, so its sha256 (``tarball.sha256``) checks the committed file and is never recomputed from a
re-pack. File contents are unchanged (CC BY 4.0: repackaged, not modified).

Standard library plus ``mace.codes.qe.pseudo_files`` (the one UPF header reader).
"""
import argparse
import datetime
import hashlib
import io
import json
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mace" / "codes" / "qe" / "data"
PSEUDO = DATA / "pseudo"
NOTICE = "pseudo/NOTICE.txt"

GITHUB = "https://raw.githubusercontent.com/{repository}/{commit}/{path}"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/legalcode"
CITATION = ("10.1016/j.cpc.2018.01.012", "10.1103/PhysRevB.88.085117")

FAMILIES: Dict[str, Dict] = {
    "pseudodojo-nc-sr-pbe-0.4": {
        "version": "0.4.1", "label": "PseudoDojo NC SR PBE v0.4.1", "xc": "PBE",
        "repository": "PseudoDojo/ONCVPSP-PBE-SR", "commit": "823b18f7701b6303e0e69114eaa645173f706600",
        # PQ_H0_REPORT.md §4: "standard.djson sha256: PBE c22539521bd9…0f26"
        "djson_sha256": "c22539521bd9b6ec0859eb53ab9948fd095d6e695437a4f6f1b1cd27fb080f26"},
    "pseudodojo-nc-sr-pbesol-0.4": {
        "version": "0.4.1", "label": "PseudoDojo NC SR PBEsol v0.4.1", "xc": "PBEsol",
        "repository": "PseudoDojo/ONCVPSP-PBEsol-SR", "commit": "a548e87ee70237ee42caa602abef395edead1d8b",
        # PQ_H0_REPORT.md §4: "PBEsol 6522857d7066…ddf3"
        "djson_sha256": "6522857d70668a10c0bc9d5f7405193e65f2cb07864079582ec465f522e2ddf3"},
    "pseudodojo-nc-sr-pbe-0.5": {
        "version": "0.5", "label": "PseudoDojo NC SR PBE v0.5 (not yet checked in pw.x)", "xc": "PBE",
        "url": "https://www.pseudo-dojo.org/pseudos/nc-sr-05_pbe_standard_upf.tgz",
        "member": "nc-sr-05_pbe_standard_upf/{el}.upf", "file": "{el}.upf",
        # fetched 2026-11-05T01:55Z from the workstation (Last-Modified: Mon, 20 Mar 2023 17:01:20 GMT)
        "sha256": "455e00dac71aa13ade7508fbc863cb52f2333e28d556fe22d374a1889aad6930", "size": 5252539,
        "last_modified": "Mon, 20 Mar 2023 17:01:20 GMT", "hints_from": "pseudodojo-nc-sr-pbe-0.4"},
}
NOTES = {
    "pseudodojo-nc-sr-pbe-0.4": "the PBE default until v0.5 is checked in pw.x",
    "pseudodojo-nc-sr-pbe-0.5": ("selectable, not the default: not yet checked in pw.x; hints only for the files "
                                 "identical to v0.4.1 (no v0.5 hints table was found)"),
}


def _pseudo_files():
    sys.path.insert(0, str(ROOT))
    from mace.codes.qe import pseudo_files
    return pseudo_files


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tar_stream(members: Iterable[Tuple[str, bytes]]) -> bytes:
    """The uncompressed tar stream of ``members`` ((name, bytes) pairs): flat, sorted by name, every header fixed
    (mtime 0, uid/gid 0, empty owner names, mode 0o444, ustar), so it depends only on names and contents."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in sorted(members):
            if "/" in name or not name:
                raise ValueError("a flat member name is needed, got %r" % name)
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o444
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.type = tarfile.REGTYPE
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def xz(stream: bytes) -> bytes:
    import lzma
    return lzma.compress(stream, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=9)


def _get(url: str) -> bytes:
    last = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError) as exc:
            last = exc
    raise SystemExit("cannot fetch %s: %s" % (url, last))


def _hints(meta: Dict) -> Optional[Dict[str, float]]:
    h = meta.get("hints") or {}
    try:
        return {k: float(h[k]["ecut"]) for k in ("low", "normal", "high")}
    except (KeyError, TypeError, ValueError):
        return None


def fetch_github(family: str) -> Tuple[List[Tuple[str, bytes]], Dict[str, Dict], Dict]:
    spec = FAMILIES[family]
    raw = _get(GITHUB.format(path="standard.djson", **spec))
    if sha256(raw) != spec["djson_sha256"]:
        raise SystemExit("%s standard.djson sha256 %s differs from the pinned %s" % (family, sha256(raw),
                                                                                     spec["djson_sha256"]))
    meta = json.loads(raw)["pseudos_metadata"]
    members, elements = [], {}
    for el in sorted(meta):
        name = "%s_std.upf" % el
        data = _get(GITHUB.format(path="%s/%s" % (el, name), **spec))
        members.append((name, data))
        elements[el] = {"file": name, "hints": _hints(meta[el]), "djson_z_val": meta[el].get("Z_val")}
    source = {"repository": "https://github.com/" + spec["repository"], "commit": spec["commit"],
              "path": "<El>/<El>_std.upf", "hints": "standard.djson", "hints_sha256": spec["djson_sha256"]}
    return members, elements, source


def read_v05(family: str, tarball: Optional[Path]) -> Tuple[List[Tuple[str, bytes]], Dict[str, Dict], Dict]:
    spec = FAMILIES[family]
    raw = tarball.read_bytes() if tarball else _get(spec["url"])
    if sha256(raw) != spec["sha256"] or len(raw) != spec["size"]:
        raise SystemExit("%s: the tarball's sha256 %s / size %d differ from the pinned %s / %d"
                         % (family, sha256(raw), len(raw), spec["sha256"], spec["size"]))
    members, elements = [], {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for info in tar.getmembers():
            if info.isdir():
                continue
            if not info.isfile() or not info.name.endswith(".upf"):
                raise SystemExit("%s: unexpected member %s" % (family, info.name))
            el = info.name.rsplit("/", 1)[-1][:-4]
            if info.name != spec["member"].format(el=el):
                raise SystemExit("%s: unexpected member %s" % (family, info.name))
            members.append((spec["file"].format(el=el), tar.extractfile(info).read()))
            elements[el] = {"file": spec["file"].format(el=el), "hints": None}
    source = {"url": spec["url"], "sha256": spec["sha256"], "size": spec["size"],
              "last_modified": spec["last_modified"], "member": spec["member"].replace("{el}", "<El>")}
    return sorted(members), elements, source


def manifest(family: str, members: Sequence[Tuple[str, bytes]], elements: Dict[str, Dict], source: Dict,
             retrieved: str, archive: bytes, stream: bytes) -> Dict:
    pf = _pseudo_files()
    spec = FAMILIES[family]
    data = dict(members)
    table = {}
    for el in sorted(elements):
        entry = elements[el]
        body = data[entry["file"]]
        attrs = pf.header_attributes(body)
        z = float(attrs["z_valence"])
        if attrs.get("element", "").strip() != el:
            raise SystemExit("%s: %s names element %r" % (family, entry["file"], attrs.get("element")))
        if entry.get("djson_z_val") is not None and float(entry["djson_z_val"]) != z:
            raise SystemExit("%s: %s z_valence %s differs from the djson Z_val %s"
                             % (family, entry["file"], z, entry["djson_z_val"]))
        table[el] = {"file": entry["file"], "sha256": sha256(body), "z_valence": z, "hints": entry["hints"]}
    out = {"family": family, "version": spec["version"], "label": spec["label"], "xc": spec["xc"],
           "source": source, "retrieved": retrieved, "license": LICENSE, "license_url": LICENSE_URL,
           "citation": list(CITATION), "notice": NOTICE,
           "tarball": {"file": "pseudo/%s.tar.xz" % family, "sha256": sha256(archive), "size": len(archive)},
           "tar_sha256": sha256(stream), "elements": table}
    if family in NOTES:
        out["note"] = NOTES[family]
    return out


def write_family(family: str, members, elements, source, retrieved: str) -> Dict:
    stream = tar_stream(members)
    archive = xz(stream)
    PSEUDO.mkdir(parents=True, exist_ok=True)
    (PSEUDO / ("%s.tar.xz" % family)).write_bytes(archive)
    man = manifest(family, members, elements, source, retrieved, archive, stream)
    with open(DATA / ("%s.json" % family), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return man


def fetch(v05_tarball: Optional[Path]) -> int:
    retrieved = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    done = {}
    for family in ("pseudodojo-nc-sr-pbe-0.4", "pseudodojo-nc-sr-pbesol-0.4"):
        members, elements, source = fetch_github(family)
        done[family] = write_family(family, members, elements, source, retrieved)
        print("%s: %d files, %d B xz" % (family, len(members), done[family]["tarball"]["size"]))
    family = "pseudodojo-nc-sr-pbe-0.5"
    members, elements, source = read_v05(family, v05_tarball)
    older = done[FAMILIES[family]["hints_from"]]["elements"]
    for el, entry in elements.items():
        body = dict(members)[entry["file"]]
        if el in older and older[el]["sha256"] == sha256(body):
            entry["hints"] = older[el]["hints"]
    man = write_family(family, members, elements, source, retrieved)
    same = sorted(el for el, e in man["elements"].items() if e["hints"] is not None)
    print("%s: %d files, %d B xz; %d identical to v0.4.1, differing: %s"
          % (family, len(members), man["tarball"]["size"], len(same),
             ", ".join(sorted(set(man["elements"]) - set(same)))))
    return 0


def check_family(path: Path) -> List[str]:
    """Every problem of one manifest and its archive (empty: fine)."""
    import lzma
    pf = _pseudo_files()
    problems = []
    man = json.loads(path.read_text(encoding="utf-8"))
    family = man["family"]
    archive = (DATA / man["tarball"]["file"]).read_bytes()
    if sha256(archive) != man["tarball"]["sha256"] or len(archive) != man["tarball"]["size"]:
        problems.append("%s: the archive's sha256 or size differs from the manifest" % family)
        return problems
    stream = lzma.decompress(archive)
    if sha256(stream) != man["tar_sha256"]:
        problems.append("%s: the tar stream's sha256 differs from tar_sha256" % family)
    expected = {e["file"]: (el, e) for el, e in man["elements"].items()}
    members = []
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:") as tar:
        for info in tar.getmembers():
            if not info.isfile() or info.name not in expected:
                problems.append("%s: unexpected member %s" % (family, info.name))
                continue
            if (info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname) != (0, 0o444, 0, 0, "", ""):
                problems.append("%s: %s has a header that is not fixed" % (family, info.name))
            data = tar.extractfile(info).read()
            el, entry = expected[info.name]
            if sha256(data) != entry["sha256"]:
                problems.append("%s: %s sha256 differs" % (family, info.name))
            if float(pf.header_attributes(data).get("z_valence", "nan")) != entry["z_valence"]:
                problems.append("%s: %s z_valence differs" % (family, info.name))
            members.append((info.name, data))
    if sorted(n for n, _ in members) != sorted(expected):
        problems.append("%s: the members are not the manifest's files" % family)
    if sha256(tar_stream(members)) != man["tar_sha256"]:
        problems.append("%s: re-packing the members does not give tar_sha256" % family)
    if not (DATA / man["notice"]).is_file():
        problems.append("%s: %s is missing" % (family, man["notice"]))
    return problems


def check() -> int:
    manifests = sorted(DATA.glob("pseudodojo-*.json"))
    problems = [p for m in manifests for p in check_family(m)]
    for p in problems:
        print(p)
    print("%d manifests, %s" % (len(manifests), "%d problems" % len(problems) if problems else "all checked"))
    return 1 if problems or not manifests else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch", action="store_true", help="fetch the sources and write archives and manifests")
    ap.add_argument("--v05-tarball", type=Path, help="nc-sr-05_pbe_standard_upf.tgz already downloaded")
    ap.add_argument("--check", action="store_true", help="check the committed archives offline")
    args = ap.parse_args(argv)
    if args.fetch:
        rc = fetch(args.v05_tarball)
        return rc or check()
    if args.check:
        return check()
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
