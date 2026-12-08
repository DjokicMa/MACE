"""``mace qe ...``: Quantum ESPRESSO's own subcommands (QE.md Q16, Q18; PQ-D's library, QL-H1b's command).

``mace qe pseudo list|install|cite|unpack`` over ``mace.codes.qe.pseudo``: ``list`` and ``cite`` read only what is
on disk (no network), ``unpack`` unpacks a bundled family now instead of at its first use, and ``install`` places a
family from a tarball you downloaded (``--from-tarball``); MACE never downloads one (reading D), so ``install`` of a
family it does not bundle without ``--from-tarball`` is refused. A refusal prints its reason on stderr and exits 2.
``mace_cli`` reaches this module through the registry (``mace.codes.<code>.cli``), never by the code's name.
Stdlib only at import; the pseudopotential library inside the functions.
"""
import argparse
import sys
from typing import List, Optional, Sequence

PROG = "mace qe"

EPILOG = """Subcommands:
  mace qe pseudo list
      the bundled and installed families: state, license, defaults
  mace qe pseudo cite [FAMILY]
      the citations and license of each family (or of FAMILY)
  mace qe pseudo unpack FAMILY
      unpack a bundled family now (else MACE unpacks it on first use)
  mace qe pseudo install FAMILY --from-tarball PATH [--manifest PATH]
      install a family from a tarball you downloaded; the manifest is
      the bundled one, else FAMILY.json beside the tarball

MACE never downloads pseudopotentials. Families unpack or install under
MACE_QE_PSEUDO_ROOT (or pseudo_root in site.toml's qe table), default
$XDG_DATA_HOME/mace/pseudo, else ~/.local/share/mace/pseudo;
qe.pseudo_family user uses the site's pseudo_dir.

Examples:
  mace qe pseudo list"""


def _parser():
    """``(parser, the pseudo subparser)``."""
    from mace.utils import helpfmt
    p = argparse.ArgumentParser(prog=PROG, description="Quantum ESPRESSO tools: pseudopotential families.",
                                epilog=EPILOG, formatter_class=helpfmt.MaceHelpFormatter)
    sub = p.add_subparsers(dest="tool", metavar="{pseudo}")
    ps = sub.add_parser("pseudo", help="pseudopotential families: list, install, cite, unpack",
                        description="Quantum ESPRESSO pseudopotential families: list, install, cite, unpack.",
                        formatter_class=helpfmt.MaceHelpFormatter)
    act = ps.add_subparsers(dest="action", metavar="{list,install,cite,unpack}")
    act.add_parser("list", help="the bundled and installed families", description=(
        "The bundled and installed pseudopotential families, their state and license (offline)."),
                   formatter_class=helpfmt.MaceHelpFormatter)
    c = act.add_parser("cite", help="citations and license", description=(
        "The citations (DOIs) and license of each family, or of FAMILY, and the bundled tables' notice."),
                       formatter_class=helpfmt.MaceHelpFormatter)
    c.add_argument("family", nargs="?", metavar="FAMILY",
                   help="a pseudopotential family (default: every family; mace qe pseudo list names them)")
    u = act.add_parser("unpack", help="unpack a bundled family now", description=(
        "Unpack a bundled family now instead of at its first use."),
                       formatter_class=helpfmt.MaceHelpFormatter)
    u.add_argument("family", metavar="FAMILY", help="the bundled family to unpack (mace qe pseudo list names them)")
    i = act.add_parser("install", help="install a family from a downloaded tarball", description=(
        "Install FAMILY from a tarball you downloaded (MACE never downloads one); a bundled family without "
        "--from-tarball is unpacked from the copy MACE ships."),
                       formatter_class=helpfmt.MaceHelpFormatter)
    i.add_argument("family", metavar="FAMILY", help="the family to install, by its name in mace qe pseudo list")
    i.add_argument("--from-tarball", metavar="PATH", dest="tarball",
                   help="the downloaded tarball (.tar.gz, .tgz, .tar.xz, .txz)")
    i.add_argument("--manifest", metavar="PATH",
                   help="the family's manifest (default: the bundled one, else FAMILY.json beside the tarball)")
    return p, ps


def _refusal_text(exc) -> str:
    return "\n".join(r.reason for r in exc.refusals)


def _list(out) -> int:
    from mace.codes.qe import pseudo
    rows = pseudo.list_families()
    width = max(len(r["family"]) for r in rows) if rows else 0
    for r in rows:
        if r["state"] == "user":
            out("%-*s  %s: %s (%d files)" % (width, r["family"], r["label"], r["folder"], r["files"]))
            continue
        default = "  default" if r["default"] else ""
        where = "  %s" % r["folder"] if r.get("folder") else ""
        out("%-*s  %s, %s, %d elements, %s%s%s" % (width, r["family"], r["label"], r["state"], r["elements"],
                                                   r["license"] or "no stated license", default, where))
    out("")
    out("Defaults: %s" % ", ".join("%s -> %s" % kv for kv in sorted(pseudo.DEFAULTS.items())))
    return 0


def _cite(family: Optional[str], out) -> int:
    from mace.codes.qe import pseudo
    if family:
        families = [family]
    else:
        families = [r["family"] for r in pseudo.list_families() if r["state"] != "user"]
    notices = []
    for fam in families:
        rec = pseudo.cite(fam)
        out("%s (%s): %s" % (pseudo.label_of(fam), fam, rec["license"] or "no stated license"))
        for doi in rec["citation"]:
            out("  cite: https://doi.org/%s" % doi)
        if rec["notice"] not in notices:
            notices.append(rec["notice"])
    for text in notices:
        out("")
        out(text.rstrip("\n"))
    return 0


def _unpack(family: str, out) -> int:
    from mace.codes.qe import pseudo
    folder, text = pseudo.ensure_unpacked(family, how="unpack")
    if text is not None:
        out(text.rstrip("\n"))
        out("")
        out("Unpacked %s into %s" % (pseudo.label_of(family), folder))
    else:
        out("%s is ready in %s" % (pseudo.label_of(family), folder))
    return 0


def _install(family: str, tarball: Optional[str], manifest: Optional[str], out) -> int:
    from mace.codes.qe import pseudo
    if tarball is None:
        if pseudo.bundled_manifest(family) is not None:
            return _unpack(family, out)
        raise pseudo._refused(pseudo.R_NOT_BUNDLED.format(label=pseudo.label_of(family)), family)
    folder, text = pseudo.install_from_tarball(family, tarball, manifest=manifest)
    out(text.rstrip("\n"))
    out("")
    out("Installed %s into %s" % (pseudo.label_of(family), folder))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser, pseudo_parser = _parser()
    ns = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if ns.tool is None or ns.action is None:          # a subcommand is required, as argparse's own exit 2
        (parser if ns.tool is None else pseudo_parser).print_help(sys.stderr)
        return 2
    from mace.core.refusal import RefusedError

    def out(text: str) -> None:
        print(text)
    try:
        if ns.action == "list":
            return _list(out)
        if ns.action == "cite":
            return _cite(ns.family, out)
        if ns.action == "unpack":
            return _unpack(ns.family, out)
        return _install(ns.family, ns.tarball, ns.manifest, out)
    except RefusedError as exc:
        print(_refusal_text(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
