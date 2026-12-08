"""Write a synthetic two-net archive in the form of EPINET's ``snet-cgd-files.zip`` (see README.md).

    python make_nets.py <out.zip>

The nets are ``pcu`` (``sqc1``) and ``dia`` (``sqc90002``), written by hand; nothing here is EPINET's data.
Standard library only.
"""
import sys
import zipfile

PCU = """PERIODIC_GRAPH
ID sqc1
EDGES
  1 1 1 0 0
  1 1 0 1 0
  1 1 0 0 1
END

CRYSTAL
  ID sqc1_maximal
  GROUP P4/mmm
  CELL 1.0 1.0 1.2 90.0 90.0 90.0
  ATOM\t1 6 0.0 0.0 0.0
  EDGE\t0.0 0.0 0.0 1.0 0.0 0.0
\t0.0 0.0 0.0 0.0 0.0 1.0
END

CRYSTAL
  ID sqc1_relaxed
  GROUP Pm-3m
  CELL 1.0 1.0 1.0 90.0 90.0 90.0
  ATOM\t1 6 0.0 0.0 0.0
  EDGE\t0.0 0.0 0.0 0.0 0.0 1.0
END

"""

#: the diamond net: two vertices of the fcc primitive cell, the second bonded to the first in four cells; the
#: embeddings in Fd-3m's origin choice 2 (8a at 1/8, 1/8, 1/8), as EPINET writes two-origin groups
DIA = """PERIODIC_GRAPH
ID sqc90002
EDGES
  1 2 0 0 0
  1 2 -1 0 0
  1 2 0 -1 0
  1 2 0 0 -1
END

CRYSTAL
  ID sqc90002_maximal
  GROUP Fd-3m
  CELL 2.5 2.5 2.5 90.0 90.0 90.0
  ATOM\t1 4 0.125 0.125 0.125
  EDGE\t0.125 0.125 0.125 0.375 0.375 0.375
END

CRYSTAL
  ID sqc90002_relaxed
  GROUP Fd-3m
  CELL 2.3094 2.3094 2.3094 90.0 90.0 90.0
  ATOM\t1 4 0.125 0.125 0.125
  EDGE\t0.125 0.125 0.125 0.375 0.375 0.375
END

"""

NETS = {"sqc1": PCU, "sqc90002": DIA}
FOLDER = "snet-cgd-files"
#: a fixed time stamp, so the same nets give the same bytes
STAMP = (2025, 11, 5, 12, 0, 20)


def write(path, nets=None, extra=None):
    """The archive at ``path``: ``snet-cgd-files/<id>.cgd`` for each net, the AppleDouble members of the real
    archive (``__MACOSX/snet-cgd-files/._<id>.cgd``, which are not nets), and ``extra`` members
    ({name: text}) as given."""
    nets = NETS if nets is None else nets
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo(FOLDER + "/", STAMP), "")
        for net, text in nets.items():
            z.writestr(zipfile.ZipInfo(f"{FOLDER}/{net}.cgd", STAMP), text)
            z.writestr(zipfile.ZipInfo(f"__MACOSX/{FOLDER}/._{net}.cgd", STAMP), "\x00\x05\x16\x07 not a net")
        for name, text in (extra or {}).items():
            z.writestr(zipfile.ZipInfo(name, STAMP), text)
    return path


if __name__ == "__main__":
    write(sys.argv[1])
