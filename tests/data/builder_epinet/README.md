# Synthetic nets in EPINET's file format

`tests/test_epinet_optin.py` runs the EPINET kinds (`topology.epinet`, `framework.build_epinet`) and the setup
(`mace build setup epinet`) without the network and without EPINET's data, which is under CC BY-NC-SA 4.0 and is
never part of MACE.

- `make_nets.py`: writes a two-net archive in the form of EPINET's `snet-cgd-files.zip` (a folder
  `snet-cgd-files/` of `sqc<N>.cgd` files, plus the `__MACOSX/` AppleDouble members the real archive carries):
  `python tests/data/builder_epinet/make_nets.py <out.zip>`. The tests call its `write()` into their own
  temporary folder; no archive is stored here.
- `fake_worker.py`: stands in for `mace/builder/workers/pormake_worker.py`. It answers the `build` request with a
  small structure and appends the request and the text of the `.cgd` file it was given to a log, so a test can
  read what PORMAKE would have read.

## The two nets

Both were written by hand from their textbook definitions; neither is copied from EPINET.

- `sqc1`: the primitive cubic net `pcu` (one vertex, edges along a, b and c). EPINET's own sqc1 is `pcu` too (its
  page names the RCSR symbol `pcu`), so this one keeps that id.
- `sqc90002`: the diamond net `dia` (two vertices of the fcc primitive cell, each bonded to the other in four
  cells). The id is beyond EPINET's last net (`sqc14645`), so it can name no real record.

The format follows the two EPINET files read on 2026-11-16 (`https://epinet.anu.edu.au/snet_cgd_files/sqc1.cgd`
and `…/sqc14645.cgd`): a `PERIODIC_GRAPH` block (`ID`, `EDGES` rows `i j dx dy dz` with 1-based vertices, `END`)
and two `CRYSTAL` blocks `ID sqc<N>_maximal` and `ID sqc<N>_relaxed` (`GROUP`, `CELL`, `ATOM <name> <cn> x y z`,
`EDGE x y z x y z`, rows after the first on continuation lines without the keyword, `END`). Positions in the
two-origin groups are in origin choice 2, as EPINET writes them. The `maximal` embeddings differ from the `relaxed`
ones on purpose, so a test can tell which embedding was used: sqc1's is a tetragonal one (P4/mmm, c = 1.2 a, two
edge rows), sqc90002's a larger cubic cell.
