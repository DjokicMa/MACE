# MACE regression tests

Parser/handler regression tests that pin the behavior fixed during the
remediation campaign so it cannot silently regress (the recurring
"claimed-but-doesn't-reproduce" failure mode).

## Running

```bash
python -m pytest                       # from the repo root
```

CI runs `python -m pytest -ra -n auto --dist loadfile` (never `--dist loadgroup`);
locally, `-n <N> --dist loadfile` with a few workers.

Install the pinned test dependencies with `pip install -r requirements-test.txt`
(pytest, pytest-xdist, pyyaml, numpy, rich, matplotlib). `ase`/`spglib`/`scipy`/`plotly` unlock
more of the suite; missing extras skip their tests.

## GUI browser tests

`tests/gui/` drives `mace gui` in a headless browser (`pip install -r
requirements-gui-test.txt`; Firefox, or Chrome/Chromium/Brave). They render
WebGL in software (Mesa llvmpipe or SwiftShader), never on a GPU.

- `MACE_GUI_BROWSER=chromium` runs the browser-generic tests in Chromium
  (Chrome, Chromium or Brave on `PATH`, or `MACE_GUI_CHROME=<binary>`).
  The driver is `MACE_GUI_CHROMEDRIVER=<path>` when set, else `chromedriver`
  on `PATH`, else Selenium Manager. Brave needs a chromedriver of its own
  Chromium major version (`brave-browser --version` prints it): download that
  one and point `MACE_GUI_CHROMEDRIVER` at it; a mismatch is named.
- `MACE_GUI_REQUIRE_BROWSER=1` makes a missing browser, driver or software
  WebGL (and a hardware WebGL renderer) fail instead of skip. The CI job
  `gui-smoke` sets it.
- `pytest -m guismoke`: the smoke subset CI runs on every push, with repo
  data only (`examples/gui`); a smoke test that reads the `test/` corpus fails.
- `MACE_GUI_ARTIFACTS=<dir>`: screenshots, page errors and server logs of
  failures land there.
- `MACE_GUI_SLOW=1` adds the real-click sweep of every menu entry.

## Data dependency

Per project policy these tests verify against the **real** CRYSTAL outputs in
`test/` — no synthetic CRYSTAL output. That corpus is ~12 GB and gitignored, so:

- On a developer machine (with `test/` present) the full suite runs.
- In a data-less CI it **skips** the data-dependent tests cleanly; the
  self-contained logic tests (`test_recovery.py`) still run.

`conftest.find_data(pattern)` locates a real file by glob or skips.

## Coverage

The suite has grown well beyond this founding set — 60+ test files now also
cover the plotting handlers, terminal UI, queue/engine logic, and database
extraction. The table below documents the original remediation wave:

| File | Locks in |
|------|----------|
| `test_energy_extraction.py` | gCP term, corrected total (final-geometry, not stale OPT line), molecular FREQ thermo header, enthalpy = G + TS, electronic energy |
| `test_band_dat.py` | BAND.DAT gap by band index (Fermi-referenced), metal detection, None-without-n_occ |
| `test_formula_extraction.py` | BASISSET-section reset (Sulfolane, EC, combined electrolyte) |
| `test_recovery.py` | recovery resubmits the FIX not the original; OPTGEOM-aware MAXCYCLE; bumped-script threading |

When adding a parser fix, add a test here with the ground-truth value read from
the real output, and reference the fixing commit.
