"""F456-61 (FIX-P456f part f3; CRT-FIX-P456-fghi m2): `mace plotting --coop --backend plotly` draws the GUI's COOP
figure. A COOP/COHP fort.25 opens in the GUI as the DOS figure of ``results.coop_data`` (bandfig.js; its signed,
two-sided axis and its own axis title, ``dos.coop`` and ``dos.axis_title``); the plotly backend of mace plotting
(``plotly_bands.py``, the Python form of bandfig.js) had neither, and the COOP handler wrote matplotlib's figure
under ``--backend plotly``.

* parity: node runs the GUI's builder on the payload and plotly_bands builds its figure from the same payload: the
  two figure JSONs are equal (``test_plotly_bands``' harness), spin-polarized and closed-shell, COOP and COHP;
* the CLI, as a subprocess: ``--backend plotly --format html`` writes the figure whose traces are the payload's
  curves, on the range the GUI's COOP document asserts (``tests/gui/test_cry_prop_a_e2e.py``: 1.08 x the largest
  value in the -6..6 eV window, both sides) and the title "COOP (1/eV)"; ``--backend matplotlib`` still draws
  matplotlib's figure.

The run is the CRYSTAL23 diamond COOP of ``tests/data/cry_prop`` (its .out, .d3 and fort.25)."""
import json
import lzma
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from mace.gui import results

DATA = REPO_ROOT / "tests" / "data" / "cry_prop"


def _run(tmp_path):
    for n in ("diamond_coop.out", "diamond_coop.d3"):
        shutil.copyfile(DATA / n, tmp_path / n)
    f25 = tmp_path / "diamond_coop.f25"
    f25.write_bytes(lzma.decompress((DATA / "diamond_coop.f25.xz").read_bytes()))
    return f25


def _closed_shell(pay):
    return {**pay, "spin_polarized": False,
            "projections": [{"label": p["label"], "up": p["up"], "down": None} for p in pay["projections"]]}


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_the_plotly_coop_figure_is_the_guis(tmp_path):
    from test_plotly_bands import _case, _compare
    f25 = _run(tmp_path)
    cases = []
    for kind in ("COOP", "COHP"):
        pay = results.coop_data(f25, kind)
        assert pay["coop"] == kind and pay["spin_polarized"], pay["coop"]
        cases += [_case(None, pay, width=520), _case(None, _closed_shell(pay), width=520),
                  _case(None, pay, look={"style": "publication"}, width=520)]
    _compare(cases, tmp_path)


def _figure_of(html):
    """The traces and layout of a plotly HTML file (its Plotly.newPlot call)."""
    at = html.rindex("Plotly.newPlot(")         # the call after the embedded plotly.js
    dec = json.JSONDecoder()
    _id, i = dec.raw_decode(html, html.index('"', at))
    i = html.index("[", i)
    traces, i = dec.raw_decode(html, i)
    i = html.index("{", i)
    layout, _ = dec.raw_decode(html, i)
    return traces, layout


def _cli(tmp_path, *args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(HOME=str(tmp_path / "home"), MPLBACKEND="Agg")
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "plotting", *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=600)


def test_mace_plotting_draws_the_coop_figure_with_plotly(tmp_path):
    pytest.importorskip("plotly")
    from mace.plotting import plotly_bands
    if not plotly_bands.available()[0]:
        pytest.skip("plotly cannot export here")
    f25 = _run(tmp_path)
    r = _cli(tmp_path, "--coop", f25.name, "--backend", "plotly", "--format", "html", "-o", "out")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "drawn with matplotlib" not in r.stdout, r.stdout
    pay = results.coop_data(f25, "COOP")
    traces, layout = _figure_of((tmp_path / "out" / "diamond_coop.COOP.html").read_text(encoding="utf-8"))
    curves = [t for t in traces if len(t.get("x") or []) > 1]
    assert [p["label"] for p in pay["projections"]] == ["C1-C2", "C1(s)-C2(p)"]
    assert all(p["down"] == p["up"] for p in pay["projections"])             # diamond: α = β (non-magnetic)
    assert len(curves) == 2, [t.get("name") for t in curves]               # two interactions; α = β: one set (U-130)
    assert [t["x"] for t in curves] == [p["up"] for p in pay["projections"]]
    assert all(t["y"] == pay["energy"] for t in curves)
    top = max(abs(v) for p in pay["projections"] for vals in (p["up"], p["down"])
              for v, e in zip(vals, pay["energy"]) if -6 <= e <= 6)
    assert layout["xaxis"]["range"] == [pytest.approx(-1.08 * top, rel=1e-9), pytest.approx(1.08 * top, rel=1e-9)]
    assert layout["xaxis"]["title"]["text"] == "COOP (1/eV)"
    assert (tmp_path / "out" / "diamond_coop.COHP.html").is_file()


def test_the_matplotlib_backend_still_draws_matplotlibs_figure(tmp_path):
    f25 = _run(tmp_path)
    r = _cli(tmp_path, "--coop", f25.name, "--backend", "matplotlib", "--format", "svg", "-o", "out")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    svg = (tmp_path / "out" / "diamond_coop.COOP.svg").read_text(encoding="utf-8")
    assert "Matplotlib" in svg and "main-svg" not in svg       # matplotlib's own SVG, not plotly's
