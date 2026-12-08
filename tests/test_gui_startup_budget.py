"""The six static files every page of MACE GUI loads before its first paint, held to a startup budget by the
server's own measure: each file's bytes as served plain and gzipped (``GuiState.static_bytes``), summed as the
memory ledger counts them (``GuiState.static_used``)."""
from mace.gui import server

#: a chosen budget (1.25 MiB, raw plus gzip), not a measured size: code not needed at first paint goes to js/lazy/
STARTUP_BUDGET = 1_310_720
EAGER = ("js/shell.js", "css/shell.css", "js/actions.js", "app.js", "index.html", "editor.js")


def test_the_six_eager_static_files_stay_within_the_startup_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("MACE_GUI_CACHE_MB", "64")
    st = server.GuiState(tmp_path, "t")
    try:
        rows = []
        for name in EAGER:
            before = st.static_used()
            st.static_bytes(name, False)
            raw = st.static_used() - before
            st.static_bytes(name, True)
            rows.append((name, raw, st.static_used() - before - raw))
            assert raw > 0, name
        total = st.static_used()
        table = "\n".join("  %-14s %9d raw %9d gzip %9d" % (n, r, g, r + g) for n, r, g in rows)
        assert total <= STARTUP_BUDGET, ("the six eager static files hold %d bytes, over the startup budget of %d:\n%s"
                                         % (total, STARTUP_BUDGET, table))
    finally:
        st.close()
