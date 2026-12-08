"""o1's request (LAUNCH-W4 §2 p1 (3)): the run card's time left from numbers. The out/progress route keeps each
level's seconds left, seconds per unit and unit count (remaining_s, per_unit_s, count) beside its text, and the
card's first line says "About 2 h left" from them (a range when the ends differ, "At least" with no upper end,
"Time left unknown" without numbers). The real `mace gui` on a copy of examples/gui; MACE_GUI_BROWSER's browser."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("eta"))
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_route_keeps_the_numbers(app):
    st, _, r = U.req(app[1], "api/out/progress?path=outputs/Ag2Br3_opt_unfinished.out")
    assert st == 200 and r["levels"], (st, r)
    for lv in r["levels"]:
        assert {"remaining_s", "per_unit_s", "count"} <= set(lv), sorted(lv)


TOTAL = "Total about {} left (from the SCF cycles so far)"


@pytest.mark.parametrize("rem,text,want", [
    ({"low": 7000, "high": 7300}, TOTAL.format("1.9 h - 2 h"), "About 2 h left"),
    ({"low": 2400, "high": 7200}, TOTAL.format("40 min - 2 h"), "About 40 min - 2 h left"),
    ({"low": 10800, "high": None}, "Total at least 3 h left (from the SCF cycles so far)", "At least 3 h left"),
    ({"low": None, "high": None}, "Total: unknown (no SCF cycle has finished)", "Time left unknown"),
])
def test_the_first_line_from_numbers(app, rem, text, want):
    drv = app[0]
    got = drv.execute_async_script("""const done = arguments[2];
      const src = [...document.querySelectorAll('script[type=module]')].map((s) => s.src).find((s) => /\\/js\\/shell\\.js/.test(s));
      import(src).then((m) => done(m.timeLeft([{id: 'total', depth: 0, text: arguments[1], remaining_s: arguments[0]}])),
                       (e) => done(String(e)));""", rem, text)
    assert isinstance(got, list) and got[0] == want, got
