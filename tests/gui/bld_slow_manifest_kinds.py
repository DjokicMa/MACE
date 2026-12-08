"""A Builder kinds module whose import takes MANIFEST_HOLD_S seconds and adds no kind (MACE_GUI_TEST_BUILDER_KINDS):
the server's first ``builder/manifest`` answer comes that much later, as on a slow or loaded computer, so a Build
menu opened at once is open while the builders arrive (tests/gui/test_build_menu_reasons_e2e.py). With
MACE_TEST_MANIFEST_FAILS=1 the import then fails, so the listing fails under the open menu."""
import os
import threading

MANIFEST_HOLD_S = 8.0
threading.Event().wait(MANIFEST_HOLD_S)
if os.environ.get("MACE_TEST_MANIFEST_FAILS") == "1":
    raise ImportError("the slow test kinds module fails after its hold")

KINDS = ()
