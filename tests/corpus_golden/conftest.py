"""The `golden` fixture for the golden items' tests (test_item_NN.py).

Every switch is an environment variable (MACE_GOLDEN_CORPUS=1 runs the corpus
cases); a package conftest loads too late for command-line options.
"""
import pytest

from corpus_golden.run import check_case


class _Golden:
    def __init__(self, tmp, mplconfig):
        self._tmp, self._mplconfig = tmp, mplconfig

    def check(self, item, case_id):
        """Run one case and compare it with the committed manifest."""
        check_case(item, case_id, self._tmp, mplconfig=self._mplconfig)


@pytest.fixture(scope="session")
def _golden_mplconfig(tmp_path_factory):
    # one matplotlib font cache per pytest process (per xdist worker), not per case
    return tmp_path_factory.mktemp("golden_mplconfig")


@pytest.fixture
def golden(tmp_path, _golden_mplconfig):
    return _Golden(tmp_path, _golden_mplconfig)
