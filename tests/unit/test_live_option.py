"""The --live switch: `live` tests are skipped by default and run only when asked.

Checked in a separate pytest session (pytester) that loads the same hooks as ours.
"""

import pytest

CONFTEST = "from tests.conftest import pytest_addoption, pytest_collection_modifyitems\n"
TESTS = """
import pytest

@pytest.mark.live
def test_calls_a_real_api():
    pass

def test_offline():
    pass
"""


@pytest.fixture
def session(pytester: pytest.Pytester, request: pytest.FixtureRequest) -> pytest.Pytester:
    root = request.config.rootpath.as_posix()
    pytester.makeini(f"[pytest]\npythonpath = {root}\nmarkers =\n    live: real API\n")
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(test_example=TESTS)
    return pytester


def test_live_tests_are_skipped_by_default(session: pytest.Pytester) -> None:
    result = session.runpytest_subprocess("-rs")

    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines(["*calls a real provider API: run with --live*"])


def test_live_flag_runs_them(session: pytest.Pytester) -> None:
    result = session.runpytest_subprocess("--live")

    result.assert_outcomes(passed=2)
