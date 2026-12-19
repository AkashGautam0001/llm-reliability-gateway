"""The --live and --chaos switches: those tests are skipped by default and run only when asked.

Checked in a separate pytest session (pytester) that loads the same hooks as ours.
"""

import pytest

CONFTEST = "from tests.conftest import pytest_addoption, pytest_collection_modifyitems\n"
TESTS = """
import pytest

@pytest.mark.live
def test_calls_a_real_api():
    pass

@pytest.mark.chaos
def test_breaks_a_stack():
    pass

def test_offline():
    pass
"""


@pytest.fixture
def session(pytester: pytest.Pytester, request: pytest.FixtureRequest) -> pytest.Pytester:
    root = request.config.rootpath.as_posix()
    pytester.makeini(
        f"[pytest]\npythonpath = {root}\nmarkers =\n    live: real API\n    chaos: breaks a stack\n"
    )
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(test_example=TESTS)
    return pytester


def test_both_are_skipped_by_default(session: pytest.Pytester) -> None:
    result = session.runpytest_subprocess("-rs")

    result.assert_outcomes(passed=1, skipped=2)
    result.stdout.fnmatch_lines(["*calls a real provider API: run with --live*"])
    result.stdout.fnmatch_lines(["*breaks a whole compose stack: run with --chaos*"])


@pytest.mark.parametrize("flag", ["--live", "--chaos"])
def test_each_flag_runs_only_its_own(session: pytest.Pytester, flag: str) -> None:
    result = session.runpytest_subprocess(flag)

    result.assert_outcomes(passed=2, skipped=1)
