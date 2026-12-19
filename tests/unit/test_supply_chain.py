"""Everything CI and the image build fetch by name is pinned to exact content: a tag can be
moved to other code, a commit or a digest can't."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_actions_are_pinned_to_a_commit_and_name_its_version(path: Path) -> None:
    uses = re.findall(r"uses:\s*(.+)", path.read_text(encoding="utf-8"))

    assert uses
    for action in uses:
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", action), action


def test_images_the_build_starts_from_are_pinned_by_digest() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    stages = set(re.findall(r"^FROM \S+ AS (\S+)", text, re.MULTILINE))
    sources = re.findall(r"^FROM (\S+)", text, re.MULTILINE)
    sources += re.findall(r"^COPY --from=(\S+)", text, re.MULTILINE)

    external = [source for source in sources if source not in stages]

    assert external
    assert all(re.search(r"@sha256:[0-9a-f]{64}$", source) for source in external), external
