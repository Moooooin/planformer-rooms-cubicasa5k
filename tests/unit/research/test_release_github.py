"""Unit tests of the public research repository (research/release/github/mirror.py)."""

import os
import shutil
import subprocess

import pytest

from research.release.github import mirror
from trajanos.core.errors import InvalidInput

PRIVATE = "Someone <private@example.org>"  # Development identity that never reaches the copy

pytestmark = pytest.mark.skipif(shutil.which("git-filter-repo") is None,
                                reason="git-filter-repo is not installed")


def commit(repo, files, message):
    """Write files and commit them under the private identity; returns the commit hash."""
    for path, text in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    name, email = PRIVATE[:-1].split(" <")
    env = {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email, "GIT_COMMITTER_NAME": name,
           "GIT_COMMITTER_EMAIL": email}
    for args in (["add", "-A"], ["-c", "commit.gpgsign=false", "commit", "--quiet", "-m", message]):
        subprocess.run(["git", *args], cwd=repo, check=True, env=os.environ | env)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()


def test_copy_keeps_listed_paths_one_identity_and_the_linked_protocol(tmp_path, monkeypatch):
    """TU-REL-08 (M2): Only listed paths, one identity, root files moved; links must resolve."""
    repo = tmp_path / "dev"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", "--initial-branch", "dev"], cwd=repo, check=True)
    protocol = commit(repo, {"study.md": "frozen protocol\n", "product/app.py": "private\n",
                             "public/README.md": "readme\n", "paper.tex": "paper\n"},
                      "Freeze the protocol")
    commit(repo, {"product/app.py": "still private\n"}, "Product only")
    paths = tmp_path / "paths.txt"
    paths.write_text("study.md\npublic/\npaper.tex\n")
    for name, value in {"REPO": repo, "BRANCH": "dev", "PATHS": paths, "ROOT_FILES": "public/",
                        "PROTOCOL": {protocol: "protocol"},
                        "CITING": ("paper.tex", "README.md")}.items():
        monkeypatch.setattr(mirror, name, value)

    # Filtered: listed paths only, public/ at the root, the product-only commit gone
    out = tmp_path / "copy"
    commits = mirror.build(out)
    files = mirror.git("ls-files", cwd=out).split()
    assert sorted(files) == ["README.md", "paper.tex", "study.md"]
    log = mirror.git("log", "--format=%an <%ae>|%cn <%ce>|%s", cwd=out).splitlines()
    public = f"{mirror.PUBLIC_NAME} <{mirror.PUBLIC_EMAIL}>"
    assert log == [f"{public}|{public}|Freeze the protocol"]

    # Links: refused until the paper and the README cite the protocol's public hash
    with pytest.raises(InvalidInput, match="do not link the protocol"):
        mirror.check(out, commits)
    with pytest.raises(InvalidInput, match="exists"):
        mirror.build(out)
    link = f"{mirror.PUBLIC_URL}/commit/{commits[protocol]}\n"
    commit(repo, {"paper.tex": link, "public/README.md": link}, "Link the protocol")
    again = mirror.build(tmp_path / "again")
    assert again[protocol] == commits[protocol]  # Later commits keep the earlier public hashes
    assert mirror.check(tmp_path / "again", again) == 2
