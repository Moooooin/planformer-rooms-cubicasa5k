"""Public research repository: this repository's history filtered to the Study A paper's files."""

import argparse
import shutil
import subprocess
from pathlib import Path

from trajanos.core.errors import InvalidInput

# Source and public copy (same filter-repo version, paths and identity -> same public hashes)
REPO = Path(__file__).resolve().parents[3]
BRANCH = "m0-foundation"  # Development branch the public history is filtered from
PUBLIC_URL = "https://github.com/Moooooin/planformer-rooms-cubicasa5k"
PUBLIC_BRANCH = "main"
PUBLIC_NAME = "Mark-Daniel Leupold"  # Author and committer of every public commit
PUBLIC_EMAIL = "mark.d.leupold@gmail.com"
FILTER_REPO = "a40bce548d2c"  # `git filter-repo --version` of git-filter-repo 2.47.0
PATHS = Path(__file__).with_name("paths.txt")  # Files and folders kept with their history
ROOT_FILES = "research/release/github/public/"  # Moved to the root of the copy

# Commits the paper and the public README link: development commit -> what it records
PROTOCOL = {
    "64ba5a70928a88135d0203817aa0c02573af76a3": "16 December protocol",
    "df322eef4f16d627b579970788b531358b275529": "first amendment",
    "ee5c6fa34b03533e602936b90acce24dc4770e5a": "17 December amendment",
    "2d2b550b1347b2a18b5115278ee4e00615b5131a": "finalist record",
}
CITING = ("research/papers/planformer-arxiv/sections/10-reproducibility.tex", "README.md")


def git(*args, cwd):
    """Output of a git command in cwd (raises on failure)."""
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


def build(out):
    """Fresh clone of BRANCH at out, filtered to PATHS, ROOT_FILES at the root, one identity."""
    tool = shutil.which("git-filter-repo")
    if tool is None:
        raise InvalidInput("git-filter-repo is missing: uv tool install git-filter-repo==2.47.0")
    version = subprocess.run([tool, "--version"], check=True, capture_output=True,
                             text=True).stdout.strip()
    if version != FILTER_REPO:
        raise InvalidInput(f"git-filter-repo {version}, expected {FILTER_REPO}: other public "
                           f"hashes")
    if Path(out).exists():
        raise InvalidInput(f"{out} exists; give a new folder")
    git("clone", "--quiet", "--no-local", "--branch", BRANCH, str(REPO), str(out), cwd=REPO)
    subprocess.run([tool, "--paths-from-file", str(PATHS), "--path-rename", f"{ROOT_FILES}:",
                    "--name-callback", f'return b"{PUBLIC_NAME}"',
                    "--email-callback", f'return b"{PUBLIC_EMAIL}"', "--force", "--quiet"],
                   cwd=out, check=True, capture_output=True)
    pairs = (Path(out) / ".git" / "filter-repo" / "commit-map").read_text().split("\n")[1:]
    return dict(line.split() for line in pairs if line)  # Development hash -> public hash


def check(out, commits):
    """Refuse unless no private address is left, every path is there and the links resolve."""
    # Identities: every author and committer address of the development history
    private = set(git("log", "--format=%ae%n%ce", BRANCH, cwd=REPO).split()) - {PUBLIC_EMAIL}
    revisions = git("rev-list", "--all", cwd=out).split()
    messages = git("log", "--format=%B%n%an <%ae> %cn <%ce>", "--all", cwd=out)
    for address in private:
        found = subprocess.run(["git", "grep", "--fixed-strings", "-l", "-e", address,
                                *revisions], cwd=out, capture_output=True, text=True).stdout
        if found or address in messages:
            raise InvalidInput(f"a private address is left in the public history: {found[:200]}")

    # Paths: every file of PATHS at the public head (ROOT_FILES at the root)
    tracked = set(git("ls-files", cwd=out).split("\n"))
    wanted = [line for line in PATHS.read_text().split("\n") if line and not line.endswith("/")]
    missing = [p for p in wanted if p.removeprefix(ROOT_FILES) not in tracked]
    if missing:
        raise InvalidInput(f"{missing} are not in the public head")

    # Links: the paper and the README cite exactly the public hashes of the protocol commits
    for private_hash, record in PROTOCOL.items():
        link = f"{PUBLIC_URL}/commit/{commits[private_hash]}"
        unlinked = [f for f in CITING if link not in (Path(out) / f).read_text()]
        if unlinked:
            raise InvalidInput(f"{unlinked} do not link the {record} as {link}")
    return len(revisions)


def main():
    """Build and check the public copy at --out; with --push, publish its head to PUBLIC_URL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new folder for the copy")
    parser.add_argument("--push", action="store_true", help=f"push to {PUBLIC_URL}")
    args = parser.parse_args()
    commits = build(args.out)
    count = check(args.out, commits)
    for private_hash, record in PROTOCOL.items():
        print(f"{record}: {private_hash[:7]} -> {commits[private_hash][:7]}")
    print(f"{count} public commits checked -> {args.out}")
    if args.push:
        git("push", f"{PUBLIC_URL}.git", f"HEAD:{PUBLIC_BRANCH}", cwd=args.out)
        print(f"pushed to {PUBLIC_URL} ({PUBLIC_BRANCH})")


if __name__ == "__main__":
    main()
