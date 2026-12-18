# research/release/github — public research repository of the PlanFormer room stage

Study A · Track V · research only (code under CC BY-NC-SA 4.0, like the weights and CubiCasa5K)

## Purpose

Publish what the Study A paper needs, with its history, as
[github.com/Moooooin/planformer-rooms-cubicasa5k](https://github.com/Moooooin/planformer-rooms-cubicasa5k):
the research code, the `trajanos` modules it imports, the tests, the Study A notebooks, the
protocol and the paper. Everything else of this repository stays private. The paper's
Reproducibility Statement links the protocol commits there.

## Files

| file | content |
|---|---|
| [mirror.py](mirror.py) | Builds the filtered copy, checks it, pushes it with `--push` |
| [paths.txt](paths.txt) | Files and folders kept with their history (`git filter-repo --paths-from-file`) |
| [public/](public) | `README.md`, `LICENSE` and `CITATION.cff` of the copy, moved to its root |

## How the copy is built

`mirror.py` clones `m0-foundation` into a new folder and runs git-filter-repo 2.47.0 on it:
only the paths of `paths.txt` stay, `public/` moves to the root, and every commit gets the one
public identity (author and committer). Commit dates and messages are kept, so the public
history shows when each protocol version was committed. The same tool version, paths and identity
give the same public hashes, so the hashes the paper cites stay valid as the history grows.

It then refuses to push unless:

- no author or committer address of the development history occurs in any public file version or
  commit message;
- every file of `paths.txt` is at the public head;
- the paper's Reproducibility Statement and the public README link each protocol commit
  (`PROTOCOL`) by its public hash.

```bash
uv tool install git-filter-repo==2.47.0
uv run python -m research.release.github.mirror --out <new folder>          # build and check
uv run python -m research.release.github.mirror --out <new folder> --push   # and publish
```

## Changing the path list

Adding a path that never existed before keeps every earlier public hash. Adding a path that
existed in earlier commits, or removing one, rewrites those commits: the paper's links then
break. So a new file the study needs is added to `paths.txt` in the commit that creates it.
`paths.txt` holds the import closure of the paper's entry scripts and tests: a new import of a
`trajanos` module needs its file in `paths.txt` too, or the public copy does not run.
