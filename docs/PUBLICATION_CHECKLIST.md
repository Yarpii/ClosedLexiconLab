# Publication checklist

## Required before making the repository public

- [ ] Record the original source, author/owner, collection method, and redistribution
  terms for `data/raw/knowledge-sample.txt` in `DATA_AND_ARTIFACTS.md` and the data
  card, **or remove the raw file from the public release** and provide acquisition
  instructions.
- [ ] Replace the generic contributor entry in `CITATION.cff` with the preferred
  author name(s), ORCID(s), and eventual repository URL/DOI.
- [ ] Review the repository once more for personal information and unpublished
  material, then choose repository visibility deliberately.

## Recommended release procedure

- [ ] Run `pytest -q` and the lexicon audit from a clean clone.
- [ ] Confirm `git status --ignored` excludes checkpoints, logs, virtual environments,
  and SQLite indexes.
- [ ] Confirm no staged file approaches GitHub's 100 MB per-file limit.
- [ ] Create a tagged release and archive its exact result JSON and source revision.
- [ ] If checkpoints are published separately, add checksums, creation commands,
  dependency versions, and explicit artifact terms.

The codebase, research narrative, CI, and reproducibility documentation are otherwise
structured for a public research repository. This checklist intentionally does not
claim that legal permission can be inferred from technical provenance.
