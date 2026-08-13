# Data and artifact terms

## Software

Project source code and project-authored documentation are released under the
[MIT License](LICENSE).

## Bundled lexicon

The repository currently contains `data/raw/knowledge-sample.txt`. Its upstream
provenance and redistribution license are not documented in the repository. The MIT
license does **not** grant rights to that file.

Before making the repository public, the maintainer must do one of the following:

1. document the dataset's source and redistribution terms here; or
2. remove the raw file from the public repository and document how authorized users
   can supply it locally.

This is the only known rights-related pre-publication blocker. Do not infer permission
from the file being present in a working copy.

## Generated artifacts

Small JSON summaries, split manifests, and figures under `results/` and
`data/processed/` are intended as reproducibility artifacts. Model checkpoints,
SQLite stress indexes, virtual environments, and logs are excluded from Git because
they are reproducible and unnecessarily large. A future archival release may attach
checkpoints separately with checksums and explicit terms.
