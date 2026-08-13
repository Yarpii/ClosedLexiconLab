# Contributing

Contributions that improve correctness, auditability, controls, or reproducibility
are welcome. Please open an issue before a large architectural change.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -q
```

## Scientific requirements

- State the hypothesis and acceptance criterion before running an experiment.
- Keep train, validation, and test information boundaries explicit.
- Report negative and unstable results alongside positive ones.
- Add a null, shuffled, permutation, or matched control when a shortcut could explain
  the result.
- Store per-seed metrics; do not report only a pooled best run.
- Do not add pretrained representations to experiments described as from-scratch.
- Do not tune on test results.

## Pull requests

Keep changes scoped, add tests, run `git diff --check`, and update the relevant
documentation/result index. Do not commit checkpoints, virtual environments, logs,
or SQLite stress databases.
