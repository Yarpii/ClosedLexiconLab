# Reproducibility guide

## Environment

Use Python 3.10 or newer from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pytest -q
```

CPU execution is supported. Full seeded experiment suites can take substantially
longer than unit tests. Result JSON stores configuration, per-seed metrics, and
histories where applicable; checkpoints and logs are intentionally ignored.

## Dataset audit

```bash
python scripts/audit_lexicon.py \
  --input data/raw/knowledge-sample.txt \
  --output data/processed/audit \
  --seeds 0 1 2
```

For the scalable synthetic preflight:

```bash
python scripts/stress_test_data_audit.py --help
```

The checked-in report is `results/data_audit_stress.json`. The SQLite index is
reproducible and excluded from Git.

## Experiments

CLI entry points follow a stable convention:

```bash
python scripts/run_exp3_known_word.py --help
python scripts/run_exp8_evidence_attention.py --help
python scripts/run_exp15_definition_intervention.py --help
python scripts/run_exp20_decoder_diagnosis.py --help
```

Replace the experiment number as needed. Use each command's `--help` rather than
assuming settings: the checked-in results are the authority for the exact historical
configuration. Plot scripts are similarly named `scripts/plot_exp*.py`.

## Verification hierarchy

1. Run `pytest -q` for implementation invariants.
2. Confirm audit and strict-split outputs contain no cross-split group overlap.
3. Reproduce one seed before launching all seeds.
4. Compare generated JSON with the corresponding checked-in aggregate.
5. Regenerate figures only from result JSON, never from hand-entered values.

Hardware, dependency patch versions, and stochastic kernels can cause small numeric
differences. Conclusions should depend on the controlled contrasts, not exact last
decimal digits.
