# Data card

## Dataset

The bundled sample contains 2,707 unique English headwords in plain-text
`word = definition` form. Definitions are intentionally closed: their useful lexical
references are predominantly entries in the same vocabulary. The parser repairs six
structurally detectable source corruptions and logs every repair.

## Intended use

The data supports controlled research on closed-lexicon graphs, corruption detection,
retrieval, morphology, compositional probes, leakage auditing, and small-model
generation. It is not a benchmark for general language understanding or factual QA.

## Processing and splitting

`data/audit.py` canonicalizes records, fingerprints content, detects exact and near
duplicates, forms leakage groups, reports affix counts, and allocates strict
group-level train/validation/test splits. The scalable near-duplicate stage is a
deterministic SQLite-backed MinHash/LSH index with exact Jaccard verification.

## Known limitations

- The source and collection method are not documented in this repository.
- Definitions may be synthetic, formulaic, circular, incorrect, or culturally
  incomplete.
- Vocabulary and affix frequencies are uneven.
- The same lexical family can create subtle leakage not captured by one heuristic.
- A 2,707-entry sample cannot establish behavior at 500k scale.

## License and release blocker

Upstream provenance and redistribution rights for
`data/raw/knowledge-sample.txt` must be documented before public distribution. The
project MIT license does not cover that raw file. See
[Data and artifact terms](../DATA_AND_ARTIFACTS.md).
