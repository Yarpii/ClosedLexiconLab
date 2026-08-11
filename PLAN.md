# PLAN.md — Closed-Lexicon Link Prediction & Corruption Detection

## Dataset inspection findings (drive the parser design)

Raw file: `data/raw/knowledge-sample.txt`, format `word = definition`, one entry per
(logical) line. Inspected directly before writing any parsing code:

- 2707 logical lines (last line has no trailing newline, so `wc -l` undercounts by one —
  handled by reading the whole file and splitting on `\n`, not by counting lines).
- 2707 unique first-field words when split naively on the first `" = "`. This matches the
  known node count (~2707) from prior research, so the naive per-line split is the right
  base case.
- 6 lines contain a **second** `=` character beyond the field delimiter. Two distinct root
  causes, confirmed by manual inspection, not assumed:
  1. **5 lines** (`instrument`, `medium`, `solutions`, `tying`, `visually`) have the word
     "means" replaced by a bare `=` inside the definition text (e.g.
     `instrument = a tool or = used to perform an action`). The substitution reads
     perfectly as "means" in all five contexts, and "means" is itself a real vocabulary
     entry (line 1507). Very likely an upstream generation bug (a blanket
     `" means "` → `" = "` replace that fired before/without scoping to the field
     delimiter). Fix: replace a stray `=` in the definition body with the literal word
     "means", and log every instance (not a silent fix).
  2. **1 line** (`question` / `questions`, line 1945) is two records glued together with
     no newline between them: `question = a request for information or inquiryquestions =
     multiple requests for information or inquiries`. `questions` also has its own,
     differently-worded entry on the next physical line. Fix: split glued lines using the
     already-known vocabulary (built from the unambiguous lines first) to find the valid
     split point, log it, and apply a documented duplicate-key policy (first occurrence
     wins) when the split produces a word that already has an entry — this keeps the final
     unique-word count at 2707, consistent with the prior research baseline.
- No missing definitions, no blank lines, no duplicate word keys at the naive-parse level,
  no uppercase words, one curly apostrophe (`'`) vs one straight apostrophe (`'`) — both
  handled by NFKC-normalizing punctuation before tokenizing.
- Words may contain internal hyphens (`back-and-forth`, `twenty-eight`); definitions may
  contain semicolons, commas, periods, apostrophes.
- A small closed class of number words (`two`, `third`, `twenty`, ...) exists, matching
  prior research's "the only non-circular category" note.

All of this is implemented in `data/loader.py` with unit tests in
`tests/test_loader.py` covering every edge case above using small inline fixtures (not the
full file), so the tests stay meaningful if the dataset changes.

## Adapter interface

`data/adapter.py` defines `LexiconSource` (word → raw definition text mapping) as
the seam. `PlainTextLexiconSource` implements it for the `word = definition` format. Any
other wordlist in the same format can be swapped in without touching graph/training code
by pointing at a different file path; a genuinely different format only requires a new
`LexiconSource` implementation, not changes downstream.

## Graph construction

`graph/build.py` builds a directed graph: edge `word -> dep` iff `dep` appears as a
token in `word`'s definition and `dep` is itself a vocabulary entry (`dep != word`,
multi-edges collapsed). Reuses the tokenizer from the loader so graph structure and
"definition text used by the corruption model" stay consistent. `graph/null_models.py`
reuses the prior research's null-model approach (Erdős–Rényi and degree-preserving
configuration model) — kept explicitly as a **sanity baseline**, not a headline result, and
reused directly by the generalization "randomized-graph" test in Experiment 1/2 rather than
re-implemented.

## Splits and negative sampling

`training/splits.py`: edge-level split 70/15/15 (train/val/test) via seeded shuffle
of the edge list, plus an optional inductive node split (holding out a fraction of nodes
entirely from training, all their incident edges routed to test). Degree statistics used for
degree-aware negatives and degree-bucket evaluation are computed **train-graph-only** where
they inform anything the model or sampler sees at train time; full-graph statistics are only
used for held-out-node inductive analysis where using train-only would be meaningless
(nodes not in train have no train degree). This distinction is logged explicitly in results
metadata.

`training/negatives.py` implements 3 required difficulty levels (easy random,
degree-aware, hard structural via shared-neighbor/short-path sampling) plus an optional 4th
(lexical co-occurrence within neighboring definitions). All negatives are documented as
*non-observed*, not *impossible*.

## Models

- Baselines (`models/baselines.py`): random, degree/popularity, directed
  common-neighbor heuristic (motivated adaptation: successor-set overlap for
  `u -> v` scored via `|succ(u) ∩ pred(v)|`), learned node embeddings + dot product,
  optional Node2Vec-style random-walk embeddings (custom, no external dep beyond what's
  already installed).
- Neural model (`models/gnn.py`): a small hand-rolled directed message-passing
  network (separate in/out aggregation, GraphSAGE-style mean aggregation via
  `torch.index_add`), not PyTorch Geometric. Justification (also in README): the graph is
  tiny (2707 nodes / ~11k edges), a directed hand-rolled aggregator is ~100 lines, easy to
  audit for correctness, and avoids an extra heavy dependency with its own build/version
  surface — PyG would be justified for a larger graph or more complex architectures
  (attention, edge features at scale), neither of which applies here.
- Corruption-detection encoder (`models/corruption_model.py`): word embedding +
  definition token embeddings trained from scratch (no pretrained vectors), mean/GRU
  encoder, binary coherence head.

## Experiments

- `experiments/exp1_link_prediction/`: config + run script producing ROC-AUC, PR-AUC, MRR,
  Hits@{1,5,10}, precision/recall@K, reported **per negative level separately** and
  aggregated.
- `experiments/exp2_corruption_detection/`: config + run script with 5 corruption levels,
  metrics reported **per level separately**.
- `experiments/generalization/`: held-out-node inductive eval, hard-negative-only eval,
  degree-bucket eval, shuffled-label / randomized-graph (config-model) sanity check reusing
  `null_models.py`.

## Reproducibility

Seeded (multiple seeds, mean ± std reported), deterministic split artifacts saved to
`data/processed/splits/`, YAML configs per experiment, CPU-first with automatic CUDA use if
available, checkpoints under `results/checkpoints/`, JSON result exports with seed/config/git
commit hash metadata, parameter counts logged, early stopping on validation metric, dropout +
weight decay in the neural model.

## Scientific integrity

All README/result language restricted to: reconstructing held-out lexicon relations,
learning predictive structure, detecting synthetic structural corruption, generalization
beyond observed edges. No "understands meaning" language anywhere. Failures on hard
negatives / inductive splits are reported as prominently as successes.
