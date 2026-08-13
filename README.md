# closed-lexicon-lab

Self-supervised link prediction and definition-corruption detection on a closed,
self-referential lexicon (~2707 words, each defined only in terms of other words in
the same list) — with no pretrained language models, no external embeddings, and no
externally-assigned semantic labels anywhere in the primary pipeline.

## Research question

**Can a neural network learn local/structural coherence within this closed lexicon —
without externally-assigned semantic labels — in a way that demonstrably generalizes
to hidden relations, rather than only reproducing density/degree?**

This is explicitly *not* the question "does the model learn meaning". See
[Scientific integrity / what this does and doesn't show](#what-this-does-and-doesnt-show)
below — none of the claims in this document go further than that scope, on purpose.

## Background: what earlier research on this dataset already established

Prior analysis of this exact `word = definition` dataset found a directed
"definition graph" (`word -> each word in its own definition that is itself an
entry`) with one giant strongly-connected component covering ~97% of nodes, and
showed via two null models (Erdos-Renyi, degree-preserving configuration model) that
this is largely a trivial consequence of graph density, not semantic signal. That
finding is the *starting point* here, not the goal — see
[Graph construction](#graph-construction--sanity-check) for how it's reused (not
re-derived as a headline result) in this codebase.

## Repository layout

```
data/            dataset loader/parser, LexiconSource adapter, text vocabulary
graph/           graph construction, descriptive stats, null models (sanity check)
training/        splits, negative/corruption sampling, metrics, training loops
models/          baselines, learned embeddings, directed GNN, corruption detector
experiments/     exp1_link_prediction/, exp2_corruption_detection/, generalization/
tests/           unit tests (pytest) -- run before trusting any result below
results/         JSON result exports (checked into results/*.json, not raw)
scripts/         CLI entrypoints (build_graph.py, run_exp1.py, run_exp2.py, ...)
PLAN.md          the plan written before implementation, kept as-is
```

## Dataset format and the adapter

`data/raw/knowledge-sample.txt`: one `word = definition` entry per logical line,
plain text. `data/adapter.py` defines `LexiconSource` as the seam — swap in a
different wordlist in the same format by pointing `PlainTextLexiconSource` at a
different path; nothing downstream (graph/training/models) needs to change. A
different *format* (CSV, JSON, ...) needs a new `LexiconSource` subclass, not changes
to existing code.

### Real edge cases found by inspecting the file (not assumed up front)

Before writing the parser, the raw file was inspected directly (see `PLAN.md`).
Two real corruptions were found and are handled explicitly in `data/loader.py`,
logged (never silently fixed), and covered by unit tests in `tests/test_loader.py`:

1. **5 lines** have the word "means" replaced by a bare `=` inside the definition
   text (e.g. `instrument = a tool or = used to perform an action`) — almost
   certainly an upstream generation bug (a `" means "` → `" = "` replace that also
   hit the word "means" itself, not just the field delimiter). Fixed by substituting
   "means" back in wherever a stray `=` appears inside definition text.
2. **1 line** glues two records together with no newline between them
   (`question`'s definition runs directly into `questions = ...`). Fixed using the
   already-known vocabulary (built from the unambiguous lines first) to find the
   correct split point, with a documented duplicate-key policy (first occurrence
   wins) since `questions` also has its own separate, differently-worded entry.

Both fixes are driven by structural signatures in the text, not hardcoded to these
specific words, so an unresolved `=` in a differently-corrupted dataset is logged as
an error and the raw text is kept (no data silently dropped) rather than crashing.

Result: 2707 unique entries, matching the node count from the prior research
described above — see [Graph construction](#graph-construction--sanity-check) for
why the *edge* count differs somewhat from that prior work despite the same node
count.

## Graph construction & sanity check

`graph/build.py`: directed edge `word -> dep` iff `dep` is a token in `word`'s
definition and `dep` is itself a vocabulary entry (`dep != word`, multi-occurrences
collapsed to one edge) — exactly the definition given in the project brief, with no
additional stopword filtering.

Measured on this dataset: **2707 nodes, 12405 edges** (mean out/in-degree 4.58),
giant SCC = 2700 nodes (**99.7%**), 8 SCCs total, 0 isolated nodes.

This is higher than the previously-reported ~11061 edges / ~97% giant SCC on
"the same dataset". The likely reason, checked directly: the top in-degree nodes
here include not just the hub *content* words the prior research listed (`act`,
`state`, `action`, `time`, `parts`, `having`, `multiple`, `place`, `process`, ...)
but also a handful of very generic connector words that happen to be lexicon entries
themselves and are used as filler across huge numbers of definitions —
`something` (in-degree 511), `from` (154), `one` (72), `not` (64), `through` (59),
`toward` (59), `between` (57), `without` (57). Whether such connector words count as
"dependency edges" is exactly the kind of tokenization/scope choice that shifts edge
count without changing the graph's fundamental character. Rather than tune the
graph-building rule to match an old number, the literal definition from the project
brief was kept, and the sanity check was **recomputed fresh on this exact graph**
instead of assumed from the earlier run:

| | giant SCC fraction |
|---|---|
| real graph | 0.9974 |
| Erdos-Renyi (same n, m), 5 trials | 0.9794 ± 0.0026 |
| degree-preserving configuration model, 5 trials | 0.9971 ± 0.0010 |

Same qualitative conclusion as the prior work: giant-SCC size is barely
distinguishable from a random graph with the same density/degree sequence. **This
number is used nowhere below as evidence of learned structure** — it is reused
directly, unmodified, as the "randomized-graph" sanity-check null model in the
generalization tests (`graph/null_models.py`, shared by
`experiments/generalization/randomized_graph.py`).

## Negative sampling — three required difficulty levels + one optional

A non-observed pair is documented throughout the code as *"not written down as this
word's dependency in this dataset"*, never as *"semantically impossible"* — see
`training/negatives.py`'s module docstring. All degree/structural statistics used to
build negatives are computed on the **train graph only**; a val/test edge's
degree-aware or hard-structural negatives are never informed by full-graph structure
that includes the very edges being predicted (`training/negatives.py`,
`NegativeSampler._build_degree_buckets` / `_two_hop_candidates`).

1. **easy** — uniform random non-edge.
2. **degree_aware** — a same-degree-bucket (train-graph degree, 10 buckets) node.
3. **hard_structural** — a node within `u`'s 2-hop train-graph neighborhood (shares
   an intermediate node with a real path from `u`) that isn't the true target.
4. **lexical** *(optional, implemented)* — a node drawn from the definitions of
   `u`'s train-graph neighbors (a second graph hop, still no external labels).

### A measured caveat about Hits@K comparisons across levels

The hard_structural/lexical candidate pools are **much smaller** than easy/degree_aware
ones for most words (2-hop neighborhoods and neighbor-definition vocabularies are
small for typical, non-hub words):

| level | mean candidate pool size (target 49) |
|---|---|
| easy | 49.0 |
| degree_aware | 49.0 |
| hard_structural | 13.4 (median 11; 42% of queries have <10 candidates) |
| lexical | 12.9 (median 11; 41% of queries have <10 candidates) |

Hits@10 on hard_structural/lexical is measured against a much smaller field, so it is
**not directly comparable** to Hits@10 on easy/degree_aware — e.g. the random
baseline's Hits@10 is ~0.20 on easy/degree_aware but ~0.77 on hard_structural/lexical,
purely because a random guess is much more likely to land in the top 10 when there
are only ~11 candidates total. ROC-AUC, PR-AUC, and MRR remain informative across
levels and are the metrics to trust for cross-level comparison; **Hits@10 should only
be compared within a level, against that level's own random-baseline row**, not
across levels. This is reported here rather than hidden because it changes how the
result tables below should be read.

## Experiment 1: edge reconstruction / link prediction

70/15/15 train/val/test split of the 12405 real edges (seeded, deterministic,
persisted to `data/processed/splits/exp1_seed{N}.json`) — chosen to leave a test set
large enough (~1860 edges) for stable ranking metrics while keeping most of the graph
for training. Models: `random`, `degree_popularity`, `directed_common_neighbor`
(directed adaptation: `|successors(u) ∩ predecessors(v)|`, i.e. length-2 directed
paths, since standard common-neighbors is undirected), `embedding_dot_product` (a
learned per-node embedding table with no message passing — 173k params, transductive
only), and `directed_gnn` (hand-rolled directed GraphSAGE-style network, 11.8k
params — see [Why not PyTorch Geometric](#why-not-pytorch-geometric)).

**3 seeds (0, 1, 2), mean ± std, test set, ROC-AUC (pooled = all 4 levels combined):**

| model | easy | degree_aware | hard_structural | lexical | pooled |
|---|---|---|---|---|---|
| random | 0.497±0.004 | 0.499±0.006 | 0.501±0.006 | 0.499±0.005 | 0.499±0.000 |
| degree_popularity | 0.709±0.007 | 0.555±0.003 | 0.554±0.012 | **0.448±0.012** | 0.604±0.006 |
| directed_common_neighbor | 0.567±0.002 | 0.565±0.002 | **0.303±0.005** | **0.288±0.002** | 0.508±0.002 |
| embedding_dot_product | 0.515±0.004 | 0.584±0.002 | 0.633±0.002 | **0.652±0.003** | 0.570±0.001 |
| **directed_gnn** | **0.717±0.016** | 0.564±0.007 | 0.610±0.024 | 0.489±0.023 | **0.621±0.014** |

MRR (same runs): random 0.09–0.28, degree_popularity 0.18–0.34, common_neighbor
0.15–0.17, embedding 0.17–0.46, directed_gnn 0.18–0.36 (full table with PR-AUC and
Hits@{1,5,10} per level in `results/exp1_link_prediction/exp1_aggregate.json`).

**Honest reading of this table, not just the winning numbers:**

- The GNN beats every baseline on `easy` and on the pooled average, and clearly beats
  `directed_common_neighbor` on `hard_structural` (0.610 vs 0.303) — the classic
  common-neighbor heuristic actively *fails* on hard negatives, because those
  negatives were specifically chosen to share neighbors with the true target, which is
  exactly the signal that heuristic relies on.
- The GNN does **not** win everywhere. On `lexical` negatives it is statistically
  indistinguishable from random (0.489), while the much simpler
  `embedding_dot_product` baseline reaches 0.652 there and also beats the GNN on
  `hard_structural` (0.633 vs 0.610). A likely reason: the GNN's node features are
  purely structural (log-degree only, by design — see
  [Node features](#node-features-and-why-theyre-purely-structural)), so it has no way
  to represent the specific local-vocabulary signal that lexical negatives are built
  from, while the embedding table can directly memorize per-node idiosyncrasies. This
  is reported as a real, unforced result, not smoothed into "the GNN wins overall".
- `degree_popularity` scores *below* random on `lexical` (0.448) — a popularity
  shortcut actively hurts once negatives are drawn from a plausible local context
  instead of the whole vocabulary.

## Experiment 2: definition consistency / corruption detection

Word-level 70/15/15 split (independent of Experiment 1's edge split, persisted to
`data/processed/splits/exp2_seed{N}.json`). `CorruptionGenerator`
(`training/corruption.py`) reuses `NegativeSampler`'s degree-aware and
hard-structural logic for corruption levels 5 and 3 respectively, so "hard" means the
same thing in both experiments. Hard/degree corruption candidates for a val/test
word are computed on the **subgraph induced by train words only**
(`training/splits.induced_subgraph_edges`), so a held-out word's own connectivity
never informs which corruption candidates are considered plausible for it.

Model: `CorruptionDetector` (90.7k params) — word and definition tokens share one
embedding table trained from scratch (no pretrained vectors, see `data/text_vocab.py`);
the definition encoder is a **mean-pool**, not a recurrent/attention encoder, on
purpose (~2700 positive training examples total is a real overfitting risk for a
higher-capacity sequence encoder, and the corruption levels being detected are about
*which* tokens appear, not their order).

**3 seeds, mean ± std, test set (407 words), ROC-AUC:**

| corruption level | ROC-AUC | PR-AUC |
|---|---|---|
| single_swap (1 token replaced) | 0.587 ± 0.007 | 0.579 |
| multi_swap (all dependency tokens replaced) | **0.893 ± 0.012** | 0.911 |
| neighbor_swap (topologically-close replacement) | 0.562 ± 0.007 | 0.554 |
| definition_swap (whole definition borrowed from elsewhere) | **0.434 ± 0.009** | 0.470 |
| structural_hard (degree-matched replacement) | 0.564 ± 0.005 | 0.555 |
| pooled (all levels) | 0.608 ± 0.002 | 0.581 |

**Honest reading — including the one result that doesn't fit the story:**

- `multi_swap` is detected well (0.89): replacing *all* dependency tokens leaves a
  strong signal for a mean-pooled representation to pick up.
- `single_swap`, `neighbor_swap`, `structural_hard` are all modest (0.56–0.58) —
  consistent, above-chance, but far from strong. A single token swap is diluted by
  averaging over the rest of the (typically 8–12 token) definition.
- `definition_swap` scores **0.434 — below chance, consistently across all 3 seeds**
  (std 0.009, not noise). This was not expected: swapping in a *completely unrelated*
  real definition should intuitively be the easiest corruption to catch. It is
  reported here as-is rather than tuned away. A plausible (not confirmed) explanation:
  under mean-pooling, a real definition borrowed from elsewhere still averages to a
  "typical definition-shaped" vector, and the classifier may have partly learned "does
  this look like a generic/average definition" rather than "does this belong to word
  W specifically" — borrowed real definitions can look *more* generic than the
  target word's own (possibly distinctive) real definition, inverting the intended
  signal. This is flagged as an open question, not resolved.

### Follow-up diagnosis of `definition_swap`

A read-only follow-up replays the exact saved test corruptions and uses the existing
checkpoints without retraining (`scripts/run_definition_swap_diagnosis.py`). The
recomputed neural ROC-AUC matches every saved seed result exactly. Its main finding is
that the mean-pooling/genericity hypothesis is **partially supported**, but is not a
complete explanation:

| seed | detector ROC-AUC | scalar-only baseline ROC-AUC | correct-pair score delta > 0 |
|---|---:|---:|---:|
| 0 | 0.428 | 0.569 | 41.3% |
| 1 | 0.426 | 0.456 | 41.5% |
| 2 | 0.446 | 0.540 | 43.7% |

Across all seeds, `score(own) - score(borrowed)` is very strongly negatively related
to the borrowed-minus-own mean-vector norm (Pearson `r = -0.848, -0.933, -0.844`)
and positively related to borrowed-minus-own cosine distance from the train-definition
centroid (`r = 0.463, 0.626, 0.443`; all `p < 1e-20`). In other words, a borrowed
definition that mean-pools to a higher-norm, more centroid-typical vector is especially
likely to be preferred by the detector. Length and mean token frequency show little
consistent relationship, while median token frequency has a smaller consistent
effect.

The scalar control does **not** consistently reproduce the detector's inversion: it
is above chance for seeds 0 and 2 but below chance for seed 1. Therefore genericity
and pooled-vector geometry explain a substantial, stable part of the behavior, but
the selected scalar statistics alone do not explain the entire anomaly; the learned
word/definition interaction still contributes something not captured by this control.
The before/after-pooling export uses the 11 target words shared by all three test
splits (the full cross-seed intersection, rather than cherry-picking 20 unavailable
shared examples). Full per-seed distributions, Pearson/Spearman tests, token-level
details, and baseline coefficients are in the exports for
[seed 0](results/exp2_corruption_detection/diagnostics/definition_swap_seed0.json),
[seed 1](results/exp2_corruption_detection/diagnostics/definition_swap_seed1.json),
[seed 2](results/exp2_corruption_detection/diagnostics/definition_swap_seed2.json),
and the compact [per-seed summary](results/exp2_corruption_detection/diagnostics/definition_swap_summary.json).

#### Paired-delta control

The original scalar baseline classifies definitions one at a time. A follow-up asks
the more direct question: can the six *borrowed-minus-own* scalar deltas reproduce
which member of each pair the frozen detector prefers? A default, untuned logistic
regression is fit per seed on train pairs. For ROC-AUC, every pair is represented in
both orientations (`delta` and `-delta`); otherwise ground truth would always be
“own” and contain only one class.

| seed | vs. detector ROC-AUC | vs. detector accuracy | vs. ground-truth ROC-AUC | vs. ground-truth accuracy |
|---|---:|---:|---:|---:|
| 0 | 0.986 | 0.931 | 0.388 | 0.413 |
| 1 | 0.999 | 0.990 | 0.393 | 0.415 |
| 2 | 0.994 | 0.956 | 0.417 | 0.432 |

This resolves the apparent conflict: absolute scalar features do not reliably label
an individual definition, but their *relative geometry within a swapped pair* almost
fully reproduces the detector's preference—and reproduces its error, not coherence.
The dominant standardized coefficient is pooled-vector norm (`-7.69`, `-11.63`,
`-8.72` for borrowed-minus-own), followed by positive cosine-distance coefficients
(`3.17`, `3.09`, `4.26`). Their signs match the earlier pairwise correlations:
higher borrowed norm pushes the model toward the borrowed definition, while a
borrowed vector farther from the train centroid pushes it back toward the real one.
All paired metrics and six coefficients are included in the same per-seed diagnostic
exports linked above.

#### Inference-only norm-normalization rescore

As a causal probe, the existing checkpoints were evaluated again after L2-normalizing
the mean-pooled definition vector immediately before the frozen classifier head. No
weights, splits, or corruption examples changed; replayed unnormalized metrics were
verified against all five saved per-seed results before rescoring.

| level | seed 0 ROC-AUC | seed 1 ROC-AUC | seed 2 ROC-AUC |
|---|---:|---:|---:|
| single_swap | 0.594 → 0.583 | 0.589 → 0.547 | 0.578 → 0.549 |
| multi_swap | 0.897 → 0.892 | 0.904 → 0.836 | 0.877 → 0.863 |
| neighbor_swap | 0.554 → 0.550 | 0.570 → 0.528 | 0.562 → 0.532 |
| definition_swap | **0.428 → 0.437** | **0.426 → 0.441** | **0.446 → 0.447** |
| structural_hard | 0.570 → 0.564 | 0.558 → 0.523 | 0.565 → 0.538 |

`definition_swap` improves only partially (`+0.001` to `+0.015`) and remains below
chance for every seed. Meanwhile all four other levels decline, with the largest
drop on seed 1's `multi_swap` (`-0.068`). The normalized paired-delta control's norm
coefficient falls from `-7.69/-11.63/-8.72` to `-0.056/-0.075/-0.017`, confirming
that the intervention removes the intended signal, but scalar deltas still reproduce
the normalized detector's preference with ROC-AUC `0.828/0.991/0.891`. Directional
geometry—particularly centroid distance—therefore survives normalization.

Under the stated decision rule, fixed blanket normalization is **not** a clean cheap
fix: norm is a real contributor but not the whole mechanism, and norm was useful for
the other corruption levels. The evidence supports testing a larger encoder or
training-objective change next, rather than baking unconditional L2 normalization
into a retrained model without further study. PR-AUC changes and the normalized
paired-control coefficients are included in the same per-seed exports.

#### Encoder/objective 2×2 ablation

The next experiment separates encoder choice from training objective. A0 is the
existing 32-dimensional mean-pool; A1 is a single-layer bidirectional GRU with 16
hidden units per direction, using its concatenated final states (32 dimensions).
B0 is the existing independent BCE objective; B1 is the untuned logistic pairwise
loss `softplus(-(score_own - score_corrupted))`. A0×B0 reuses the existing runs;
the other three cells were trained from scratch on the same saved splits, corruption
streams, hyperparameters, and seeds. No pretrained representation or test-driven
tuning was introduced.

Primary result below is `ROC-AUC mean±std / PR-AUC mean±std` over seeds 0/1/2:

| cell | single | multi | neighbor | definition | structural | pooled |
|---|---|---|---|---|---|---|
| A0×B0 mean+BCE | 0.587±0.007 / 0.579±0.012 | **0.893±0.012 / 0.911±0.004** | **0.562±0.007 / 0.554±0.014** | 0.434±0.009 / 0.470±0.011 | 0.564±0.005 / 0.555±0.001 | **0.608±0.002 / 0.581±0.007** |
| A0×B1 mean+pairwise | 0.581±0.008 / 0.574±0.009 | 0.884±0.007 / 0.907±0.003 | 0.556±0.010 / 0.554±0.012 | **0.439±0.020 / 0.468±0.015** | 0.557±0.004 / 0.551±0.003 | 0.603±0.003 / 0.579±0.006 |
| A1×B0 BiGRU+BCE | 0.580±0.000 / 0.572±0.003 | 0.869±0.006 / 0.887±0.006 | 0.559±0.010 / 0.554±0.013 | 0.435±0.023 / **0.475±0.019** | **0.565±0.004 / 0.554±0.001** | 0.601±0.006 / 0.579±0.009 |
| A1×B1 BiGRU+pairwise | 0.580±0.007 / 0.577±0.005 | 0.868±0.011 / 0.894±0.006 | 0.557±0.010 / 0.554±0.009 | 0.427±0.004 / 0.468±0.008 | 0.560±0.004 / 0.553±0.001 | 0.599±0.004 / 0.578±0.006 |

Per-seed values (`ROC-AUC / PR-AUC`) show that no aggregate hides a consistently
successful seed:

| cell/seed | single | multi | neighbor | definition | structural | pooled |
|---|---|---|---|---|---|---|
| A0×B0 / 0 | 0.594/0.582 | 0.897/0.914 | 0.554/0.540 | 0.428/0.454 | 0.570/0.556 | 0.609/0.574 |
| A0×B0 / 1 | 0.589/0.592 | 0.904/0.915 | 0.570/0.572 | 0.426/0.477 | 0.558/0.554 | 0.609/0.591 |
| A0×B0 / 2 | 0.578/0.563 | 0.877/0.905 | 0.562/0.549 | 0.446/0.478 | 0.565/0.555 | 0.606/0.579 |
| A0×B1 / 0 | 0.592/0.585 | 0.889/0.908 | 0.542/0.540 | 0.411/0.448 | 0.562/0.554 | 0.599/0.571 |
| A0×B1 / 1 | 0.576/0.573 | 0.889/0.910 | 0.564/0.569 | 0.452/0.481 | 0.553/0.547 | 0.607/0.586 |
| A0×B1 / 2 | 0.575/0.564 | 0.874/0.904 | 0.561/0.552 | 0.454/0.476 | 0.557/0.553 | 0.604/0.579 |
| A1×B0 / 0 | 0.581/0.573 | 0.860/0.880 | 0.546/0.537 | 0.425/0.458 | 0.560/0.552 | 0.594/0.569 |
| A1×B0 / 1 | 0.580/0.568 | 0.876/0.893 | 0.562/0.568 | 0.466/0.501 | 0.565/0.555 | 0.610/0.590 |
| A1×B0 / 2 | 0.580/0.575 | 0.870/0.889 | 0.570/0.556 | 0.413/0.465 | 0.569/0.555 | 0.600/0.577 |
| A1×B1 / 0 | 0.586/0.580 | 0.870/0.898 | 0.544/0.543 | 0.428/0.460 | 0.555/0.552 | 0.597/0.572 |
| A1×B1 / 1 | 0.584/0.581 | 0.881/0.900 | 0.562/0.566 | 0.432/0.480 | 0.561/0.553 | 0.604/0.586 |
| A1×B1 / 2 | 0.571/0.570 | 0.853/0.886 | 0.566/0.554 | 0.422/0.466 | 0.565/0.553 | 0.595/0.575 |

The shortcut diagnostic also remains high:

| cell | seed 0 | seed 1 | seed 2 | mean±std |
|---|---:|---:|---:|---:|
| A0×B0 | 0.986 | 0.999 | 0.994 | 0.993±0.006 |
| A0×B1 | 0.998 | 0.999 | 0.997 | 0.998±0.001 |
| A1×B0 | 0.941 | 0.995 | 0.746 | 0.894±0.107 |
| A1×B1 | 1.000 | 0.998 | 0.996 | 0.998±0.002 |

Neither factor fixes the anomaly. Pairwise training alone changes mean
`definition_swap` ROC-AUC by only `+0.005` while slightly lowering every other
aggregate and making scalar deltas even more predictive of model preference. The
BiGRU alone changes it by `+0.001`, lowers `multi_swap` and pooled performance, and
reduces shortcut predictability inconsistently (only seed 2 falls substantially).
Their interaction is negative: A1×B1 reaches `0.427`, below the control, while its
shortcut AUC returns to `0.998`. Parameter count rises only from 90,689 to 95,489,
so this is a deliberately small encoder comparison rather than a capacity contest.

The documented outcome is therefore that neither order preservation, the pairwise
objective, nor their combination gets `definition_swap` meaningfully above chance
while preserving the other levels. The shortcut appears more deeply tied to this
dataset/task construction than either isolated design choice resolves. Per-seed
training histories, metadata, parameter counts, full metrics, and paired-control
coefficients are exported under
[the encoder-ablation results directory](results/exp2_corruption_detection/encoder_ablation/aggregate.json).

![Visual summary of the encoder/objective ablation](results/exp2_corruption_detection/encoder_ablation/ablation_summary.png)

The left panel shows performance per corruption type (the dashed line is chance),
the middle panel isolates the unusually large `definition_swap` deficit, and the
right panel shows how strongly simple scalar deltas still predict the detector's
preference. Training curves can be generated with
`python scripts/plot_encoder_ablation.py`. Existing result files retained only the
last five epochs. They are therefore shown as four separate model panels, aligned
from four epochs before stopping to the stopping epoch (`0`); future runs export and
show the complete history.

![Training and validation curves (tail view for the existing runs)](results/exp2_corruption_detection/encoder_ablation/training_curves.png)

## Generalization tests

All results below use `directed_gnn` (Experiment 1's architecture and, where noted,
its trained checkpoint), 3 seeds, mean ± std unless stated otherwise.

- **Held-out edges (standard test split)**: see Experiment 1's table above — GNN
  pooled ROC-AUC 0.621 ± 0.014.
- **Hard-negative-only evaluation**: already broken out above per level
  (`hard_structural` 0.610 ± 0.024, `lexical` 0.489 ± 0.023) — not hidden behind the
  pooled number.
- **Held-out nodes (inductive split)** — 270 nodes (10%) held out entirely from
  training loss; each keeps 50% of its real edges visible as message-passing
  *context* (never used for loss), the other 50% (~1140 "probe" edges/seed) scored
  only after training, using the same frozen aggregation weights
  (`experiments/generalization/inductive.py`):

  | level | probe ROC-AUC |
  |---|---|
  | easy | 0.640 ± 0.023 |
  | degree_aware | 0.553 ± 0.021 |
  | hard_structural | 0.577 ± 0.017 |
  | lexical | 0.479 ± 0.020 |
  | pooled | 0.579 ± 0.020 |

  Genuine but limited generalization to nodes never seen during training: pooled
  0.579 vs. 0.621 transductive — a real drop, not a collapse to chance. This only
  works because node features are purely structural (see below); a plain per-node
  embedding table (like the `embedding_dot_product` baseline) has no defined behavior
  at all for a node it never trained a row for.

- **Degree-bucket evaluation** (4 train-degree quartiles of the edge's source word,
  Experiment 1's test edges, Experiment 1's trained checkpoint,
  `experiments/generalization/degree_bucket.py`):

  | degree bucket (low → high) | pooled ROC-AUC |
  |---|---|
  | bucket_0 (lowest) | 0.614 ± 0.012 |
  | bucket_1 | 0.642 ± 0.013 |
  | bucket_2 | 0.649 ± 0.018 |
  | bucket_3 (highest) | 0.689 ± 0.014 |

  A real, monotonic gap: the model is measurably better at reconstructing edges for
  **popular** words than for the long tail of low-degree words. Aggregate numbers
  above over-represent how well this generalizes to rare words.

- **Shuffled-label / randomized-graph sanity check** — same architecture, same
  training procedure, same split methodology, applied to a fresh
  degree-preserving-configuration-model reshuffling of the real graph each trial (3
  trials/seed, 9 total, reusing `graph/null_models.py`,
  `experiments/generalization/randomized_graph.py`):

  | | pooled ROC-AUC |
  |---|---|
  | real graph | 0.621 ± 0.014 |
  | randomized graph (9 trials) | 0.530 ± 0.021 |

  Performance drops substantially (though not all the way to 0.5) on the randomized
  graph, supporting that the model is picking up on graph structure specific to this
  lexicon's actual definitions, not merely degree/density patterns that a
  degree-preserving shuffle would preserve. The residual ~0.53 (rather than exactly
  0.5) is consistent with the model still exploiting *some* degree signal even on
  the shuffled graph, since degree is literally its only input feature.

## Node features and why they're purely structural

`models/gnn.py`'s `DirectedGraphSAGELinkPredictor` takes `[log1p(out_degree),
log1p(in_degree)]` as its only per-node input — no learnable per-node ID embedding
table. This is a deliberate trade-off, not an oversight: a shared, node-agnostic
input feature is what makes the *same* architecture usable, unmodified, for the
inductive generalization test above (a held-out node has no ID-embedding row to fall
back on, but does have degree computed from whatever context edges are visible). The
`embedding_dot_product` baseline is where a per-node lookup table is deliberately
tested instead, precisely to make this trade-off visible in the results rather than
asserted.

## Why not PyTorch Geometric

The graph is tiny (2707 nodes, ~12.4k edges). A directed mean-aggregation layer is
~30 lines of `torch.index_add`-based scatter-mean and is easy to audit end-to-end
(`models/gnn.py`); pulling in PyG adds a large dependency with its own build/version
surface for no architectural benefit at this scale. PyG would earn its place for a
much larger graph or an architecture that needs its optimized sparse/attention
kernels — neither applies here. In- and out-neighborhoods are aggregated separately
(never symmetrized into an undirected graph), and the final scorer applies distinct
learned projections to a node's "source role" vs. "target role", so
`score(u, v) != score(v, u)` in general.

## What this does and doesn't show

This project measures **reconstruction of held-out relations in one specific closed
lexicon**, **detection of synthetic structural corruption**, and **generalization
beyond directly observed edges/definitions** — under multiple difficulty levels, with
null-model and randomized-graph controls. It does not measure, and this document
never claims, that any model "understands" or "learns the meaning of" these words.
Every result above is reported per negative-difficulty / corruption level and per
generalization test **separately**, including the ones that look bad
(`directed_common_neighbor` on hard negatives, `directed_gnn` on lexical negatives,
`definition_swap` below chance, the real-vs-randomized-graph gap not reaching all the
way to chance) — a model or metric that only looks good in a pooled average is called
out as such above, not hidden behind it.

Scope restrictions honored throughout: no pretrained language models, no external
embeddings (GloVe/word2vec/BERT/sentence-transformers/API embeddings), no
externally-assigned semantic labels of any kind. All embeddings (node, token, word)
are trained from scratch on this dataset alone.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate   # or use --without-pip + get-pip.py
                                                       # bootstrap if ensurepip is unavailable
pip install -e ".[dev]"

pytest tests/ -v                       # 53 tests, ~1s

python scripts/build_graph.py          # graph stats + null-model sanity check -> results/graph_stats.json
python scripts/run_exp1.py             # -> results/exp1_link_prediction/
python scripts/run_exp2.py             # -> results/exp2_corruption_detection/
python scripts/run_exp2_encoder_ablation.py  # reuses exp2 control; trains the 3 new ablation cells
python scripts/plot_encoder_ablation.py      # -> ablation summary + training-curve PNGs
python scripts/run_generalization.py   # requires run_exp1.py to have run first (reuses its checkpoints/splits)
# or: python scripts/run_all.py
```

Each script accepts `--seeds 0 1 2 ...` to override the config's seed list. All
configs are YAML under `experiments/*/config.yaml` — no hyperparameters are hardcoded
in the training code. Every run writes seeded, deterministic split artifacts
(`data/processed/splits/`), model checkpoints (`results/checkpoints/`), and a JSON
result file stamped with seed, config, git commit hash, and timestamp
(`training/utils.run_metadata`). GPU is used automatically via
`torch.cuda.is_available()`; the environment this was built in only had a CPU-only
PyTorch wheel available (network constraints — see commit history), so all reported
numbers above are CPU runs; nothing in the code path is GPU-specific.

Training, validation, and test corruption/negative samplers use separate deterministic
random streams. Every Experiment 1 model is evaluated against the same sampled
candidate pairs; test candidates therefore do not depend on model order, early-stopping
epoch, or how many random samples a preceding training run consumed.

Two hyperparameter choices were tuned by measurement, not guessed, and are documented
inline in the relevant `config.yaml`: the embedding baseline's learning rate/patience
(the default `lr=0.01, patience=20` left it stuck at chance under full-batch
gradient descent — sparse per-node rows only get gradient when their node appears in
a batch, so it converges much slower than the GNN's shared weights) and the GNN's/
corruption model's patience (too-short patience was measured to trip early stopping
before validation performance plateaus).
