# Closed Lexicon Lab: Auditing Structure, Morphology, and Composition from Definitions

## Abstract

Can useful lexical structure be learned from a small, closed dictionary without a
pretrained language model or externally supplied semantic labels? We study 2,707
self-referential `word = definition` entries through twenty controlled experiments.
Early corruption classifiers appeared successful but exploited scalar shortcuts and
failed on held-out word–definition compatibility. Known-word evaluation established
a high ceiling (definition-swap ROC-AUC 0.933), showing that the base model can learn
compatibility when target rows receive information. Explicit InfoNCE retrieval,
character encoders, family-separated evaluation, counterfactual spelling tests,
definition interventions, and synthetic compositional tasks then isolate where the
remaining signal comes from. Ordered character encoding responds causally to affix
position; permuting definition content collapses retrieval and affix performance;
and controlled models solve two-step and encode much of three-step composition.
Free three-step generation nevertheless falls to 0.070 exact match when trained only
on shorter chains. Length-matched training raises it to 0.833, identifying length
extrapolation—not a missing representation or ordinary teacher-forcing exposure
bias—as the main decoder bottleneck in this setup. Finally, a disk-backed
MinHash/LSH audit is stress-tested at 500,000 synthetic entries with perfect injected
duplicate recall and bounded candidate generation. These findings support a staged
larger-scale study, but do not establish general language understanding or guarantee
scaling to an uncontrolled 500k-entry corpus.

## 1. Research question and scope

The project asks which kinds of structural, morphological, and compositional signal
can be recovered from definitions alone. The primary pipeline uses no pretrained
representations and no external semantic labels. This makes failure modes unusually
visible, but it also narrows the claims: success is evidence about these tasks and
data constructions, not evidence of unrestricted meaning or reasoning.

The lexicon is a directed graph: each headword points to in-vocabulary tokens in its
definition. The observed graph has 2,707 nodes and 12,405 edges and is extremely
connected. Density therefore cannot itself be treated as semantic evidence.

## 2. Methods

Entries are parsed with explicit repair logs for malformed delimiters and joined
records. Experiments use fixed train/validation/test protocols and seeds 0, 1, and 2
unless noted. Reported uncertainty is the across-seed standard deviation. Evaluation
includes ROC-AUC and PR-AUC for corruption detection, MRR and Hits@1 for retrieval,
pairwise counterfactual accuracy, and exact/token accuracy for generation.

The model ladder deliberately starts small. It covers mean and bidirectional-GRU
definition encoders, classifier and cosine heads, graph encoders, InfoNCE retrieval,
character averaging and character CNNs, evidence attention, and small controlled
sequence decoders. Negative examples become progressively stricter: random and
structural corruptions, full-candidate retrieval, word-family separation, moved or
shuffled affixes, wrong definitions, definition permutations, and synthetic
multi-step chains.

All central conclusions rely on a control that can falsify an easier explanation.
Examples include equal or lower parameter counts, family-held-out splits,
counterfactual spellings, content permutation, shuffled chain order, incomplete
chains, wrong base binding, and length-matched decoder training.

## 3. Results

### 3.1 Shortcut discovery and the information bottleneck

The initial corruption task performed well on some corruption levels but remained
near chance on `definition_swap`. A 2×2 ablation of mean versus BiGRU encoders and
BCE versus pairwise objectives did not repair it. A scalar-delta diagnostic remained
highly predictive of preference, revealing that the apparent success was compatible
with shortcut learning.

The decisive control changed whether target words were known during training. With
unseen target rows, definition ROC-AUC was 0.494 ± 0.010; when the dictionary entries
were known, it rose to 0.933 ± 0.002 and pooled ROC-AUC rose from 0.632 to 0.909.
Performance also increased observationally with the number of train-definition
mentions: words with six or more mentions reached definition ROC-AUC 0.578 ± 0.049,
versus 0.459 ± 0.018 for zero mentions. The known-word intervention supports an
information-access explanation; the mention analysis alone is correlational.

Flat incoming context and character fallback did not reliably close the inductive
gap. This ruled out the simplest context aggregation strategy, not contextual
learning in general.

### 3.2 Retrieval and morphology

Many-candidate InfoNCE retrieval was the first stable inductive improvement. The
character-based random-split model reached ROC-AUC 0.671 and full-vocabulary MRR
0.083. Separating morphological families reduced these to 0.630 and 0.053, still
above random but showing that related-family exposure contributed part of the gain.

A character CNN, with no capacity advantage, reached ROC-AUC 0.660 and made order
testable. Correct spellings outscored shuffled forms (pairwise accuracy 0.710), and
held-out affix prototypes strongly preferred canonical affix placement over moved
placement (0.969 pairwise; canonical classification accuracy 1.000). Moved and
shuffled controls remaining above chance show that unordered character content also
contributes. The justified claim is therefore productive, position-sensitive signal
for the tested affixes—not a universal morphological grammar.

### 3.3 Definition content is causal

Compositional reconstruction improved retrieval when supplied the correct component
definition (delta MRR 0.159), while a wrong definition hurt it (0.070 versus a 0.116
base). More sharply, permuting definition assignments drove full MRR from 0.0617 to
0.0174, approximately random, and affix accuracy from 1.000 to 0.332. Because the
word inventory and architecture remain available, this intervention establishes
that definition content—not merely graph topology or spelling—causes a substantial
part of the measured performance.

### 3.4 Controlled multi-step composition and generation

On controlled unseen constructions, two-step retrieval was nearly solved (MRR 0.978,
Hits@1 0.958), while three-step retrieval remained harder (MRR 0.546, Hits@1 0.386).
Free generation showed a much steeper gap: double-chain exact match was 0.847 but
triple-chain exact match only 0.070, despite token accuracy 0.616.

Separate probes showed that triple representations retained chain order (0.835),
completeness (0.853), and base binding (0.988). Scheduled sampling raised free triple
exact match only from 0.070 to 0.092. Training on length-matched triples, however,
raised both teacher-forced and free exact match to 0.833. Thus the strongest diagnosis
supported here is length extrapolation. Ordinary exposure bias is not the principal
cause, and the representation contains information that the short-trained decoder
does not reliably express.

## 4. Data readiness for a larger corpus

A public 500k-entry run should begin with canonicalization, provenance checks,
near-duplicate grouping, strict group-level splitting, and affix power analysis. The
implemented deterministic, SQLite-backed MinHash/LSH pipeline uses unigram and
ordered-bigram shingles followed by exact Jaccard verification. On a synthetic
500,000-entry stress test it recovered all injected duplicate pairs, skipped no
buckets, had a p99 bucket size of 30, generated at most 4,083 candidates for one
record, used roughly 65.5 MB peak process memory, and produced exact 350k/75k/75k
group-safe splits. The large monitored bucket (73,488) demonstrates why disk backing
and candidate controls matter.

This validates engineering feasibility, not the quality of a future corpus. Real
data can contain circular definitions, erroneous links, frequency imbalance,
insufficient contexts, leakage clusters unlike the synthetic distribution, and
affixes without adequate statistical power.

## 5. What the evidence supports

The experiments support five bounded conclusions:

1. Target representations need meaningful train-time information; capacity alone
   does not repair uninformed held-out IDs.
2. Many-candidate contrastive learning avoids some shortcuts that binary objectives
   encourage in this dataset.
3. Ordered spelling and correct affix position contribute causal predictive signal
   for the tested constructions.
4. Correct definition assignment contributes causal signal beyond topology and
   character identity.
5. The tested decoder's three-step failure is primarily a training-length mismatch;
   matching the training horizon repairs most of it.

The work does not establish general language understanding, unrestricted definition
generation, robust arbitrary-depth reasoning, universal affix rules, or automatic
improvement from adding more entries.

## 6. Limitations and threats to validity

The real lexicon is small and its provenance is not yet documented. Several
morphological categories contain few independent test pairs. Synthetic composition
provides controlled causal tests but may be easier and cleaner than natural lexical
chains. Twenty sequential experiments create researcher degrees of freedom even
though individual comparisons use fixed seeds and explicit controls. Most uncertainty
estimates use only three seeds. Hyperparameters are not presented as globally
optimized. Finally, no claim is made about human-like semantics.

## 7. Recommended 500k protocol

Before training, establish redistribution rights and publish dataset fingerprints;
run the full audit; inspect duplicate recall and leakage-cluster tails on real data;
require sufficient examples per affix; and freeze splits and evaluation before model
selection. Retain the strongest baselines: random and family-held-out retrieval,
definition permutation, order/moved-affix counterfactuals, and length-matched versus
length-extrapolation generation. Scale data first with the smallest model that passes
these controls, then vary capacity. Report failures and compute cost alongside means,
per-seed values, and confidence intervals.

## 8. Reproducibility and artifacts

Code, tests, figures, seeded summaries, and commands are described in the
[reproducibility guide](REPRODUCIBILITY.md) and [results index](RESULTS_INDEX.md).
Dataset and artifact terms are documented separately. The long-form README remains
the experimental laboratory record and contains per-experiment protocol details.

## Conclusion

The project progressed from a misleadingly successful classifier to a collection of
interventions that identify information access, contrastive comparison, character
order, definition content, and training horizon as distinct causal factors. That is
enough evidence to justify a carefully audited larger-corpus experiment. It is not a
promise that scale alone will create general understanding—and the controls developed
here are precisely what make that future question answerable.
