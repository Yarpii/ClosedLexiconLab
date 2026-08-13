# Model card

## Overview

Closed Lexicon Lab is an experimental suite, not one production model. It contains
small from-scratch encoders and decoders for corruption classification, retrieval,
morphological counterfactuals, and controlled composition. Architectures include
mean/BiGRU text encoders, graph layers, character averaging/CNN encoders, attention,
InfoNCE heads, and controlled sequence decoders.

## Intended use

Use these models to reproduce or extend the documented scientific controls. They are
not suitable for user-facing dictionary definitions, safety-critical decisions,
translation, factual lookup, or claims about human language competence.

## Evaluation

Metrics include ROC-AUC, PR-AUC, MRR, Hits@1, counterfactual pairwise accuracy, exact
match, and token accuracy. The most important evaluations alter one suspected source
of signal: known versus unseen targets, family-held-out splits, moved/shuffled
affixes, definition permutations, wrong evidence, incomplete/reordered chains, and
training-length interventions.

## Limitations

Results use a small lexicon, usually three seeds, narrow synthetic tasks, and compact
models. Some variants memorize known lexicon entries by design. High performance in
that closed protocol is not inductive generalization. No model is claimed to possess
general semantics, unrestricted reasoning, or reliable free-form generation.

## Artifacts

Checkpoints are excluded from version control. Result summaries and configurations
under `results/` support comparison; reproduce a checkpoint using the matching run
script and seed.
