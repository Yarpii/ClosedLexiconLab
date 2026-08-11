# Closed Lexicon Lab

**Self-supervised learning from a self-referential lexicon**

Closed Lexicon Lab is an experimental deep-learning and graph-learning project that investigates whether useful predictive structure can emerge from a dictionary-like dataset without externally supplied semantic labels.

The project starts from a simple constraint:

> Words are defined primarily using other words from the same vocabulary.

Instead of importing pretrained embeddings, language models, human similarity scores, or manually created yes/no labels, the system attempts to learn directly from the internal structure of the lexicon itself.

The central research question is:

> **Can a neural network learn binary semantic consistency from a self-referential lexicon without externally supplied semantic labels?**

This repository treats that as an empirical question rather than an assumption.

---

## Why this project exists

A dictionary is not just a collection of isolated definitions.

It can also be represented as a directed graph:

```text
word
 ├── definition word
 ├── definition word
 └── definition word
```

For example:

```text
accurate
    ↓
correct
    ↓
conforming
    ↓
standard
```

Every definition creates relationships between concepts.

If most of the words used inside those definitions are themselves present in the same vocabulary, the result becomes a largely self-referential network.

That raises an interesting question:

**How much learnable structure exists inside such a closed lexical system by itself?**

Closed Lexicon Lab explores that question using graph analysis, self-supervised learning, controlled corruption, link prediction, and binary consistency classification.

---

# Core Principle

The primary experiments use no manually created semantic labels.

Instead, the lexicon creates its own training signal.

Observed relations become positive examples:

```text
act → action
1
```

Artificially corrupted or non-observed relations become training negatives:

```text
act → unrelated_target
0
```

The network therefore learns a binary distinction:

```text
1 = structurally consistent with the observed lexicon
0 = generated corruption / non-observed relation
```

These labels should **not** be interpreted as absolute truth and falsehood.

A missing dictionary edge does not necessarily mean that two concepts are semantically unrelated.

The binary task is instead used as a self-supervised mechanism for learning and testing structural consistency.

---

# No pretrained semantic knowledge

The primary experiments intentionally exclude external semantic knowledge.

They do not use:

* pretrained language models
* BERT
* sentence transformers
* OpenAI embeddings
* pretrained word vectors
* external semantic similarity datasets
* manually assigned semantic labels
* LLM-generated correctness labels

The goal is to determine what can be learned from the lexicon itself.

Optional later experiments may introduce textual neural encoders, but those models must be trained from scratch on the local dataset if they are intended to remain part of the closed-lexicon experiment.

---

# Dataset

The initial dataset contains approximately:

```text
~2,700 words
~11,000 directed definition relationships
```

Each word has a definition composed primarily of other words contained within the same vocabulary.

The dataset is converted into a directed lexical graph:

```text
G = (V, E)

V = vocabulary words
E = word → definition-word relationships
```

The dataset loader is intentionally kept separate from the rest of the system so that additional lexicons can later be tested using the same experimental framework.

---

# Earlier observation: the giant closed ring

An early graph analysis revealed that approximately 97% of the vocabulary belonged to one giant strongly connected component.

At first glance this appeared to suggest an unusually strong circular lexical structure.

However, null-model experiments showed that this result was largely explained by graph density.

Observed values were approximately:

| Graph                              | Giant SCC |
| ---------------------------------- | --------: |
| Real lexical graph                 |    ~97.0% |
| Random graph with similar density  |    ~96.6% |
| Degree-preserving randomized graph |    ~97.5% |

With an average directed degree of approximately 4.1, a giant strongly connected component is expected from random graph theory.

This was an important negative result.

The project therefore does **not** use giant-SCC size as evidence of semantic organization.

Instead, the focus shifted toward a harder question:

> Can local predictive structure be learned beyond what graph density, degree distribution, memorization, or trivial negative sampling can explain?

That question forms the basis of the current experiments.

---

# Experiment 1 — Lexical Link Prediction

The primary experiment treats definition relations as a link-prediction problem.

Given:

```text
word A
word B
```

the model estimates:

```text
P(A → B)
```

A subset of genuine lexical edges is hidden before training.

For example:

```text
trust → confidence
```

may be removed from the training graph entirely.

The model must then determine whether that hidden relationship is plausible based on the remaining structure.

The important part is that evaluation is performed on relationships the model did not observe during training.

---

## Edge splitting

Edges are divided into deterministic:

```text
train
validation
test
```

sets.

Held-out validation and test edges are removed from the graph representation available during training wherever required to prevent information leakage.

The exact split is stored so experiments can be reproduced.

---

# Negative Sampling

Random negative examples alone are too easy.

For example:

```text
process → pineapple
```

may allow a network to achieve impressive-looking accuracy without learning meaningful structure.

Closed Lexicon Lab therefore uses several levels of negative difficulty.

## Easy negatives

Randomly selected non-observed edges.

```text
process → unrelated_word
```

These provide a basic sanity check but are not considered sufficient evidence of learning.

## Degree-aware negatives

The corrupted target is replaced with a node having similar graph frequency or degree.

This prevents the model from solving the task primarily through node popularity.

## Structural hard negatives

Targets are selected from graph-topologically plausible alternatives.

They may:

* share neighbors
* occupy similar graph regions
* have comparable degrees
* occur at short graph distance
* have similar structural roles

These negatives are intentionally difficult.

## Local lexical hard negatives

Where possible, difficult corruptions may also be generated using only information contained inside the dataset itself.

No external semantic model is used to select them.

---

# Experiment 2 — Definition Consistency

The second experiment evaluates entire definitions.

Input:

```text
(word, definition)
```

Output:

```text
P(definition is structurally consistent with word)
```

Positive examples are real definitions.

Negative examples are generated automatically.

Possible corruptions include:

* replacing one dependency
* replacing several dependencies
* swapping graph-neighbor words
* replacing high-frequency definition concepts
* combining parts of definitions from different words
* replacing a dependency with a structurally plausible alternative
* exchanging definitions between related nodes

The goal is not merely to distinguish real text from random noise.

Results are therefore reported separately for each corruption difficulty.

---

# The 1 / 0 Learning Idea

The project deliberately reduces the training signal to a minimal binary distinction.

```text
1
```

means:

> This relationship was observed as internally consistent with the lexicon.

```text
0
```

means:

> This example was generated by controlled corruption or negative sampling.

The interesting question is whether repeated exposure to these binary structural decisions is sufficient for a neural network to build representations that generalize to previously unseen lexical relationships.

The system is therefore not given an explicit theory of meaning.

It is only given repeated internal distinctions between observed structure and controlled violations of that structure.

---

# Models

The project intentionally begins with small models.

The dataset is small enough that large neural architectures would create severe overfitting risk and make interpretation harder.

Planned model progression:

```text
random baseline
        ↓
degree/popularity baseline
        ↓
graph heuristics
        ↓
learned node embeddings
        ↓
small MLP edge scorer
        ↓
graph neural network
        ↓
optional text + graph model
```

Candidate graph architectures include:

* GraphSAGE
* GCN
* GAT
* custom directed message passing

The exact architecture is less important than proving that it improves over simpler baselines.

---

# Baselines

A neural network is only interesting if it beats simpler explanations.

Closed Lexicon Lab therefore compares learned models against:

* random prediction
* node degree
* target popularity
* graph distance
* common-neighbor-style heuristics
* simple node embeddings
* dot-product scoring
* randomized graph controls
* degree-preserving null models

If a neural model cannot outperform these baselines, that result is reported directly.

---

# Evaluation

Accuracy alone is not sufficient.

The project evaluates both binary classification and ranking performance.

Metrics may include:

```text
ROC-AUC
PR-AUC
MRR
Hits@1
Hits@5
Hits@10
Precision@K
Recall@K
```

Results are also separated by negative difficulty.

For example:

```text
Easy negatives
Degree-aware negatives
Structural hard negatives
```

A model that scores 99% against random negatives but fails against hard negatives is not considered successful.

---

# Generalization Tests

A major goal is distinguishing learning from memorization.

Experiments therefore include tests such as:

## Held-out edges

Real relations are completely removed from training and later reconstructed.

## Hard-negative-only evaluation

Models are evaluated without easy random negatives.

## Degree buckets

Performance is measured separately for:

```text
low-degree words
medium-degree words
high-degree words
```

This helps expose models that simply memorize hubs.

## Inductive evaluation

Where dataset size allows, selected nodes or relation groups may be excluded from training.

The model is then tested on structures it has not directly observed.

## Randomized graph controls

Training can be repeated on randomized or degree-preserving shuffled graphs.

If performance survives structural randomization, the model may be exploiting artifacts rather than lexical organization.

## Label sanity checks

Shuffled-label experiments should cause predictive performance to collapse toward chance.

If they do not, leakage or an implementation problem may exist.

---

# Scientific Constraints

The project follows several rules intended to prevent accidental overclaiming.

### No hidden external knowledge

Primary models must not import pretrained semantic representations.

### No train/test leakage

Held-out relations must remain genuinely unseen.

### No success through trivial negatives

Hard negatives are part of the main evaluation.

### No cherry-picked seeds

Important experiments are repeated over multiple random seeds.

Results are reported as:

```text
mean ± standard deviation
```

### No hidden failures

Negative results remain results.

If the system fails to generalize, that is reported rather than disguised through easier evaluation.

---

# What this project does NOT claim

Closed Lexicon Lab does not claim to prove:

* machine understanding
* consciousness
* grounded semantics
* human-like language acquisition
* philosophical truth or falsity
* that graph connectivity itself creates meaning

A successful experiment would support a narrower claim:

> A model can learn predictive regularities from the internal structure of a self-referential lexicon and use them to reconstruct or discriminate lexical relationships that were not directly observed during training.

That is the claim the experiments are designed to test.

---

# Reproducibility

Experiments should be reproducible by default.

The project aims to provide:

* fixed random seeds
* deterministic dataset splits
* stored split manifests
* configuration files
* experiment metadata
* model checkpoints
* CPU execution
* optional automatic GPU acceleration
* JSON result exports
* CSV summaries
* parameter counts
* training curves
* early stopping
* explicit logging
* multiple-seed evaluation

The initial dataset is intentionally small enough that core experiments should remain practical on ordinary hardware.

---

# Planned Repository Structure

```text
closed-lexicon-lab/
├── data/
│   ├── raw/
│   └── processed/
│
├── graph/
│   ├── build_graph.py
│   ├── statistics.py
│   ├── scc.py
│   └── null_models.py
│
├── training/
│   ├── splits.py
│   ├── positives.py
│   ├── negatives.py
│   └── hard_negatives.py
│
├── models/
│   ├── baselines.py
│   ├── embeddings.py
│   ├── edge_mlp.py
│   └── graph_model.py
│
├── experiments/
│   ├── edge_reconstruction.py
│   ├── definition_consistency.py
│   ├── null_model.py
│   └── inductive_generalization.py
│
├── evaluation/
│   ├── metrics.py
│   └── ranking.py
│
├── results/
│
├── scripts/
│
├── tests/
│
├── configs/
│
└── README.md
```

The exact structure may evolve during implementation.

---

# Example

Suppose the real lexicon contains:

```text
accurate → correct
```

During training this edge may be hidden.

The model receives the remaining graph and later ranks possible targets:

```text
accurate → correct       0.91
accurate → exact         0.78
accurate → state         0.21
accurate → furniture     0.03
```

If `correct` was genuinely held out and the model ranks it highly, the system has reconstructed an unseen lexical relation from surrounding structure.

That is considerably more interesting than simply memorizing existing dictionary edges.

---

# Research Questions

Closed Lexicon Lab currently focuses on several questions:

1. Can hidden definition relationships be reconstructed from the rest of the lexical graph?

2. Does a neural graph model outperform graph heuristics and simple embeddings?

3. How much performance disappears when random negatives are replaced by hard structural negatives?

4. Do useful representations emerge despite the lexicon being highly self-referential?

5. How much apparent performance can be explained purely by node degree or graph density?

6. Does degree-preserving graph randomization destroy predictive performance?

7. Can binary structural supervision produce useful internal representations without external semantic labels?

8. Which lexical relations are easiest and hardest to reconstruct?

9. Do low-frequency words benefit from information propagated through highly connected lexical concepts?

10. What structural information, if any, remains predictive after trivial graph statistics are controlled for?

---

# Status

This project is experimental.

The original embedding experiment showed that simple word-context training on a small single-definition dataset was insufficient for reliable semantic similarity.

Subsequent graph analysis revealed a giant strongly connected component, but null-model testing demonstrated that this was largely expected from graph density.

Those negative results directly motivated the current design.

Instead of asking whether the lexicon merely looks highly connected, Closed Lexicon Lab now asks whether its specific relationships contain enough information to support **out-of-sample prediction**.

That experiment is the real test.

---

# Philosophy

The purpose of this repository is not to make the dataset appear more intelligent than it is.

The purpose is to keep removing simpler explanations.

If a result can be explained by:

```text
density
degree
memorization
data leakage
easy negatives
random chance
```

then that explanation should win.

Only whatever remains after those controls becomes interesting.

---

## License

License to be determined.

---

## Experimental Disclaimer

This repository contains exploratory research software.

Results should be interpreted as properties of the tested dataset, graph construction, sampling strategy, and model configuration unless independently reproduced on additional lexicons.
