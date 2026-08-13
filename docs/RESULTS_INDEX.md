# Results index

The README is the detailed laboratory record. This index groups the machine-readable
artifacts by question.

| experiments | question | artifact root |
|---|---|---|
| 1–2 | graph prediction, corruption, and shortcut diagnosis | `results/exp1_link_prediction/`, `results/exp2_corruption_detection/` |
| 3–4 | known-word ceiling and inductive context/character fallback | `results/exp3_known_word_consistency/`, `results/exp4_context_encoder/` |
| 5–8 | retrieval, hard negatives, density, and evidence attention | `results/exp5_graph_retrieval/` through `results/exp8_evidence_attention/` |
| 9–13 | family leakage, productive morphology, order, and affix position | `results/exp9_morphology_audit/` through `results/exp13_semantic_affix/` |
| 14–15 | compositional evidence and definition-content intervention | `results/exp14_compositional_reconstruction/`, `results/exp15_definition_intervention/` |
| 16–20 | multi-step retrieval, generation, scale controls, and decoder diagnosis | `results/exp16_multistep_composition/` through `results/exp20_decoder_diagnosis/` |
| audit | canonicalization, strict splits, and 500k synthetic stress test | `data/processed/audit/`, `results/data_audit_stress.json` |

Figures live beside their source JSON. Generated checkpoints, logs, and SQLite
indexes are deliberately not versioned.
