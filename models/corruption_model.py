"""Definition consistency / corruption detection model.

Input: (word, definition tokens). Output: a logit for P(coherent | word, definition).

Word and definition tokens share one embedding table trained from scratch on this
dataset (no pretrained vectors, no external tokenizer -- see data/text_vocab.py).
The definition encoder is deliberately a mean-pool over token embeddings rather than
a recurrent/attention encoder: with ~2700 positive examples total, a higher-capacity
sequence encoder is a real overfitting risk for a binary yes/no classification signal
that doesn't obviously require modeling word order (the corruption levels being
detected -- token swaps, whole-definition swaps -- are about *which tokens* appear,
not their order).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from data.text_vocab import TextVocab


class CorruptionDetector(nn.Module):
    def __init__(self, vocab: TextVocab, dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.vocab = vocab
        self.token_embedding = nn.Embedding(vocab.size, dim, padding_idx=vocab.pad_idx)
        nn.init.normal_(self.token_embedding.weight, std=0.1)
        with torch.no_grad():
            self.token_embedding.weight[vocab.pad_idx].zero_()
        self.classifier = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def encode_definition(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """token_ids: [B, L] padded with vocab.pad_idx. Mean-pool over real tokens only."""
        embedded = self.token_embedding(token_ids)  # [B, L, D]
        mask = (token_ids != self.vocab.pad_idx).unsqueeze(-1).float()
        summed = (embedded * mask).sum(dim=1)
        return summed / lengths.clamp(min=1).unsqueeze(-1).float()

    def forward(self, word_ids: torch.Tensor, def_token_ids: torch.Tensor, def_lengths: torch.Tensor) -> torch.Tensor:
        word_repr = self.token_embedding(word_ids)
        def_repr = self.encode_definition(def_token_ids, def_lengths)
        combined = torch.cat([word_repr, def_repr, word_repr * def_repr], dim=-1)
        return self.classifier(combined).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def pad_token_batch(token_id_lists: list[list[int]], pad_idx: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = [max(len(t), 1) for t in token_id_lists]
    max_len = max(lengths)
    padded = torch.full((len(token_id_lists), max_len), pad_idx, dtype=torch.long, device=device)
    for i, ids in enumerate(token_id_lists):
        if ids:
            padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    return padded, torch.tensor(lengths, dtype=torch.long, device=device)
