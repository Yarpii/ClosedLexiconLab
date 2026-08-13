"""Definition consistency / corruption detection model.

Input: (word, definition tokens). Output: a logit for P(coherent | word, definition).

Word and definition tokens share one embedding table trained from scratch on this
dataset (no pretrained vectors, no external tokenizer -- see data/text_vocab.py).
The primary model uses mean-pooling.  The optional small BiGRU exists only for the
predeclared encoder/objective ablation; it preserves token order with 16 hidden units
per direction while retaining the same 32-dimensional classifier interface.  Both
variants use the same from-scratch token embeddings and classifier.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from data.text_vocab import TextVocab


class CorruptionDetector(nn.Module):
    def __init__(
        self, vocab: TextVocab, dim: int = 32, dropout: float = 0.3,
        encoder_type: str = "mean",
    ):
        super().__init__()
        if encoder_type not in {"mean", "bigru"}:
            raise ValueError(f"unknown definition encoder: {encoder_type!r}")
        if encoder_type == "bigru" and dim % 2:
            raise ValueError("BiGRU encoder requires an even representation dimension")
        self.vocab = vocab
        self.encoder_type = encoder_type
        self.token_embedding = nn.Embedding(vocab.size, dim, padding_idx=vocab.pad_idx)
        nn.init.normal_(self.token_embedding.weight, std=0.1)
        with torch.no_grad():
            self.token_embedding.weight[vocab.pad_idx].zero_()
        self.definition_gru = (
            nn.GRU(
                input_size=dim, hidden_size=dim // 2, num_layers=1,
                batch_first=True, bidirectional=True,
            )
            if encoder_type == "bigru" else None
        )
        self.classifier = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def encode_definition(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Encode padded definitions with the configured mean or BiGRU encoder."""
        embedded = self.token_embedding(token_ids)  # [B, L, D]
        if self.definition_gru is not None:
            # Concatenated final forward/backward states preserve order while
            # retaining the same D-dimensional classifier interface as mean-pool.
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.clamp(min=1).cpu(), batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.definition_gru(packed)  # [2, B, D/2]
            return torch.cat([hidden[0], hidden[1]], dim=-1)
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
