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
import torch.nn.functional as F

from data.text_vocab import TextVocab
from models.gnn import DirectedSAGELayer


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


class ContextCorruptionDetector(CorruptionDetector):
    """Detector whose target representation comes from spelling and train-only context.

    Atomic word-ID embeddings are deliberately not used for the target. This lets a
    held-out word receive a representation from shared characters and, when
    available, definition texts of training words that mention it.
    """

    def __init__(
        self,
        vocab: TextVocab,
        word_strings: dict[int, str],
        context_token_ids: dict[int, list[int]],
        dim: int = 32,
        dropout: float = 0.3,
        use_context: bool = True,
        matching_head: str = "classifier",
    ):
        super().__init__(vocab, dim=dim, dropout=dropout, encoder_type="mean")
        if matching_head not in {"classifier", "cosine"}:
            raise ValueError(f"unknown matching head: {matching_head!r}")
        self.use_context = use_context
        self.matching_head = matching_head

        characters = sorted({char for word in word_strings.values() for char in word})
        self.char_to_idx = {char: i + 1 for i, char in enumerate(characters)}
        self.char_embedding = nn.Embedding(len(self.char_to_idx) + 1, dim, padding_idx=0)
        nn.init.normal_(self.char_embedding.weight, std=0.1)
        with torch.no_grad():
            self.char_embedding.weight[0].zero_()

        char_lists = {
            word_id: [self.char_to_idx[char] for char in word]
            for word_id, word in word_strings.items()
        }
        char_padded, char_lengths = _indexed_padded_rows(char_lists, vocab.size)
        context_padded, context_lengths = _indexed_padded_rows(context_token_ids, vocab.size)
        self.register_buffer("word_char_ids", char_padded)
        self.register_buffer("word_char_lengths", char_lengths)
        self.register_buffer("word_context_ids", context_padded)
        self.register_buffer("word_context_lengths", context_lengths)

        input_dim = dim * 2 if use_context else dim
        self.word_encoder = nn.Sequential(
            nn.Linear(input_dim, dim),
            nn.ReLU(),
            nn.LayerNorm(dim),
        )
        if matching_head == "cosine":
            # The score must be relational: no definition-only classifier path.
            for parameter in self.classifier.parameters():
                parameter.requires_grad = False
            self.logit_scale = nn.Parameter(torch.tensor(2.3025851))  # log(10)
        else:
            self.register_parameter("logit_scale", None)

    @staticmethod
    def _masked_mean(embedded: torch.Tensor, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).unsqueeze(-1).float()
        return (embedded * mask).sum(dim=1) / lengths.clamp(min=1).unsqueeze(-1).float()

    def encode_words(self, word_ids: torch.Tensor) -> torch.Tensor:
        unique_ids, inverse = torch.unique(word_ids, sorted=False, return_inverse=True)
        chars = self.word_char_ids[unique_ids]
        char_lengths = self.word_char_lengths[unique_ids]
        char_repr = self._masked_mean(self.char_embedding(chars), chars, char_lengths)
        if self.use_context:
            contexts = self.word_context_ids[unique_ids]
            context_lengths = self.word_context_lengths[unique_ids]
            context_repr = self._masked_mean(
                self.token_embedding(contexts), contexts, context_lengths
            )
            encoded = self.word_encoder(torch.cat([char_repr, context_repr], dim=-1))
        else:
            encoded = self.word_encoder(char_repr)
        return encoded[inverse]

    def forward(
        self, word_ids: torch.Tensor, def_token_ids: torch.Tensor, def_lengths: torch.Tensor
    ) -> torch.Tensor:
        word_repr = self.encode_words(word_ids)
        def_repr = self.encode_definition(def_token_ids, def_lengths)
        if self.matching_head == "cosine":
            scale = self.logit_scale.exp().clamp(max=100.0)
            return scale * (
                F.normalize(word_repr, dim=-1) * F.normalize(def_repr, dim=-1)
            ).sum(dim=-1)
        combined = torch.cat([word_repr, def_repr, word_repr * def_repr], dim=-1)
        return self.classifier(combined).squeeze(-1)


def _indexed_padded_rows(
    rows: dict[int, list[int]], n_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn sparse index->IDs mappings into fixed tensors suitable for buffers."""
    max_len = max((len(values) for values in rows.values()), default=0)
    max_len = max(max_len, 1)
    padded = torch.zeros((n_rows, max_len), dtype=torch.long)
    lengths = torch.zeros(n_rows, dtype=torch.long)
    for row, values in rows.items():
        if not 0 <= row < n_rows:
            raise ValueError(f"row index {row} outside [0, {n_rows})")
        if values:
            padded[row, : len(values)] = torch.tensor(values, dtype=torch.long)
            lengths[row] = len(values)
    return padded, lengths


class GraphContextCorruptionDetector(ContextCorruptionDetector):
    """Target encoder that preserves directed train-definition reference edges."""

    def __init__(
        self, vocab: TextVocab, word_strings: dict[int, str],
        graph_word_ids: list[int], visible_edges: tuple[tuple[int, int], ...],
        dim: int = 32, dropout: float = 0.3, n_layers: int = 2,
        matching_head: str = "classifier",
    ):
        super().__init__(
            vocab, word_strings, {}, dim=dim, dropout=dropout,
            use_context=False, matching_head=matching_head,
        )
        self.graph_layers = nn.ModuleList([
            DirectedSAGELayer(dim, dim, dropout=dropout) for _ in range(n_layers)
        ])
        src = torch.tensor([edge[0] for edge in visible_edges], dtype=torch.long)
        dst = torch.tensor([edge[1] for edge in visible_edges], dtype=torch.long)
        self.register_buffer("graph_src", src)
        self.register_buffer("graph_dst", dst)
        self.register_buffer("graph_word_ids", torch.tensor(graph_word_ids, dtype=torch.long))
        vocab_to_graph = torch.full((vocab.size,), -1, dtype=torch.long)
        for graph_idx, vocab_idx in enumerate(graph_word_ids):
            vocab_to_graph[vocab_idx] = graph_idx
        self.register_buffer("vocab_to_graph", vocab_to_graph)

    def encode_words(self, word_ids: torch.Tensor) -> torch.Tensor:
        # Shared character encoder initializes every node; directed messages then
        # preserve which visible word referred to which target.
        all_char_ids = self.word_char_ids[self.graph_word_ids]
        all_lengths = self.word_char_lengths[self.graph_word_ids]
        h = self.word_encoder(self._masked_mean(
            self.char_embedding(all_char_ids), all_char_ids, all_lengths
        ))
        for layer in self.graph_layers:
            h = layer(h, self.graph_src, self.graph_dst, len(self.graph_word_ids))
        graph_indices = self.vocab_to_graph[word_ids]
        if torch.any(graph_indices < 0):
            raise ValueError("target word is not a lexicon graph node")
        return h[graph_indices]


class EvidenceAttentionCorruptionDetector(ContextCorruptionDetector):
    """Encode each referring train definition separately and attend over evidence."""

    def __init__(
        self, vocab: TextVocab, word_strings: dict[int, str],
        evidence_token_ids: dict[int, list[list[int]]], dim: int = 32,
        dropout: float = 0.3, max_evidence: int = 8, max_tokens: int = 32,
        use_evidence: bool = True,
    ):
        super().__init__(
            vocab, word_strings, {}, dim=dim, dropout=dropout,
            use_context=False, matching_head="cosine",
        )
        self.use_evidence = use_evidence
        evidence = torch.zeros((vocab.size, max_evidence, max_tokens), dtype=torch.long)
        evidence_mask = torch.zeros((vocab.size, max_evidence), dtype=torch.bool)
        for word_id, definitions in evidence_token_ids.items():
            for slot, ids in enumerate(definitions[:max_evidence]):
                trimmed = ids[:max_tokens]
                if trimmed:
                    evidence[word_id, slot, :len(trimmed)] = torch.tensor(trimmed)
                    evidence_mask[word_id, slot] = True
        self.register_buffer("evidence_token_ids", evidence)
        self.register_buffer("evidence_mask", evidence_mask)
        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)
        self.evidence_fusion = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.ReLU(), nn.LayerNorm(dim)
        )

    def encode_words(self, word_ids: torch.Tensor) -> torch.Tensor:
        unique, inverse = torch.unique(word_ids, sorted=False, return_inverse=True)
        chars = self.word_char_ids[unique]
        lengths = self.word_char_lengths[unique]
        char_repr = self.word_encoder(self._masked_mean(
            self.char_embedding(chars), chars, lengths
        ))
        if not self.use_evidence:
            return char_repr[inverse]

        token_ids = self.evidence_token_ids[unique]  # [U, E, T]
        mask = self.evidence_mask[unique]            # [U, E]
        embedded = self.token_embedding(token_ids)
        token_mask = (token_ids != self.vocab.pad_idx).unsqueeze(-1).float()
        evidence_repr = (embedded * token_mask).sum(dim=2) / token_mask.sum(dim=2).clamp(min=1)
        query = self.query_proj(char_repr).unsqueeze(1)
        attention_logits = (query * self.key_proj(evidence_repr)).sum(dim=-1) / (char_repr.shape[-1] ** 0.5)
        attention_logits = attention_logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(attention_logits, dim=1) * mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-12)
        context = (weights.unsqueeze(-1) * self.value_proj(evidence_repr)).sum(dim=1)
        fused = self.evidence_fusion(torch.cat([char_repr, context], dim=-1))
        # With no evidence, use the character fallback exactly.
        output = torch.where(mask.any(dim=1, keepdim=True), fused, char_repr)
        return output[inverse]


class CharacterCNNCorruptionDetector(ContextCorruptionDetector):
    """Order-sensitive target encoder using boundary-aware character bi/tri-grams."""

    def __init__(
        self, vocab: TextVocab, word_strings: dict[int, str], dim: int = 32,
        dropout: float = 0.3, definition_encoder_type: str = "mean",
    ):
        super().__init__(
            vocab, word_strings, {}, dim=dim, dropout=dropout,
            use_context=False, matching_head="cosine",
        )
        if definition_encoder_type not in {"mean", "bigru"}:
            raise ValueError(f"unknown definition encoder: {definition_encoder_type}")
        if definition_encoder_type == "bigru":
            if dim % 2:
                raise ValueError("BiGRU requires an even dimension")
            self.encoder_type = "bigru"
            self.definition_gru = nn.GRU(
                dim, dim // 2, batch_first=True, bidirectional=True
            )
        # Explicit boundaries let the convolutions distinguish prefixes/suffixes
        # from the same character sequence occurring word-internally.
        self.start_idx = len(self.char_to_idx) + 1
        self.end_idx = len(self.char_to_idx) + 2
        old_embedding = self.char_embedding
        self.char_embedding = nn.Embedding(self.end_idx + 1, dim, padding_idx=0)
        nn.init.normal_(self.char_embedding.weight, std=0.1)
        with torch.no_grad():
            self.char_embedding.weight[0].zero_()
            self.char_embedding.weight[1:old_embedding.num_embeddings].copy_(
                old_embedding.weight[1:]
            )
        rows = {
            word_id: [self.start_idx] + [self.char_to_idx[c] for c in word] + [self.end_idx]
            for word_id, word in word_strings.items()
        }
        padded, lengths = _indexed_padded_rows(rows, vocab.size)
        self.word_char_ids = padded
        self.word_char_lengths = lengths
        channels = dim // 2
        self.char_convs = nn.ModuleList([
            nn.Conv1d(dim, channels, kernel_size=2),
            nn.Conv1d(dim, channels, kernel_size=3),
        ])
        self.word_encoder = nn.Sequential(
            nn.Linear(channels * 2, dim), nn.ReLU(), nn.LayerNorm(dim),
        )

    def _encode_character_ids(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.char_embedding(ids).transpose(1, 2)
        pooled = []
        for conv in self.char_convs:
            features = F.relu(conv(embedded))
            valid = lengths - conv.kernel_size[0] + 1
            positions = torch.arange(features.shape[-1], device=ids.device)[None, :]
            features = features.masked_fill(positions[:, None, :] >= valid[:, None, None], -1e9)
            pooled.append(features.max(dim=-1).values)
        return self.word_encoder(torch.cat(pooled, dim=-1))

    def encode_words(self, word_ids: torch.Tensor) -> torch.Tensor:
        unique, inverse = torch.unique(word_ids, sorted=False, return_inverse=True)
        encoded = self._encode_character_ids(
            self.word_char_ids[unique], self.word_char_lengths[unique]
        )
        return encoded[inverse]

    def encode_character_strings(self, strings: list[str], device) -> torch.Tensor:
        rows = []
        for word in strings:
            unknown = set(word) - set(self.char_to_idx)
            if unknown:
                raise ValueError(f"characters absent from training alphabet: {sorted(unknown)}")
            rows.append([self.start_idx] + [self.char_to_idx[c] for c in word] + [self.end_idx])
        max_len = max(map(len, rows))
        ids = torch.zeros((len(rows), max_len), dtype=torch.long, device=device)
        lengths = torch.tensor([len(row) for row in rows], device=device)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row, device=device)
        return self._encode_character_ids(ids, lengths)


def pad_token_batch(token_id_lists: list[list[int]], pad_idx: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = [max(len(t), 1) for t in token_id_lists]
    max_len = max(lengths)
    padded = torch.full((len(token_id_lists), max_len), pad_idx, dtype=torch.long, device=device)
    for i, ids in enumerate(token_id_lists):
        if ids:
            padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    return padded, torch.tensor(lengths, dtype=torch.long, device=device)
