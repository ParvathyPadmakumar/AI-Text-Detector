"""Four controlled DeBERTa architectures, sharing one input contract."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from aitd.features import UPOS


class Detector(nn.Module):
    def __init__(self, model_id: str, encoder_name: str = "microsoft/deberta-v3-base",
                 pos_vocab_size: int = len(UPOS), feature_dim: int = 17 + 17**2 + 17**3 + 17**2 + 3,
                 hidden_size: int = 256, dropout: float = 0.2, encoder=None):
        super().__init__()
        if model_id not in {"A1", "A2", "A3", "A4"}:
            raise ValueError(f"Unknown model id {model_id}")
        self.model_id, self.encoder_name = model_id, encoder_name
        self.encoder = encoder or AutoModel.from_pretrained(encoder_name)
        dim = self.encoder.config.hidden_size
        self.context_attention = nn.Linear(dim, 1)
        self.pos_embedding = nn.Embedding(pos_vocab_size, 48, padding_idx=0)
        self.pos_lstm = nn.LSTM(48, 64, batch_first=True, bidirectional=True)
        self.pos_attention = nn.Linear(128, 1)
        self.feature_encoder = nn.Sequential(nn.Linear(feature_dim, 128), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(nn.Linear(dim + 128 + 128, 128), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Linear(dim + (128 if model_id in {"A3", "A4"} else 0)
                                                       + (128 if model_id in {"A2", "A4"} else 0), hidden_size),
                                        nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_size, 2))

    @staticmethod
    def _pool(sequence: torch.Tensor, mask: torch.Tensor, scorer: nn.Module) -> torch.Tensor:
        scores = scorer(sequence).squeeze(-1).masked_fill(~mask.bool(), torch.finfo(sequence.dtype).min)
        return torch.sum(torch.softmax(scores, dim=-1).unsqueeze(-1) * sequence, dim=1)

    def forward(self, input_ids, attention_mask, pos_ids=None, pos_features=None):
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        context = self._pool(encoded, attention_mask, self.context_attention)
        batch, length = input_ids.shape
        if pos_ids is None: pos_ids = torch.zeros((batch, length), dtype=torch.long, device=input_ids.device)
        if pos_features is None: pos_features = torch.zeros((batch, 17 + 17**2 + 17**3 + 17**2 + 3), device=input_ids.device)
        pos_mask = attention_mask.bool() & pos_ids.ne(0)
        sequence, _ = self.pos_lstm(self.pos_embedding(pos_ids))
        pos = self._pool(sequence, pos_mask, self.pos_attention)
        stats = self.feature_encoder(pos_features.float())
        if self.model_id == "A1": fused = context
        elif self.model_id == "A2": fused = torch.cat([context, stats], dim=-1)
        elif self.model_id == "A3": fused = torch.cat([context, pos], dim=-1)
        else:
            gate = self.gate(torch.cat([context, pos, stats], dim=-1))
            fused = torch.cat([context, gate * pos, (1 - gate) * stats], dim=-1)
        return {"logits": self.classifier(fused), "gate": gate if self.model_id == "A4" else None}
