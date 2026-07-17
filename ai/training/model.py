"""Sequence model for sign language recognition."""

from __future__ import annotations

import torch
from torch import nn

try:
    from .config import ModelConfig
except ImportError:
    from config import ModelConfig


class SignLanguageRecognitionModel(nn.Module):
    """BiLSTM plus self-attention classifier for sign sequences."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_classes <= 0:
            raise ValueError("ModelConfig.num_classes must be positive.")

        self.config = config
        self.lstm_1 = nn.LSTM(
            input_size=config.input_size,
            hidden_size=config.lstm_hidden_size_1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.lstm_2 = nn.LSTM(
            input_size=config.lstm_hidden_size_1 * 2,
            hidden_size=config.lstm_hidden_size_2,
            batch_first=True,
            bidirectional=True,
        )
        attention_dim = config.lstm_hidden_size_2 * 2
        self.attention = nn.MultiheadAttention(
            embed_dim=attention_dim,
            num_heads=config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.layer_norm = nn.LayerNorm(attention_dim)
        self.mlp = nn.Sequential(
            nn.Linear(attention_dim, config.mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.classifier = nn.Linear(
            config.mlp_hidden_size,
            config.num_classes,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return raw class logits for a batch of sequences."""

        x, _ = self.lstm_1(inputs)
        x = self.dropout(x)
        x, _ = self.lstm_2(x)

        attention_output, _ = self.attention(
            query=x,
            key=x,
            value=x,
            need_weights=False,
        )
        x = self.layer_norm(x + attention_output)
        pooled = x.mean(dim=1)
        features = self.mlp(pooled)
        logits = self.classifier(features)
        return logits

    def predict_proba(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return normalized class probabilities."""

        return torch.softmax(self.forward(inputs), dim=-1)
