"""Temporal encoder modules for the emg2qwerty architecture comparison.

All encoders take input of shape (T, N, num_features) and produce output of
shape (T_out, N, out_features). The CTC head (Linear + LogSoftmax) sits on
top and is defined in the LightningModule, not here.

The shared front end (LogSpec -> SpectrogramNorm -> MultiBandRotationInvariantMLP
-> Flatten) produces 768-dim features at 125 Hz. These encoders consume that.
"""

import math
from collections.abc import Sequence

import torch
from torch import nn

from emg2qwerty.modules import TDSConv2dBlock, TDSFullyConnectedBlock


# ---------------------------------------------------------------------------
# 1. BiLSTM / BiGRU / Unidirectional LSTM
# ---------------------------------------------------------------------------

class RNNEncoder(nn.Module):
    """Bidirectional or unidirectional LSTM/GRU encoder.

    Args:
        num_features: input dim (768 from the shared front end).
        hidden_size: hidden units per direction.
        num_layers: number of stacked RNN layers.
        rnn_type: "LSTM" or "GRU".
        bidirectional: if True, uses bidirectional RNN.
        dropout: dropout between RNN layers (0 if num_layers == 1).
    """

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        rnn_type: str = "LSTM",
        bidirectional: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        rnn_cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,  # input is (T, N, F)
        )
        self.output_size = hidden_size * (2 if bidirectional else 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, num_features)
        output, _ = self.rnn(inputs)
        return output  # (T, N, output_size)


# ---------------------------------------------------------------------------
# 2. CNN + RNN hybrid
# ---------------------------------------------------------------------------

class CNNRNNEncoder(nn.Module):
    """A short TDS conv stack for local feature extraction followed by a
    BiLSTM for long-range temporal modeling.

    The TDS blocks reduce the sequence length (no padding, like the baseline),
    providing a fixed local receptive field. The BiLSTM then captures
    long-range dependencies over the reduced-length sequence.

    Args:
        num_features: input dim (768).
        tds_channels: channel count for TDS blocks.
        tds_kernel_width: kernel width for TDS conv blocks.
        num_tds_blocks: number of TDS conv + FC block pairs.
        rnn_hidden_size: LSTM hidden size per direction.
        rnn_num_layers: number of stacked LSTM layers.
        dropout: dropout between LSTM layers.
    """

    def __init__(
        self,
        num_features: int,
        tds_channels: int = 24,
        tds_kernel_width: int = 16,
        num_tds_blocks: int = 2,
        rnn_hidden_size: int = 192,
        rnn_num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        assert num_features % tds_channels == 0
        tds_blocks: list[nn.Module] = []
        for _ in range(num_tds_blocks):
            tds_blocks.extend([
                TDSConv2dBlock(tds_channels, num_features // tds_channels, tds_kernel_width),
                TDSFullyConnectedBlock(num_features),
            ])
        self.cnn = nn.Sequential(*tds_blocks)

        self.rnn = nn.LSTM(
            input_size=num_features,
            hidden_size=rnn_hidden_size,
            num_layers=rnn_num_layers,
            bidirectional=True,
            dropout=dropout if rnn_num_layers > 1 else 0.0,
            batch_first=False,
        )
        self.output_size = rnn_hidden_size * 2

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.cnn(inputs)  # (T_out, N, num_features), T_out < T
        x, _ = self.rnn(x)   # (T_out, N, 2*rnn_hidden_size)
        return x


# ---------------------------------------------------------------------------
# 3. Transformer encoder
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for time-first tensors."""

    def __init__(self, d_model: int, max_len: int = 8000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, N, d_model)
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """Transformer encoder: Linear(768 -> d_model) + sinusoidal positions +
    pre-norm self-attention layers. Output length equals input length.

    Self-attention sees the whole input it is given, in both directions, so
    this encoder is not causal. Attention costs O(T^2) memory, so it cannot
    take a whole session (about 140k frames) at once; `full_session = False`
    tells the LightningModule to skip full-session decoding for it. Test
    scores for all models come from the same sliding-window decoding (see
    EMGModule.forward_windowed), so this does not affect comparability.

    Args:
        num_features: input dim (768).
        d_model: transformer hidden dim.
        nhead: number of attention heads.
        num_layers: number of transformer encoder layers.
        dim_feedforward: FFN intermediate dim.
        dropout: dropout rate.
    """

    full_session = False

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.proj = nn.Linear(num_features, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
            norm_first=True,  # pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),  # pre-norm needs a final norm
            enable_nested_tensor=False,
        )
        self.output_size = d_model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.proj(inputs)  # (T, N, d_model)
        x = self.pos_enc(x)
        return self.transformer(x)  # (T, N, d_model)
