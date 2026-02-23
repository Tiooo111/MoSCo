import math
import torch
from torch import nn

def PE1d_sincos(seq_length, dim):
    if dim % 2 != 0:
        raise ValueError(f"Cannot use sin/cos positional encoding with odd dim (got dim={dim})")
    pe = torch.zeros(seq_length, dim)
    position = torch.arange(0, seq_length).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * (-(math.log(10000.0) / dim)))
    pe[:, 0::2] = torch.sin(position.float() * div_term)
    pe[:, 1::2] = torch.cos(position.float() * div_term)
    return pe  # shape (seq_length, dim)

class PositionEmbedding(nn.Module):
    """
    Absolute learned sin/cos positional embedding.
    Supports:
      - adding to a feature tensor x with shape (B, L, D)
      - direct lookup from position indices of shape (B, L) or (L,)
    """
    def __init__(self, seq_length, dim, dropout=0.0, grad=False):
        super().__init__()
        # store as (seq_length, dim) for easy indexing
        pe = PE1d_sincos(seq_length, dim)           # (S, D)
        self.embed = nn.Parameter(pe, requires_grad=grad)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x=None, positions=None):
        """
        Args:
          x: Tensor of shape (B, L, D). Will add positional encodings to x.
          positions: LongTensor of shape (B, L) or (L,). Will return embeddings[positions].
        Returns:
          If x is provided: Tensor same shape as x.
          Else if positions is provided: Tensor of shape (B, L, D) or (L, D).
        """
        if x is not None:
            B, L, D = x.size()
            # take first L positions, expand to (B, L, D)
            pos = self.embed[:L, :].unsqueeze(0).expand(B, -1, -1)
            return self.dropout(x + pos)
        elif positions is not None:
            # direct lookup
            # positions: (B, L) or (L,)
            pe = self.embed[positions]  # indexing along dim 0
            return pe  # shape matches positions + [D]
        else:
            raise ValueError("Must provide either x or positions")