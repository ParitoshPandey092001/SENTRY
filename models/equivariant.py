# models/equivariant.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------
# 1. DeepSets-style permutation equivariant block
# -----------------------------------------------------------

class DeepSetsEquivariant(nn.Module):
    """
    Simple permutation-equivariant transformation:
        e_i' = phi(e_i, sum_j g(e_j))
    Both g and phi are small MLPs shared across elements.
    """

    def __init__(
        self,
        emb_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()

        self.g = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
            nn.ReLU(),
        )

        self.phi = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
            nn.ReLU(),
        )

    def forward(self, E: torch.Tensor) -> torch.Tensor:
        """
        Args:
            E: (batch, set_size, emb_dim)
        Returns:
            E_out: same shape, permutation-equivariant
        """
        # Global summary (sum over set elements)
        g_sum = self.g(E).sum(dim=1, keepdim=True)  # (batch, 1, emb_dim)
        g_sum = g_sum.expand_as(E)

        # Concatenate each element with the global summary
        concat = torch.cat([E, g_sum], dim=-1)
        E_out = self.phi(concat)

        return E_out


# -----------------------------------------------------------
# 2. Light Set Transformer block (self-attention equivariant)
# -----------------------------------------------------------

class SetEquivariantAttention(nn.Module):
    """
    Permutation-equivariant self-attention block
    (single transformer encoder layer, batch_first=True)
    """

    def __init__(
        self,
        emb_dim: int = 768,
        num_heads: int = 4,
        hidden_dim: int = 768,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(emb_dim)
        self.attn = nn.MultiheadAttention(
            emb_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(emb_dim)
        self.ff = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
            nn.Dropout(dropout),
        )

    # inside SetEquivariantAttention.forward(...)
    def forward(self, E: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        E: (batch, set_size, emb_dim)
        mask: (batch, set_size) where 1=valid, 0=pad  OR already boolean with True=pad
        """
        key_padding_mask = None
        if mask is not None:
            if mask.dtype != torch.bool:
                # convert 1/0 -> bool with True=pad for MultiheadAttention
                key_padding_mask = (mask == 0)
            else:
                # assume True means pad already
                key_padding_mask = mask

        attn_out, _ = self.attn(E, E, E, key_padding_mask=key_padding_mask)
        E = self.ln1(E + attn_out)
        ff_out = self.ff(E)
        E = self.ln2(E + ff_out)
        return E



# -----------------------------------------------------------
# 3. Factory
# -----------------------------------------------------------

def get_equivariant_module(
    eq_type: str,
    emb_dim: int = 768,
    hidden_dim: int = 256,
    num_heads: int = 4,
    dropout: float = 0.1,
    num_layers: int = 1,
) -> nn.Module | None:
    """
    Build an equivariant module based on config.
    eq_type: 'none' | 'deepsets' | 'attention'
    """
    if eq_type == "none" or eq_type is None:
        return None

    if eq_type == "deepsets":
        layers = [
            DeepSetsEquivariant(emb_dim, hidden_dim, dropout)
            for _ in range(num_layers)
        ]
    elif eq_type == "attention":
        layers = [
            SetEquivariantAttention(emb_dim, num_heads, hidden_dim, dropout)
            for _ in range(num_layers)
        ]
    else:
        raise ValueError(f"Unknown equivariant type: {eq_type}")

    return nn.Sequential(*layers)
