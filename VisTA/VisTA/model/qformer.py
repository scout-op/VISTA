import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class QFormerBlock(nn.Module):
    """
    A minimal Q-Former block with:
    1) Self-attention on learnable queries
    2) Cross-attention from queries (Q) to text tokens (K/V)
    3) Feed-forward network
    Shapes:
      - queries: B x Nq x D
      - text_tokens: B x L x D
    """

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.ln_q1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.ln_q2 = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.ln_q3 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, mlp_ratio=mlp_ratio, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        # Self-attention on queries
        q = self.ln_q1(queries)
        sa_out, _ = self.self_attn(q, q, q, need_weights=False)
        queries = queries + self.drop(sa_out)

        # Cross-attention: queries attend to text tokens
        q = self.ln_q2(queries)
        kv = self.ln_kv(text_tokens)
        ca_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        queries = queries + self.drop(ca_out)

        # FFN
        ffn_out = self.ffn(self.ln_q3(queries))
        queries = queries + self.drop(ffn_out)
        return queries


class QFormer(nn.Module):
    """
    Minimal Q-Former as a learnable set of queries that extract compact textual queries
    from token-level CLIP text embeddings via self- and cross-attention.

    Args:
        dim: hidden width (should match CLIP text width, 512 in this repo)
        num_queries: number of learnable query tokens (e.g., 16)
        depth: number of Q-Former blocks (e.g., 2-4)
        num_heads: attention heads
        mlp_ratio: FFN expansion ratio
        dropout: dropout rate
    Input:
        text_tokens: [B, L, D] from CLIP encode_text (before projection)
    Output:
        q_tokens: [B, Nq, D] compact queries to feed Reason_Decoder
    """

    def __init__(
        self,
        dim: int = 512,
        num_queries: int = 16,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_queries = num_queries
        self.query_embed = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [QFormerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(depth)]
        )

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        B, L, D = text_tokens.shape
        # Expand learnable queries per batch and cast to the same dtype/device as text_tokens
        q = self.query_embed.unsqueeze(0).expand(B, -1, -1).to(text_tokens.dtype).to(text_tokens.device)
        for blk in self.blocks:
            q = blk(q, text_tokens)
        return q
