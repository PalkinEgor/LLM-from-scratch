import torch
from multiHeadAttention import MultiHeadAttention
from feedForward import FeedForward

class Decoder(torch.nn.Module):
    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, dropout: float=0.1):
        super().__init__()
        self.multiHeadAttention = MultiHeadAttention(num_heads, emb_size, head_size, max_seq_len, dropout)
        self.feedForward = FeedForward(emb_size, dropout)
        self.norm1 = torch.nn.LayerNorm(emb_size)
        self.norm2 = torch.nn.LayerNorm(emb_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.multiHeadAttention(x) + x
        x = self.norm1(x)
        x = self.feedForward(x) + x
        x = self.norm2(x)
        return x