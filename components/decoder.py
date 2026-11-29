import torch
from components.multiHeadAttention import MultiHeadAttention
from components.feedForward import FeedForwardGPT1, FeedForwardGPT2
from components.SwiGLU import SwiGLU

class DecoderGPT1(torch.nn.Module):
    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, dropout: float=0.1):
        super().__init__()
        self.multiHeadAttention = MultiHeadAttention(num_heads, emb_size, head_size, max_seq_len, dropout)
        self.feedForward = FeedForwardGPT1(emb_size, dropout)
        self.norm1 = torch.nn.LayerNorm(emb_size)
        self.norm2 = torch.nn.LayerNorm(emb_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.multiHeadAttention(x) + x
        x = self.norm1(x)
        x = self.feedForward(x) + x
        x = self.norm2(x)
        return x

class DecoderGPT2(DecoderGPT1):
    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, dropout: float=0.1):
        super().__init__(num_heads, emb_size, head_size, max_seq_len, dropout)
        self.feedForward = FeedForwardGPT2(emb_size, dropout)
    
    def forward(self, x: torch.Tensor, use_cache: bool=True, cache: list=None) -> torch.Tensor:
        x = self.norm1(x)
        x1, new_cache = self.multiHeadAttention(x, use_cache, cache)
        x = x1 + x
        x = self.norm2(x)
        x = self.feedForward(x) + x

        if use_cache:
            return x, new_cache
        else:
            return x, None

class DecoderLLama(DecoderGPT2):
    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__(num_heads, emb_size, head_size, max_seq_len, dropout)
        self.swiglu = SwiGLU(emb_size, dropout)

    def forward(self, x: torch.Tensor, use_cache: bool = True, cache: list = None) -> torch.Tensor:
        x = self.norm1(x)
        x1, new_cache = self.multiHeadAttention(x, use_cache, cache)
        x = x1 + x
        x = self.norm2(x)
        x = self.swiglu(x) + x

        if use_cache:
            return x, new_cache
        else:
            return x, None