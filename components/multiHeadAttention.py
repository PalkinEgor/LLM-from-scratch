import torch
from components.headAttention import HeadAttention, HeadAttentionRoPE
from components.RoPE import RoPE

class MultiHeadAttention(torch.nn.Module):
    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, dropout: float=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.emb_size = emb_size
        self.head_size = head_size
        self.max_seq_len = max_seq_len

        self.heads = torch.nn.ModuleList([HeadAttention(emb_size, head_size, max_seq_len) for _ in range(num_heads)])
        self.linear = torch.nn.Linear(head_size * num_heads, emb_size)
        self.dropout = torch.nn.Dropout(dropout)        
    
    def forward(self, x: torch.Tensor, use_cache: bool=True, cache: list=None) -> torch.Tensor:
        result_tensor = []
        result_cache = []
        for i, head in enumerate(self.heads):
            if cache:
                result = head(x, use_cache, cache[i])
            else:
                result = head(x, use_cache)
            result_tensor.append(result[0])
            if use_cache:
                result_cache.append(result[1])

        if use_cache:    
            return self.dropout(self.linear(torch.cat(result_tensor, 2))), result_cache
        else:
            return self.dropout(self.linear(torch.cat(result_tensor, 2))), None

class MultiHeadAttentionRope(MultiHeadAttention):
    def __init__(self, num_heads: int, emb_size: int, head_size: int, max_seq_len: int, rope: RoPE, dropout: float=0.1):
        super().__init__(num_heads, emb_size, head_size, max_seq_len, dropout)
        self.heads = torch.nn.ModuleList([HeadAttentionRoPE(emb_size, head_size, max_seq_len, rope) for _ in range(num_heads)])