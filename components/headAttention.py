import torch
import math
from components.RoPE import RoPE

class HeadAttention(torch.nn.Module):
    def __init__(self, emb_size: int, head_size: int, max_seq_len: int):
        super().__init__()
        self.emb_size = emb_size
        self.head_size = head_size
        self.max_seq_len = max_seq_len

        self.W_k = torch.nn.Linear(emb_size, head_size)
        self.W_q = torch.nn.Linear(emb_size, head_size)
        self.W_v = torch.nn.Linear(emb_size, head_size)

        self.softmax = torch.nn.Softmax(dim=2)
        self.attention_mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
    
    def forward(self, x: torch.Tensor, use_cache: bool=True, cache: tuple=None) -> torch.Tensor:
        seq_len = x.shape[1]
        offset = 0
        if cache is not None:
            offset = cache[0].shape[1]

        w_k = self.W_k(x)
        w_q = self.W_q(x)
        w_v = self.W_v(x)
        if cache is not None:
            w_k = torch.cat([cache[0], w_k], dim=1)
            w_v = torch.cat([cache[1], w_v], dim=1)

        attn_score = torch.matmul(w_q, torch.transpose(w_k, 1, 2)) / math.sqrt(self.head_size)
        mask = self.attention_mask[offset:offset + seq_len, :offset + seq_len]
        attn_score *= mask
        attn_score[attn_score == 0.0] = float('-inf')
        attn_score = self.softmax(attn_score)

        if use_cache:
            return torch.matmul(attn_score, w_v), (w_k, w_v)
        else:
            return torch.matmul(attn_score, w_v), None

class HeadAttentionRoPE(HeadAttention):
    def __init__(self, emb_size: int, head_size: int, max_seq_len: int, rope: RoPE):
        super().__init__(emb_size, head_size, max_seq_len)
        self.rope = rope

    def forward(self, x: torch.Tensor, use_cache: bool=True, cache: tuple=None):
        seq_len = x.shape[1]
        offset = 0
        if cache is not None:
            offset = cache[0].shape[1]
        
        w_k = self.rope(self.W_k(x), offset)
        w_q = self.rope(self.W_q(x), offset)
        w_v = self.W_v(x)
        if cache is not None:
            w_k = torch.cat([cache[0], w_k], dim=1)
            w_v = torch.cat([cache[1], w_v], dim=1)
        
        attn_score = torch.matmul(w_q, torch.transpose(w_k, 1, 2)) / math.sqrt(self.head_size)
        mask = self.attention_mask[offset:offset + seq_len, :offset + seq_len]
        attn_score *= mask
        attn_score[attn_score == 0.0] = float('-inf')
        attn_score = self.softmax(attn_score)
        
        if use_cache:
            return torch.matmul(attn_score, w_v), (w_k, w_v)
        else:
            return torch.matmul(attn_score, w_v), None