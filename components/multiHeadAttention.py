import torch
from headAttention import HeadAttention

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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = []
        for head in self.heads:
            result.append(head(x))
        return self.dropout(self.linear(torch.cat(result, 2)))