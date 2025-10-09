import torch

class PositionalEmbeddings(torch.nn.Module):
    def __init__(self, max_seq_len: int, emb_size: int):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.emb_size = emb_size
        self.embeddings = torch.nn.Embedding(max_seq_len, emb_size)
    
    def forward(self, seq_len: int) -> torch.Tensor:
        return self.embeddings(torch.LongTensor(range(0, seq_len)))