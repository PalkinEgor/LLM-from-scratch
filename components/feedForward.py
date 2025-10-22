import torch

class FeedForward(torch.nn.Module):
    def __init__(self, emb_size: int, dropout: float=0.1):
        super().__init__()
        self.emb_size = emb_size

        self.linear1 = torch.nn.Linear(emb_size, 4 * emb_size)
        self.relu = torch.nn.ReLU()
        self.linear2 = torch.nn.Linear(4 * emb_size, emb_size)
        self.dropout = torch.nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.linear2(self.relu(self.linear1(x))))