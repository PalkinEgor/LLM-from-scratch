import torch

class SwiGLU(torch.nn.Module):
    def __init__(self, emb_size: int, dropout: float=0.1):
        super().__init__()
        self.gate = torch.nn.Linear(emb_size, emb_size * 4)
        self.up = torch.nn.Linear(emb_size, emb_size * 4)
        self.down = torch.nn.Linear(emb_size * 4, emb_size)
        self.silu = torch.nn.SiLU()
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.silu(self.gate(x))
        x2 = self.up(x)
        x = self.dropout(self.down(x1 * x2))
        return x