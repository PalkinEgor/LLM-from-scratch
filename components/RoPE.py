import torch

class RoPE(torch.nn.Module):
    def __init__(self, head_size: int, max_seq_len: int, base: int=10000):
        super().__init__()
        self.frequencies = torch.tensor([1 / (base ** (2 * i / head_size)) for i in range(0, int(head_size / 2))], dtype=torch.float32).unsqueeze(-1)
        self.positions = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(-1)
        self.frequency_matrix = self.positions @ torch.transpose(self.frequencies, 1, 0)
        self.cos_matrix = torch.cos(self.frequency_matrix)
        self.sin_matrix = torch.sin(self.frequency_matrix)

    def forward(self, x: torch.Tensor, start_pos: int=0):
        seq_len = x.shape[1]
        cos_rows = self.cos_matrix[start_pos: start_pos+seq_len, :]
        sin_rows = self.sin_matrix[start_pos: start_pos+seq_len, :]
        even_x = x[:,:,::2]
        odd_x = x[:,:,1::2]
        x_even = even_x * cos_rows - odd_x * sin_rows
        x_odd = odd_x * cos_rows + even_x * sin_rows
        return torch.stack([x_even, x_odd], dim=3).reshape(x.shape[0], seq_len, -1)
