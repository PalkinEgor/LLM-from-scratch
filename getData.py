from torch.utils.data import Dataset
import torch

class GetData(Dataset):
    def __init__(self, data: list, seq_len: int, device: str):
        self.data = data
        self.seq_len = seq_len
        self.device = device

    def __len__(self):
        return len(self.data) - self.seq_len - 1
    
    def __getitem__(self, idx):
        return (torch.tensor(self.data[idx:idx + self.seq_len]).to(self.device), 
                torch.tensor(self.data[idx + 1:idx + 1 + self.seq_len]).to(self.device))