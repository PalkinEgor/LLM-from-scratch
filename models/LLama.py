import torch
from components.decoder import DecoderLLama
from models.gpt2 import GPT2

class LLama(GPT2):
    def __init__(self, vocab_size: int, max_seq_len: int, emb_size: int,
                  num_heads: int, head_size: int, num_layers: int, dropout: float = 0.1, device='cpu'):
        super().__init__(vocab_size, max_seq_len, emb_size, num_heads, head_size, num_layers, dropout, device)
        self.decoderBlocks = torch.nn.ModuleList([DecoderLLama(num_heads, emb_size, head_size, max_seq_len, dropout) for _ in range(num_layers)])
        self.norm = torch.nn.RMSNorm(emb_size)