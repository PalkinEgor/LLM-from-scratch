import torch
from tokenEmbeddings import TokenEmbeddings
from positionalEmbeddings import PositionalEmbeddings
from decoder import Decoder

class GPT(torch.nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, emb_size: int, 
                 num_heads: int, head_size: int, num_layers: int, dropout: float=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_layers = num_layers
        self.dropout = dropout

        self.tokenEmbeddings = TokenEmbeddings(vocab_size, emb_size)
        self.positionalEmbeddings = PositionalEmbeddings(max_seq_len, emb_size)
        self.dropout = torch.nn.Dropout(dropout)
        self.decoderBlocks = torch.nn.Sequential(*[Decoder(num_heads, emb_size, head_size, max_seq_len, dropout) for _ in range(num_layers)])
        self.linear = torch.nn.Linear(emb_size, vocab_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = self.tokenEmbeddings(x) + self.positionalEmbeddings(x.shape[1])
        embeddings = self.dropout(embeddings)
        embeddings = self.decoderBlocks(embeddings)
        logits = self.linear(embeddings)
        return logits
    
    def generate(self, x: torch.Tensor, max_new_tokens: int):
        start = x.clone()
        end = []
        for _ in range(max_new_tokens):
            if x.shape[1] > self.max_seq_len:
                x = x[:, x.shape[1] - self.max_seq_len:]
            logits = self.forward(x)[:, -1, :]
            probs = torch.nn.functional.softmax(logits, -1)
            tokens = torch.argmax(probs, -1)
            x = torch.cat((x, torch.unsqueeze(tokens, 1)), -1)
            end.append(torch.unsqueeze(tokens, 1))
        end = torch.cat(end, -1)
        return torch.cat((start, end), -1)


