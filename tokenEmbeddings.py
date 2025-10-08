import torch

class ToikenEmbedding(torch.nn.Module):
    def __init__(self, vocab_size: int, emb_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_size = emb_size
        self.embeddings = torch.nn.Embedding(vocab_size, emb_size)
    
    def forward(self, x):
        result = torch.zeros([x.shape[0], x.shape[1]])
        for i, seq in x:
            encoded = torch.tensor([self.embeddings[idx] for idx in seq])
            result

    
