import torch
from components.decoder import DecoderLLama
from components.RoPE import RoPE
from models.gpt2 import GPT2

class LLama(GPT2):
    def __init__(self, vocab_size: int, max_seq_len: int, emb_size: int,
                  num_heads: int, head_size: int, num_layers: int, dropout: float = 0.1, device='cpu'):
        super().__init__(vocab_size, max_seq_len, emb_size, num_heads, head_size, num_layers, dropout, device)
        self.rope = RoPE(head_size, max_seq_len)
        self.decoderBlocks = torch.nn.ModuleList([DecoderLLama(num_heads, emb_size, head_size, max_seq_len, self.rope, dropout) for _ in range(num_layers)])
        self.norm = torch.nn.RMSNorm(emb_size)

    def forward(self, x, use_cache = True, cache = None):
        embeddings = self.tokenEmbeddings(x)
        embeddings = self.dropout(embeddings)
        
        new_cache = []
        for i, decoder in enumerate(self.decoderBlocks):
            if cache:
                result = decoder(embeddings, use_cache, cache[i])
            else:
                result = decoder(embeddings, use_cache)
            embeddings = result[0]
            if use_cache:
                new_cache.append(result[1])
        
        embeddings = self.norm(embeddings)
        logits = self.linear(embeddings)
        
        if use_cache:
            return logits, new_cache
        else:
            return logits, None