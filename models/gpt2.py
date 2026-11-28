import torch
from torch.utils.data import DataLoader
from components.tokenEmbeddings import TokenEmbeddings
from components.positionalEmbeddings import PositionalEmbeddings
from components.decoder import DecoderGPT2
from models.gpt1 import GPT1

class GPT2(GPT1):
    def __init__(self, vocab_size: int, max_seq_len: int, emb_size: int,
                  num_heads: int, head_size: int, num_layers: int, dropout: float=0.1, device = 'cpu'):
        super().__init__(vocab_size, max_seq_len, emb_size, num_heads, head_size, num_layers, dropout, device)

        self.decoderBlocks = torch.nn.ModuleList([DecoderGPT2(num_heads, emb_size, head_size, max_seq_len, dropout) for _ in range(num_layers)])
        self.norm = torch.nn.LayerNorm(emb_size)

    def forward(self, x: torch.Tensor, use_cache: bool=True, cache: list=None) -> torch.Tensor:
        offset = cache[0][0][0].shape[1] if cache is not None else 0
        embeddings = self.tokenEmbeddings(x) + self.positionalEmbeddings(x.shape[1], offset)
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

    def fit(self, train_loader: DataLoader, valid_loader: DataLoader, num_epoch: int, learning_rate: float):
        self.to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        loss_fn = torch.nn.CrossEntropyLoss()
        for i in range(num_epoch):
            self.train()
            total_loss = 0.0
            for batch in train_loader:
                input_ids = batch[0]
                target = batch[1].reshape(-1)
    
                logits, _ = self(input_ids, use_cache=False)
                logits = logits.reshape(-1, logits.shape[-1])
                loss = loss_fn(logits, target)
                total_loss += loss.item()
    
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()            
            print(f'Epoch: {i + 1}; Train Loss: {total_loss}')
                
            self.eval()
            total_eval_loss = 0.0
            with torch.no_grad():
                for batch in valid_loader:
                    input_ids = batch[0]
                    target = batch[1].reshape(-1)
    
                    logits, _ = self(input_ids, use_cache=False)
                    logits = logits.reshape(-1, logits.shape[-1])
    
                    loss = loss_fn(logits, target)  
                    total_eval_loss += loss.item()
            print(f'Epoch: {i + 1}; Eval Loss: {total_eval_loss}')

    def generate(self, x: torch.Tensor, max_new_tokens: int, do_sample: bool, temperature: float=1.0, top_k=None, top_p=None):
        x = x[:, -self.max_seq_len:]
        start = x.clone()
        end = []

        self.eval()
        with torch.no_grad():
            logits, cache = self(x, use_cache=True, cache=None)
            logits = logits[:, -1, :] / temperature

            for i in range(max_new_tokens):
                if do_sample and top_k is not None:
                    _, sorted_indices = torch.sort(logits, descending=True)
                    for b in range(sorted_indices.shape[0]):
                        mask = sorted_indices[b, top_k:]
                        logits[b, mask] = float('-inf')

                if do_sample and top_p is not None:
                    probs = torch.nn.functional.softmax(logits, -1)
                    _, sorted_indices = torch.sort(probs, descending=True)
                    for b in range(sorted_indices.shape[0]):
                        cum_probs = torch.cumsum(probs[b, sorted_indices[b]], -1)
                        mask = cum_probs > top_p
                        mask[0] = 0
                        logits[b, sorted_indices[b, mask]] = float('-inf')

                probs = torch.nn.functional.softmax(logits, -1)

                if do_sample:
                    tokens = torch.multinomial(probs, 1)
                    end.append(tokens)
                else:
                    tokens = torch.argmax(probs, -1)
                    tokens = torch.unsqueeze(tokens, 1)
                    end.append(tokens)

                if start.shape[1] + len(end) >= self.max_seq_len:
                    break

                logits, cache = self(tokens, use_cache=True, cache=cache)
                logits = logits[:, -1, :] / temperature

        return torch.cat([start] + end, dim=-1)