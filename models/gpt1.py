import torch
from torch.utils.data import DataLoader
from components.tokenEmbeddings import TokenEmbeddings
from components.positionalEmbeddings import PositionalEmbeddings
from components.decoder import DecoderGPT1

class GPT1(torch.nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, emb_size: int, 
                 num_heads: int, head_size: int, num_layers: int, dropout: float=0.1, device: str='cpu'):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_layers = num_layers
        self.device = device

        self.tokenEmbeddings = TokenEmbeddings(vocab_size, emb_size)
        self.positionalEmbeddings = PositionalEmbeddings(max_seq_len, emb_size)
        self.dropout = torch.nn.Dropout(dropout)
        self.decoderBlocks = torch.nn.Sequential(*[DecoderGPT1(num_heads, emb_size, head_size, max_seq_len, dropout) for _ in range(num_layers)])
        self.linear = torch.nn.Linear(emb_size, vocab_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = self.tokenEmbeddings(x) + self.positionalEmbeddings(x.shape[1])
        embeddings = self.dropout(embeddings)
        embeddings = self.decoderBlocks(embeddings)
        logits = self.linear(embeddings)
        return logits
    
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

                logits = self(input_ids)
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

                    logits = self(input_ids)
                    logits = logits.reshape(-1, logits.shape[-1])

                    loss = loss_fn(logits, target)  
                    total_eval_loss += loss.item()
            print(f'Epoch: {i + 1}; Eval Loss: {total_eval_loss}')            
    
    def generate(self, x: torch.Tensor, max_new_tokens: int, do_sample: bool, temperature: float=1.0, 
                 top_k=None, top_p=None):
        start = x.clone()
        end = []
        for _ in range(max_new_tokens):
            if x.shape[1] > self.max_seq_len:
                x = x[:, x.shape[1] - self.max_seq_len:]

            logits = self.forward(x)[:, -1, :] / temperature
            if do_sample and top_k is not None:
                _, sorted_indices = torch.sort(logits, descending=True)
                for i in range(sorted_indices.shape[0]):
                    mask = sorted_indices[i, top_k:]
                    logits[i, mask] = float('-inf')
                
            if do_sample and top_p is not None:
                probs = torch.nn.functional.softmax(logits, -1)
                _, sorted_indices = torch.sort(probs, descending=True)
                for i in range(sorted_indices.shape[0]):
                    cum_probs = torch.cumsum(probs[i, sorted_indices[i]], -1)
                    mask = cum_probs > top_p
                    mask[0] = 0
                    logits[i, sorted_indices[i, mask]] = float('-inf')     

            probs = torch.nn.functional.softmax(logits, -1)      

            if do_sample:
                tokens = torch.multinomial(probs, 1)
                x = torch.cat((x, tokens), -1)
                end.append(tokens)
            else:
                tokens = torch.argmax(probs, -1)
                x = torch.cat((x, torch.unsqueeze(tokens, 1)), -1)
                end.append(torch.unsqueeze(tokens, 1))
        end = torch.cat(end, -1)
        return torch.cat((start, end), -1)