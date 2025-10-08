from typing import List
import dill


class BPE():
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.unique_tokens = []
        self.id2token = {}
        self.token2id = {}

    def fit(self, text: str) -> None:
        self.unique_tokens.extend(sorted(list(set([i for i in text])))) 

        tokens = [i for i in text]
        while len(self.unique_tokens) < self.vocab_size:
            pair_counter = {}
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_counter[pair] = pair_counter.get(pair, 0) + 1

            most_common_pair = sorted(pair_counter.items(), key=lambda x: x[1], reverse=True)[0][0]
            self.unique_tokens.append(''.join(most_common_pair))
            
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == most_common_pair[0] and tokens[i + 1] == most_common_pair[1]:
                    new_token = ''.join(most_common_pair)
                    tokens.pop(i + 1)
                    tokens[i] = new_token
                i += 1      
        
        self.id2token = {i: token for i, token in enumerate(self.unique_tokens)}
        self.token2id = {token: i for i, token in enumerate(self.unique_tokens)}
    
    def encode(self, text: str) -> List[int]:
        chars = [i for i in text]
        i = 0
        while i < len(chars):
            candidates = [token for token in self.unique_tokens if token[0] == chars[i]]
            max_len = 0
            max_token = None
            for cand in candidates:
                if cand == ''.join(chars[i:i+len(cand)]):
                    if len(cand) > max_len:
                        max_len = len(cand)
                        max_token = cand
            if max_token:
                chars[i] = max_token
                del chars[i+1:i+len(max_token)]
            i += 1
        
        return [self.token2id[char] for char in chars]
    
    def decode(self, token_ids: List[int]) -> str:
        return ''.join([self.id2token[token_id] for token_id in token_ids])
    
    def save(self, filename: str) -> None:
        with open(filename, 'wb') as f:
            dill.dump(self, f)
        print(f'Объект сохранен в {filename}')

    @classmethod
    def load(cls, filename: str):
        with open(filename, 'rb') as f:
            obj = dill.load(f)
        print(f'Объект загружен из {filename}')
        return obj


    

bpe = BPE(30)
bpe.fit('Однажды был случай в далёком Макао: макака коалу в какао макала, коала лениво какао лакала, макака макала, коала икала.')
print(bpe.decode(bpe.encode('Однажды был случай в далёком Макао: макака коалу в какао макала, коала лениво какао лакала, макака макала, коала икала.')))