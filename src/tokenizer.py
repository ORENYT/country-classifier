import pickle
from typing import List


class CharTokenizer:
    def __init__(self, max_length: int = 32):
        self.max_length = max_length
        self.char2idx = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<CLS>': 2
        }
        self.idx2char = {0: '<PAD>', 1: '<UNK>', 2: '<CLS>'}
        self.vocab_size = 3

    def fit(self, usernames: List[str]):
        unique_chars = set()
        for username in usernames:
            unique_chars.update(username.lower())

        for char in sorted(unique_chars):
            if char not in self.char2idx:
                self.char2idx[char] = self.vocab_size
                self.idx2char[self.vocab_size] = char
                self.vocab_size += 1

        print(f"✅ Tokenizer built!")
        print(f"   Vocab size: {self.vocab_size}")
        print(f"   Sample chars: {list(self.char2idx.keys())[3:23]}")

    def encode(self, username: str) -> List[int]:
        username = username.lower()
        tokens = [self.char2idx['<CLS>']]

        for char in username[:self.max_length - 1]:
            tokens.append(self.char2idx.get(char, self.char2idx['<UNK>']))

        while len(tokens) < self.max_length:
            tokens.append(self.char2idx['<PAD>'])

        return tokens

    def decode(self, tokens: List[int]) -> str:

        chars = []
        for token_id in tokens:
            char = self.idx2char.get(token_id, '<UNK>')
            if char not in ['<PAD>', '<CLS>', '<UNK>']:
                chars.append(char)
        return ''.join(chars)

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"💾 Tokenizer saved to {path}")

    @staticmethod
    def load(path: str):
        with open(path, 'rb') as f:
            tokenizer = pickle.load(f)
        print(f"📂 Tokenizer loaded from {path}")
        return tokenizer