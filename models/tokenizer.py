import json
import re
from pathlib import Path

import torch


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def get_symbol_pairs(word):
    pairs = set()
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


def normalize_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


class CLIPBPETokenizer:
    def __init__(self, vocab_path: Path, merges_path: Path, max_len: int = 77):
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.encoder = json.load(f)
        with open(merges_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if lines and lines[0].startswith("#version"):
            lines = lines[1:]
        merges = [tuple(line.split()) for line in lines]
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.byte_encoder = bytes_to_unicode()
        self.cache = {
            "<|startoftext|>": "<|startoftext|>",
            "<|endoftext|>": "<|endoftext|>",
        }
        self.pattern = re.compile(
            r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",
            re.IGNORECASE,
        )
        self.bos_id = self.encoder["<|startoftext|>"]
        self.eos_id = self.encoder["<|endoftext|>"]
        self.max_len = max_len

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = get_symbol_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if j < len(word) - 1 and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_symbol_pairs(word)
        result = " ".join(word)
        self.cache[token] = result
        return result

    def encode(self, text: str, max_len: int | None = None):
        limit = self.max_len if max_len is None else max_len
        token_ids = [self.bos_id]
        for match in re.findall(self.pattern, normalize_text(text)):
            encoded = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for sub in self.bpe(encoded).split(" "):
                if sub in self.encoder:
                    token_ids.append(self.encoder[sub])
        token_ids = token_ids[: limit - 1]
        token_ids.append(self.eos_id)
        if len(token_ids) < limit:
            token_ids.extend([self.eos_id] * (limit - len(token_ids)))
        return token_ids

    def encode_batch(self, texts: list[str], max_len: int | None = None):
        return torch.tensor([self.encode(t, max_len=max_len) for t in texts], dtype=torch.long)
