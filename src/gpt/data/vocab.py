from typing import Dict, List, Tuple


class Vocab:
    @staticmethod
    def build_vocab(text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
        vocab = sorted(set(text))
        stoi = {char: i for i, char in enumerate(vocab)}
        itos = {i: char for char, i in stoi.items()}
        return stoi, itos

    @staticmethod
    def encode(text: str, stoi: Dict[str, int]) -> List[int]:
        return [stoi[char] for char in text]

    @staticmethod
    def decode(ids: List[int], itos: Dict[int, str]) -> str:
        return "".join(itos[token_id] for token_id in ids)
