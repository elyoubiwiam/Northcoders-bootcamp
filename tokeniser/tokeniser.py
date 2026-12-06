import string
from typing import List
from typing import Dict, List
from typing import Dict, List, Tuple


class Tokeniser:
    def tokenise(self, text: str) -> List[str]:
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        return text.split()

    def count_tokens(self, tokens: List[str]) -> Dict[str, int]:
        counts = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        return counts

    def sort_vocab(self, token_counts: Dict[str, int]) -> List[Tuple[str, int]]:
        return sorted(token_counts.items(), key=lambda item: item[1], reverse=True)