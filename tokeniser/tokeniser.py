import string
from typing import List


class Tokeniser:
    def tokenise(self, text: str) -> List[str]:
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        return text.split()