"""Text preparation shared by training and prediction."""

import re

NEGATIONS = {
    "not", "no", "never", "dont", "didnt", "doesnt", "isnt", "wasnt", "arent",
    "cant", "couldnt", "wont", "wouldnt", "shouldnt", "havent", "aint",
}
# Words to look past, so "not feeling very happy" still marks "happy".
FILLERS = {"a", "an", "the", "very", "so", "really", "too", "that", "be",
           "being", "feel", "feeling", "at"}


def normalise(text):
    """Lowercase, remove apostrophes and mark the word that follows a negation."""
    text = text.lower().replace("'", "").replace("’", "")
    words = []
    negate = False
    for word in re.findall(r"\w+|[.,!?;]", text):
        if word in NEGATIONS:
            negate = True
        elif not word[0].isalnum():
            negate = False  # a negation stops at punctuation
        elif negate and word not in FILLERS:
            word = f"not_{word}"
            negate = False
        words.append(word)
    return " ".join(words)