"""Find the pieces of the knowledge documents that match a message."""

import logging
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def chunk_text(text, size=100, overlap=20):
    """Split text into chunks of words that overlap slightly."""
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def load_chunks(path):
    """Read a .txt file, or every .txt file in a folder, as chunks."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.txt"))
    elif path.is_file() and path.suffix.lower() == ".txt":
        files = [path]
    else:
        raise ValueError(f"{path} is not a .txt file or a folder.")

    chunks = []
    for file in files:
        chunks.extend(chunk_text(file.read_text(encoding="utf-8")))
    if not chunks:
        raise ValueError(f"There is no text to read in {path}.")
    return chunks


class Retriever:
    def __init__(self, chunks, model=None):
        if model is None:
            # Imported here so the tests can run without loading the model.
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(EMBEDDING_MODEL)
        self._model = model
        self._chunks = chunks
        self._embeddings = model.encode(chunks)

    def search(self, query, top_k=3):
        """Return the chunks closest in meaning to the query, best first."""
        query_embedding = self._model.encode([query])
        scores = cosine_similarity(query_embedding, self._embeddings)[0]
        best = scores.argsort()[::-1][:top_k]
        for i in best:
            logger.debug("Retrieved (%.2f): %s", scores[i], self._chunks[i])
        return [self._chunks[i] for i in best]