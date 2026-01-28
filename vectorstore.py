"""
vectorstore.py
Simple vector store using word matching and cosine similarity for retrieval.
Pure Python implementation - no external ML libraries required.
"""

from typing import List, Dict, Tuple
import math
from collections import Counter


class VectorStore:
    """
    Simple vector store using word frequencies and cosine similarity.
    Pure Python implementation without sklearn.
    """
    
    def __init__(self):
        """Initialize the vector store."""
        self.metadatas = []
        self.word_vectors = []
        self.vocab = set()
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you',
            'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who', 'when', 'where',
            'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more', 'most',
            'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'same', 'so',
            'than', 'too', 'very', 'as', 'if', 'then'
        }
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization - split on whitespace and lowercase."""
        # Split on whitespace and punctuation, convert to lowercase
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        # Filter out stop words
        return [t for t in tokens if t not in self.stop_words and len(t) > 2]
    
    def _compute_vector(self, text: str) -> Dict[str, float]:
        """
        Compute word frequency vector for text.
        Returns dict mapping word to count.
        """
        tokens = self._tokenize(text)
        counts = Counter(tokens)
        # Normalize by document length
        total = sum(counts.values())
        if total == 0:
            return {}
        return {word: count / total for word, count in counts.items()}
    
    def _cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """
        Compute cosine similarity between two word frequency vectors.
        """
        # Get all words in either vector
        all_words = set(vec1.keys()) | set(vec2.keys())
        
        if not all_words:
            return 0.0
        
        # Compute dot product
        dot_product = sum(vec1.get(w, 0) * vec2.get(w, 0) for w in all_words)
        
        # Compute magnitudes
        mag1 = math.sqrt(sum(v * v for v in vec1.values()))
        mag2 = math.sqrt(sum(v * v for v in vec2.values()))
        
        if mag1 == 0 or mag2 == 0:
            return 0.0
        
        return dot_product / (mag1 * mag2)
    
    def add_chunks(self, chunks: List[Dict]):
        """
        Build word frequency vectors from chunks and store metadata.
        
        Args:
            chunks: List of dicts with keys: chunk_id, source_file, chunk_text
        """
        self.metadatas = chunks
        self.word_vectors = []
        
        for chunk in chunks:
            vector = self._compute_vector(chunk['chunk_text'])
            self.word_vectors.append(vector)
            self.vocab.update(vector.keys())
        
        print(f"Built word frequency index with {len(self.metadatas)} chunks")
        print(f"Vocabulary size: {len(self.vocab)} unique words")
    
    def search(self, query: str, k: int = 3) -> List[Tuple[float, Dict]]:
        """
        Search for the k most similar chunks.
        
        Args:
            query: Query text
            k: Number of results to return
        
        Returns:
            List of tuples: (score, metadata_dict) sorted by score descending
        """
        if not self.metadatas or not self.word_vectors:
            return []
        
        # Compute query vector
        query_vector = self._compute_vector(query)
        
        if not query_vector:
            # Empty query after filtering
            return []
        
        # Compute similarities with all chunks
        similarities = []
        for i, chunk_vector in enumerate(self.word_vectors):
            score = self._cosine_similarity(query_vector, chunk_vector)
            similarities.append((score, i))
        
        # Sort by score descending and get top k
        similarities.sort(reverse=True, key=lambda x: x[0])
        
        results = []
        for score, idx in similarities[:k]:
            results.append((score, self.metadatas[idx]))
        
        return results
