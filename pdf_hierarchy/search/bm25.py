import math
import re
from typing import List, Dict, Any

class BM25:
    def __init__(self, b: float = 0.75, k1: float = 1.5):
        self.b = b
        self.k1 = k1
        self.doc_len = []
        self.avg_doc_len = 0.0
        self.doc_freqs = []
        self.idf = {}
        self.corpus_size = 0
        
    def _tokenize(self, text: str) -> List[str]:
        # Lowercase, preserve internal hyphens and dots for exact codes (e.g. SKU-123, 404.1)
        text = text.lower()
        tokens = re.findall(r'\b[a-z0-9]+(?:[-.][a-z0-9]+)*\b', text)
        return tokens

    def fit(self, corpus: List[str]):
        self.corpus_size = len(corpus)
        self.doc_len = []
        self.doc_freqs = []
        
        # Word -> document frequency
        df = {}
        
        for doc in corpus:
            tokens = self._tokenize(doc)
            self.doc_len.append(len(tokens))
            
            # Count word frequencies in document
            frequencies = {}
            for t in tokens:
                frequencies[t] = frequencies.get(t, 0) + 1
            self.doc_freqs.append(frequencies)
            
            # Update doc frequency
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1
                
        self.avg_doc_len = sum(self.doc_len) / max(1, self.corpus_size)
        
        # Calculate IDF
        for word, freq in df.items():
            # BM25 IDF formulation
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            
    def score(self, query: str) -> List[float]:
        query_tokens = self._tokenize(query)
        scores = []
        
        for idx in range(self.corpus_size):
            score = 0.0
            doc_freq = self.doc_freqs[idx]
            d_len = self.doc_len[idx]
            
            for token in query_tokens:
                if token not in self.idf:
                    continue
                tf = doc_freq.get(token, 0)
                # BM25 formula
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (d_len / self.avg_doc_len))
                score += self.idf[token] * (numerator / denominator)
                
            scores.append(score)
            
        return scores
