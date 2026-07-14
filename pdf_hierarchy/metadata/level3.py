from typing import List, Dict, Any, Optional

from pdf_hierarchy.metadata.base import BaseEnricher
from pdf_hierarchy.embeddings.generator import EmbeddingGenerator

class Level3Enricher(BaseEnricher):
    def __init__(
        self,
        gemini_client: Optional[Any] = None,
        embedding_generator: Optional[EmbeddingGenerator] = None
    ):
        self.client = gemini_client
        self.embedding_generator = embedding_generator

    def enrich(self, chunks: List[Dict[str, Any]], batch_size: int = 20):
        """
        No Gemini calls for level 3. Initialize summary to empty.
        """
        for c in chunks:
            c["summary"] = ""

    def compute_embeddings(self, chunks: List[Dict[str, Any]]):
        """
        Formats chunks into the Enriched Text Representation and computes embeddings.
        """
        if not self.embedding_generator:
            return
            
        for chunk in chunks:
            summary = chunk.get("summary", "")
            c_text = chunk["content"]
            # Formatting Level 3 structure without Gemini summary since we only get embedding
            if summary:
                enriched_text = f"Book:\n{chunk['book_title']}\n\nSection:\n{chunk['path_string']}\n\nSummary:\n{summary}\n\nChunk:\n{c_text}"
            else:
                enriched_text = f"Book:\n{chunk['book_title']}\n\nSection:\n{chunk['path_string']}\n\nChunk:\n{c_text}"
            
            chunk["enriched_text"] = enriched_text
            chunk["text"] = enriched_text
            chunk["embedding"] = self.embedding_generator.encode([enriched_text])[0]
