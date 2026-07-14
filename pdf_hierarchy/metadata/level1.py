import json
from typing import Dict, Any, Optional

from pdf_hierarchy.metadata.base import BaseEnricher
from pdf_hierarchy.embeddings.generator import EmbeddingGenerator

class Level1Enricher(BaseEnricher):
    def __init__(
        self,
        gemini_client: Optional[Any] = None,
        embedding_generator: Optional[EmbeddingGenerator] = None
    ):
        self.client = gemini_client
        self.embedding_generator = embedding_generator

    def enrich(self, title: str, content: str) -> Dict[str, Any]:
        """
        Extracts author, summary, topics, and keywords.
        Uses headings from the markdown content as topics, and uses Gemini
        to get the summary and keywords based on these topics to minimize tokens.
        """
        # Parse section headings from the markdown content
        lines = content.splitlines()
        topics = [line.strip().lstrip("#").strip() for line in lines if line.strip().startswith("#")]
        # Keep only the first 100 topics to prevent exceeding prompt limits
        topics = topics[:100]

        if not self.client:
            return {
                "author": "Unknown",
                "summary": f"Document titled: {title}",
                "topics": topics,
                "keywords": []
            }
        
        prompt = f"""Analyze the list of section headings from a document/book to generate document-level metadata.
Title: {title}

Section Headings:
{json.dumps(topics, indent=2)}

Generate a concise representation in JSON format with exactly these keys:
- 'author': Name of the author(s) or 'Unknown'
- 'summary': A concise summary of the entire document (max 3 sentences)
- 'keywords': A list of up to 10 keywords

Example response:
{{
  "author": "David Allen",
  "summary": "Explains stress-free productivity techniques.",
  "keywords": ["gtd", "inbox", "next actions"]
}}
"""
        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={"response_mime_type": "application/json"}
            )
            res_data = json.loads(response.text.strip())
            return {
                "author": res_data.get("author", "Unknown"),
                "summary": res_data.get("summary", f"Document titled: {title}"),
                "topics": topics,
                "keywords": res_data.get("keywords", [])
            }
        except Exception as e:
            print(f"[ERROR] Level 1 enrichment failed: {e}. Using fallback.")
            return {
                "author": "Unknown",
                "summary": f"Document titled: {title}",
                "topics": topics,
                "keywords": []
            }

    def compute_embedding(self, title: str, metadata: Dict[str, Any]) -> Optional[list]:
        """
        Computes the Level 1 embedding using the embedding generator.
        """
        if not self.embedding_generator:
            return None
            
        topics_str = ", ".join(metadata.get('topics', []))
        keywords_str = ", ".join(metadata.get('keywords', []))
        l1_text = f"Title: {title}\nAuthor: {metadata.get('author', 'Unknown')}\nSummary: {metadata.get('summary', '')}\nTopics: {topics_str}\nKeywords: {keywords_str}"
        
        return self.embedding_generator.encode([l1_text])[0]
