import json
from typing import List, Dict, Any, Optional

from pdf_hierarchy.metadata.base import BaseEnricher
from pdf_hierarchy.embeddings.generator import EmbeddingGenerator

class Level2Enricher(BaseEnricher):
    def __init__(
        self,
        gemini_client: Optional[Any] = None,
        embedding_generator: Optional[EmbeddingGenerator] = None
    ):
        self.client = gemini_client
        self.embedding_generator = embedding_generator

    def enrich(self, sections: List[Dict[str, Any]], batch_size: int = 15):
        """
        Enriches a list of section nodes with Gemini summaries, concepts, and keywords.
        Uses section titles and child subheadings instead of full text to minimize costs.
        """
        if not self.client:
            for s in sections:
                s["summary"] = s.get("content", "")[:150]
                s["keywords"] = []
                s["concepts"] = []
            return
            
        for i in range(0, len(sections), batch_size):
            batch = sections[i:i+batch_size]
            batch_data = []
            for idx, s in enumerate(batch):
                subheadings = [child["title"] for child in s.get("children", [])]
                snippet = s.get("content", "")[:200]
                batch_data.append({
                    "id": idx,
                    "heading": s["title"],
                    "subheadings": subheadings,
                    "context_snippet": snippet if not subheadings else ""
                })
                
            prompt = f"""For each of the following sections/chapters of a document, generate:
1. A concise summary of the section (max 2 sentences) based on its heading and subheadings (or context snippet).
2. Up to 5 key concepts discussed.
3. Up to 5 keywords.

Input Sections:
{json.dumps(batch_data, indent=2)}

Respond with a JSON object containing a 'sections' key which maps to a list of objects. Each object must have:
- 'id': matches the input ID
- 'summary': the section summary
- 'concepts': list of concepts
- 'keywords': list of keywords

Ensure you return results for all input sections.
"""
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config={"response_mime_type": "application/json"}
                )
                res_data = json.loads(response.text.strip())
                sections_res = res_data.get("sections", [])
                
                res_by_id = {item["id"]: item for item in sections_res if "id" in item}
                for idx, s in enumerate(batch):
                    res_item = res_by_id.get(idx)
                    if res_item:
                        s["summary"] = res_item.get("summary", "")
                        s["keywords"] = res_item.get("keywords", [])
                        s["concepts"] = res_item.get("concepts", [])
                    else:
                        s["summary"] = s.get("content", "")[:150]
                        s["keywords"] = []
                        s["concepts"] = []
            except Exception as e:
                print(f"[ERROR] Level 2 enrichment batch failed: {e}. Using fallback.")
                for s in batch:
                    s["summary"] = s.get("content", "")[:150]
                    s["keywords"] = []
                    s["concepts"] = []

    def compute_embeddings(self, sections: List[Dict[str, Any]]):
        """
        Computes Level 2 embeddings for the sections.
        """
        if not self.embedding_generator:
            return
            
        for node in sections:
            heading = node["title"]
            summary = node.get("summary", "")
            keywords = ", ".join(node.get("keywords", []))
            concepts = ", ".join(node.get("concepts", []))
            l2_text = f"Heading: {heading}\nSection summary: {summary}\nKeywords: {keywords}\nConcepts: {concepts}"
            node["embedding"] = self.embedding_generator.encode([l2_text])[0]
