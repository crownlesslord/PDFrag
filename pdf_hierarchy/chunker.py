from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from pdf_hierarchy.chunking.text_splitter import HierarchySplitter
from pdf_hierarchy.chunking.level1_enricher import Level1Enricher
from pdf_hierarchy.chunking.level2_enricher import Level2Enricher
from pdf_hierarchy.chunking.level3_enricher import Level3Enricher

class HierarchyChunker:
    def __init__(
        self,
        markdown_file: str = "output_hierarchy.md",
        tree_json: str = "data/tree.json",
        chunks_json: str = "data/chunks.json",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.markdown_file = Path(markdown_file)
        self.model_name = model_name

    def process(
        self,
        book_filename: str = "",
        book_title: str = "",
        metadata: Dict[str, Any] = None,
        print_preview: bool = True,
        save_to_json: bool = True,
        segmentation_strategy: str = "semantic",
        gemini_client: Optional[Any] = None
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        splitter = HierarchySplitter(model_name=self.model_name)
        target_file = self.markdown_file
        if not target_file.exists():
            # Try fallback to raw
            raw_path = target_file.parent / f"raw_{target_file.name}"
            if raw_path.exists():
                target_file = raw_path
            else:
                raise FileNotFoundError(f"Markdown file not found: {self.markdown_file} or {raw_path}")
            
        markdown_content = target_file.read_text(encoding="utf-8")
        
        tree = splitter.parse_markdown_to_tree(markdown_content)
        if not tree:
            if segmentation_strategy == "semantic":
                tree = splitter.build_semantic_segment_tree(markdown_content, book_title, gemini_client=gemini_client)
            else:
                tree = splitter.build_page_fallback_tree(markdown_content, book_title)
                
        chunks = splitter.flatten_tree(tree, book_filename=book_filename, book_title=book_title, metadata=metadata)
        
        # Level 1 Enrichment
        l1_enricher = Level1Enricher(gemini_client=gemini_client, embedding_model=splitter.model)
        doc_metadata = l1_enricher.enrich(book_title, markdown_content)
        if metadata is None:
            metadata = {}
        metadata.update(doc_metadata)
        
        l1_emb = l1_enricher.compute_embedding(book_title, metadata)
        metadata["embedding"] = l1_emb
        
        # Level 2 Enrichment
        l2_enricher = Level2Enricher(gemini_client=gemini_client, embedding_model=splitter.model)
        sections_list = []
        splitter.collect_sections(tree, sections_list)
        l2_enricher.enrich(sections_list)
        l2_enricher.compute_embeddings(sections_list)
        
        # Level 3 Enrichment
        l3_enricher = Level3Enricher(gemini_client=gemini_client, embedding_model=splitter.model)
        l3_enricher.enrich(chunks)
        l3_enricher.compute_embeddings(chunks)
        
        return tree, chunks
