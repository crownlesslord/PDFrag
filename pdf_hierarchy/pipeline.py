import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from sentence_transformers import SentenceTransformer

from pdf_hierarchy.extraction import HierarchyExtractor, HierarchyOptimizer
from pdf_hierarchy.chunking import HierarchySplitter, Level1Enricher, Level2Enricher, Level3Enricher
from pdf_hierarchy.storage import CheckpointManager, save_document_tree, save_document_chunks, init_db

class IngestionPipeline:
    def __init__(
        self,
        pdf_dir: str = "inputs",
        output_dir: str = "output_hierarchies",
        gemini_client: Optional[Any] = None,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        segmentation_strategy: str = "semantic"
    ):
        self.pdf_dir = Path(pdf_dir)
        self.output_dir = Path(output_dir)
        self.client = gemini_client
        self.model_name = embedding_model_name
        self.segmentation_strategy = segmentation_strategy
        
        self.checkpoint_manager = CheckpointManager()
        self._model = None
        
        # Ensure database and tables exist
        init_db()

    @property
    def model(self):
        if self._model is None:
            print(f"Loading embedding model '{self.model_name}'...")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def run_all(self):
        """
        Runs the full ingestion pipeline for all PDF files in the directory.
        Resumes from the last successful checkpoint for each file.
        """
        if not self.pdf_dir.exists():
            print(f"[ERROR] PDF directory '{self.pdf_dir}' does not exist.")
            return

        pdf_files = sorted(list(self.pdf_dir.glob("*.pdf")))
        if not pdf_files:
            print(f"[INFO] No PDF files found in '{self.pdf_dir}'.")
            return

        print(f"[Pipeline] Found {len(pdf_files)} PDF files to process.")
        
        for idx, pdf_path in enumerate(pdf_files, 1):
            filename = pdf_path.name
            print(f"\n[{idx}/{len(pdf_files)}] Processing: {filename}")
            try:
                self.run_for_file(pdf_path)
            except Exception as e:
                print(f"[ERROR] Failed processing {filename}: {e}")

    def run_for_file(self, pdf_path: Path, target_stage: Optional[str] = None, run_only: bool = False):
        """
        Runs ingestion stages for a single PDF.
        Supports executing up to a specific target_stage or running end-to-end.
        Also supports executing ONLY a single target_stage in isolation when run_only=True.
        """
        filename = pdf_path.name
        status = self.checkpoint_manager.get_status(filename)
        print(f"Current status of '{filename}': {status}")
        
        # Prepare paths
        output_md = self.output_dir / f"{pdf_path.stem}_hierarchy.md"
        raw_md = self.output_dir / f"raw_{pdf_path.stem}_hierarchy.md"

        if run_only:
            if not target_stage:
                print("[ERROR] run_only requires a target_stage to be specified.")
                return
                
            print(f"[Pipeline] Running ONLY stage '{target_stage}' for '{filename}'...")
            
            # STAGE 1
            if target_stage == "extract-raw":
                print("[Stage 1] Extracting raw Markdown, tables, and images using Docling...")
                extractor = HierarchyExtractor(
                    pdf_path=str(pdf_path),
                    output_md=str(output_md)
                )
                extractor.process()
                self.checkpoint_manager.set_status(filename, "DOCLING_EXTRACTED")
                return
                
            # STAGE 2
            elif target_stage == "optimize-hierarchy":
                print("[Stage 2] Optimizing document hierarchy using Gemini...")
                optimizer = HierarchyOptimizer(
                    gemini_key=None,
                    model_name="gemini-2.5-flash"
                )
                optimizer.optimize(raw_md, output_md)
                self.checkpoint_manager.set_status(filename, "HIERARCHY_OPTIMIZED")
                return
                
            # STAGE 3
            elif target_stage == "split-chunks":
                print("[Stage 3] Parsing markdown into section tree & raw chunks...")
                splitter = HierarchySplitter(model_name=self.model_name)
                target_md = output_md if output_md.exists() else raw_md
                if not target_md.exists():
                    raise FileNotFoundError(f"Markdown file not found: {output_md} or {raw_md}")
                
                markdown_content = target_md.read_text(encoding="utf-8")
                tree = splitter.parse_markdown_to_tree(markdown_content)
                if not tree:
                    if self.segmentation_strategy == "semantic":
                        tree = splitter.build_semantic_segment_tree(markdown_content, pdf_path.stem, gemini_client=self.client)
                    else:
                        tree = splitter.build_page_fallback_tree(markdown_content, pdf_path.stem)
                        
                chunks = splitter.flatten_tree(tree, book_filename=filename, book_title=pdf_path.stem, metadata={})
                
                temp_tree_path = self.output_dir / f"{pdf_path.stem}_tree_temp.json"
                temp_chunks_path = self.output_dir / f"{pdf_path.stem}_chunks_temp.json"
                
                import json
                with open(temp_tree_path, "w", encoding="utf-8") as f:
                    json.dump(tree, f, indent=4, ensure_ascii=False)
                with open(temp_chunks_path, "w", encoding="utf-8") as f:
                    json.dump(chunks, f, indent=4, ensure_ascii=False)
                    
                self.checkpoint_manager.set_status(filename, "CHUNKS_SPLIT", {
                    "temp_tree": str(temp_tree_path),
                    "temp_chunks": str(temp_chunks_path)
                })
                return
                
            # STAGE 4
            elif target_stage == "enrich-level1":
                print("[Stage 4] Generating Level 1 (Document) metadata...")
                target_md = output_md if output_md.exists() else raw_md
                if not target_md.exists():
                    raise FileNotFoundError(f"Markdown file not found: {target_md}")
                markdown_content = target_md.read_text(encoding="utf-8")
                
                metadata = self.checkpoint_manager.get_metadata(filename)
                
                l1_enricher = Level1Enricher(gemini_client=self.client, embedding_model=self.model)
                doc_metadata = l1_enricher.enrich(pdf_path.stem, markdown_content)
                l1_emb = l1_enricher.compute_embedding(pdf_path.stem, doc_metadata)
                doc_metadata["embedding"] = l1_emb
                
                metadata["doc_metadata"] = doc_metadata
                self.checkpoint_manager.set_status(filename, "LEVEL1_ENRICHED", metadata)
                return
                
            # STAGE 5
            elif target_stage == "enrich-level2":
                print("[Stage 5] Generating Level 2 (Section/Chapter) metadata...")
                metadata = self.checkpoint_manager.get_metadata(filename)
                temp_tree_path = Path(metadata.get("temp_tree", ""))
                if not temp_tree_path.exists():
                    raise FileNotFoundError(f"Temp tree path does not exist: {temp_tree_path}")
                    
                import json
                with open(temp_tree_path, "r", encoding="utf-8") as f:
                    tree = json.load(f)
                    
                splitter = HierarchySplitter(model_name=self.model_name)
                l2_enricher = Level2Enricher(gemini_client=self.client, embedding_model=self.model)
                
                sections_list = []
                splitter.collect_sections(tree, sections_list)
                l2_enricher.enrich(sections_list)
                l2_enricher.compute_embeddings(sections_list)
                
                doc_metadata = metadata.get("doc_metadata", {})
                save_document_tree(
                    filename=filename,
                    title=pdf_path.stem,
                    owner_id=1,
                    scope="general",
                    metadata=doc_metadata,
                    tree=tree
                )
                
                with open(temp_tree_path, "w", encoding="utf-8") as f:
                    json.dump(tree, f, indent=4, ensure_ascii=False)
                    
                self.checkpoint_manager.set_status(filename, "LEVEL2_ENRICHED", metadata)
                return
                
            # STAGE 6
            elif target_stage == "enrich-level3":
                print("[Stage 6] Generating Level 3 (Chunk) summaries...")
                metadata = self.checkpoint_manager.get_metadata(filename)
                temp_tree_path = Path(metadata.get("temp_tree", ""))
                temp_chunks_path = Path(metadata.get("temp_chunks", ""))
                if not temp_chunks_path.exists():
                    raise FileNotFoundError(f"Temp chunks path does not exist: {temp_chunks_path}")
                    
                import json
                with open(temp_chunks_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)
                    
                l3_enricher = Level3Enricher(gemini_client=self.client, embedding_model=self.model)
                l3_enricher.enrich(chunks)
                l3_enricher.compute_embeddings(chunks)
                
                save_document_chunks(filename, chunks)
                
                if temp_tree_path.exists():
                    os.remove(temp_tree_path)
                if temp_chunks_path.exists():
                    os.remove(temp_chunks_path)
                    
                self.checkpoint_manager.set_status(filename, "COMPLETED")
                print(f"[Pipeline] '{filename}' successfully completed Stage 6 (Level 3 Enrichment)!")
                return
                
            else:
                print(f"[ERROR] Stage '{target_stage}' is not a valid individual stage.")
                return

        if status == "COMPLETED" and not target_stage:
            print(f"[Pipeline] '{filename}' is already fully processed. Skipping.")
            return

        # ----------------------------------------------------
        # STAGE 1: Docling Raw Extraction
        # ----------------------------------------------------
        if status == "PENDING":
            print("[Stage 1] Extracting raw Markdown, tables, and images using Docling...")

            extractor = HierarchyExtractor(
                pdf_path=str(pdf_path),
                output_md=str(output_md)
            )
            raw_md = extractor.process()
            self.checkpoint_manager.set_status(filename, "DOCLING_EXTRACTED")
            status = "DOCLING_EXTRACTED"
            
        if target_stage == "extract-raw":
            return

        # ----------------------------------------------------
        # STAGE 2: Gemini Hierarchy Optimization
        # ----------------------------------------------------
        if status == "DOCLING_EXTRACTED":
            print("[Stage 2] Optimizing document hierarchy using Gemini...")
            optimizer = HierarchyOptimizer(
                gemini_key=None,  # Will fallback to env/global default key
                model_name="gemini-2.5-flash"
            )
            optimizer.optimize(raw_md, output_md)
            self.checkpoint_manager.set_status(filename, "HIERARCHY_OPTIMIZED")
            status = "HIERARCHY_OPTIMIZED"

        if target_stage == "optimize-hierarchy":
            return

        # ----------------------------------------------------
        # STAGE 3: Local Markdown Parsing & Chunk Splitting
        # ----------------------------------------------------
        # At this stage, we need to load or split chunks
        splitter = HierarchySplitter(model_name=self.model_name)
        
        # We need a way to pass trees and chunks across enrichment stages.
        # We will cache them using checkpoint metadata.
        metadata = self.checkpoint_manager.get_metadata(filename)
        
        if status == "HIERARCHY_OPTIMIZED":
            print("[Stage 3] Parsing markdown into section tree & raw chunks...")
            target_md = output_md if output_md.exists() else raw_md
            if not target_md.exists():
                raise FileNotFoundError(f"Markdown file not found: {output_md} or {raw_md}")
            
            markdown_content = target_md.read_text(encoding="utf-8")
            
            tree = splitter.parse_markdown_to_tree(markdown_content)
            if not tree:
                if self.segmentation_strategy == "semantic":
                    tree = splitter.build_semantic_segment_tree(markdown_content, pdf_path.stem, gemini_client=self.client)
                else:
                    tree = splitter.build_page_fallback_tree(markdown_content, pdf_path.stem)
                    
            chunks = splitter.flatten_tree(tree, book_filename=filename, book_title=pdf_path.stem, metadata={})
            
            # Cache the tree and chunks locally in memory/JSON for subsequent enrichments
            temp_tree_path = self.output_dir / f"{pdf_path.stem}_tree_temp.json"
            temp_chunks_path = self.output_dir / f"{pdf_path.stem}_chunks_temp.json"
            
            with open(temp_tree_path, "w", encoding="utf-8") as f:
                json.dump(tree, f, indent=4, ensure_ascii=False)
            with open(temp_chunks_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, indent=4, ensure_ascii=False)
                
            self.checkpoint_manager.set_status(filename, "CHUNKS_SPLIT", {
                "temp_tree": str(temp_tree_path),
                "temp_chunks": str(temp_chunks_path)
            })
            status = "CHUNKS_SPLIT"
            metadata = self.checkpoint_manager.get_metadata(filename)

        if target_stage == "split-chunks":
            return

        # Load cached trees and chunks
        temp_tree_path = Path(metadata.get("temp_tree", ""))
        temp_chunks_path = Path(metadata.get("temp_chunks", ""))
        
        if not temp_tree_path.exists() or not temp_chunks_path.exists():
            # If temp cache is lost, rollback to optimized stage to recreate
            self.checkpoint_manager.set_status(filename, "HIERARCHY_OPTIMIZED")
            self.run_for_file(pdf_path, target_stage)
            return

        import json
        with open(temp_tree_path, "r", encoding="utf-8") as f:
            tree = json.load(f)
        with open(temp_chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        # ----------------------------------------------------
        # STAGE 4: Level 1 Document Enrichment
        # ----------------------------------------------------
        if status == "CHUNKS_SPLIT":
            print("[Stage 4] Generating Level 1 (Document) metadata...")
            target_md = output_md if output_md.exists() else raw_md
            if not target_md.exists():
                raise FileNotFoundError(f"Markdown file not found: {target_md}")
            markdown_content = target_md.read_text(encoding="utf-8")
            
            l1_enricher = Level1Enricher(gemini_client=self.client, embedding_model=self.model)
            doc_metadata = l1_enricher.enrich(pdf_path.stem, markdown_content)
            
            l1_emb = l1_enricher.compute_embedding(pdf_path.stem, doc_metadata)
            doc_metadata["embedding"] = l1_emb
            
            # Update cache files and metadata status
            metadata["doc_metadata"] = doc_metadata
            self.checkpoint_manager.set_status(filename, "LEVEL1_ENRICHED", metadata)
            status = "LEVEL1_ENRICHED"

        if target_stage == "enrich-level1":
            return

        # ----------------------------------------------------
        # STAGE 5: Level 2 Section/Chapter Enrichment
        # ----------------------------------------------------
        if status == "LEVEL1_ENRICHED":
            print("[Stage 5] Generating Level 2 (Section/Chapter) metadata...")
            l2_enricher = Level2Enricher(gemini_client=self.client, embedding_model=self.model)
            
            sections_list = []
            splitter.collect_sections(tree, sections_list)
            l2_enricher.enrich(sections_list)
            l2_enricher.compute_embeddings(sections_list)
            
            # Register document tree structure and section metadata in SQL
            doc_metadata = metadata.get("doc_metadata", {})
            save_document_tree(
                filename=filename,
                title=pdf_path.stem,
                owner_id=1,  # Default admin owner
                scope="general",
                metadata=doc_metadata,
                tree=tree
            )
            
            # Save updated tree back to temp cache
            with open(temp_tree_path, "w", encoding="utf-8") as f:
                json.dump(tree, f, indent=4, ensure_ascii=False)
                
            self.checkpoint_manager.set_status(filename, "LEVEL2_ENRICHED", metadata)
            status = "LEVEL2_ENRICHED"

        if target_stage == "enrich-level2":
            return

        # ----------------------------------------------------
        # STAGE 6: Level 3 Semantic Chunk Enrichment & Persistence
        # ----------------------------------------------------
        if status == "LEVEL2_ENRICHED":
            print("[Stage 6] Generating Level 3 (Chunk) summaries...")
            l3_enricher = Level3Enricher(gemini_client=self.client, embedding_model=self.model)
            
            l3_enricher.enrich(chunks)
            l3_enricher.compute_embeddings(chunks)
            
            # Save final chunks into SQL database
            save_document_chunks(filename, chunks)
            
            # Clean up temp cache files
            if temp_tree_path.exists():
                os.remove(temp_tree_path)
            if temp_chunks_path.exists():
                os.remove(temp_chunks_path)
                
            # Finalize checkpoint status
            self.checkpoint_manager.set_status(filename, "COMPLETED")
            print(f"[Pipeline] '{filename}' successfully ingested end-to-end!")
