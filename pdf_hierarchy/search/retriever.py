import numpy as np
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from sentence_transformers import SentenceTransformer

from pdf_hierarchy.search.bm25 import BM25
from pdf_hierarchy.embeddings.generator import EmbeddingGenerator

class MultiStageRetriever:
    def __init__(
        self,
        books: List[Dict[str, Any]],
        chunks: List[Dict[str, Any]],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_generator: Optional[EmbeddingGenerator] = None
    ):
        self.books = books
        self.chunks = chunks
        self.model_name = model_name
        self._embedding_generator = embedding_generator
        self._cross_encoder = None
        self.chunk_embeddings = None
        self.bm25 = None
        
        # Precompute chunk mapping for fast lookup
        self.section_to_chunks = {}
        for idx, chunk in enumerate(self.chunks):
            book = chunk.get("book_filename", "")
            path = tuple(chunk.get("path", []))
            key = (book, path)
            if key not in self.section_to_chunks:
                self.section_to_chunks[key] = []
            self.section_to_chunks[key].append(idx)
        self.last_compression_stats = None

    @property
    def embedding_generator(self):
        if self._embedding_generator is None:
            self._embedding_generator = EmbeddingGenerator(self.model_name)
        return self._embedding_generator

    @property
    def cross_encoder(self):
        if self._cross_encoder is None:
            print("Loading Cross-Encoder model 'cross-encoder/ms-marco-MiniLM-L-6-v2'...")
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return self._cross_encoder

    def prepare_embeddings(self):
        """
        Precompute embeddings for all chunks.
        """
        if self.chunk_embeddings is not None:
            return
            
        if not self.chunks:
            print("No chunks available to embed.")
            return

        # Check if they are precomputed in chunk dictionaries
        precomputed = []
        for c in self.chunks:
            if "embedding" in c and c["embedding"] is not None:
                precomputed.append(np.array(c["embedding"], dtype=np.float32))
            else:
                precomputed.append(None)
                
        if all(e is not None for e in precomputed) and len(precomputed) > 0:
            print("Using precomputed chunk embeddings from database.")
            self.chunk_embeddings = np.stack(precomputed)
            return

        print(f"Precomputing embeddings for {len(self.chunks)} chunks...")
        texts = [c["text"] for c in self.chunks]
        embeddings = self.embedding_generator.encode(texts)
        self.chunk_embeddings = np.array(embeddings, dtype=np.float32)
        
        # Populate back to dictionaries so they can be saved/cached
        for idx, emb in enumerate(self.chunk_embeddings):
            self.chunks[idx]["embedding"] = emb.tolist()
            
        print("Chunk embeddings precomputed.")

    def prepare_bm25(self):
        """
        Precompute BM25 index on all chunks.
        """
        if self.bm25 is not None:
            return
        if not self.chunks:
            print("No chunks available for BM25.")
            return
        print(f"Fitting BM25 index on {len(self.chunks)} chunks...")
        self.bm25 = BM25()
        self.bm25.fit([c["text"] for c in self.chunks])
        print("BM25 index fitted.")

    def _matches_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        if not filters:
            return True
        for k, v in filters.items():
            meta_val = metadata.get(k)
            if isinstance(v, list):
                if meta_val not in v:
                    return False
            else:
                if meta_val != v:
                    return False
        return True

    def _hybrid_score(self, candidate_indices: List[int], query: str, alpha: float = 0.5) -> List[float]:
        self.prepare_embeddings()
        self.prepare_bm25()
        
        # 1. Dense scores
        query_embedding = np.array(self.embedding_generator.encode([query])[0])
        candidate_embeddings = self.chunk_embeddings[candidate_indices]
        dense_scores = list(candidate_embeddings @ query_embedding)
        
        # 2. Sparse scores
        all_bm25_scores = self.bm25.score(query)
        sparse_scores = [all_bm25_scores[idx] for idx in candidate_indices]
        
        # 3. Normalize dense scores
        min_dense, max_dense = min(dense_scores), max(dense_scores)
        range_dense = max_dense - min_dense
        if range_dense < 1e-6:
            dense_norm = [1.0] * len(dense_scores)
        else:
            dense_norm = [(s - min_dense) / range_dense for s in dense_scores]
            
        # 4. Normalize sparse scores
        min_sparse, max_sparse = min(sparse_scores), max(sparse_scores)
        range_sparse = max_sparse - min_sparse
        if range_sparse < 1e-6:
            sparse_norm = [1.0] * len(sparse_scores)
        else:
            sparse_norm = [(s - min_sparse) / range_sparse for s in sparse_scores]
            
        # 5. Combine
        hybrid_scores = []
        for d, s in zip(dense_norm, sparse_norm):
            hybrid_scores.append(alpha * d + (1 - alpha) * s)
            
        return hybrid_scores

    def _get_book_description(self, book: Dict[str, Any]) -> str:
        title = book.get("book_title") or book.get("book_filename", "")
        filename = book.get("book_filename", "")
        metadata = book.get("metadata") or {}
        
        meta_parts = []
        for k, v in metadata.items():
            meta_parts.append(f"{k.capitalize()}: {v}")
            
        meta_str = ". ".join(meta_parts)
        desc = f"Book Title: {title}. Filename: {filename}"
        if meta_str:
            desc += f". Metadata: {meta_str}"
        return desc

    def _get_sections_for_book(self, book: Dict[str, Any]) -> List[Tuple[List[str], str]]:
        sections = []
        
        def traverse(node, current_path):
            path = current_path + [node["title"]]
            sections.append((path, " > ".join(path)))
            for child in node.get("children", []):
                traverse(child, path)
                
        for root in book.get("tree", []):
            traverse(root, [])
            
        return sections

    def _get_recursive_content(self, book_filename: str, path: List[str], chunk_id: str = "") -> str:
        book = next((b for b in self.books if b.get("book_filename") == book_filename), None)
        if not book:
            return ""
            
        def find_node(nodes, path_left):
            if not path_left:
                return None
            target = path_left[0]
            for n in nodes:
                if n["title"] == target:
                    if len(path_left) == 1:
                        return n
                    return find_node(n.get("children", []), path_left[1:])
            return None
            
        target_node = find_node(book.get("tree", []), path)
        if not target_node:
            return ""
            
        has_children = len(target_node.get("children", [])) > 0
        
        if not has_children and chunk_id:
            book_chunks = [c for c in self.chunks if c.get("book_filename") == book_filename]
            try:
                idx = next(i for i, c in enumerate(book_chunks) if c.get("chunk_id") == chunk_id)
                collected_parts = []
                for j in range(idx, min(idx + 4, len(book_chunks))):
                    c_text = book_chunks[j].get("content", "").strip()
                    c_path = book_chunks[j].get("path_string", "")
                    if c_text:
                        collected_parts.append(f"### {c_path}\n{c_text}")
                if collected_parts:
                    return "\n\n".join(collected_parts)
            except Exception:
                pass

        collected_parts = []
        
        def collect(node, depth=0):
            prefix = "#" * min(6, node.get("level", depth + 2))
            title = node.get("title", "")
            content = node.get("content", "").strip()
            
            node_text = f"{prefix} {title}\n"
            if content:
                node_text += f"{content}\n"
                
            collected_parts.append(node_text)
            
            for child in node.get("children", []):
                collect(child, depth + 1)
                
        collect(target_node)
        return "\n".join(collected_parts)

    def retrieve(
        self,
        query: str,
        top_books: int = 1,
        top_sections: int = 3,
        top_chunks: int = 5,
        filters: Dict[str, Any] = None,
        alpha: float = 0.5,
        use_reranking: bool = True,
        parent_child_retrieval: bool = True,
        direct_hybrid: bool = False,
        step_by_step: bool = True,
        allowed_filenames: List[str] = None,
        compress_context: bool = False,
        query_processor: Optional[Any] = None,
        token_budget: int = 2000,
        similarity_threshold: float = 0.35,
        hierarchical_strategy: str = "field-based"
    ) -> List[Dict[str, Any]]:
        """
        Performs the hybrid search with multi-stage filtering, reranking, parent-child retrieval and citations.
        """
        if not self.chunks:
            print("No chunks loaded.")
            return []

        filtered_books = [b for b in self.books if self._matches_filters(b.get("metadata") or {}, filters)]
        
        if allowed_filenames is not None:
            filtered_books = [b for b in filtered_books if b.get("book_filename") in allowed_filenames]

        query_lower = query.lower()
        exact_match_books = []
        for b in filtered_books:
            title = b.get("book_title", "").lower()
            filename = b.get("book_filename", "").lower()
            fn_clean = re.sub(r"\.pdf$", "", filename)
            
            if (fn_clean and fn_clean in query_lower) or (title and title in query_lower) or ("resume" in query_lower and "resume" in filename):
                exact_match_books.append(b)
                
        if exact_match_books:
            print(f"[Query Router] Query mentions explicit books: {[eb.get('book_filename') for eb in exact_match_books]}. Filtering search scope.")
            filtered_books = exact_match_books
            
        filtered_book_filenames = {b.get("book_filename") for b in filtered_books}
        
        if not filtered_books:
            print("No books match the specified filters or you do not have permission to access them.")
            return []

        print("\n" + "="*80)
        print("HYBRID RETRIEVAL RUNNING")
        print("="*80)
        print(f"Query  : '{query}'")
        if filters:
            print(f"Filters: {filters}")

        candidates = []

        if step_by_step:
            print("\nRunning Step-by-Step Retrieval Pipeline...")
            
            candidate_indices = [
                idx for idx, c in enumerate(self.chunks)
                if c.get("book_filename") in filtered_book_filenames
            ]
            if not candidate_indices:
                print("No candidate chunks match current filters.")
                return []
                
            self.prepare_embeddings()
            self.prepare_bm25()
            
            query_embedding = np.array(self.embedding_generator.encode([query])[0])
            candidate_embeddings = self.chunk_embeddings[candidate_indices]
            dense_scores = candidate_embeddings @ query_embedding
            
            top_k_count = min(25, len(candidate_indices))
            sorted_candidate_indices = np.argsort(dense_scores)[::-1][:top_k_count]
            
            top_candidates = []
            for rank_idx in sorted_candidate_indices:
                global_idx = candidate_indices[rank_idx]
                top_candidates.append({
                    "global_idx": global_idx,
                    "dense_score": float(dense_scores[rank_idx]),
                    "chunk": self.chunks[global_idx]
                })
                
            print(f"\n--- STEP 1: Selected top {len(top_candidates)} chunks from full corpus via Dense Retrieval ---")
            for idx, cand in enumerate(top_candidates):
                title = cand["chunk"].get("book_title")
                snippet = cand["chunk"].get("text", "")[:100].replace('\n', ' ')
                print(f"  [{idx+1}] Score: {cand['dense_score']:.4f} | Book: {title} | Snippet: {snippet}...")
                
            # Step 2: Hierarchical Clustering (Agglomerative Clustering)
            print(f"\n--- STEP 2: Clustering top {len(top_candidates)} candidates using Hierarchical Clustering ---")
            if len(top_candidates) > 1:
                from sklearn.cluster import AgglomerativeClustering
                top_embs = self.chunk_embeddings[[cand["global_idx"] for cand in top_candidates]]
                num_clusters = min(5, len(top_candidates))
                clusterer = AgglomerativeClustering(n_clusters=num_clusters)
                cluster_labels = clusterer.fit_predict(top_embs)
            else:
                cluster_labels = [0] * len(top_candidates)
                
            for idx, cand in enumerate(top_candidates):
                cand["cluster"] = int(cluster_labels[idx])
                
            cluster_groups = {}
            for cand in top_candidates:
                c = cand["cluster"]
                if c not in cluster_groups:
                    cluster_groups[c] = []
                cluster_groups[c].append(cand)
            for c_id, group in cluster_groups.items():
                print(f"  [*] Cluster {c_id} ({len(group)} chunks):")
                for cand in group:
                    snippet = cand["chunk"].get("text", "")[:80].replace('\n', ' ')
                    print(f"      - Score: {cand['dense_score']:.4f} | Snippet: {snippet}...")
                    
            # Step 3: Reranking using Cross-Encoder & Select top 10 (with cluster diversification)
            print(f"\n--- STEP 3: Reranking candidates and selecting top 10 with cluster diversification ---")
            pairs = [(query, cand["chunk"]["text"]) for cand in top_candidates]
            rerank_scores = self.cross_encoder.predict(pairs)
            
            for idx, score in enumerate(rerank_scores):
                top_candidates[idx]["rerank_score"] = float(score)
                
            cluster_candidates = {}
            for cand in top_candidates:
                c_id = cand["cluster"]
                if c_id not in cluster_candidates:
                    cluster_candidates[c_id] = []
                cluster_candidates[c_id].append(cand)
                
            for c_id in cluster_candidates:
                cluster_candidates[c_id].sort(key=lambda x: x["rerank_score"], reverse=True)
                
            sorted_clusters = sorted(
                cluster_candidates.keys(),
                key=lambda c: cluster_candidates[c][0]["rerank_score"],
                reverse=True
            )
            
            selected_candidates = []
            max_rounds = max(len(cluster_candidates[c]) for c in cluster_candidates)
            for r in range(max_rounds):
                for c_id in sorted_clusters:
                    if r < len(cluster_candidates[c_id]):
                        selected_candidates.append(cluster_candidates[c_id][r])
                        if len(selected_candidates) >= 10:
                            break
                if len(selected_candidates) >= 10:
                    break
                    
            print(f"  Selected top {len(selected_candidates)} chunks across clusters.")
            
            # Step 4: Apply Word Search from query (BM25)
            print(f"\n--- STEP 4: Scoring and sorting selected chunks by query word search (BM25) ---")
            all_bm25_scores = self.bm25.score(query)
            for cand in selected_candidates:
                cand["bm25_score"] = float(all_bm25_scores[cand["global_idx"]])
                
            selected_candidates.sort(
                key=lambda x: (x["rerank_score"], x["bm25_score"], x["dense_score"]),
                reverse=True
            )
            
            for idx, cand in enumerate(selected_candidates):
                snippet = cand["chunk"].get("text", "")[:80].replace('\n', ' ')
                print(f"  [{idx+1}] BM25: {cand['bm25_score']:.4f} | Rerank: {cand['rerank_score']:.4f} | Dense: {cand['dense_score']:.4f} | Snippet: {snippet}...")
                
            for cand in selected_candidates:
                candidates.append((cand["chunk"], cand["bm25_score"]))

        else:
            candidate_indices = []

            if direct_hybrid:
                print("\nRunning Direct/Flat Hybrid Search...")
                candidate_indices = [
                    idx for idx, c in enumerate(self.chunks)
                    if c.get("book_filename") in filtered_book_filenames
                ]
            else:
                query_embedding = np.array(self.embedding_generator.encode([query])[0])
                
                if hierarchical_strategy == "field-based":
                    print(f"\n--- STAGE 1: Selecting top fields/domains (Field-based Strategy) ---")
                    field_to_books = {}
                    for book in filtered_books:
                        fld = book.get("metadata", {}).get("field", "General / Uncategorized")
                        if not fld:
                            fld = "General / Uncategorized"
                        if fld not in field_to_books:
                            field_to_books[fld] = []
                        field_to_books[fld].append(book)
                    
                    fields_list = list(field_to_books.keys())
                    field_descriptions = [f"Domain: {f}" for f in fields_list]
                    
                    field_embeddings = np.array(self.embedding_generator.encode(field_descriptions))
                    field_scores = field_embeddings @ query_embedding
                    sorted_field_indices = np.argsort(field_scores)[::-1]
                    
                    selected_fields_count = min(max(2, top_books), len(fields_list))
                    selected_fields = [fields_list[i] for i in sorted_field_indices[:selected_fields_count]]
                    
                    print("Selected Fields:")
                    for i in sorted_field_indices[:selected_fields_count]:
                        print(f"[*] Field: '{fields_list[i]}' (Score: {field_scores[i]:.4f})")
                    
                    selected_books = []
                    for fld in selected_fields:
                        selected_books.extend(field_to_books[fld])
                else:
                    print(f"\n--- STAGE 1: Selecting top {top_books} book(s) (Level 1 Document Embeddings) ---")
                    
                    book_embeddings = []
                    valid_books = []
                    for b in filtered_books:
                        if b.get("embedding") is not None:
                            book_embeddings.append(np.array(b["embedding"], dtype=np.float32))
                            valid_books.append(b)
                            
                    if len(book_embeddings) == len(filtered_books) and len(filtered_books) > 0:
                        book_embeddings = np.stack(book_embeddings)
                        book_scores = book_embeddings @ query_embedding
                        sorted_book_indices = np.argsort(book_scores)[::-1]
                    else:
                        print("[INFO] Fallback to description-based on-the-fly Book embeddings...")
                        book_descs = [self._get_book_description(b) for b in filtered_books]
                        book_embs = np.array(self.embedding_generator.encode(book_descs))
                        book_scores = book_embs @ query_embedding
                        sorted_book_indices = np.argsort(book_scores)[::-1]
                        valid_books = filtered_books
                        
                    selected_books = []
                    selected_filenames = set()
                    for idx in sorted_book_indices[:top_books]:
                        book = valid_books[idx]
                        score = book_scores[idx]
                        selected_books.append(book)
                        selected_filenames.add(book.get("book_filename"))
                        title = book.get("book_title") or book.get("book_filename")
                        print(f"[*] Selected Book: '{title}' (Score: {score:.4f})")

                # STAGE 2: Section Selection
                print(f"\n--- STAGE 2: Selecting top {top_sections} section(s) within selected books ---")
                
                candidate_sections = []
                section_embeddings = []
                
                def collect_sections_with_emb(node, current_path, filename):
                    path = current_path + [node["title"]]
                    if "embedding" in node and node["embedding"] is not None:
                        candidate_sections.append((filename, path, " > ".join(path), node))
                        section_embeddings.append(np.array(node["embedding"], dtype=np.float32))
                    for child in node.get("children", []):
                        collect_sections_with_emb(child, path, filename)
                        
                for book in selected_books:
                    filename = book.get("book_filename")
                    for root in book.get("tree", []):
                        collect_sections_with_emb(root, [], filename)
                        
                if len(section_embeddings) > 0:
                    section_embeddings = np.stack(section_embeddings)
                    section_scores = section_embeddings @ query_embedding
                    sorted_section_indices = np.argsort(section_scores)[::-1]
                    
                    selected_sections = []
                    for idx in sorted_section_indices[:top_sections]:
                        filename, path_list, path_str, node = candidate_sections[idx]
                        score = section_scores[idx]
                        selected_sections.append((filename, path_list))
                        print(f"[*] Selected Section: '{path_str}' [in {filename}] (Score: {score:.4f})")
                else:
                    print("[INFO] Fallback to path-based on-the-fly Section embeddings...")
                    candidate_sections = []
                    section_texts = []
                    for book in selected_books:
                        filename = book.get("book_filename")
                        book_sections = self._get_sections_for_book(book)
                        for path_list, path_str in book_sections:
                            candidate_sections.append((filename, path_list, path_str))
                            book_title = book.get("book_title") or filename
                            section_texts.append(f"Book: {book_title} > Section: {path_str}")

                    if not section_texts:
                        print("No sections found in selected books.")
                        return []

                    section_embeddings = np.array(self.embedding_generator.encode(section_texts))
                    section_scores = section_embeddings @ query_embedding
                    sorted_section_indices = np.argsort(section_scores)[::-1]

                    selected_sections = []
                    for idx in sorted_section_indices[:top_sections]:
                        filename, path_list, path_str = candidate_sections[idx]
                        score = section_scores[idx]
                        selected_sections.append((filename, path_list))
                        print(f"[*] Selected Section: '{path_str}' [in {filename}] (Score: {score:.4f})")

                # Collect matching chunk indices
                for filename, path_list in selected_sections:
                    path_tuple = tuple(path_list)
                    key = (filename, path_tuple)
                    if key in self.section_to_chunks:
                        candidate_indices.extend(self.section_to_chunks[key])
                    
                    for (bk, pth), idx_list in self.section_to_chunks.items():
                        if bk == filename and len(pth) > len(path_list) and pth[:len(path_list)] == path_tuple:
                            for idx in idx_list:
                                if idx not in candidate_indices:
                                    candidate_indices.append(idx)

            if not candidate_indices:
                print("No candidate chunks found.")
                return []

            if direct_hybrid:
                candidate_indices = [idx for idx in candidate_indices if self.chunks[idx].get("book_filename") in filtered_book_filenames]

            # STAGE 3: Hybrid Search
            print(f"\n--- STAGE 3: Computing hybrid scores (alpha={alpha}) across {len(candidate_indices)} candidate chunks ---")
            hybrid_scores = self._hybrid_score(candidate_indices, query, alpha=alpha)
            
            top_k_candidates = min(25, len(candidate_indices))
            sorted_indices = np.argsort(hybrid_scores)[::-1][:top_k_candidates]
            
            flat_candidates = []
            for idx in sorted_indices:
                global_idx = candidate_indices[idx]
                chunk = self.chunks[global_idx]
                flat_candidates.append((chunk, float(hybrid_scores[idx])))

            # STAGE 4: Cross-Encoder Reranking
            if use_reranking and len(flat_candidates) > 0:
                print(f"\n--- RERANKING: Reranking top {len(flat_candidates)} candidates using Cross-Encoder ---")
                pairs = [(query, c[0]["text"]) for c in flat_candidates]
                rerank_scores = self.cross_encoder.predict(pairs)
                
                reranked_candidates = []
                for (chunk, h_score), r_score in zip(flat_candidates, rerank_scores):
                    reranked_candidates.append((chunk, float(r_score)))
                    
                reranked_candidates.sort(key=lambda x: x[1], reverse=True)
                candidates = reranked_candidates
            else:
                flat_candidates.sort(key=lambda x: x[1], reverse=True)
                candidates = flat_candidates

        # STAGE 5: Parent-Child Retrieval
        final_results = []
        seen_parents = set()
        
        for chunk, score in candidates:
            parent_id = chunk.get("parent_id")
            book_filename = chunk.get("book_filename")
            path = chunk.get("path", [])
            recursive_content = self._get_recursive_content(book_filename, path, chunk.get("chunk_id"))
            
            if parent_child_retrieval:
                if parent_id not in seen_parents:
                    seen_parents.add(parent_id)
                    
                    parent_chunk = chunk.copy()
                    parent_chunk["chunk_id"] = parent_id
                    
                    parent_path = path[:-1] if len(path) > 1 else path
                    p_recursive = self._get_recursive_content(book_filename, parent_path)
                    
                    parent_chunk["content"] = p_recursive if p_recursive else (recursive_content if recursive_content else chunk.get("parent_content", chunk["content"]))
                    parent_chunk["text"] = p_recursive if p_recursive else (recursive_content if recursive_content else chunk.get("parent_text", chunk["text"]))
                    
                    parent_chunk["child_content"] = recursive_content if recursive_content else chunk["content"]
                    parent_chunk["score"] = score
                    parent_chunk["retrieved_as_parent"] = True
                    
                    final_results.append(parent_chunk)
            else:
                chunk_copy = chunk.copy()
                chunk_copy["score"] = score
                if recursive_content:
                    chunk_copy["content"] = recursive_content
                    chunk_copy["text"] = recursive_content
                final_results.append(chunk_copy)
                
            if len(final_results) >= top_chunks:
                break

        print("\n" + "="*80)
        print("TOP RETRIEVED CHUNKS")
        print("="*80)
        
        for rank, chunk in enumerate(final_results, 1):
            score = chunk["score"]
            print(f"\nRank {rank} (Score: {score:.4f})")
            
            book_title = chunk.get("book_title")
            book_file = chunk.get("book_filename")
            page_start = chunk.get("page_start", 1)
            page_end = chunk.get("page_end", page_start)
            path_str = chunk.get("path_string")
            print(f"[Citation] Book '{book_title}' (pages {page_start}-{page_end}), path: '{path_str}' [File: {book_file}]")
            
            if chunk.get("has_image") and chunk.get("images"):
                print("[Images] Extracted Images:")
                for img_path in chunk["images"]:
                    print(f"    - file:///{Path(img_path).absolute()}")
            if chunk.get("has_table") and chunk.get("tables"):
                print("[Tables] Extracted Tables:")
                for tbl_path in chunk["tables"]:
                    print(f"    - file:///{Path(tbl_path).absolute()}")
            
            if "child_content" in chunk:
                print("\n[Match] Exact Matching Snippet:")
                print(f"  > {chunk['child_content'][:400]}...")
                print("\n[Parent Context] Context:")
                print(chunk.get("content", "")[:600])
            else:
                print("\n[Content] Context:")
                print(chunk.get("content", "")[:700])
            print("-" * 80)
            
        if compress_context and query_processor:
            compressed, stats = query_processor.compress_context(
                retrieved_chunks=final_results,
                query=query,
                similarity_threshold=similarity_threshold,
                token_budget=token_budget
            )
            self.last_compression_stats = stats
            return compressed
        else:
            self.last_compression_stats = {
                "original_chars": sum(len(c.get("content", "")) for c in final_results),
                "compressed_chars": sum(len(c.get("content", "")) for c in final_results),
                "ratio": 0.0
            }
            return final_results
