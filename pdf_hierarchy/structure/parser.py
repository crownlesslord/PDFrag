import re
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter

from pdf_hierarchy.structure.base import BaseSplitter
from pdf_hierarchy.embeddings.generator import EmbeddingGenerator

class HierarchySplitter(BaseSplitter):
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_generator: Optional[EmbeddingGenerator] = None
    ):
        self.model_name = model_name
        self._embedding_generator = embedding_generator

    @property
    def embedding_generator(self):
        if self._embedding_generator is None:
            self._embedding_generator = EmbeddingGenerator(self.model_name)
        return self._embedding_generator

    def parse_markdown_to_tree(self, markdown_content: str) -> List[Dict[str, Any]]:
        heading_pattern = re.compile(r"^(#{1,6})\s+(.*)$")
        page_pattern = re.compile(r"<!--\s*Pages\s*(\d+)(?:-(\d+))?\s*-->", re.IGNORECASE)
        tree = []
        stack = []
        current_pages = (1, 1)

        for line in markdown_content.splitlines():
            page_match = page_pattern.search(line)
            if page_match:
                start_p = int(page_match.group(1))
                end_p = int(page_match.group(2)) if page_match.group(2) else start_p
                current_pages = (start_p, end_p)
                for node in stack:
                    node["page_start"] = min(node.get("page_start", start_p), start_p)
                    node["page_end"] = max(node.get("page_end", end_p), end_p)

            m = heading_pattern.match(line)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()

                node = {
                    "title": title,
                    "level": level,
                    "content": "",
                    "children": [],
                    "page_start": current_pages[0],
                    "page_end": current_pages[1]
                }

                while stack and stack[-1]["level"] >= level:
                    stack.pop()

                if stack:
                    stack[-1]["children"].append(node)
                else:
                    tree.append(node)

                stack.append(node)
            elif stack:
                stack[-1]["content"] += line + "\n"

        return tree

    def build_page_fallback_tree(self, markdown_content: str, book_title: str) -> List[Dict[str, Any]]:
        page_blocks = re.split(r"(<!--\s*Pages\s*\d+(?:-\d+)?\s*-->)", markdown_content, flags=re.IGNORECASE)
        if len(page_blocks) <= 1:
            return [{
                "title": book_title or "Overview",
                "level": 1,
                "content": markdown_content,
                "children": [],
                "page_start": 1,
                "page_end": 1
            }]
            
        page_nodes = []
        current_page_str = "Page 1"
        current_p_start = 1
        current_p_end = 1
        
        i = 0
        while i < len(page_blocks):
            block = page_blocks[i]
            if not block.strip():
                i += 1
                continue
                
            page_match = re.match(r"<!--\s*Pages\s*(\d+)(?:-(\d+))?\s*-->", block, re.IGNORECASE)
            if page_match:
                start_p = int(page_match.group(1))
                end_p = int(page_match.group(2)) if page_match.group(2) else start_p
                current_page_str = f"Page {start_p}" if start_p == end_p else f"Pages {start_p}-{end_p}"
                current_p_start = start_p
                current_p_end = end_p
                
                content_block = ""
                if i + 1 < len(page_blocks):
                    content_block = page_blocks[i+1]
                    i += 1
                    
                page_nodes.append({
                    "title": current_page_str,
                    "level": 2,
                    "content": content_block,
                    "children": [],
                    "page_start": current_p_start,
                    "page_end": current_p_end
                })
            else:
                page_nodes.append({
                    "title": "Introduction/Overview",
                    "level": 2,
                    "content": block,
                    "children": [],
                    "page_start": 1,
                    "page_end": 1
                })
            i += 1
            
        min_p = min((n["page_start"] for n in page_nodes), default=1)
        max_p = max((n["page_end"] for n in page_nodes), default=1)
        
        root_node = {
            "title": book_title or "Document Content",
            "level": 1,
            "content": "",
            "children": page_nodes,
            "page_start": min_p,
            "page_end": max_p
        }
        return [root_node]

    def build_semantic_segment_tree(
        self,
        markdown_content: str,
        book_title: str,
        gemini_client: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        raw_paragraphs = markdown_content.split("\n\n")
        paragraphs = []
        current_p_start = 1
        current_p_end = 1
        page_pattern = re.compile(r"<!--\s*Pages\s*(\d+)(?:-(\d+))?\s*-->", re.IGNORECASE)

        for p_raw in raw_paragraphs:
            p_clean = p_raw.strip()
            if not p_clean:
                continue
            
            page_match = page_pattern.search(p_clean)
            if page_match:
                start_p = int(page_match.group(1))
                end_p = int(page_match.group(2)) if page_match.group(2) else start_p
                current_p_start = start_p
                current_p_end = end_p
                p_clean = page_pattern.sub("", p_clean).strip()
            
            if p_clean:
                paragraphs.append({
                    "text": p_clean,
                    "page_start": current_p_start,
                    "page_end": current_p_end
                })

        if not paragraphs:
            return [{
                "title": book_title or "Overview",
                "level": 1,
                "content": markdown_content,
                "children": [],
                "page_start": 1,
                "page_end": 1
            }]

        texts = [p["text"] for p in paragraphs]
        print(f"Embedding {len(texts)} paragraphs for semantic segmentation...")
        embeddings = self.embedding_generator.encode(texts)
        embeddings_arr = np.array(embeddings)

        sections_data = []
        current_section_paras = [paragraphs[0]]
        
        min_paras = 3
        max_paras = 8
        split_threshold = 0.55

        for i in range(1, len(paragraphs)):
            para = paragraphs[i]
            embed = embeddings_arr[i]
            prev_embed = embeddings_arr[i-1]
            similarity = float(np.dot(embed, prev_embed))
            
            should_split = False
            if len(current_section_paras) >= max_paras:
                should_split = True
            elif len(current_section_paras) >= min_paras and similarity < split_threshold:
                should_split = True
                
            if should_split:
                sections_data.append(current_section_paras)
                current_section_paras = [para]
            else:
                current_section_paras.append(para)
                
        if current_section_paras:
            sections_data.append(current_section_paras)

        page_nodes = []
        stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from", "is", "are", "was", "were", "be", "been", "this", "that", "these", "those", "it", "its", "we", "our", "you", "your", "they", "their"}

        for idx, sec_paras in enumerate(sections_data, 1):
            content_text = "\n\n".join(p["text"] for p in sec_paras)
            p_start = min(p["page_start"] for p in sec_paras)
            p_end = max(p["page_end"] for p in sec_paras)
            
            title = ""
            if gemini_client:
                first_words = " ".join(content_text.split()[:150])
                prompt = f"""Generate a concise, descriptive 3-5 word topic title for the following text segment. Return ONLY the topic title text, nothing else.

Text:
{first_words}
"""
                try:
                    response = gemini_client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )
                    title = response.text.strip().strip('"').strip("'")
                except Exception as e:
                    print(f"Gemini title generation failed: {e}. Falling back to keywords.")
            
            if not title:
                words = re.findall(r"\b[a-zA-Z]{3,15}\b", content_text.lower())
                filtered_words = [w for w in words if w not in stopwords]
                counts = Counter(filtered_words)
                top_k = [item[0] for item in counts.most_common(3)]
                if top_k:
                    title = f"Topic: " + ", ".join(top_k).title()
                else:
                    title = f"Section {idx}"
                    
            page_nodes.append({
                "title": title,
                "level": 2,
                "content": content_text,
                "children": [],
                "page_start": p_start,
                "page_end": p_end
            })

        min_p = min((n["page_start"] for n in page_nodes), default=1)
        max_p = max((n["page_end"] for n in page_nodes), default=1)
        
        root_node = {
            "title": book_title or "Document Content",
            "level": 1,
            "content": "",
            "children": page_nodes,
            "page_start": min_p,
            "page_end": max_p
        }
        return [root_node]

    def flatten_tree(self, tree: List[Dict[str, Any]], book_filename: str = "", book_title: str = "", metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        chunks = []
        meta_dict = metadata or {}

        child_chunk_size = 150
        child_overlap = 30

        def split_text(text: str, chunk_size: int = 150, overlap: int = 30) -> List[str]:
            words = text.split()
            if len(words) <= chunk_size:
                return [text]
            
            sub_chunks = []
            step = chunk_size - overlap
            if step <= 0:
                step = chunk_size // 2
                
            for i in range(0, len(words), step):
                chunk_words = words[i:i + chunk_size]
                sub_chunks.append(" ".join(chunk_words))
                if i + chunk_size >= len(words):
                    break
            return sub_chunks

        def flatten(node, parents):
            path = parents + [node["title"]]
            path_string = " > ".join(path)
            content = node["content"].strip()
            parent_text = "\n".join(path) + "\n\n" + content
            parent_id = f"{book_filename}_{path_string}"
            
            page_start = node.get("page_start", 1)
            page_end = node.get("page_end", page_start)
            
            images = re.findall(r"extracted_images/[^\s\)\'\"]+", content)
            tables = re.findall(r"extracted_tables/[^\s\)\'\"]+", content)
            has_image = "<!-- image -->" in content or len(images) > 0
            has_table = "<!-- table -->" in content or "|" in content or len(tables) > 0

            sub_contents = split_text(content, child_chunk_size, child_overlap)
            
            if len(sub_contents) <= 1:
                chunks.append({
                    "chunk_id": parent_id,
                    "parent_id": parent_id,
                    "is_child": False,
                    "title": node["title"],
                    "level": node["level"],
                    "path": path,
                    "path_string": path_string,
                    "content": content,
                    "text": parent_text,
                    "parent_content": content,
                    "parent_text": parent_text,
                    "book_filename": book_filename,
                    "book_title": book_title,
                    "metadata": meta_dict,
                    "page_start": page_start,
                    "page_end": page_end,
                    "has_image": has_image,
                    "images": images,
                    "has_table": has_table,
                    "tables": tables
                })
            else:
                for idx, sub_content in enumerate(sub_contents):
                    child_id = f"{parent_id}_child_{idx}"
                    child_text = f"{path_string}\n\n{sub_content}"
                    
                    child_images = re.findall(r"extracted_images/[^\s\)\'\"]+", sub_content)
                    child_tables = re.findall(r"extracted_tables/[^\s\)\'\"]+", sub_content)
                    child_has_image = "<!-- image -->" in sub_content or len(child_images) > 0
                    child_has_table = "<!-- table -->" in sub_content or "|" in sub_content or len(child_tables) > 0
                    
                    chunks.append({
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "is_child": True,
                        "title": node["title"],
                        "level": node["level"],
                        "path": path,
                        "path_string": path_string,
                        "content": sub_content,
                        "text": child_text,
                        "parent_content": content,
                        "parent_text": parent_text,
                        "book_filename": book_filename,
                        "book_title": book_title,
                        "metadata": meta_dict,
                        "page_start": page_start,
                        "page_end": page_end,
                        "has_image": child_has_image,
                        "images": child_images,
                        "has_table": child_has_table,
                        "tables": child_tables
                    })

            for child in node.get("children", []):
                flatten(child, path)

        for root in tree:
            flatten(root, [])

        return chunks

    def collect_sections(self, nodes: List[Dict[str, Any]], sections_list: List[Dict[str, Any]]):
        for node in nodes:
            sections_list.append(node)
            self.collect_sections(node.get("children", []), sections_list)
            
    def print_tree(self, nodes: List[Dict[str, Any]], indent: int = 0):
        for node in nodes:
            try:
                print("    " * indent + f"📁 {node['title']} (p.{node.get('page_start', 1)}-{node.get('page_end', 1)})")
            except UnicodeEncodeError:
                print("    " * indent + f"[Folder] {node['title']} (p.{node.get('page_start', 1)}-{node.get('page_end', 1)})")
            self.print_tree(node.get("children", []), indent + 1)
