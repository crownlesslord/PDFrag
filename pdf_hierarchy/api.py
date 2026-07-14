import os
import shutil
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from pdf_hierarchy.embeddings.generator import EmbeddingGenerator
from pdf_hierarchy.storage import (
    set_db_path,
    init_db,
    CheckpointManager,
    get_db_connection,
    save_document_tree,
    save_document_chunks,
    load_allowed_data
)
from pdf_hierarchy.search.retriever import MultiStageRetriever
from pdf_hierarchy.search.query_processor import QueryProcessor
from pdf_hierarchy.pipeline import IngestionPipeline


class Config:
    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        workspace_dir: str = "data",
        **kwargs
    ):
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        self.embedding_model_name = embedding_model_name
        self.workspace_dir = Path(workspace_dir)
        
        # Derived paths
        self.db_path = self.workspace_dir / "pdfrag.db"
        self.checkpoint_file = self.workspace_dir / "ingestion_checkpoints.json"
        self.raw_dir = self.workspace_dir / "raw"
        self.hierarchy_dir = self.workspace_dir / "hierarchies"
        self.images_dir = self.workspace_dir / "images"
        self.tables_dir = self.workspace_dir / "tables"
        
        # Additional custom overrides
        for k, v in kwargs.items():
            setattr(self, k, v)


class Project:
    def __init__(self, workspace_dir: str = "data", config: Optional[Config] = None):
        self.config = config or Config(workspace_dir=workspace_dir)
        
        # Create directories if they do not exist
        self.config.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.config.raw_dir.mkdir(parents=True, exist_ok=True)
        self.config.hierarchy_dir.mkdir(parents=True, exist_ok=True)
        self.config.images_dir.mkdir(parents=True, exist_ok=True)
        self.config.tables_dir.mkdir(parents=True, exist_ok=True)

        # Configure database and checkpoint manager
        set_db_path(self.config.db_path)
        init_db()
        self.checkpoint_manager = CheckpointManager(self.config.checkpoint_file)
        
        # Lazy client initialization
        self._gemini_client = None
        self._embedding_generator = None
        self._query_processor = None
        self._retriever = None

    @property
    def gemini_client(self):
        if self._gemini_client is None and self.config.gemini_api_key:
            from google import genai
            self._gemini_client = genai.Client(api_key=self.config.gemini_api_key)
        return self._gemini_client

    @property
    def embedding_generator(self):
        if self._embedding_generator is None:
            self._embedding_generator = EmbeddingGenerator(self.config.embedding_model_name)
        return self._embedding_generator

    @property
    def query_processor(self):
        if self._query_processor is None:
            self._query_processor = QueryProcessor(
                gemini_client=self.gemini_client,
                embedding_generator=self.embedding_generator
            )
        return self._query_processor

    @property
    def books(self) -> List["Book"]:
        # Query documents from DB
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT filename FROM documents")
        rows = cursor.fetchall()
        conn.close()
        return [Book(r["filename"], project=self) for r in rows]

    def add_book(self, filepath: str) -> "Book":
        # Copy file to raw_dir
        path = Path(filepath)
        dest = self.config.raw_dir / path.name
        if not dest.exists():
            shutil.copy(path, dest)
        return Book(path.name, project=self)

    @property
    def retriever(self) -> MultiStageRetriever:
        if self._retriever is None:
            books_data, chunks_data = load_allowed_data(user_id=1, role="admin")
            self._retriever = MultiStageRetriever(
                books=books_data,
                chunks=chunks_data,
                model_name=self.config.embedding_model_name,
                embedding_generator=self.embedding_generator
            )
        return self._retriever

    def query(self, query_text: str, **kwargs) -> List["Chunk"]:
        # Query using hybrid search
        results = self.retriever.retrieve(query_text, query_processor=self.query_processor, **kwargs)
        
        # Build chunks from result dicts
        chunks = []
        for c in results:
            book_obj = next((b for b in self.books if b.filename == c.get("book_filename")), None)
            
            c_data = c.copy()
            if "embedding" in c_data:
                c_data["embedding_json"] = json.dumps(c_data["embedding"])
            if "images" in c_data:
                c_data["images_json"] = json.dumps(c_data["images"])
            if "tables" in c_data:
                c_data["tables_json"] = json.dumps(c_data["tables"])
            if "path" in c_data:
                c_data["path_json"] = json.dumps(c_data["path"])
                
            chunks.append(Chunk(data=c_data, book=book_obj))
        return chunks


class BookHierarchy:
    def __init__(self, book: "Book"):
        self.book = book

    def build(self, force: bool = False):
        if force:
            self.book.project.checkpoint_manager.reset(self.book.filename)
        pipeline = self.book._get_pipeline()
        pipeline.run_for_file(self.book.path, target_stage="optimize-hierarchy")


class BookMetadata:
    def __init__(self, book: "Book"):
        self.book = book

    def generate(self, force: bool = False):
        status = self.book.project.checkpoint_manager.get_status(self.book.filename)
        if status in ("PENDING", "DOCLING_EXTRACTED") or force:
            self.book.hierarchy.build(force=force)
        pipeline = self.book._get_pipeline()
        pipeline.run_for_file(self.book.path, target_stage="enrich-level2")


class BookEmbeddings:
    def __init__(self, book: "Book"):
        self.book = book

    def generate(self, level: str = "all", force: bool = False):
        # Generate embeddings for sections (L2) or chunks (L3) or documents (L1)
        status = self.book.project.checkpoint_manager.get_status(self.book.filename)
        if level == "document":
            if status in ("PENDING", "DOCLING_EXTRACTED", "HIERARCHY_OPTIMIZED", "CHUNKS_SPLIT") or force:
                self.book.metadata.generate(force=force)
            pipeline = self.book._get_pipeline()
            pipeline.run_for_file(self.book.path, target_stage="enrich-level1")
        elif level == "section":
            if status in ("PENDING", "DOCLING_EXTRACTED", "HIERARCHY_OPTIMIZED", "CHUNKS_SPLIT", "LEVEL1_ENRICHED") or force:
                self.book.metadata.generate(force=force)
            pipeline = self.book._get_pipeline()
            pipeline.run_for_file(self.book.path, target_stage="enrich-level2")
        elif level == "chunk" or level == "all":
            self.book.chunks.build(force=force)


class BookChunks:
    def __init__(self, book: "Book"):
        self.book = book

    def build(self, force: bool = False):
        status = self.book.project.checkpoint_manager.get_status(self.book.filename)
        if status != "COMPLETED" or force:
            if force:
                self.book.project.checkpoint_manager.reset(self.book.filename)
            pipeline = self.book._get_pipeline()
            pipeline.run_for_file(self.book.path)


class Book:
    def __init__(self, filename: str, project: Project):
        self.filename = filename
        self.project = project
        
        self.hierarchy = BookHierarchy(self)
        self.metadata = BookMetadata(self)
        self.embeddings = BookEmbeddings(self)
        self.chunks = BookChunks(self)

    @property
    def path(self) -> Path:
        return self.project.config.raw_dir / self.filename

    @property
    def title(self) -> str:
        return self._db_record.get("title") or self.path.stem

    @property
    def _db_record(self) -> Dict[str, Any]:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM documents WHERE filename = ?", (self.filename,))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else {}

    @property
    def author(self) -> str:
        return self._db_record.get("author") or "Unknown"

    @property
    def summary(self) -> str:
        return self._db_record.get("summary") or ""

    @property
    def topics(self) -> List[str]:
        topics_json = self._db_record.get("topics")
        try:
            return json.loads(topics_json) if topics_json else []
        except Exception:
            return []

    @property
    def keywords(self) -> List[str]:
        keywords_json = self._db_record.get("keywords")
        try:
            return json.loads(keywords_json) if keywords_json else []
        except Exception:
            return []

    @property
    def sections(self) -> List["Section"]:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT s.* FROM sections s
            JOIN documents d ON s.document_id = d.id
            WHERE d.filename = ?
        """, (self.filename,))
        rows = cursor.fetchall()
        conn.close()
        return [Section(data=dict(r), book=self) for r in rows]

    @property
    def chunks(self) -> List["Chunk"]:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT c.*, s.path_json FROM chunks c
            LEFT JOIN sections s ON c.section_id = s.id
            JOIN documents d ON c.document_id = d.id
            WHERE d.filename = ?
        """, (self.filename,))
        rows = cursor.fetchall()
        conn.close()
        return [Chunk(data=dict(r), book=self) for r in rows]

    def _get_pipeline(self) -> IngestionPipeline:
        pipeline = IngestionPipeline(
            pdf_dir=str(self.project.config.raw_dir),
            output_dir=str(self.project.config.hierarchy_dir),
            gemini_client=self.project.gemini_client,
            embedding_model_name=self.project.config.embedding_model_name
        )
        # Link shared checkpoint manager configured with correct file path
        pipeline.checkpoint_manager = self.project.checkpoint_manager
        return pipeline

    def process(self, tasks: Optional[List[str]] = None):
        """
        Processes the book.
        Args:
            tasks: Optional list of tasks to build, e.g. ["hierarchy", "metadata", "embeddings", "chunks"]
        """
        if not tasks:
            self.chunks.build()
            return
            
        if "hierarchy" in tasks:
            self.hierarchy.build()
        if "metadata" in tasks:
            self.metadata.generate()
        if "embeddings" in tasks:
            self.embeddings.generate()
        if "chunks" in tasks:
            self.chunks.build()

    def __repr__(self):
        return f"<Book: {self.filename}>"


class Section:
    def __init__(self, data: Dict[str, Any], book: Book):
        self.book = book
        self._section_id = data.get("id")
        self.heading = data.get("heading")
        self.summary = data.get("summary")
        
        try:
            self.keywords = json.loads(data.get("keywords")) if data.get("keywords") else []
        except Exception:
            self.keywords = []
            
        try:
            self.concepts = json.loads(data.get("concepts")) if data.get("concepts") else []
        except Exception:
            self.concepts = []
            
        try:
            self.path = json.loads(data.get("path_json")) if data.get("path_json") else []
        except Exception:
            self.path = []
            
        try:
            self.embedding = json.loads(data.get("embedding_json")) if data.get("embedding_json") else []
        except Exception:
            self.embedding = []
            
        self.page_start = data.get("page_start", 1)
        self.page_end = data.get("page_end", 1)
        
    @property
    def path_string(self) -> str:
        return " > ".join(self.path)

    @property
    def children(self) -> List["Section"]:
        all_sections = self.book.sections
        my_len = len(self.path)
        res = []
        for s in all_sections:
            if len(s.path) == my_len + 1 and s.path[:my_len] == self.path:
                res.append(s)
        return res

    def __repr__(self):
        return f"<Section: {self.path_string}>"


class Chunk:
    def __init__(self, data: Dict[str, Any], book: Optional[Book] = None):
        self.book = book
        self.chunk_id = data.get("chunk_id")
        self.content = data.get("content")
        self.enriched_text = data.get("enriched_text")
        self.summary = data.get("summary")
        
        try:
            self.embedding = json.loads(data.get("embedding_json")) if data.get("embedding_json") else []
        except Exception:
            self.embedding = []
            
        self.page_start = data.get("page_start", 1)
        self.page_end = data.get("page_end", 1)
        self.has_image = bool(data.get("has_image"))
        self.has_table = bool(data.get("has_table"))
        
        try:
            self.images = json.loads(data.get("images_json")) if data.get("images_json") else []
        except Exception:
            self.images = []
            
        try:
            self.tables = json.loads(data.get("tables_json")) if data.get("tables_json") else []
        except Exception:
            self.tables = []
            
        self.score = data.get("score")
        self._section_path_json = data.get("path_json")
        self._section_id = data.get("section_id")

    @property
    def section(self) -> Optional[Section]:
        if not self.book or not self._section_id:
            return None
        for s in self.book.sections:
            if s._section_id == self._section_id:
                return s
        return None

    @property
    def path(self) -> List[str]:
        try:
            return json.loads(self._section_path_json) if self._section_path_json else []
        except Exception:
            return []

    @property
    def path_string(self) -> str:
        return " > ".join(self.path)

    def __repr__(self):
        return f"<Chunk: {self.chunk_id} in {self.path_string}>"
