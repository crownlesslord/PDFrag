"""
PDF Hierarchy Package exports.
Provides layout extraction, tree chunking, multi-stage hybrid retrieval,
and interactive CLI classes.
"""
from pdf_hierarchy.extractor import HierarchyExtractor
from pdf_hierarchy.chunker import HierarchyChunker
from pdf_hierarchy.retriever import MultiStageRetriever
from pdf_hierarchy.query_processor import QueryProcessor
from pdf_hierarchy.cli import HierarchyCLI
from pdf_hierarchy.pipeline import IngestionPipeline
from pdf_hierarchy.storage import CheckpointManager
from pdf_hierarchy.database import (
    get_db_connection,
    init_db,
    authenticate_user,
    register_user,
    register_document,
    get_allowed_documents,
    get_document_owner_info
)

# New PyTorch-like Resource-Oriented API
from pdf_hierarchy.api import Project, Book, Section, Chunk, Config

__all__ = [
    "HierarchyExtractor",
    "HierarchyChunker",
    "MultiStageRetriever",
    "QueryProcessor",
    "HierarchyCLI",
    "IngestionPipeline",
    "CheckpointManager",
    "get_db_connection",
    "init_db",
    "authenticate_user",
    "register_user",
    "register_document",
    "get_allowed_documents",
    "get_document_owner_info",
    
    # Framework exports
    "Project",
    "Book",
    "Section",
    "Chunk",
    "Config"
]
