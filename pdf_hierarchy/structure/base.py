from abc import ABC, abstractmethod
from pathlib import Path

class BaseExtractor(ABC):
    @abstractmethod
    def process(self) -> Path:
        """Extracts PDF content to a raw markdown file and returns its path."""
        pass

class BaseOptimizer(ABC):
    @abstractmethod
    def optimize(self, raw_md_path: Path, output_md_path: Path) -> bool:
        """Optimizes a raw markdown file hierarchy and returns success."""
        pass

class BaseSplitter(ABC):
    @abstractmethod
    def parse_markdown_to_tree(self, markdown_content: str) -> list:
        """Parses a markdown content string into a hierarchical section tree."""
        pass

    @abstractmethod
    def flatten_tree(self, tree: list, book_filename: str, book_title: str, metadata: dict) -> list:
        """Flattens a section tree into list of semantic chunk dictionaries."""
        pass

