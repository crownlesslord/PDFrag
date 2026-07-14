# PDF Hierarchy Package

This package contains modular scripts to extract the document hierarchy from a PDF, optimize it using Gemini, chunk the content hierarchically, and run interactive semantic search.

## Features
1. **Hierarchy Extractor (`extractor.py`)**: Converts a PDF in page batches into Markdown using Docling, extracts headings, runs Gemini to infer and clean up heading hierarchy, and merges them.
2. **Hierarchy Chunker (`chunker.py`)**: Parses the hierarchical Markdown into a structured tree (saved as `tree.json` and `chunks.json`), flattens it into text chunks, encodes them using SentenceTransformers (`all-MiniLM-L6-v2`), and enters an interactive retrieval/Q&A loop.

## Usage

### Run both steps end-to-end:
```bash
python -m pdf_hierarchy --pdf inputs/mini_final_report[1].pdf
```

### Run only step 1 (extraction & Gemini hierarchy refinement):
```bash
python -m pdf_hierarchy.extractor --pdf inputs/mini_final_report[1].pdf --output output_hierarchy.md
```

### Run only step 2 (chunking, embedding & interactive retrieval):
```bash
python -m pdf_hierarchy.chunker --markdown output_hierarchy.md
```

## Options
You can view all available command-line arguments by running:
```bash
python -m pdf_hierarchy --help
```
