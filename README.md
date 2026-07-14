# pdf_hierarchy

A PyTorch-like, resource-oriented framework for structured layout extraction, multi-level hierarchy optimization, metadata enrichment, and multi-stage hybrid search from PDF books and documents.

## Key Features

- **Document Layout Extraction**: Uses Docling to parse PDFs into rich markdown formats, preserving tables, figures, and structural boundaries.
- **Gemini Hierarchy Optimization**: Uses Gemini-2.5-Flash to clean, validate, and structure section hierarchies.
- **3-Level Indexing**:
  - **Level 1 (Book)**: Full book metadata (author, summary, topics, keywords) and vector embedding.
  - **Level 2 (Section)**: Section-level context, parent/child links, summaries, concepts, and embeddings.
  - **Level 3 (Chunk)**: Fine-grained text chunks formatted with structural paths and semantic embeddings.
- **Multi-Stage Search Engine**: Hybrid search combining dense embeddings, sparse lexical scoring (BM25), cross-encoder reranking, and parent-child context expansion.

---

## Installation

### Local Install

Clone the repository and run:

```bash
pip install -e.
```

### Google Colab Install

Run the following cell to install the library along with its dependencies:

```python
!pip install git+https://github.com/your-username/my-chatbot.git
```

*(Replace the URL with your actual GitHub repository URL)*

---

## Quick Start (PyTorch-Style API)

Here is how to ingest and query a document in under 10 lines of code:

```python
import os
import pdf_hierarchy as ph

# 1. Initialize Project (uses a local folder workspace)
project = ph.Project(workspace_dir="./my_workspace")

# 2. Add your PDF book
book = project.add_book("inputs/getting_things_done.pdf")

# 3. Process the book (extract, structure, enrich, embed, and store)
book.process()

# 4. Search and retrieve matching chunks
results = project.query("How do I manage my inbox?")
for chunk in results:
    print(f"[{chunk.score:.4f}] {chunk.book.title} > {chunk.path_string}")
    print(chunk.content[:200])
    print("-" * 50)
```

---

## Google Colab Walkthrough

### Step 1: Install Dependencies and Package

In a Colab cell, install the package:

```python
# Install the library from your git repository
!pip install git+https://github.com/your-username/my-chatbot.git
```

### Step 2: Set Up Environment Variables

Configure your Gemini API Key:

```python
import os
from google.colab import userdata

# Get key from Colab secrets/secrets manager (recommended)
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
```

### Step 3: Run the Ingestion & Retrieval Pipeline

```python
import pdf_hierarchy as ph

# Initialize project workspace
project = ph.Project(workspace_dir="./colab_workspace")

# Upload a PDF manually or download a sample
!wget -O sample.pdf https://arxiv.org/pdf/1706.03762.pdf

# Add and process the book
book = project.add_book("sample.pdf")
book.process()

# Query the document
query = "Explain self-attention mechanism"
results = project.query(query)

for rank, chunk in enumerate(results, 1):
    print(f"Rank {rank} (Score: {chunk.score:.4f})")
    print(f"Location: {chunk.path_string}")
    print(f"Content: {chunk.content[:300]}...")
    print("=" * 60)
```

---

## Advanced API Reference

### Fine-Grained Processing

Instead of calling `book.process()`, you can run specific tasks lazily:

```python
# Build hierarchy only (Docling extract + Gemini optimize)
book.hierarchy.build(force=True)

# Generate metadata enrichments (Level 1 + Level 2 metadata)
book.metadata.generate(force=True)

# Compute embeddings (supports 'document', 'section', 'chunk', or 'all')
book.embeddings.generate(level="section", force=True)

# Split and save semantic chunks
book.chunks.build(force=True)
```

### Resource Inspection

You can inspect all processed resources programmatically:

```python
# Access book metadata
print("Author:", book.author)
print("Summary:", book.summary)
print("Topics:", book.topics)

# List all sections and traverse their parent-child structures
for section in book.sections:
    print(f"Section Path: {section.path_string}")
    print(f"Section Summary: {section.summary}")
    print(f"Number of sub-sections: {len(section.children)}")

# Access flat chunks
for chunk in book.chunks:
    print(f"Chunk ID: {chunk.chunk_id} | Characters: {len(chunk.content)}")
    if chunk.has_table:
        print("Chunk contains tables:", chunk.tables)
```
