"""
Main entry point for pdf_hierarchy package.
Defines argument parsing and kicks off HierarchyCLI run loops.
"""
import argparse
from pdf_hierarchy.cli import HierarchyCLI

def main():
    parser = argparse.ArgumentParser(description="PDF Multi-Book Hierarchy Extraction, Chunking and Multi-Stage Retrieval Tool")
    
    # Global/pipeline options
    parser.add_argument("--pdf-dir", type=str, default="inputs", help="Directory containing multiple PDF books")
    parser.add_argument("--metadata-file", type=str, default="data/pdf_metadata_config.json", help="JSON config file mapping PDFs to metadata")
    parser.add_argument("--fields", type=str, default=None, help="JSON string of default metadata fields to apply to all books")
    parser.add_argument("--output-dir", type=str, default="output_hierarchies", help="Directory to save extracted hierarchy markdown files")
    
    # Ingestion tuning
    parser.add_argument("--batch-size", type=int, default=5, help="Number of pages per conversion batch")
    parser.add_argument("--temp-dir", type=str, default="temp_batches", help="Temporary directory for PDF batches")
    parser.add_argument("--gemini-key", type=str, default=None, help="Gemini API Key")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash", help="Gemini model name for hierarchy refinement")
    
    # Chunker & Retriever tuning
    parser.add_argument("--embed-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model name")
    
    # Flags
    parser.add_argument("--skip-extraction", action="store_true", help="Skip the PDF extraction/Gemini stage and chunk existing markdowns")
    parser.add_argument("--no-interactive", action="store_true", help="Skip interactive retrieval QA loop")
    parser.add_argument("--no-step-by-step", action="store_false", dest="step_by_step", help="Disable step-by-step retrieval pipeline")
    parser.set_defaults(step_by_step=True)

    args = parser.parse_args()
    
    cli = HierarchyCLI(args)
    cli.run()

if __name__ == "__main__":
    main()
