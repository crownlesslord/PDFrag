import os
import re
from pathlib import Path
from typing import Optional
from pypdf import PdfReader, PdfWriter
from docling.document_converter import DocumentConverter

from pdf_hierarchy.structure.base import BaseExtractor

class HierarchyExtractor(BaseExtractor):
    def __init__(
        self,
        pdf_path: str,
        output_md: str = "output_hierarchy.md",
        batch_size: int = 5,
        temp_dir: str = "temp_batches",
    ):
        self.pdf_path = Path(pdf_path)
        self.output_md = Path(output_md)
        self.batch_size = batch_size
        self.temp_dir = Path(temp_dir)
        
        # Initialize Docling Document Converter with image extraction enabled
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import PdfFormatOption
        
        pipeline_options = PdfPipelineOptions()
        pipeline_options.generate_picture_images = True
        pipeline_options.images_scale = 2.0
        
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def process(self) -> Path:
        """
        Processes PDF batch-by-batch using Docling, extracts images and tables,
        and saves raw markdown to a temporary file.
        Returns the path to the raw markdown file.
        """
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        print(f"PDF File: {self.pdf_path}")
        print(f"Batch Size: {self.batch_size}")
        
        self.temp_dir.mkdir(exist_ok=True)
        
        reader = PdfReader(self.pdf_path)
        total_pages = len(reader.pages)
        print(f"Total Pages: {total_pages}")

        # Ensure output directory exists
        self.output_md.parent.mkdir(parents=True, exist_ok=True)

        # Temporary Markdown file path (holds raw markdown before hierarchical adjustment)
        raw_md_path = self.output_md.parent / f"raw_{self.output_md.name}"
        
        # Clear/Create temp raw markdown file
        with open(raw_md_path, "w", encoding="utf-8") as f:
            pass

        # Clean book name to be safe for filenames and folders
        book_name_clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", self.pdf_path.stem)
        image_dir = Path("extracted_images") / book_name_clean
        table_dir = Path("extracted_tables") / book_name_clean
        image_dir.mkdir(parents=True, exist_ok=True)
        table_dir.mkdir(parents=True, exist_ok=True)
        
        image_count = 0
        table_count = 0
        book_name_prefix = book_name_clean

        print("Converting PDF to Markdown using Docling...")
        for start in range(0, total_pages, self.batch_size):
            end = min(start + self.batch_size, total_pages)
            print(f"Processing pages {start+1} -> {end}")
            
            batch_pdf = self.temp_dir / f"batch_{start+1}_{end}.pdf"
            writer = PdfWriter()
            
            for i in range(start, end):
                writer.add_page(reader.pages[i])
                
            with open(batch_pdf, "wb") as f:
                writer.write(f)
                
            try:
                result = self.converter.convert(str(batch_pdf))
                doc = result.document
                markdown = doc.export_to_markdown()
                
                # Discover images and tables in this batch
                batch_images_list = []
                batch_tables_list = []
                for item, level in doc.iterate_items():
                    label = str(getattr(item, "label", "")).lower()
                    if label in ("picture", "image", "figure"):
                        batch_images_list.append(item)
                    elif label == "table":
                        batch_tables_list.append(item)
                
                # Save batch images
                for item in batch_images_list:
                    try:
                        img = item.get_image(doc)
                        if img:
                            image_count += 1
                            img.save(image_dir / f"{book_name_prefix}_image_{image_count}.png")
                    except Exception as e:
                        print(f"Error saving image: {e}")
                        
                # Save batch tables
                for item in batch_tables_list:
                    try:
                        import pandas as pd
                        table_count += 1
                        if hasattr(item, "export_to_dataframe"):
                            df = item.export_to_dataframe()
                            if isinstance(df, pd.DataFrame):
                                df.to_csv(table_dir / f"{book_name_prefix}_table_{table_count}.csv", index=False)
                        if hasattr(item, "export_to_markdown"):
                            (table_dir / f"{book_name_prefix}_table_{table_count}.md").write_text(
                                item.export_to_markdown(), encoding="utf-8"
                            )
                    except Exception as e:
                        print(f"Error saving table: {e}")
                
                # Replace image comments
                next_image_idx = image_count - len(batch_images_list) + 1
                def repl_image(match):
                    nonlocal next_image_idx
                    replacement = f"![Image](extracted_images/{book_name_prefix}/{book_name_prefix}_image_{next_image_idx}.png)"
                    next_image_idx += 1
                    return replacement
                
                markdown = re.sub(r"<!--\s*(image|picture|figure)\s*-->", repl_image, markdown)
                
                # Replace table blocks
                next_table_idx = table_count - len(batch_tables_list) + 1
                parts = re.split(r"((?:^\|.+\|\s*\n)+)", markdown, flags=re.MULTILINE)
                new_parts = []
                for part in parts:
                    if part.startswith("|") and next_table_idx <= table_count:
                        link_line = f"\n[Download Table CSV](extracted_tables/{book_name_prefix}/{book_name_prefix}_table_{next_table_idx}.csv)\n"
                        new_parts.append(part + link_line)
                        next_table_idx += 1
                    else:
                        new_parts.append(part)
                markdown = "".join(new_parts)

                with open(raw_md_path, "a", encoding="utf-8") as f:
                    f.write(f"\n\n<!-- Pages {start+1}-{end} -->\n\n")
                    f.write(markdown)
                    f.write("\n\n")
                print("[OK] Batch converted, images/tables extracted, and markdown added.")
            except Exception as e:
                print(f"[ERROR] Error converting batch {start+1}-{end}: {e}")
            finally:
                if batch_pdf.exists():
                    os.remove(batch_pdf)

        print("\nRaw Markdown generation complete.")
        print(f"Total Extracted Images: {image_count}")
        print(f"Total Extracted Tables: {table_count}")
        
        # Cleanup temp dir if empty
        try:
            if self.temp_dir.exists() and not any(self.temp_dir.iterdir()):
                self.temp_dir.rmdir()
        except Exception:
            pass

        return raw_md_path
