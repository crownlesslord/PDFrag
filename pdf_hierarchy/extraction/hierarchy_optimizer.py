import os
import re
from pathlib import Path
from typing import Optional
from google import genai

class HierarchyOptimizer:
    def __init__(
        self,
        gemini_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
    ):
        gemini_key = gemini_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self.client = genai.Client(api_key=gemini_key) if gemini_key else None

    def optimize(self, raw_md_path: Path, output_md_path: Path) -> bool:
        """
        Reads raw markdown, finds headings, and uses Gemini to optimize them.
        Saves the resulting clean markdown to output_md_path.
        """
        if not raw_md_path.exists():
            raise FileNotFoundError(f"Raw markdown file not found: {raw_md_path}")
            
        output_md_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Read raw content
        with open(raw_md_path, "r", encoding="utf-8") as f:
            markdown_content = f.read()
            
        # Extract headings
        print("Extracting headings for optimization...")
        headings = []
        for line in markdown_content.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                headings.append(re.sub(r"^#+\s*", "", line))
            elif re.fullmatch(r"\*\*.+\*\*", line):
                headings.append(line.strip("*").strip())

        print(f"Found {len(headings)} headings.")
        
        if not headings or not self.client:
            print("Skipping Gemini hierarchy optimization (either no headings or Gemini API client not available). Keeping file raw.")
            return False

        # Clean headings using Gemini
        print("Sending headings to Gemini to optimize hierarchy...")
        heading_text = "\n".join(f"{i}. {h}" for i, h in enumerate(headings, 1))
        
        prompt = f"""
You are an expert document structure analyzer. Your task is to process a list of headings extracted from a PDF, correct OCR errors, merge headings that were split across lines, filter out false headings (such as table content, page numbers, or noise), and assign the appropriate Markdown heading level (#, ##, ###, ####).

Rules:
1. You must return a JSON array of objects of the EXACT same length as the input array.
2. Each object in the array must contain two keys:
   - "original": The exact string of the input heading.
   - "corrected": The corrected heading with its Markdown level prepended, or null if the heading is noise or was merged.
3. Correct OCR mistakes (e.g., fix typos, merge broken words, fix spacing like "1 . 1 lntroduction" -> "1.1 Introduction") but do not rewrite the wording of valid headings.
4. If a heading is split across multiple items (e.g., "Chapter 1" and then "Introduction" on the next line):
   - Merge them into the "corrected" field of the first item (e.g., "# Chapter 1: Introduction").
   - Set the "corrected" field of the subsequent split item(s) to null.
5. If an item is noise (e.g., table headers, table cells, page numbers, footer noise):
   - Set "corrected" to null to remove it.
6. Infer hierarchy and prepend the correct Markdown heading syntax:
   - # (Level 1) for main chapters or major sections (e.g., "1. Introduction").
   - ## (Level 2) for subsections (e.g., "1.1 Background").
   - ### (Level 3) for sub-subsections.

Input Headings:
{heading_text}
"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            
            new_headings = [
                line.strip()
                for line in response.text.splitlines()
                if line.strip().startswith("#")
            ]
            
            print(f"Original headings count: {len(headings)}")
            print(f"Gemini headings count:   {len(new_headings)}")
            
            # Map/replace in markdown
            idx = 0
            heading_pattern = re.compile(r'^(#{1,6}\s+.*|\*\*.+\*\*)$', re.MULTILINE)
            
            def replace_heading(match):
                nonlocal idx
                if idx >= len(new_headings):
                    return match.group(0)
                replacement = new_headings[idx]
                idx += 1
                return replacement

            updated_markdown = heading_pattern.sub(replace_heading, markdown_content)
            
            with open(output_md_path, "w", encoding="utf-8") as f:
                f.write(updated_markdown)
                
            print(f"Successfully wrote hierarchical markdown to: {output_md_path} (Replaced {idx} headings)")
            
            # Delete raw file if successfully optimized
            if raw_md_path.exists():
                os.remove(raw_md_path)
            return True
            
        except Exception as e:
            print(f"[ERROR] Error during Gemini hierarchy optimization: {e}")
            print("Keeping raw Markdown without optimization instead.")
            return False
