import uuid
"""
Enterprise-grade PDF → JSON processor.

- Loads PDFs using pdf_loader
- Adds metadata
- Saves processed JSON files
"""

from pathlib import Path
from typing import List, Dict
import os
import json
import random

from dotenv import load_dotenv
from langchain_core.documents import Document

from pdf_loader import load_pdfs_from_directory


# Load environment variables
load_dotenv()


# -------------------------------
# Metadata configuration
# -------------------------------
COUNTRIES = [
    "India", "USA", "Germany", "France",
    "Japan", "UK", "Canada", "Australia"
]

AUTHORS = [
    "Amit Verma", "John Smith", "Maria Garcia",
    "Akira Tanaka", "Sophie Martin", "Rahul Sharma"
]


# -------------------------------
# Core processing function
# -------------------------------
def process_pdfs_to_json() -> List[Dict]:
    """
    Process all PDFs from RAW_PDF_FILE directory
    and convert them into JSON files inside OUTPUT_JSON_DIR.

    Returns:
        List[Dict]: List of processed JSON objects.
    """

    raw_pdf_path = os.getenv("RAW_PDF_FILE")
    output_json_path = os.getenv("OUTPUT_JSON_DIR")

    if not raw_pdf_path:
        raise ValueError("Environment variable RAW_PDF_FILE is not set")

    if not output_json_path:
        raise ValueError("Environment variable OUTPUT_JSON_DIR is not set")

    pdf_dir = Path(raw_pdf_path)
    output_dir = Path(output_json_path)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load PDFs
    documents: List[Document] = load_pdfs_from_directory(pdf_dir)

    # Group pages by PDF file
    grouped_docs: Dict[str, List[str]] = {}

    for doc in documents:
        if "source" in doc.metadata:
            pdf_name = Path(doc.metadata["source"]).name
        elif "source_path" in doc.metadata:
            pdf_name = Path(doc.metadata["source_path"]).name
        else:
            raise ValueError("PDF source path missing in document metadata")

        grouped_docs.setdefault(pdf_name, []).append(doc.page_content)

    processed_data: List[Dict] = []

    # Convert each PDF into JSON
    for pdf_file_name, pages in grouped_docs.items():
        body_text = "\n".join(pages).strip()

        json_data = {
            "uuid": str(uuid.uuid4()), 
            "file_name": pdf_file_name,
            "country": random.choice(COUNTRIES),
            "author": random.choice(AUTHORS),
            "body": body_text
        }

        json_file_path = output_dir / f"{Path(pdf_file_name).stem}.json"

        with open(json_file_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=4, ensure_ascii=False)

        processed_data.append(json_data)

    return processed_data


# -------------------------------
# Optional CLI execution
# -------------------------------
if __name__ == "__main__":
    results = process_pdfs_to_json()
    print(f"✅ Successfully processed {len(results)} PDF files into JSON")
