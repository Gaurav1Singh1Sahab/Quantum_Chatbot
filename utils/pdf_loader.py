
from pathlib import Path
from typing import List
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

# Load environment variables (optional)
load_dotenv()


def load_pdfs_from_directory(pdf_dir: Path) -> List[Document]:
    """
    Load all PDF files from a directory using PyPDFLoader.

    Args:
        pdf_dir (Path): Path to directory containing PDF files.

    Returns:
        List[Document]: List of LangChain Document objects.
    """

    if not pdf_dir.exists():
        raise FileNotFoundError(f"Directory not found: {pdf_dir}")

    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(f"No PDF files found in directory: {pdf_dir}")

    documents: List[Document] = []

    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()  # Use load() for simplicity
        documents.extend(docs)

    print(f"Loaded {len(documents)} pages from PDFs")
    return documents


# Optional test block (runs only if file executed directly)
if __name__ == "__main__":
    pdf_path = os.getenv("RAW_PDF_FILE")
    if not pdf_path:
        raise ValueError("RAW_PDF_FILE environment variable not set")
    PDF_DIR = Path(pdf_path)
    load_pdfs_from_directory(PDF_DIR)
