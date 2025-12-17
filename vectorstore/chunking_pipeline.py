"""
Enterprise-grade document chunking pipeline for ERP Chatbot.

Pipeline:
JSON -> LangChain Documents -> Semantic Chunking -> UUID-enriched Chunks

Compatible with:
- Ollama embeddings (nomic-embed-text)
- Chroma / FAISS / Qdrant vector stores
"""

import json
import uuid
from pathlib import Path
from typing import List, Dict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120


# ------------------------------------------------------------------
# Load processed JSON files
# ------------------------------------------------------------------

def load_processed_json(json_dir: Path) -> List[Dict]:
    """
    Load processed JSON documents from disk.

    Args:
        json_dir (Path): Directory containing processed JSON files

    Returns:
        List[Dict]: Parsed JSON documents
    """
    if not json_dir.exists():
        raise FileNotFoundError(f"JSON directory not found: {json_dir}")

    json_files = list(json_dir.glob("*.json"))
    if not json_files:
        raise ValueError(f"No JSON files found in {json_dir}")

    documents: List[Dict] = []

    for file in json_files:
        with open(file, "r", encoding="utf-8") as f:
            documents.append(json.load(f))

    return documents


# ------------------------------------------------------------------
# Convert JSON -> LangChain Documents
# ------------------------------------------------------------------

def json_to_documents(processed_docs: List[Dict]) -> List[Document]:
    """
    Convert JSON documents into LangChain Document objects.

    Args:
        processed_docs (List[Dict]): JSON records

    Returns:
        List[Document]: LangChain documents
    """
    documents: List[Document] = []

    for item in processed_docs:
        documents.append(
            Document(
                page_content=item["body"],
                metadata={
                    "uuid": item["uuid"],
                    "file_name": item["file_name"],
                    "country": item["country"],
                    "author": item["author"],
                },
            )
        )

    return documents


# ------------------------------------------------------------------
# Semantic Chunking (Ollama-safe)
# ------------------------------------------------------------------

def chunk_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Perform semantic-aware chunking using RecursiveCharacterTextSplitter.

    Args:
        documents (List[Document]): Input documents
        chunk_size (int): Max chunk size (characters)
        chunk_overlap (int): Overlap between chunks

    Returns:
        List[Document]: Chunked documents
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    return splitter.split_documents(documents)


# ------------------------------------------------------------------
# Add Chunk-Level Metadata
# ------------------------------------------------------------------

def enrich_chunks(chunks: List[Document]) -> List[Document]:
    """
    Add UUID and index metadata to each chunk.

    Args:
        chunks (List[Document]): Chunked documents

    Returns:
        List[Document]: Enriched chunks
    """
    enriched_chunks: List[Document] = []

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = str(uuid.uuid4())
        chunk.metadata["chunk_index"] = idx
        enriched_chunks.append(chunk)

    return enriched_chunks


# ------------------------------------------------------------------
# Embedding Model (Ollama)
# ------------------------------------------------------------------

def get_embedding_model() -> OllamaEmbeddings:
    """
    Initialize Ollama embedding model.

    Returns:
        OllamaEmbeddings
    """
    return OllamaEmbeddings(model="nomic-embed-text:latest")


# ------------------------------------------------------------------
# End-to-End Chunking Pipeline
# ------------------------------------------------------------------

def run_chunking_pipeline(processed_json_dir: Path) -> List[Document]:
    """
    Complete chunking pipeline from JSON to vector-store-ready chunks.

    Args:
        processed_json_dir (Path): Directory of processed JSON files

    Returns:
        List[Document]: Final enriched chunks
    """
    json_docs = load_processed_json(processed_json_dir)
    documents = json_to_documents(json_docs)
    chunks = chunk_documents(documents)
    final_chunks = enrich_chunks(chunks)

    return final_chunks




