"""
Enterprise-grade RAG pipeline using:
- Ollama (Embeddings + LLM)
- ChromaDB (Persistent Vector Store)
- Incremental Re-indexing
- Streamlit-ready
"""

from pathlib import Path
from typing import List
from duckduckgo_search import DDGS
import os
import uuid

from dotenv import load_dotenv
load_dotenv()

# LangChain imports
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma

# --------------------------------------------------
# ENV CONFIG
# --------------------------------------------------

PROCESSED_JSON_DIR = Path(os.getenv("PROCESSED_JSON_DIR"))
CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR", "./chroma_db"))

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text:latest")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:1b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# --------------------------------------------------
# EMBEDDING + LLM
# --------------------------------------------------

def load_embedding_model() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def load_llm() -> Ollama:
    return Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL)


# --------------------------------------------------
# VECTOR STORE
# --------------------------------------------------

def load_vectorstore(embedding_model: OllamaEmbeddings) -> Chroma:
    """
    Load an existing Chroma vector store.
    """
    if not CHROMA_DB_DIR.exists():
        raise FileNotFoundError(f"Vector DB not found at {CHROMA_DB_DIR}. Please run ingestion first.")
    return Chroma(persist_directory=str(CHROMA_DB_DIR), embedding_function=embedding_model)


def create_vectorstore(documents: List[Document], embedding_model: OllamaEmbeddings) -> Chroma:
    """
    Create a new Chroma vector store from documents.
    """
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=str(CHROMA_DB_DIR)
    )
    vectorstore.persist()
    return vectorstore


def incremental_index(new_chunks: List[Document], embedding_model: OllamaEmbeddings) -> None:
    """
    Incrementally index new documents into existing Chroma DB.
    """
    vectorstore = load_vectorstore(embedding_model)
    existing_ids = set(vectorstore.get()["ids"])

    docs_to_add = [
        doc for doc in new_chunks
        if doc.metadata.get("chunk_id") not in existing_ids
    ]

    if not docs_to_add:
        print("✅ No new chunks to index.")
        return

    vectorstore.add_documents(docs_to_add)
    vectorstore.persist()
    print(f"✅ Indexed {len(docs_to_add)} new chunks.")


# --------------------------------------------------
# RETRIEVER
# --------------------------------------------------

def build_retriever(vectorstore: Chroma):
    """
    Build a retriever for RAG querying.
    """
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )


# --------------------------------------------------
# RAG QUERY
# --------------------------------------------------

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an expert enterprise research assistant.

Use ONLY the following context to answer the question.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
)


def rag_query(question: str, retriever, llm):
    """
    Run RAG query using vectorstore retriever and Ollama LLM
    """
    # Use .invoke() instead of .get_relevant_documents()
    docs = retriever.invoke(question)

    # if not docs:
    #     return "No relevant documents found."
    if len(docs) == 0:
        return None   # <-- KEY CHANGE

    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = f"""
You are an expert enterprise research assistant.

Use ONLY the following context to answer the question.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""

    return llm.invoke(final_prompt)

# Web Based search
def web_search_answer(query, llm):

    with DDGS() as ddg:
        results = ddg.text(query, max_results=5)

    web_text = "\n\n".join([r["body"] for r in results])

    if not web_text.strip():
        return "Unable to find this information online."

    prompt = f"""
Use this online information to answer the question:

Online info:
{web_text}

Question:
{query}

Answer clearly:
"""
    
    return llm.invoke(prompt)

# Hybrid Search
def hybrid_query(question, retriever, llm):

    rag_answer = rag_query(question, retriever, llm)

    if rag_answer:
        return rag_answer
    
    else:
        return web_search_answer(question, llm)



# --------------------------------------------------
# PIPELINE ORCHESTRATOR
# --------------------------------------------------

def run_rag_pipeline(chunks: List[Document]):
    """
    Full end-to-end pipeline:
    - Embedding
    - Vector store creation / loading
    - Retrieval
    - RAG querying
    """

    embedding_model = load_embedding_model()
    llm = load_llm()

    if CHROMA_DB_DIR.exists():
        print("📦 Loading existing ChromaDB...")
        incremental_index(chunks, embedding_model)
        vectorstore = load_vectorstore(embedding_model)
    else:
        print("🆕 Creating new ChromaDB...")
        vectorstore = create_vectorstore(chunks, embedding_model)

    retriever = build_retriever(vectorstore)
    return retriever, llm
