"""PHASE 8 — operational knowledge: the documents, the index, the retrieval.

Five small modules rather than one RAG class:

    documents_loader   read the six SOPs, parse their frontmatter, chunk them
    embeddings         text -> vectors, behind one interface
    store              vectors -> a vector database, behind one interface
    ingest             load -> chunk -> embed -> upsert, as a script
    retriever          a question -> the passages that answer it

The division matters more than it looks. Each end of the pipeline has a real
implementation and a local one — Pinecone and an exact in-memory search,
Gemini and a deterministic bag-of-words projection — so the test suite and the
offline demos run the *actual* chunking, upsert, top-k and threshold logic with
no credentials and no network, rather than a mock of it.

What this package is not allowed to do, and does not: touch live state. It
reads documents and writes vectors. The battery, the mission and the fleet live
in the simulator and PostgreSQL, and a retrieved passage is guidance about
procedure — never a fact about a drone, and never an instruction to anything.
"""

from app.rag.documents_loader import (
    DOCUMENTS_DIR,
    DocumentError,
    KnowledgeChunk,
    KnowledgeDocument,
    chunk_document,
    chunk_documents,
    load_document,
    load_documents,
)
from app.rag.embeddings import (
    EmbeddingError,
    EmbeddingProvider,
    GeminiEmbeddings,
    HashingEmbeddings,
    build_embeddings,
    try_build_embeddings,
)
from app.rag.ingest import IngestReport, ingest
from app.rag.retriever import (
    KnowledgeContext,
    KnowledgeRetriever,
    build_mission_query,
    build_query,
    build_retriever,
    offline_retriever,
    try_build_retriever,
)
from app.rag.store import (
    InMemoryStore,
    PineconeStore,
    VectorMatch,
    VectorRecord,
    VectorStore,
    VectorStoreError,
    build_store,
    try_build_store,
)

__all__ = [
    "DOCUMENTS_DIR",
    "DocumentError",
    "EmbeddingError",
    "EmbeddingProvider",
    "GeminiEmbeddings",
    "HashingEmbeddings",
    "InMemoryStore",
    "IngestReport",
    "KnowledgeChunk",
    "KnowledgeContext",
    "KnowledgeDocument",
    "KnowledgeRetriever",
    "PineconeStore",
    "VectorMatch",
    "VectorRecord",
    "VectorStore",
    "VectorStoreError",
    "build_embeddings",
    "build_mission_query",
    "build_query",
    "build_retriever",
    "build_store",
    "chunk_document",
    "chunk_documents",
    "ingest",
    "load_document",
    "load_documents",
    "offline_retriever",
    "try_build_embeddings",
    "try_build_retriever",
    "try_build_store",
]
