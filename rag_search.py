"""
RAG (Retrieval-Augmented Generation) search module.
Uses ChromaDB + OpenAI embeddings to semantically index and query resumes.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils import VECTOR_DB_DIR, get_candidate_id, get_candidate_name, load_text_file

logger = logging.getLogger(__name__)

COLLECTION_NAME = "resumes"


class ResumeRAG:
    """
    Manages a ChromaDB vector store for resume documents.

    Usage:
        rag = ResumeRAG()
        if not rag.load_existing_index():
            rag.build_index(resume_files)
        results = rag.search("Python FastAPI PostgreSQL 3 years", k=5)
    """

    def __init__(self, persist_dir: Optional[str] = None) -> None:
        self.persist_dir = persist_dir or str(VECTOR_DB_DIR)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vectorstore: Optional[Chroma] = None
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=80,
            separators=["\n\n", "\n", " ", ""],
        )

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def load_existing_index(self) -> bool:
        """
        Attempt to load a pre-existing ChromaDB collection.
        Returns True if the index is non-empty and ready to use.
        """
        try:
            store = Chroma(
                collection_name=COLLECTION_NAME,
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings,
            )
            if store._collection.count() > 0:
                self.vectorstore = store
                logger.info(
                    "Loaded existing index with %d chunks.",
                    store._collection.count(),
                )
                return True
        except Exception as exc:
            logger.debug("Could not load existing index: %s", exc)
        return False

    def build_index(self, resume_files: List[str]) -> None:
        """
        Build (or rebuild) the ChromaDB index from *resume_files*.
        Each file is split into overlapping chunks with metadata.
        """
        if not resume_files:
            logger.warning("No resume files provided – index not built.")
            return

        documents: List[Document] = []
        for file_path in resume_files:
            try:
                text = load_text_file(file_path)
            except OSError as exc:
                logger.error("Cannot read %s: %s", file_path, exc)
                continue

            candidate_id = get_candidate_id(file_path)
            candidate_name = get_candidate_name(file_path)
            chunks = self._splitter.split_text(text)
            for i, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "candidate_id": candidate_id,
                            "candidate_name": candidate_name,
                            "file_path": file_path,
                            "chunk_index": i,
                        },
                    )
                )

        # Delete any prior collection to start fresh
        try:
            import chromadb

            client = chromadb.PersistentClient(path=self.persist_dir)
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=self.persist_dir,
        )
        logger.info(
            "Built index: %d chunks from %d resumes.",
            len(documents),
            len(resume_files),
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """
        Semantic search for the *k* most relevant resume chunks.

        Returns a deduplicated list of candidates (one entry per candidate),
        ordered by best relevance score.  Each entry has::

            {
                "candidate_id": str,
                "candidate_name": str,
                "file_path": str,
                "relevance_score": float,   # 0–1, higher = more relevant
                "relevant_excerpt": str,
            }
        """
        if self.vectorstore is None:
            logger.warning("Vector store not initialised – returning empty results.")
            return []

        try:
            raw = self.vectorstore.similarity_search_with_relevance_scores(query, k=k * 3)
        except Exception as exc:
            logger.error("Search error: %s", exc)
            return []

        # Deduplicate: keep the highest-scoring chunk per candidate
        best: Dict[str, Dict[str, Any]] = {}
        for doc, score in raw:
            cid = doc.metadata["candidate_id"]
            if cid not in best or score > best[cid]["relevance_score"]:
                best[cid] = {
                    "candidate_id": cid,
                    "candidate_name": doc.metadata["candidate_name"],
                    "file_path": doc.metadata["file_path"],
                    "relevance_score": round(float(score), 4),
                    "relevant_excerpt": doc.page_content,
                }

        # Sort by relevance descending, return top-k unique candidates
        return sorted(best.values(), key=lambda x: x["relevance_score"], reverse=True)[:k]

    def search_by_requirements(
        self, requirements: Dict[str, Any], k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Convenience wrapper: build a query from *requirements* dict and search.
        """
        parts: List[str] = []
        if requirements.get("role_title"):
            parts.append(requirements["role_title"])
        parts.extend(requirements.get("must_have", [])[:6])
        parts.extend(requirements.get("tech_skills", [])[:4])
        query = " ".join(parts)
        return self.search(query, k=k)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def is_ready(self) -> bool:
        """Return True when the index is loaded and non-empty."""
        return (
            self.vectorstore is not None
            and self.vectorstore._collection.count() > 0
        )
