"""
Document Ingestion Pipeline
Medical document processing with semantic chunking and metadata extraction.
"""

import os
import re
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime
from pathlib import Path

import structlog

logger = structlog.get_logger()


@dataclass
class DocumentMetadata:
    doc_id: str
    title: str
    authors: List[str] = field(default_factory=list)
    publication_date: Optional[str] = None
    version: str = "1.0"
    specialties: List[str] = field(default_factory=list)
    content_type: str = "unknown"  # guideline, textbook, research, drug_reference
    authority_level: int = 3  # 1-5 scale
    jurisdiction: str = "global"
    source_hash: str = ""
    ingestion_date: str = ""
    page_count: int = 0


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    sparse_vector: Optional[Dict] = None


class SemanticChunker:
    """Hierarchical semantic chunking for medical content."""

    HEADER_PATTERNS = [
        r"^Chapter\s+\d+",
        r"^\d+\.\d+\s+",
        r"^\d+\.\d+\.\d+\s+",
        r"^[A-Z][A-Z\s]{3,}$",
        r"^\d+\.\s+[A-Z]",
    ]

    def __init__(
        self,
        target_chunk_size: int = 512,
        chunk_overlap: int = 50,
        max_chunk_size: int = 1024,
    ):
        self.target_chunk_size = target_chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunk_size = max_chunk_size
        self.headers = [re.compile(p) for p in self.HEADER_PATTERNS]

    def chunk_document(
        self,
        text: str,
        doc_metadata: DocumentMetadata,
    ) -> List[Chunk]:
        """Split document into semantic chunks."""
        sections = self._split_by_headers(text)
        chunks = []

        for section in sections:
            section_chunks = self._chunk_section(section, doc_metadata)
            chunks.extend(section_chunks)

        logger.info(
            "Document chunked",
            doc_id=doc_metadata.doc_id,
            sections=len(sections),
            chunks=len(chunks),
        )
        return chunks

    def _split_by_headers(self, text: str) -> List[Dict]:
        """Split text by section headers."""
        lines = text.split("\n")
        sections = []
        current_header = ""
        current_lines = []

        for line in lines:
            is_header = any(h.match(line.strip()) for h in self.headers)
            if is_header and current_lines:
                sections.append({
                    "header": current_header,
                    "text": "\n".join(current_lines),
                })
                current_header = line.strip()
                current_lines = []
            elif is_header:
                current_header = line.strip()
            else:
                current_lines.append(line)

        if current_lines:
            sections.append({
                "header": current_header,
                "text": "\n".join(current_lines),
            })

        return sections if sections else [{"header": "", "text": text}]

    def _chunk_section(
        self,
        section: Dict,
        doc_metadata: DocumentMetadata,
    ) -> List[Chunk]:
        """Split section into overlapping token-sized chunks."""
        import uuid

        text = section["text"]
        words = text.split()

        if len(words) <= self.target_chunk_size:
            return [self._create_chunk(text, section["header"], doc_metadata)]

        chunks = []
        start = 0

        while start < len(words):
            end = min(start + self.target_chunk_size, len(words))
            chunk_text = " ".join(words[start:end])

            # Add section context
            if section["header"]:
                chunk_text = f"Section: {section['header']}\n{chunk_text}"

            chunks.append(self._create_chunk(chunk_text, section["header"], doc_metadata))
            start = end - self.chunk_overlap

        return chunks

    def _create_chunk(
        self,
        text: str,
        section_header: str,
        doc_metadata: DocumentMetadata,
    ) -> Chunk:
        import uuid

        return Chunk(
            chunk_id=str(uuid.uuid4()),
            doc_id=doc_metadata.doc_id,
            text=text,
            metadata={
                "source_title": doc_metadata.title,
                "section_path": section_header,
                "authority_level": doc_metadata.authority_level,
                "content_type": doc_metadata.content_type,
                "specialties": doc_metadata.specialties,
                "jurisdiction": doc_metadata.jurisdiction,
                "publication_date": doc_metadata.publication_date,
            },
        )


class DocumentParser:
    """Parse various document formats."""

    def parse(self, file_path: str) -> tuple[str, DocumentMetadata]:
        """Parse document and extract content + metadata."""
        ext = Path(file_path).suffix.lower()

        if ext == ".pdf":
            return self._parse_pdf(file_path)
        elif ext in (".docx", ".doc"):
            return self._parse_docx(file_path)
        elif ext == ".txt":
            return self._parse_txt(file_path)
        else:
            raise ValueError(f"Unsupported format: {ext}")

    def _parse_pdf(self, file_path: str) -> tuple[str, DocumentMetadata]:
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        text_parts = []

        for page in doc:
            text_parts.append(page.get_text())

        full_text = "\n\n".join(text_parts)

        # Extract metadata from PDF
        meta = doc.metadata or {}

        doc_meta = DocumentMetadata(
            doc_id=self._compute_hash(file_path),
            title=meta.get("title", Path(file_path).stem),
            authors=[meta.get("author", "")] if meta.get("author") else [],
            publication_date=meta.get("creationDate", ""),
            page_count=len(doc),
            source_hash=self._compute_hash(full_text),
            ingestion_date=datetime.utcnow().isoformat(),
        )

        doc.close()
        return full_text, doc_meta

    def _parse_docx(self, file_path: str) -> tuple[str, DocumentMetadata]:
        from docx import Document

        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)

        doc_meta = DocumentMetadata(
            doc_id=self._compute_hash(file_path),
            title=doc.core_properties.title or Path(file_path).stem,
            authors=[doc.core_properties.author] if doc.core_properties.author else [],
            publication_date=str(doc.core_properties.created) if doc.core_properties.created else None,
            source_hash=self._compute_hash(full_text),
            ingestion_date=datetime.utcnow().isoformat(),
        )

        return full_text, doc_meta

    def _parse_txt(self, file_path: str) -> tuple[str, DocumentMetadata]:
        with open(file_path, "r", encoding="utf-8") as f:
            full_text = f.read()

        doc_meta = DocumentMetadata(
            doc_id=self._compute_hash(file_path),
            title=Path(file_path).stem,
            source_hash=self._compute_hash(full_text),
            ingestion_date=datetime.utcnow().isoformat(),
        )

        return full_text, doc_meta

    def _compute_hash(self, content: str) -> str:
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class IngestionPipeline:
    """End-to-end document ingestion pipeline."""

    def __init__(self, config):
        self.config = config
        self.parser = DocumentParser()
        self.chunker = SemanticChunker()
        self.openai_client = None
        try:
            from openai import OpenAI
            self.openai_client = OpenAI(api_key=config.get("OPENAI_API_KEY", ""))
        except Exception:
            pass

    def ingest(self, file_path: str, metadata_overrides: Optional[Dict] = None) -> Dict:
        """
        Full ingestion pipeline:
        1. Parse document
        2. Extract metadata
        3. Semantic chunking
        4. Generate embeddings
        5. Upsert to vector store
        """
        logger.info("Starting ingestion", file=file_path)
        start = datetime.utcnow()

        # Step 1: Parse
        text, doc_meta = self.parser.parse(file_path)

        # Apply overrides
        if metadata_overrides:
            for key, value in metadata_overrides.items():
                if hasattr(doc_meta, key):
                    setattr(doc_meta, key, value)

        # Step 2: Chunk
        chunks = self.chunker.chunk_document(text, doc_meta)

        # Step 3: Generate embeddings
        embedded_chunks = self._generate_embeddings(chunks)

        # Step 4: Store (Pinecone)
        store_result = self._store_chunks(embedded_chunks)

        duration = (datetime.utcnow() - start).total_seconds()

        return {
            "doc_id": doc_meta.doc_id,
            "title": doc_meta.title,
            "chunks_created": len(chunks),
            "chunks_stored": store_result.get("stored", 0),
            "duration_sec": duration,
            "status": "success",
        }

    def _generate_embeddings(self, chunks: List[Chunk]) -> List[Chunk]:
        """Generate embeddings for chunks."""
        if not self.openai_client:
            return chunks

        batch_size = 32
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.text[:8000] for c in batch]  # Truncate to 8k chars

            try:
                response = self.openai_client.embeddings.create(
                    model=self.config.get("EMBEDDING_MODEL", "text-embedding-3-large"),
                    input=texts,
                )
                for chunk, embedding in zip(batch, response.data):
                    chunk.embedding = embedding.embedding
            except Exception as e:
                logger.error("Embedding generation failed", error=str(e))

        return chunks

    def _store_chunks(self, chunks: List[Chunk]) -> Dict:
        """Store chunks in vector database."""
        try:
            from pinecone import Pinecone
            pc = Pinecone(api_key=self.config.get("PINECONE_API_KEY", ""))
            index = pc.Index(self.config.get("PINECONE_INDEX", "medical-rag"))

            vectors = []
            for chunk in chunks:
                if chunk.embedding:
                    vectors.append({
                        "id": chunk.chunk_id,
                        "values": chunk.embedding,
                        "metadata": {
                            **chunk.metadata,
                            "text": chunk.text[:1000],  # Truncate for metadata
                            "doc_id": chunk.doc_id,
                        },
                    })

            if vectors:
                # Upsert in batches
                batch_size = 100
                for i in range(0, len(vectors), batch_size):
                    batch = vectors[i:i + batch_size]
                    index.upsert(vectors=batch)

            return {"stored": len(vectors)}

        except Exception as e:
            logger.error("Vector store failed", error=str(e))
            return {"stored": 0, "error": str(e)}
