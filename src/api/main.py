"""FastAPI application for the Semantic GraphRAG Engine."""

import logging
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.graph.neo4j_client import Neo4jClient
from src.ingestion.pipeline import ingest_document
from src.retrieval.hybrid_retriever import HybridRetriever


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


app = FastAPI(
    title="Semantic GraphRAG Engine",
    description=(
        "A hybrid Retrieval-Augmented Generation system "
        "using vector search, Neo4j and configurable LLMs."
    ),
    version="1.0.0",
)


class QueryRequest(BaseModel):
    """Request model for document retrieval."""

    question: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0, le=20)
    expand_graph_hops: int = Field(default=1, ge=1, le=2)


@app.get("/")
def root() -> dict[str, str]:
    """Return API information."""

    return {
        "message": "Semantic GraphRAG Engine API is running.",
        "version": "1.0.0",
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Check API and Neo4j connectivity."""

    client: Neo4jClient | None = None

    try:
        client = Neo4jClient()
        client.verify_connection()

        return {
            "status": "healthy",
            "database": "connected",
        }

    except Exception as error:
        logger.exception("Health check failed.")

        raise HTTPException(
            status_code=503,
            detail="Health check failed: database connection is unavailable.",
        ) from error

    finally:
        if client is not None:
            client.close()


@app.post("/api/v1/rag/ingest")
async def ingest_endpoint(
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Upload and index a Markdown or PDF document."""

    filename = file.filename or "uploaded_document"
    suffix = Path(filename).suffix.lower()

    if suffix not in (".md", ".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only Markdown and PDF files are supported.",
        )

    temporary_path: Path | None = None

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        document_id = (
            Path(filename)
            .stem
            .lower()
            .replace(" ", "_")
        )

        result = ingest_document(
            file_path=temporary_path,
            store=True,
            document_id=document_id,
        )

        logger.info(
            "Document indexed successfully: %s",
            document_id,
        )

        return {
            "message": "Document indexed successfully.",
            "document_urn": result.get("document_urn"),
            "chunks_indexed": result.get("chunks_indexed", 0),
            "entities": result.get("entities", {}),
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Document ingestion failed.")

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed. Check application logs.",
        ) from error

    finally:
        await file.close()

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@app.post("/api/v1/rag/query")
def query_endpoint(
    request: QueryRequest,
) -> dict[str, Any]:
    """Answer questions using vector and graph retrieval."""

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="question cannot be empty",
        )

    client: Neo4jClient | None = None

    try:
        client = Neo4jClient()
        client.verify_connection()

        retriever = HybridRetriever(client.driver)

        result = retriever.retrieve(
            question=request.question,
            top_k=request.top_k,
            expand_graph_hops=request.expand_graph_hops,
        )

        sources = [
            {
                "chunk_urn": source["chunk_urn"],
                "score": source["score"],
                "text": source["text"],
                "text_snippet": source["text"][:300],
            }
            for source in result["sources"]
        ]

        graph_context = [
            {
                **entity,
                "related_actors": entity.get(
                    "related_actors",
                    [],
                ),
            }
            for entity in result["graph_context"]
        ]

        logger.info(
            "Query completed successfully. Retrieved %d sources "
            "and %d graph entities.",
            len(sources),
            len(graph_context),
        )

        return {
            "answer": result["answer"],
            "sources": sources,
            "graph_context": graph_context,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("RAG query failed.")

        raise HTTPException(
            status_code=500,
            detail="Query failed. Check application logs.",
        ) from error

    finally:
        if client is not None:
            client.close()



