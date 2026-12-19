"""Hybrid retrieval using vector search, Neo4j and configurable LLMs."""


import json
from typing import Any

from neo4j import Driver

from src.retrieval.embeddings import EmbeddingService
from src.retrieval.vector_search import VectorSearch
from src.retrieval.graph_expansion import GraphExpansion
from src.llm.gemini_service import GeminiService


class HybridRetriever:
    """Combine semantic search, graph expansion and LLM generation."""

    def __init__(self, driver: Driver) -> None:
        self.embedding_service = EmbeddingService()
        self.vector_search = VectorSearch(driver)
        self.graph_expansion = GraphExpansion(driver)
        self.gemini_service = GeminiService()

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        expand_graph_hops: int = 1,
    ) -> dict[str, Any]:
        """Retrieve relevant information and generate a grounded answer."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if expand_graph_hops not in (1, 2):
            raise ValueError("Graph expansion hops must be 1 or 2.")

        # 1. Generate question embedding.
        query_embedding = self.embedding_service.embed_text(question)

        # 2. Perform semantic vector search.
        sources = self.vector_search.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        # 3. Extract retrieved chunk identifiers.
        chunk_urns = [
            source["chunk_urn"]
            for source in sources
        ]

        # 4. Expand the Neo4j knowledge graph.
        graph_context = self.graph_expansion.expand(
            chunk_urns=chunk_urns,
            hops=expand_graph_hops,
        )

        # 5. Generate an evidence-grounded answer.
        if not sources:
            answer = (
                "I could not find relevant information "
                "in the indexed documents."
            )

        else:
            prompt = f"""
You are an assistant answering questions about technical systems.

Answer the user's question using only the supplied evidence.

IMPORTANT RULES:

1. Do not invent information or permissions.
2. Clearly state when information is unavailable.
3. Use the retrieved document chunks as evidence.
4. Use the knowledge graph to explain relationships
   between systems, resources, roles and actors.
5. Mention relevant entity names from the graph context.
6. Cite graph entities using their exact URNs from the
   supplied graph context, in the format [Entity: entity_urn].
7. Never invent or modify an entity URN.
8. Include supporting chunk URNs in your answer
   using the format [Source: chunk_urn].
9. Distinguish explicitly stated permissions from
   permissions that cannot be confirmed.
10. Keep the answer clear and concise.
USER QUESTION:
{question}

RETRIEVED DOCUMENT CHUNKS:
{json.dumps(sources, indent=2, ensure_ascii=False)}

KNOWLEDGE GRAPH CONTEXT:
{json.dumps(graph_context, indent=2, ensure_ascii=False)}

Provide the final answer with supporting document and
graph entity references. Only cite entities present in
the supplied knowledge graph context.
"""

            answer = self.gemini_service.generate_answer(prompt)

        # 6. Return answer, document evidence and graph context.
        return {
            "answer": answer,
            "sources": sources,
            "graph_context": graph_context,
        }