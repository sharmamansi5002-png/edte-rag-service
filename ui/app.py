"""Streamlit dashboard for the Semantic GraphRAG Engine."""

import os

import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Semantic GraphRAG Engine",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Semantic GraphRAG Engine")
st.caption(
    "EDTE Team 4 | Hybrid Retrieval-Augmented Generation "
    "with Vector Search and Neo4j Knowledge Graph"
)

# SYSTEM STATUS

st.header("System Status")

try:
    response = requests.get(
        f"{API_URL}/health",
        timeout=(5, 10),
    )

    if response.ok:
        st.success("API and Neo4j database are connected.")
        st.json(response.json())
    else:
        st.error(f"Health check failed: {response.status_code}")

except requests.RequestException as error:
    st.error(f"Cannot connect to the API: {error}")

st.divider()

# DOCUMENT INGESTION

st.header("📄 Document Upload and Indexing")

st.write(
    "Upload a PDF or Markdown document to extract text, "
    "create semantic chunks, generate embeddings, "
    "and populate the knowledge graph."
)

uploaded_file = st.file_uploader(
    "Choose a document",
    type=["pdf", "md"],
)

if st.button(
    "Upload and Index Document",
    disabled=uploaded_file is None,
):
    with st.spinner("Processing and indexing document..."):
        try:
            response = requests.post(
                f"{API_URL}/api/v1/rag/ingest",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                    )
                },
                timeout=(10, 300),
            )

            if response.ok:
                result = response.json()

                st.success(
                    result.get(
                        "message",
                        "Document indexed successfully.",
                    )
                )

                st.write(
                    "**Document URN:**",
                    result.get("document_urn", "N/A"),
                )

                st.metric(
                    "Chunks Indexed",
                    result.get("chunks_indexed", 0),
                )

                st.subheader("Extracted Entities")
                st.json(result.get("entities", {}))

            else:
                st.error(
                    f"Indexing failed ({response.status_code}): "
                    f"{response.text[:1000]}"
                )

        except requests.Timeout:
            st.error("Document processing timed out.")

        except requests.RequestException as error:
            st.error(f"Could not connect to API: {error}")

st.divider()

# QUESTION ANSWERING

st.header("💬 Ask Questions")

st.write(
    "Ask questions about your uploaded documents using "
    "semantic vector retrieval and knowledge graph expansion."
)

question = st.text_area(
    "Enter your question",
    placeholder="Example: What permissions does the Manager have?",
    height=100,
)

col1, col2 = st.columns(2)

with col1:
    top_k = st.number_input(
        "Number of retrieved chunks",
        min_value=1,
        max_value=20,
        value=5,
    )

with col2:
    graph_hops = st.selectbox(
        "Knowledge graph expansion hops",
        options=[1, 2],
        index=0,
    )

if st.button("🔍 Ask Question", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner(
            "Retrieving documents, expanding graph context "
            "and generating your answer..."
        ):
            try:
                response = requests.post(
                    f"{API_URL}/api/v1/rag/query",
                    json={
                        "question": question.strip(),
                        "top_k": int(top_k),
                        "expand_graph_hops": int(graph_hops),
                    },
                    timeout=(10, 300),
                )

                if response.ok:
                    result = response.json()

                    # GENERATED ANSWER
                    st.divider()
                    st.subheader("💡 Generated Answer")
                    st.write(
                        result.get(
                            "answer",
                            "No answer was returned by the API.",
                        )
                    )

                    # RETRIEVED SOURCE CHUNKS
                    st.subheader("📚 Retrieved Source Documents")

                    sources = result.get("sources", [])

                    if sources:
                        for index, source in enumerate(
                            sources,
                            start=1,
                        ):
                            with st.expander(
                                f"Source {index}: "
                                f"{source.get('chunk_urn', 'Unknown')}"
                            ):
                                st.write(
                                    "**Chunk URN:**",
                                    source.get("chunk_urn", "N/A"),
                                )
                                st.write(
                                    "**Similarity Score:**",
                                    source.get("score", "N/A"),
                                )
                                st.write(
                                    source.get(
                                        "text",
                                        source.get("text_snippet", ""),
                                    )
                                )
                    else:
                        st.info("No source chunks were retrieved.")

                    # KNOWLEDGE GRAPH CONTEXT
                    st.subheader("🔗 Knowledge Graph Context")

                    graph_context = result.get(
                        "graph_context",
                        [],
                    )

                    if graph_context:
                        for index, entity in enumerate(
                            graph_context,
                            start=1,
                        ):
                            with st.expander(
                                f"Graph Entity {index}: "
                                f"{entity.get('entity_name', 'Unknown')}"
                            ):
                                st.write(
                                    "**Entity Name:**",
                                    entity.get("entity_name", "N/A"),
                                )
                                st.write(
                                    "**Entity Type:**",
                                    entity.get("entity_type", "N/A"),
                                )
                                st.write(
                                    "**Entity URN:**",
                                    entity.get("entity_urn", "N/A"),
                                )
                                st.write(
                                    "**Related Actors:**",
                                    entity.get("related_actors", []),
                                )
                                st.write(
                                    "**Source Chunks:**",
                                    entity.get("source_chunks", []),
                                )
                                st.write(
                                    "**Connection Type:**",
                                    entity.get("connection_type", "N/A"),
                                )
                    else:
                        st.info(
                            "No related knowledge graph entities found."
                        )

                else:
                    st.error(
                        f"Query failed ({response.status_code}): "
                        f"{response.text[:1500]}"
                    )

            except requests.Timeout:
                st.error(
                    "The query timed out. Check the API logs "
                    "and LLM availability before retrying."
                )

            except requests.RequestException as error:
                st.error(f"Could not connect to API: {error}")

            except ValueError:
                st.error("The API returned an invalid JSON response.")

st.divider()

st.caption(
    "EDTE Team 4 | Semantic GraphRAG Engine | "
    "FastAPI | Neo4j | Gemini / Ollama | Streamlit"
)