# Semantic GraphRAG Engine

A hybrid Retrieval-Augmented Generation (RAG) system that combines vector-based document retrieval with knowledge graph expansion to answer questions using document context and entity relationships.

## Features

- Ingest Markdown and PDF documents.
- Split documents into searchable chunks.
- Extract entities and relationships from documents.
- Store document and graph data in Neo4j.
- Retrieve relevant chunks and expand context through graph relationships.
- Generate answers using a language model.
- Expose functionality through a FastAPI REST API.
- Provide a Streamlit user interface for document uploads and questions.

## Technology Stack

- **Python 3.11** – Core programming language
- **FastAPI** – Backend API framework
- **Streamlit** – Interactive user dashboard
- **Neo4j** – Knowledge graph database
- **Vector Search** – Semantic document retrieval
- **Google Gemini** – LLM-based answer generation
- **Ollama** – Optional local LLM provider
- **PyVis** – Interactive knowledge graph visualization
- **Pydantic** – Data validation and request models
- **Pytest** – Automated testing
- **MyPy** – Static type checking
- **Docker and Docker Compose** – Containerization and deployment

## Project Structure

```text
edte-rag-service/
├── docs/
├── src/
├── tests/
├── ui/
│   └── app.py
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11 or later
- Neo4j
- A Google Gemini API key, if required by your configured language-model provider
- Docker Desktop (for containerized deployment)

## Installation

Clone or open the project, then create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file in the project root using `.env.example` as a template:

```powershell
Copy-Item .env.example .env
```

Configure the following environment variables:

| Variable | Description |
|---|---|
| `NEO4J_URI` | Neo4j Bolt connection URI |
| `NEO4J_USERNAME` | Neo4j database username |
| `NEO4J_PASSWORD` | Neo4j database password |
| `LLM_PROVIDER` | LLM provider: `gemini` or `ollama` |
| `GEMINI_API_KEY` | Google Gemini API key |
| `GEMINI_MODEL` | Gemini model name |
| `OLLAMA_URL` | Local Ollama server URL |
| `OLLAMA_MODEL` | Local Ollama model name |

**Default configuration:** The example file uses Gemini as the LLM provider.

For local execution, the default Neo4j URI is `bolt://localhost:7687`. Docker Compose configures the application to connect to the Neo4j service internally.

**Security:** Never commit your `.env` file or expose API keys and database passwords. Use placeholder values in `.env.example`.

## Running the Application

### 1. Start Neo4j

Start your Neo4j database and make sure it is accessible using the connection settings in `.env`.

### 2. Start the FastAPI backend

```powershell
python -m uvicorn src.api.main:app --reload
```

The API is available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 3. Start the Streamlit interface

Open another terminal, activate the virtual environment, and run:

```powershell
python -m streamlit run ui/app.py
```

The interface is available at:

```text
http://localhost:8501
```

## Using the CLI

The application provides two command-line operations.

### 1. Index documents

Index Markdown and PDF documents from a directory:

```powershell
python -m src.cli index-docs --dir docs
```

The command recursively discovers supported documents, processes them, and stores their chunks and extracted entities in Neo4j.

### 2. Ask questions

Ask a question using the indexed knowledge graph:

```powershell
python -m src.cli ask --query "What information is available about the Finance System?"
```

Additional retrieval options:

- `--top-k`: Number of relevant chunks to retrieve.
- `--expand-graph-hops`: Number of graph expansion hops (1 or 2).

## API Endpoints

The FastAPI application exposes the following endpoints.

### 1. Root

**GET `/`**

Returns basic API information and version.

### 2. Health Check

**GET `/health`**

Checks API availability and Neo4j database connectivity.

Example response:

```json
{
  "status": "healthy",
  "database": "connected"
}
```

Returns HTTP 503 if the database connection is unavailable.

### 3. Document Ingestion

**POST `/api/v1/rag/ingest`**

Uploads and indexes a Markdown or PDF document.

- Content type: `multipart/form-data`
- Form field: `file`
- Supported formats: `.md`, `.pdf`

Example successful response:

```json
{
  "message": "Document indexed successfully.",
  "document_urn": "urn:doc:example",
  "chunks_indexed": 1,
  "entities": {}
}
```

The `entities` object contains the entities extracted during ingestion.

### 4. RAG Query

**POST `/api/v1/rag/query`**

Answers a question using hybrid vector and knowledge graph retrieval.

Request body:

```json
{
  "question": "What permissions does the Manager have?",
  "top_k": 5,
  "expand_graph_hops": 1
}
```

| Parameter | Description | Default | Allowed values |
|---|---|---:|---|
| `question` | Question to answer | Required | Non-empty string |
| `top_k` | Number of relevant chunks to retrieve | 5 | 1–20 |
| `expand_graph_hops` | Knowledge graph expansion depth | 1 | 1–2 |

Example response structure:

```json
{
  "answer": "Generated answer with supporting evidence.",
  "sources": [
    {
      "chunk_urn": "urn:chunk:example:0",
      "score": 0.85,
      "text": "Source document content.",
      "text_snippet": "Source document content."
    }
  ],
  "graph_context": []
}
```

The response includes the generated answer, retrieved source chunks, relevance scores, and related knowledge graph entities.

### Interactive API Documentation

When the application is running, access Swagger UI at:

`http://localhost:8000/docs`
## Running Tests

Run the complete test suite from the project root:

```powershell
python -m pytest tests -q
```

To display detailed test results:

```powershell
python -m pytest tests -v
```

### Latest Verified Test Results

- **81 tests passed**
- **2 tests skipped** (live Neo4j tests require explicit configuration)
- **0 test failures**

### Static Type Checking

Run MyPy to check the source code:

```powershell
python -m mypy --strict src
```

The project passed strict type checking with no reported issues across 20 source files.
```powershell
python -m pytest -v
```

## Docker Deployment

Make sure Docker Desktop is running and the required environment variables are configured in `.env`.

### Build and Start Services

```powershell
docker compose up --build
```

### Accessing Docker Services

After starting the containers, the services are available at:

| Service | URL |
|---|---|
| FastAPI | http://localhost:8001 |
| FastAPI Swagger documentation | http://localhost:8001/docs |
| Streamlit dashboard | http://localhost:8502 |
| Neo4j Browser | http://localhost:7475 |
| Neo4j Bolt connection | bolt://localhost:7690 |

The application container connects internally to Neo4j using `bolt://neo4j:7687`.

### Stop Services

```powershell
docker compose down
```

**Important:** The `docker compose down` command preserves the named Neo4j data volumes. Avoid using `docker compose down -v` unless you intentionally want to delete the persisted database data.


To stop the services and remove the Neo4j data volume:

```powershell
docker compose down -v
```

**Warning:** The `-v` option deletes the persisted Neo4j database volume.

## System Overview

The application follows a hybrid retrieval workflow:

1. Documents are uploaded and processed.
2. Text is split into chunks.
3. Entities and relationships are extracted.
4. Document and graph information is stored in Neo4j.
5. Relevant chunks are retrieved for a user question.
6. Related graph information is added to the retrieval context.
7. The language model generates an answer using the retrieved context.
8. The answer and supporting sources are returned to the user.