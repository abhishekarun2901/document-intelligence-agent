# 🔍 LocalRAG — Privacy-First Document Intelligence Agent

> A fully local, end-to-end Retrieval-Augmented Generation (RAG) pipeline that lets you chat with any PDF or text document — powered by Ollama, LangChain, and ChromaDB. No cloud. No API keys. No data leaves your machine.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-green?logo=chainlink&logoColor=white)](https://www.langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?logo=ollama)](https://ollama.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-purple)](https://www.trychroma.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-teal?logo=fastapi)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Usage](#-usage)
- [API Reference](#-api-reference)
- [Project Structure](#-project-structure)
- [Tutorial Reference](#-tutorial-reference)
- [Key Concepts Explained](#-key-concepts-explained)
- [Extending the Project](#-extending-the-project)
- [Known Limitations](#-known-limitations)
- [License](#-license)

---

## 🧠 Overview

**LocalRAG** is a privacy-first AI agent that answers natural-language questions over your own documents. Unlike cloud-based solutions (ChatGPT, Claude API, Gemini), everything runs locally on your machine — the LLM, the embeddings, and the vector database.

**Core capabilities:**
- Ingest any PDF or `.txt` document into a local vector store
- Ask natural-language questions and receive grounded, context-aware answers
- Expose the entire pipeline as a REST API via FastAPI
- Swap between local LLMs (Llama 3, Mistral, Phi-3) with a single config change
- Zero cloud dependency — fully air-gapped if needed

**Why this matters:** Enterprise AI adoption is often blocked by data privacy concerns. LocalRAG demonstrates how Retrieval-Augmented Generation can be deployed without sending sensitive documents to external servers.

---

## ⚙️ How It Works

LocalRAG implements the standard RAG pattern in three phases:

### Phase 1 — Ingestion (offline, run once)
```
PDF / TXT file
      │
      ▼
 Document Loader  (LangChain PyPDFLoader)
      │
      ▼
 Text Splitter    (RecursiveCharacterTextSplitter — 500 char chunks, 50 overlap)
      │
      ▼
 Embedding Model  (Ollama nomic-embed-text)
      │
      ▼
 ChromaDB         (persisted local vector store)
```

### Phase 2 — Retrieval & Generation (at query time)
```
User Query
      │
      ▼
 Embed query      (same embedding model)
      │
      ▼
 Similarity Search (ChromaDB — top-k=3 most relevant chunks)
      │
      ▼
 Prompt Assembly  (query + retrieved context → LangChain PromptTemplate)
      │
      ▼
 Local LLM        (Ollama — Llama 3 / Mistral)
      │
      ▼
 Grounded Answer  (with source citations)
```

### Phase 3 — Serving (optional)
```
FastAPI REST endpoint → /query  →  JSON response
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        LocalRAG System                      │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   Document   │    │   ChromaDB   │    │    Ollama    │  │
│  │   Ingestion  │───▶│  Vector Store│    │  LLM Server  │  │
│  │  (one-time)  │    │  (local disk)│    │ localhost:   │  │
│  └──────────────┘    └──────┬───────┘    │   11434      │  │
│                             │            └──────┬───────┘  │
│  ┌──────────────┐           │                   │          │
│  │   FastAPI    │    ┌──────▼───────────────────▼───────┐  │
│  │  REST Layer  │───▶│       LangChain RAG Chain        │  │
│  │  :8000/query │    │  Retriever + PromptTemplate + LLM│  │
│  └──────────────┘    └──────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

All components run on `localhost`. No external network calls are made after the initial model download.

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| LLM Runtime | [Ollama](https://ollama.com/) | Run Llama 3 / Mistral locally via REST |
| Orchestration | [LangChain](https://www.langchain.com/) | RAG chain, prompt templates, retriever |
| Vector Store | [ChromaDB](https://www.trychroma.com/) | Persist and query document embeddings |
| Embeddings | Ollama `nomic-embed-text` | Convert text chunks to dense vectors |
| Document Loader | LangChain PyPDFLoader | Parse and split PDF/text files |
| API Layer | [FastAPI](https://fastapi.tiangolo.com/) | Serve the RAG pipeline as REST endpoints |
| Language | Python 3.9+ | Core implementation |

---

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- **Python 3.9 or higher** — [Download](https://www.python.org/downloads/)
- **Ollama** — [Download for your OS](https://ollama.com/download)
- **Git** — [Download](https://git-scm.com/)
- Minimum **8 GB RAM** recommended (16 GB for larger models like Llama 3 8B)
- A GPU is optional but significantly improves response speed

---

## 🚀 Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/abhishekarun2901/LocalRAG.git
cd LocalRAG
```

### Step 2 — Create and activate a virtual environment

```bash
# On macOS / Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt**
```
langchain>=0.3.0
langchain-community>=0.3.0
langchain-ollama>=0.2.0
chromadb>=0.5.0
pypdf>=4.0.0
fastapi>=0.110.0
uvicorn>=0.29.0
python-dotenv>=1.0.0
```

### Step 4 — Install and configure Ollama

```bash
# After installing Ollama, pull the LLM and embedding models
ollama pull llama3          # ~4.7 GB — main inference model
ollama pull nomic-embed-text  # ~274 MB — embedding model

# Verify models are available
ollama list
```

### Step 5 — Start the Ollama server

```bash
ollama serve
# Server starts at http://localhost:11434
# Keep this terminal open while running LocalRAG
```

---

## 💬 Usage

### Option A — Command Line Interface

**1. Ingest your documents**

Place your PDF or `.txt` files inside the `docs/` directory, then run:

```bash
python ingest.py
```

This will:
- Load all documents from `docs/`
- Split them into 500-character chunks (50-character overlap)
- Generate embeddings using `nomic-embed-text`
- Persist the vector store to `chroma_db/` on disk

**2. Ask questions**

```bash
python query.py
```

You will see an interactive prompt:
```
LocalRAG > What are the key findings of the report?
LocalRAG > Summarise the methodology section.
LocalRAG > What does the document say about data privacy?
LocalRAG > exit
```

### Option B — REST API

**Start the FastAPI server:**

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

**Query via curl:**

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main topics covered?"}'
```

**Query via Python:**

```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={"question": "Summarise the key conclusions."}
)
print(response.json())
```

---

## 📡 API Reference

### `POST /query`

Ask a question against the ingested document corpus.

**Request body:**
```json
{
  "question": "string"
}
```

**Response:**
```json
{
  "answer": "Based on the documents, ...",
  "sources": [
    {
      "file": "report.pdf",
      "page": 3,
      "excerpt": "...relevant chunk text..."
    }
  ]
}
```

**Status codes:**

| Code | Meaning |
|---|---|
| `200` | Successful response |
| `422` | Validation error — malformed request body |
| `500` | Internal error — Ollama server not running |

### `GET /health`

Check whether the API and Ollama connection are live.

```json
{ "status": "ok", "ollama": "connected", "documents_indexed": 42 }
```

### `POST /ingest`

Trigger document ingestion programmatically (for pipeline automation).

```json
{ "status": "success", "chunks_created": 87 }
```

---

## 📁 Project Structure

```
LocalRAG/
│
├── docs/                   # Place your PDF / TXT files here
│   └── sample.pdf
│
├── chroma_db/              # Auto-generated — persisted vector store
│
├── ingest.py               # Document loading, chunking, embedding pipeline
├── query.py                # CLI interactive Q&A loop
├── app.py                  # FastAPI application — REST API server
├── rag_chain.py            # Core LangChain RAG chain assembly
├── config.py               # Model names, chunk size, top-k, paths
│
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore
└── README.md
```

### Key files explained

**`ingest.py`** — Runs once to build the vector store. Loads documents from `docs/`, splits them using `RecursiveCharacterTextSplitter`, generates embeddings with Ollama's `nomic-embed-text`, and persists to ChromaDB.

**`rag_chain.py`** — Assembles the LangChain pipeline: ChromaDB retriever → prompt template → Ollama LLM → output parser. This is the core RAG logic.

**`app.py`** — Wraps `rag_chain.py` in a FastAPI application. Exposes `/query`, `/health`, and `/ingest` endpoints.

**`config.py`** — Central configuration. Change the LLM model, embedding model, chunk size, or top-k retrieved documents here without touching application code.

---

## 🎬 Tutorial Reference

This project was built by following the tutorial:

> **"How to Build a Local AI Agent With Python (Ollama, LangChain & RAG)"**
> by **Tech with Tim**
> 📺 [Watch on YouTube](https://www.youtube.com/watch?v=GWB9ApTPTv4)

**Tutorial timestamps (28 minutes):**

| Time | Topic |
|---|---|
| `00:00` | Video overview and architecture walkthrough |
| `00:34` | Project demo — live Q&A over documents |
| `02:02` | Python setup and virtual environment |
| `04:33` | Ollama installation and model download |
| `08:22` | Local LLM usage with LangChain |
| `14:52` | Vector store setup with ChromaDB |
| `23:24` | Connecting LLM and vector store into a full RAG chain |

> **Extensions beyond the tutorial:** This implementation adds a FastAPI REST layer, configurable `config.py`, source citation in responses, and a `/health` endpoint — going beyond what the tutorial covers to demonstrate production-readiness.

---

## 📚 Key Concepts Explained

### Retrieval-Augmented Generation (RAG)
RAG solves the problem of LLM hallucination and knowledge cutoffs by dynamically fetching relevant context from your own documents before generating a response. Instead of relying solely on what the model was trained on, it retrieves the most relevant chunks from your corpus and includes them in the prompt.

### Vector Embeddings
Text chunks are converted into dense numerical vectors (embeddings) that capture semantic meaning. "machine learning" and "deep learning" will have similar vectors even though the words differ. ChromaDB stores these vectors and performs fast approximate nearest-neighbour search to find the top-k most relevant chunks for any query.

### Ollama
Ollama provides a lightweight local server that runs open-source LLMs (Llama 3, Mistral, Phi-3, etc.) directly on your machine. It exposes an OpenAI-compatible REST API at `localhost:11434`, making it a drop-in replacement for cloud LLM APIs.

### LangChain
LangChain is an orchestration framework that chains together LLMs, retrievers, prompt templates, and output parsers into reusable pipelines. The LCEL (LangChain Expression Language) syntax used here — `retriever | prompt | llm | parser` — makes the pipeline declarative and easy to extend.

---

## 🔧 Extending the Project

### Swap the LLM model

In `config.py`:
```python
LLM_MODEL = "mistral"      # or "llama3", "phi3", "codellama"
EMBED_MODEL = "nomic-embed-text"
```

### Adjust chunk size and retrieval depth

```python
CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 50      # overlap between adjacent chunks
TOP_K = 3               # number of chunks retrieved per query
```

Larger `CHUNK_SIZE` preserves more context per chunk; smaller improves retrieval precision. Tune based on your document type.

### Add multi-document support

Drop multiple PDFs into `docs/` and re-run `ingest.py`. ChromaDB tracks source file and page metadata automatically, so source citations in responses will reflect the correct document.

### Add conversation memory

To support multi-turn conversations, replace `RetrievalQA` with `ConversationalRetrievalChain` and pass a `ConversationBufferMemory` object — LangChain supports this natively.

---

## ⚠️ Known Limitations

- **First response is slow** — Ollama loads the model into memory on the first query (~10–30 seconds depending on hardware). Subsequent queries are much faster.
- **Context window limits** — Very large documents may exceed the LLM's context window. Tune `CHUNK_SIZE` and `TOP_K` to manage this. Setting a higher `num_ctx` in Ollama config helps for larger models.
- **CPU-only mode is slow** — Without a GPU, inference on Llama 3 8B can take 30–120 seconds per response. Use Mistral 7B or Phi-3 Mini for faster CPU-only performance.
- **No re-ranking** — Retrieved chunks are selected by cosine similarity only. Adding a cross-encoder re-ranker (e.g. `FlashRank`) can significantly improve answer quality.

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  Built by <a href="https://github.com/abhishekarun2901">Abhishek Arunkumar</a> · 
  <a href="https://www.linkedin.com/in/abhishekarun2901">LinkedIn</a>
</p>