# Local RAG Assistant (Ollama + ChromaDB)

A simple, 100% local Retrieval-Augmented Generation (RAG) pipeline built with Python, **Ollama**, and **ChromaDB**. Drop your PDFs into a folder, index them into a local vector database, chat with your documents from the terminal, and evaluate retrieval/answer quality automatically.

## Features
- **100% Local & Private:** Runs completely on your machine using Ollama—no API keys or cloud costs required.
- **PDF Ingestion Pipeline:** Extracts text from PDFs, splits it into overlapping chunks, generates embeddings, and stores them persistently in ChromaDB.
- **Grounded Terminal Chat:** Retrieves the most relevant chunks for your question, streams answers, and cites source filenames.
- **Automated Evaluation:** Includes an LLM-as-a-Judge script (`eval.py`) to measure **Retrieval Recall** and **Answer Faithfulness**.

## Tech Stack
- **Language:** Python 3.10+
- **LLM:** `llama3.2:3b` (via Ollama)
- **Embeddings:** `nomic-embed-text` (via Ollama)
- **Vector Database:** ChromaDB (local persistent storage)
- **PDF Parsing:** `pypdf`

## Project Structure
```text
local-rag/
├── docs/                # Place your PDF files here
├── chroma_db/           # Auto-generated local vector database (ignored by Git)
├── ingest.py            # Loads PDFs, chunks text, embeds, and stores in ChromaDB
├── chat.py              # Interactive CLI to query your documents
├── eval.py              # Automated evaluation script (Recall & Faithfulness)
├── eval_dataset.json    # Test questions and ground-truth answers for eval.py
├── .gitignore
└── README.md
```

## Setup

### 1. Pull the Local Models
Make sure [Ollama](https://ollama.com/) is installed and running, then pull the required models:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Activate virtual environment:
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install ollama chromadb pypdf
```

## Usage

### 1. Ingest Your Documents
Drop one or more PDF files into the `docs/` folder and run:
```bash
python ingest.py
```
*(Re-run this whenever you add new PDFs to `docs/`.)*

### 2. Chat with Your Documents
Start the interactive terminal chat:
```bash
python chat.py
```
Type `exit` or `quit` to end the session.

### 3. Evaluate Your Pipeline
Add your test questions and expected answers to `eval_dataset.json`, then run:
```bash
python eval.py
```

## Future Upgrades
- [ ] Add Hybrid Search (BM25 + Vector Search)
- [ ] Add a local Cross-Encoder Reranker
- [ ] Wrap the chat interface in a Streamlit web UI