# DataMind — Agentic RAG Platform

A config-driven Agentic Retrieval-Augmented Generation (RAG) platform that enables
natural language search, AI-powered analysis, and automated workflows across
multiple independent datasets — all from a single codebase.

Built as a Final Year Project demonstrating production-grade AI system design.

---

## What It Does

Three independent AI assistants, each powered by the same underlying architecture:

| Product | Dataset | Domain |
|---------|---------|--------|
| EstateAI | 99,999 US property listings | Real estate search, deal analysis, tour booking |
| BazarPK | 100,000 Pakistan e-commerce orders | Order analysis, price tracking, category insights |
| ScholarAI | 100,000 arXiv research papers | Paper discovery, BibTeX export, related work |

Users interact in plain English. The agent classifies intent, refines the query,
retrieves relevant results from a vector database, and generates a grounded answer.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.14 |
| API Framework | FastAPI + Uvicorn |
| Vector Database | ChromaDB (local, HNSW index) |
| Embeddings | SentenceTransformers — all-MiniLM-L6-v2 (384-dim) |
| LLM | Groq API — llama-3.3-70b-versatile |
| Data Processing | pandas |
| Config | PyYAML |
| Automation | n8n (self-hosted via Docker) + Python |
| Frontend | Vanilla HTML/CSS/JS |

---

## Evaluation Results

| Metric | Score | Target |
|--------|-------|--------|
| Context Recall | 1.0 | >= 0.80 |
| Correctness | 0.889 | >= 0.70 |
| Faithfulness | 1.0 | >= 0.80 |
| Fluency | 1.0 | >= 0.80 |
| Hallucination Rate | 0.0 | 0.00 |
| MRR | 1.0 | >= 0.80 |

---

## Project Structure

    agentic-rag-platform/
    backend/
        main.py                 # Config-driven entry point
        api.py                  # FastAPI endpoints
        start_all.py            # Starts all 3 backends
        ingest_realestate.py
        ingest_ecommerce.py
        ingest_arxiv.py
        config/
            realestate.yaml
            ecommerce.yaml
            arxiv.yaml
        rag_engine/
            agent.py            # Agentic decision loop
            search_engine.py    # Semantic search
            query_parser.py     # Filter extraction
            embedding_pipeline.py
            memory.py
            tools.py
            config_loader.py
        ingestion/
            excel_chunk_reader.py
        datasets/
            README.md           # Download instructions
    frontend/
        index.html              # Platform landing page
        app.html                # Main application
    eval/
        eval_cases.py
        test_rag_eval.py
        full_system_test.py

---

## Setup

### Prerequisites

- Python 3.10+
- Docker Desktop (for n8n automations)
- Groq API key — free at https://console.groq.com

### Installation

    git clone https://github.com/zararshahid25/datamind-agentic-rag.git
    cd datamind-agentic-rag
    pip install fastapi uvicorn chromadb sentence-transformers pandas pyyaml httpx groq

### Configuration

Add your Groq API key to each config file:

    groq_api_key: "your_groq_api_key_here"

### Dataset Ingestion

Download datasets and place in backend/datasets/ — see backend/datasets/README.md

| Dataset | File | Download |
|---------|------|----------|
| Real Estate USA | real_estate_100k.xlsx | [Download](https://docs.google.com/spreadsheets/d/1CWLKNNedgE4fz-7BgX76NkQxn5iKL5DF/edit?usp=sharing) |
| Pakistan E-Commerce | Pakistan_Ecommerce_100k.csv | [Download](https://drive.google.com/file/d/1dOCPC4GNLJPgxwMAbIZmIYZDtq6415ZD/view?usp=sharing) |
| arXiv Papers | arxiv_100k_enriched.csv | [Download](https://drive.google.com/file/d/10kg-CJFqbwKYWRwPTt35rqju9uGXoWXb/view?usp=sharing) |

Then run:

    cd backend
    python ingest_realestate.py
    python ingest_ecommerce.py
    python ingest_arxiv.py

### Running

    cd backend
    python start_all.py

Open frontend/index.html in your browser.

---

## Key Features

- Agentic pipeline — intent classification, query refinement, memory-aware follow-ups
- Config-driven — any tabular dataset added via YAML file, no code changes
- Two memory systems — ConversationMemory + EntityMemory
- Anti-hallucination — temperature 0.2, grounded answers only
- Real automations — n8n workflows + Python handlers
- Evaluation suite — 6 metrics, all above target

---

## Adding a New Dataset

1. Write backend/config/your_dataset.yaml
2. Run python ingest_your_dataset.py
3. Run python main.py --config config/your_dataset.yaml

No code changes required.

---

## License

MIT License
