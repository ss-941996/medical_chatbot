# Medical Literature Q&A (PubMed RAG)

Open-source chatbot that answers medical questions by retrieving and synthesizing PubMed abstracts. Fully local — no API keys or REST API needed.

## Features
- Retrieves relevant medical papers from PubMed
- Generates answers using local LLM (Ollama + Mistral)
- Fast vector search with ChromaDB
- Interactive terminal interface
- Works completely offline after setup

## Requirements
- Ollama running locally ([download](https://ollama.ai))
- Python 3.10+

## Quick Start

### 1. Install Ollama & Download Model
```bash
# Download Ollama from https://ollama.ai
# Then run:
ollama pull mistral
ollama serve  # Keep this running in background/separate terminal
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 4. Fetch PubMed Data & Build Vector Store
```bash
python ingest.py --topic "traumatic brain injury" --num 50
```
This fetches 50 abstracts and builds the ChromaDB vector store (takes ~2-3 min on first run).

### 5. Start Querying
```bash
python rag.py
```
Then type your questions:
```
Query: What are treatment options for TBI?
Query: How long does recovery take?
Query: quit
```

## How It Works
1. **Data Ingestion** (`ingest.py`): Fetches abstracts from PubMed API (free, no auth)
2. **Chunking & Embedding**: Splits abstracts into chunks & embeds with sentence-transformers (local)
3. **Vector Storage**: Stores embeddings in ChromaDB (persistent, local)
4. **RAG Chain** (`rag.py`): Retrieves top-3 relevant abstracts → feeds to Mistral → generates answer

## File Structure
```
.
├── ingest.py          # Fetch PubMed, build vector store
├── rag.py             # Interactive query interface
├── chroma_db/         # Vector store (created after ingest.py)
├── requirements.txt
└── README.md
```

## Commands

**Fetch different medical topic:**
```bash
python ingest.py --topic "stroke" --num 100
python rag.py  # Queries will use new data
```

**Custom ChromaDB location:**
```bash
python ingest.py --topic "cancer" --db ./my_vectors
```

## Example Queries
```
"What are the causes of traumatic brain injury?"
"How long does TBI recovery take?"
"What are first aid steps for head trauma?"
"Explain the Glasgow Coma Scale"
"What medications treat TBI?"
```

## Notes
- First run downloads embeddings model (~500MB) — takes ~2-3 min
- After that, vector store is persistent in `./chroma_db/`
- Works completely offline after initial setup
- Ollama must be running (`ollama serve`) in separate terminal
- Top-3 most relevant abstracts are retrieved and passed to Mistral

## Troubleshooting

**"Connection refused" error:**
```bash
# In another terminal, run:
ollama serve
```

**Slow first query:**
- Sentence-transformer embedding model downloads ~500MB on first run
- Subsequent queries are fast

**"PMID not found" errors during ingest:**
- Normal — some PubMed IDs don't have abstracts. System skips them and continues.

**Change model:**
Edit `rag.py` line with `Ollama(model="mistral")` to use different model:
```python
llm = Ollama(model="llama2")  # or "neural-chat", etc.
```
