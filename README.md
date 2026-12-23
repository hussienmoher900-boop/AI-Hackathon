# NeuroSync

A Retrieval-Augmented Generation system for biomedical research. Ask a question in plain language and get an answer grounded in the source paper, with the page number and the passage it came from.

Built by the **NeuroSync Core Team** for **AI Hackathon 2026**, Biomedical AI track.

This repository is a fork of the team's original project. The commit history belongs to the upstream repository.

## The problem

Medical knowledge is locked inside PDFs nobody can search efficiently. Fibromyalgia affects around 200 million people worldwide, the average time to a diagnosis is about five years, and a single peer-reviewed article runs to roughly 22 dense pages.

## What it does

NeuroSync does not generate from memory. It retrieves, reasons and cites.

- Natural-language questions, with no medical training needed to ask them
- Answers grounded only in the retrieved passages
- Full citation transparency: the page number and a passage preview for every retrieved chunk

## How it works

### Ingestion

1. Extract the text of the paper with PyPDFLoader.
2. Clean it with seven deterministic steps: strip journal running headers, remove duplicate watermarks, remove publisher metadata, rejoin hyphenated line breaks, remove inline citations, fix spaced-character artefacts, normalise residual whitespace.
3. Chunk with `RecursiveCharacterTextSplitter` at 800 characters with 150 characters of overlap, tagging every chunk with its page index and chunk index so citations stay exact.
4. Embed with `BAAI/bge-base-en-v1.5` at 768 dimensions and store the vectors in ChromaDB.

### Retrieval

1. MMR search at lambda 0.7 fetches 40 candidates.
2. The shortlist is cut to 20.
3. A cross-encoder (`ms-marco-MiniLM-L-6-v2`) reranks the shortlist.
4. The top passages go to Groq `openai/gpt-oss-120b`, which composes the answer from those passages only.

## Stack

| Layer | What is used |
| --- | --- |
| Orchestration | LangChain |
| Vector store | ChromaDB (local, on disk) |
| Embeddings | BAAI/bge-base-en-v1.5, 768 dimensions |
| Reranking | CrossEncoder ms-marco-MiniLM-L-6-v2 |
| LLM | Groq API, openai/gpt-oss-120b |
| Backend | FastAPI |
| Frontend | Vanilla JavaScript |

## Results

The pipeline was evaluated on four biomedical queries with hand-written ground-truth keyword sets, with and without cross-encoder reranking:

- **Hit rate 100%**: at least one relevant chunk was retrieved for all four queries
- **Precision@5**: improved with cross-encoder reranking
- **Hallucinations: 0**: the model answered strictly from the retrieved context

## Running it

Requires Python 3 and a [Groq API key](https://console.groq.com).

```bash
pip install -r requirements.txt
cp .env.example .env          # then set GROQ_API_KEY in .env
python scripts/build_index.py  # builds the Chroma index from data/raw
uvicorn app.api.main:app --reload
```

- `scripts/build_index.py` reads `data/raw/biomedicines-12-01543.pdf` by default. Pass `--pdf path/to/paper.pdf` to ingest a different paper, and `--out` or `--collection` to change where the index is written.
- The API loads the Chroma index once at startup, so build the index before starting the server. Without it, the endpoints return 503 and tell you to run the build script.
- The API exposes `POST /ask` with a JSON body `{"question": "...", "k": 5}` (`k` is optional) and returns the answer with its sources.
- `CHROMA_DIR` in `.env` is optional and only overrides where the index is stored.
- `frontend/` is a Vite scaffold (`npm install`, then `npm run dev`).

## Repository layout

```
app/api        FastAPI app, routes, startup loading of the index
app/core       settings
app/ingestion  PDF loading, cleaning, chunking, embedding
app/rag        retriever, RAG chain and prompts
scripts        index build and evaluation scripts
data/raw       the source paper
data/evaluation question, keyword and ground-truth files used for evaluation
tests          pipeline tests
frontend       Vite scaffold
```
