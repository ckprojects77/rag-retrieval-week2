# CloudOps Knowledge Navigator

A Retrieval-Augmented Generation (RAG) application for answering questions about Cloud Computing and DevOps using a local document collection. It supports both a terminal assistant and a Streamlit web interface, with source citations for generated answers.

## Features

- Load PDF, TXT and Markdown documents.
- Split documents using five chunking strategies.
- Build a local ChromaDB vector index using Gemini embeddings.
- Retrieve relevant chunks through six selectable strategies.
- Generate answers grounded in retrieved documents.
- Evaluate retrieval quality using labelled questions and ranking metrics.
- Ask questions through the terminal or Streamlit interface.

## Architecture

```text
Documents (PDF, TXT, Markdown)
             |
             v
     Cleaning and Chunking
             |
             v
     Embeddings + ChromaDB
             |
             v
     Retrieval and Reranking
             |
             v
     Context Builder
             |
             v
     Gemini Answer + Citations
```

## Chunking Strategies

| Strategy | Description |
|---|---|
| Fixed | Splits text into overlapping character windows. |
| Recursive | Splits text using paragraph, sentence and word boundaries. |
| Token | Creates chunks based on estimated token counts. |
| Markdown | Preserves heading structure and section metadata. |
| Semantic | Uses embeddings to identify changes in topic. |

## Retrieval Strategies

| Strategy | Description |
|---|---|
| BM25 | Ranks chunks using keyword relevance. |
| Semantic | Searches stored embeddings by cosine similarity. |
| Top-K | Returns a configurable number of semantic matches. |
| Metadata | Filters results by source, category or other supported fields. |
| MMR | Balances relevance and diversity among retrieved chunks. |
| Hybrid | Combines keyword and semantic rankings using weighted RRF. |

## Technology Stack

- Python
- LangChain
- Google Gemini
- ChromaDB
- Streamlit
- NumPy
- Pytest

## Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Configure the API key

```powershell
copy .env.example .env
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your-api-key
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
GEMINI_ANSWER_MODEL=gemini-3.1-flash-lite
```

Keep `.env` out of version control.

## Run the Pipeline

### Ingest documents

```powershell
python rag_cli.py --strategy recursive
```

### Build the vector index

```powershell
python indexing.py
```

### Start the terminal assistant

```powershell
python ask.py
```

### Launch the web interface

```powershell
python -m streamlit run app.py
```

## Compare Chunking Strategies

```powershell
python demo_chunking.py
python compare_all.py
```

Semantic chunking requires a Gemini API key. The other four chunking strategies can run offline.

## Evaluation

The project includes a labelled retrieval evaluation set and supports:

- Precision@K
- Recall@K
- Hit Rate@K
- Mean Reciprocal Rank (MRR)
- Latency measurements
- Answer-quality checks

Saved evaluation reports are located in `evaluation_results/`.

## Testing

Run the offline test suite:

```powershell
python -m pytest -q
```

The tests use mock embeddings and model responses, so they do not require a live Gemini API key.

## Example Questions

- What is Amazon EC2?
- How do Docker containers work?
- Explain Kubernetes Pods.
- What is the purpose of Terraform?

## Project Structure

```text
├── src/
│   ├── loaders.py
│   ├── chunking.py
│   ├── ingestion.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrievers/
│   ├── generation/
│   ├── recommendations/
│   └── evaluation/
├── data/
├── output/
├── evaluation_results/
├── tests/
├── app.py
├── rag_cli.py
├── indexing.py
├── ask.py
├── demo_chunking.py
├── compare_all.py
├── requirements.txt
└── README.md
```

## Current Limitations

- Semantic chunking and answer generation require Gemini API access.
- Scanned PDFs require OCR, which is not included.
- Shell and Terraform examples are not ingested by the current loaders.
- Token counts from the regex tokenizer are approximate.

## Future Improvements

- Expand the labelled evaluation dataset.
- Add chat history and follow-up questions.
- Support additional document formats.
- Introduce Docker and cloud deployment.

## Attribution

Adapted from [CloudOps Knowledge Navigator](https://github.com/Arshad786-king/CloudOps-Knowledge-Navigator) by Arshad786-king.