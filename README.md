# LLM-Powered Document Query System

This project uses Large Language Models (LLMs) to process natural language queries and retrieve relevant information from large unstructured documents such as policy documents, contracts, and emails.

## Features
- Parse and structure user queries (e.g., age, procedure, location, policy duration)
- Ingest and chunk documents (PDF, Word, Email)
- Semantic search using embeddings and vector database
- LLM-powered reasoning and decision-making
- Structured, explainable JSON responses

## Project Structure
```
llm_doc_query/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── document_ingest.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── query_parser.py
│   ├── retriever.py
│   └── decision_engine.py
│
├── data/
│   └── BAJHLIP23020V012223 (1).pdf
│
├── requirements.txt
├── README.md
└── .env
```

## Setup
1. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Place your documents in the `data/` folder.
4. Run the app:
   ```
   uvicorn app.main:app --reload
   ```

## Configuration
- Add your API keys and config to a `.env` file if needed.

## Usage
- Send a natural language query to the API endpoint.
- Receive a structured JSON response with decision, amount, justification, and referenced clauses. 