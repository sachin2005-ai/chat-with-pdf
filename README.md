# Chat with Your PDF

A Python RAG (Retrieval-Augmented Generation) app that lets you upload a PDF, ask questions in a chat interface, get answers with **page numbers**, and respond with **`not found in the document`** when the answer isn't in the PDF.

## Demo

![Chat with Your PDF Demo](docs/demo.jpg)

## Stack

- **UI**: Streamlit
- **PDF parsing**: `pypdf`
- **Local embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector search**: ChromaDB
- **LLM**: Gemini API (`google-genai`, default `gemini-3.5-flash-lite`)

## Project Structure

```text
.
├── app.py                    # Streamlit chat UI
├── src/
│   ├── __init__.py
│   ├── pdf_loader.py         # Extract text per page with 1-indexed page numbers
│   ├── chunker.py            # Split pages into overlapping chunks with metadata
│   ├── vector_store.py       # Local embeddings + ChromaDB similarity search
│   └── llm.py                # Grounded Gemini answers with page citations
├── docs/
│   └── demo.jpg              # Demo screenshot
├── tests/
│   ├── test_pdf_loader.py
│   ├── test_chunker.py
│   ├── test_vector_store.py
│   └── test_llm.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup

1. **Create and activate a virtual environment** (Python 3.13 recommended):

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key**:

   ```bash
   cp .env.example .env
   ```

   Open `.env` and add your real key:

   ```text
   GEMINI_API_KEY=your_real_key_here
   ```

   Optionally, set `GEMINI_MODEL` in `.env` to use a different Gemini model (defaults to `gemini-3.5-flash-lite`).

   > **Security note:** `.env` is listed in `.gitignore` and should never be committed or shared.

## Run Tests

```bash
python -m pytest -v
```

All tests run offline without using your Gemini API key.

## Run the App

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`), upload a PDF in the sidebar, and start asking questions.

## How It Works

1. **`src/pdf_loader.py`** reads each page of the PDF, cleans whitespace, and skips blank pages while keeping real 1-indexed page numbers.
2. **`src/chunker.py`** splits each page into overlapping chunks while keeping `page_number` and `chunk_index` on every chunk.
3. **`src/vector_store.py`** embeds chunks locally using `sentence-transformers`, stores them in ChromaDB, and retrieves the top matching chunks for each question.
4. **`src/llm.py`** sends only those retrieved excerpts to Gemini with a strict prompt to cite page numbers or reply `not found in the document`. If no chunks pass the relevance threshold, it returns `not found in the document` immediately without calling Gemini.
5. **`app.py`** connects everything in a Streamlit chat UI with error messages, cited page numbers, and expandable source excerpts.

## Troubleshooting

- **"No extractable text found in the PDF"**: The PDF may be empty or scanned images only (OCR is not included).
- **"GEMINI_API_KEY is missing"**: Make sure `.env` exists in the project root with a non-empty `GEMINI_API_KEY=...`.
- **First upload is slow**: The `all-MiniLM-L6-v2` embedding model (~80 MB) downloads once and is cached locally.
