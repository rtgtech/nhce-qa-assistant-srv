# NHCE Q&A Assistant (RAG)

A Q&A assistant that answers questions about New Horizon College of Engineering from web pages and files you list. It retrieves the most relevant passages and asks a language model (local Ollama or Google Gemini) to answer from them.

## Setup

Requires Python 3.11 or newer (for `tomllib`).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install sentence-transformers numpy httpx beautifulsoup4 lxml python-dotenv ollama google-genai
```

Download the embedding model once. The app loads it with `local_files_only=True`, so it will not download it for you.

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

For the default local backend, install [Ollama](https://ollama.com), start it, and run `ollama pull qwen3:4b`.

## Sources

Create `sources.toml` next to `main.py`:

```toml
[[source]]
location = "https://example.edu/admissions"   # replace with a real page

[[source]]
location = "docs"                             # file or folder, relative to this file
```

Supported: `.txt`, `.html`, `.htm` and HTTP(S) pages, up to 5 MB each. PDFs and JavaScript-rendered pages are not supported.

## Configuration

Set these in the environment or in a `.env` file. Never commit `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `USE_GEMINI` | `false` | `true` selects Gemini, `false` selects Ollama |
| `GEMINI_API_KEY` | none | Required for Gemini |
| `GEMINI_MODEL` | none | Required for Gemini |
| `OLLAMA_MODEL` | `qwen3:4b` | Local model name |

With Gemini, your question, recent history and retrieved passages are sent to Google.

## Run

```bash
python main.py
```

Type `exit` or press Ctrl+C to quit. Sources are re-ingested on every start.

## How it works

```
sources.toml -> ingest -> chunks.jsonl -> LiveIndex -> top 3 chunks -> LLM -> answer + sources
```

## Project structure

```
project/
├── main.py              # startup, wiring, chat loop
├── session.py           # recent conversation turns
├── llm.py               # Ollama and Gemini backends
├── fetch.py             # web page download, limits, retries
├── extract_html.py      # HTML to blocks
├── blocks.py            # blocks to chunks
├── ingest.py            # sources to chunks.jsonl
├── live_index.py        # embeddings and search
│
├── sources.toml         # add if missing
├── requirements.txt     # add
├── README.md            # new, copy into the project
├── .gitignore           # new, copy into the project
│
│   # local only, ignored by Git
├── .env
├── .venv/
├── chunks.jsonl
├── ingest_report.json
├── index.npz
└── rag.log
```

## Generated files

`chunks.jsonl`, `index.npz`, `ingest_report.json` and `rag.log` are written next to `main.py` and ignored by Git.

## Troubleshooting

- **A source is missing from answers:** check `ingest_report.json` for `failed` status or low `coverage`.
- **Startup fails loading the model:** run the download command above.
- **"Sorry, something went wrong":** see `rag.log`.

## Known limitations

- A source that fails during ingest is removed from that run's index. If every source fails (for example, no network), the previous chunks are overwritten with nothing.
- A follow-up is searched together with the previous question, which can pull in old-topic passages after a topic change.
- "Retrieved from" lists what was searched up, not proof the answer used it.
- Web page text goes into the prompt, so only add sources you trust.