# College Q&A Assistant (local RAG)

A command-line assistant that answers questions about New Horizon College of Engineering using only the text in `context.txt`. Retrieval and generation both run on your machine.

**Status:** a single-user learning project. See [Known limitations](#known-limitations) before relying on its answers.

## Features

- Answers from retrieved context, and is instructed to say when it doesn't know
- Handles follow-up questions using the last 4 turns
- Picks up edits to `context.txt` without a restart
- Re-embeds only new or edited chunks
- Keeps serving the previous index if a rebuild fails

## Quick start

You need Python 3.10+ (recommended) and [Ollama](https://ollama.com) installed and running.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install ollama sentence-transformers numpy
ollama pull qwen3:4b
python main.py
```

The first run downloads the embedding model, so it needs an internet connection.

Create `context.txt` beside `main.py` before starting. Separate chunks with a blank line, and make each chunk understandable on its own:

```text
<Department name>: <facts about that department>

<Hostel>: <facts about the hostel>
```

Type `exit` or press Ctrl+C to quit.

## How it works

```text
context.txt ──> LiveIndex (chunk, embed, cache) ──> index.npz
                          │
question ──> search top 3 ┘
                          │
Session history ──> prompt ──> Ollama ──> answer
```

For each question:

1. The previous question, if any, is joined to the new one to form the search query.
2. `LiveIndex` checks whether `context.txt` changed, then returns the 3 closest chunks.
3. The prompt is built from the system rules, past turns, retrieved chunks and the question.
4. The turn is saved only if the model call succeeds.

## Components

| Component | Why it exists | Without it |
|---|---|---|
| `main.py` / `Assistant` | Coordinates retrieval, prompting and generation for one request | That logic would be tangled with terminal input and output |
| `main.py` / `chat` | Handles input, validation and user-facing errors | One failed request would end the program |
| `session.py` / `Session` | Holds a bounded conversation history | Follow-ups would fail, or the prompt would keep growing |
| `live_index.py` / `LiveIndex` | Keeps vectors in step with the source file | Answers would come from outdated text until a restart |

## Design decisions

Each choice buys something and costs something. Revisit it when the condition in the last column becomes true.

| Decision | What it buys | What it costs | Revisit when |
|---|---|---|---|
| Local models | No per-request fee; questions stay on the machine | Speed and quality depend on your hardware | Answers are too slow or too weak |
| In-memory NumPy search | No database to run; exact results | Every query scores every chunk | Search time becomes noticeable, or several processes need the index |
| Blank-line chunking | Simple and predictable | Quality depends on how the file is written | Documents come from PDFs or web pages |
| Content-hash cache | Unchanged chunks are never re-embedded | Any edit to a chunk re-embeds all of it | Chunks need metadata, such as dates |
| Check for changes on each search | Fresh results with no extra thread | Reads and hashes the file every time; one user waits for each rebuild | The file grows large or latency matters |
| In-memory sessions | Nothing to store or secure | History is lost on exit | Users need to resume conversations |
| History excludes old context | Smaller prompts | The model can't recheck what an old answer was based on | Follow-ups need earlier evidence |

## Configuration

Settings are constants at the top of `main.py`.

| Setting | Default | Raising it |
|---|---|---|
| `MODEL` | `qwen3:4b` | (a larger model may answer better, but slower) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | (changing it re-embeds everything) |
| `TOP_K` | 3 | More evidence, but more noise and a longer prompt |
| `HISTORY_TURNS` | 4 | More memory, but more stale or irrelevant text |
| `MAX_QUESTION_CHARS` | 2000 | Allows longer input that uses more of the context window |
| `NUM_CTX` | 8192 | Fits longer prompts, but uses more memory |

## Files created at runtime

- `index.npz`: cached vectors. Safe to delete; it is rebuilt on the next start.
- `rag.log`: session and request IDs, retrieved chunk IDs with scores, latency and errors.

## Troubleshooting

- **`Could not build an index`:** check that `context.txt` exists, is UTF-8 and isn't empty. Details are in `rag.log`.
- **`Sorry, something went wrong`:** check that Ollama is running and the model is pulled, then read `rag.log`.
- **Wrong or "I don't know" answers:** check the retrieved IDs and scores in `rag.log`. Decide whether retrieval or generation failed before changing either.

## Known limitations

- **Stale history:** after `context.txt` changes, earlier answers in the conversation may still repeat old facts.
- **Conflicting notices:** if old and new notices are both in the file, nothing tells the system which one wins.
- **Follow-ups:** only the previous question is added to the search. A chain of follow-ups can lose the topic, and a topic change can drag in the old one.
- **No relevance threshold:** the top 3 chunks are sent even if none is relevant.
- **Long chunks:** the embedding model truncates long input (about 256 word pieces by default), so text near the end may not affect search.
- **Error tracing:** failure logs include the session ID but not the request ID.
- **No automated tests or pinned dependencies.**

## Roadmap

1. Add tests for indexing: add, edit, delete, empty file and failed rebuild.
2. Build a small set of questions with expected chunks, to measure retrieval.
3. Pin dependency versions.
4. Remove history answers whose source chunks changed.
5. Add effective dates and "supersedes" metadata to notices.