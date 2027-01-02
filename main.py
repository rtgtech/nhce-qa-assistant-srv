"""RAG QA assistant with sessions. Usage: python main.py"""
import logging
import sys
import time
import uuid
from pathlib import Path
from contextlib import closing

from sentence_transformers import SentenceTransformer

from session import Session
from live_index import LiveIndex
from ingest import ConfigError, ingest

from dotenv import load_dotenv
load_dotenv()

from llm import create_generator

BASE = Path(__file__).parent
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3
HISTORY_TURNS = 4
MAX_QUESTION_CHARS = 2000

SYSTEM_PROMPT = (
    "You are a warm Q and A assistant for New Horizon College of Engineering. "
    "Answer only from the context given with the latest question. Use earlier "
    "messages only to understand what the user is referring to. If the context "
    "does not contain the answer, say you don't know."
)

log = logging.getLogger("rag")


class Assistant:
    def __init__(self, index, generator):
        self.index = index
        self.generator = generator

    def answer(self, session, question):
        request_id = uuid.uuid4().hex[:8]
        start = time.perf_counter()
        history = session.history()

        # A follow-up like "what about its fees?" needs the previous question.
        query = f"{history[-1][0]}\n{question}" if history else question
        hits = self.index.search(query, TOP_K)
        log.info("session=%s request=%s history=%d hits=%s", session.id, request_id,
                 len(history), [(i, round(s, 3)) for i, _, s, _ in hits])


        context = "\n\n".join(text for _, text, _, _ in hits)
        prompt = f"Context:\n{context}\n\nQuestion: {question}"
        text = self.generator.generate(SYSTEM_PROMPT, history, prompt)

        # Saved only after success, so a failed call leaves no half turn behind.
        session.add_turn(question, text)
        log.info("session=%s request=%s latency_s=%.2f", session.id, request_id,
                 time.perf_counter() - start)
        # Added after saving, so citations never enter the conversation history.
        sources = dict.fromkeys(o["source"] for *_, origins in hits for o in origins)
        if sources:
            text += "\n\nRetrieved from: " + ", ".join(sources)
        return text

def run(generator) :
    t0 = time.perf_counter()
    embedder = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    t1 = time.perf_counter()
    chunks_path = BASE / "chunks.jsonl"
    _, failed = ingest(
        BASE / "sources.toml", chunks_path, BASE / "ingest_report.json",
        lambda text: len(embedder.tokenizer.tokenize(text)))
    if failed:
        print(f"Warning: {failed} source(s) failed, see ingest_report.json")
    index = LiveIndex(chunks_path, 
                        embedder, 
                        EMBEDDING_MODEL, 
                        BASE / "index.npz")
    log.info("startup model_load_s=%.2f index_s=%.2f",
            t1 - t0, time.perf_counter() - t1)
    assistant = Assistant(index,generator)
    session = Session(HISTORY_TURNS)
    log.info("session=%s started", session.id)
    print("Ask me about the college. Type 'exit' or press Ctrl+C to quit.")
    try:
        chat(assistant, session)
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        log.info("session=%s ended", session.id)

def main():
    logging.basicConfig(filename=BASE / "rag.log", level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)

    try:
        generator = create_generator()
    except ValueError as error:
        sys.exit(f"Error creating a generator: {error}")

    with closing(generator):
        try:
            run(generator)
        except ConfigError as error:
            sys.exit(f"Bad source configuration: {error}")
    


def chat(assistant, session):
    while True:
        question = input("\nAsk : ").strip()
        if question.lower() == "exit":
            return
        if not question:
            continue
        if len(question) > MAX_QUESTION_CHARS:
            print("That question is too long. Please shorten it.")
            continue
        try:
            print(assistant.answer(session, question))
        except Exception:
            log.exception("session=%s request failed", session.id)
            print("Sorry, something went wrong. Please try again.")


if __name__ == "__main__":
    main()