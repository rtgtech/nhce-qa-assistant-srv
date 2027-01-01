"""RAG QA assistant with sessions. Usage: python appv2.py"""
import logging
import sys
import time
import uuid
from pathlib import Path
from contextlib import closing

import ollama
from sentence_transformers import SentenceTransformer

from session import Session
from live_index import LiveIndex

from dotenv import load_dotenv
load_dotenv()

from llm import create_generator

BASE = Path(__file__).parent
MODEL = "qwen3:4b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3
HISTORY_TURNS = 4
MAX_QUESTION_CHARS = 2000
NUM_CTX = 8192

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
                 len(history), [(i, round(s, 3)) for i,_, s in hits])


        context = "\n\n".join(text for _ ,text, _ in hits)
        prompt = f"Context:\n{context}\n\nQuestion: {question}"
        text = self.generator.generate(SYSTEM_PROMPT, history, prompt)

        # Saved only after success, so a failed call leaves no half turn behind.
        session.add_turn(question, text)
        log.info("session=%s request=%s latency_s=%.2f", session.id, request_id,
                 time.perf_counter() - start)
        return text

def run(generator) :
    t0 = time.perf_counter()
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    t1 = time.perf_counter()
    index = LiveIndex(BASE / "context.txt", 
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
        run(generator)
    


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
