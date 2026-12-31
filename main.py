"""RAG QA assistant with sessions. Usage: python appv2.py"""
import logging
import sys
import time
import uuid
from pathlib import Path

import ollama
from sentence_transformers import SentenceTransformer

from session import Session

BASE = Path(__file__).parent
MODEL = "qwen3:4b"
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
    def __init__(self, chunks, embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = embedder.encode(chunks, normalize_embeddings=True)

    def retrieve(self, query):
        scores = self.vectors @ self.embedder.encode(query, normalize_embeddings=True)
        best = scores.argsort()[::-1][:TOP_K]
        return [(int(i), float(scores[i])) for i in best]

    def answer(self, session, question):
        request_id = uuid.uuid4().hex[:8]
        start = time.perf_counter()
        history = session.history()

        # A follow-up like "what about its fees?" needs the previous question.
        query = f"{history[-1][0]}\n{question}" if history else question
        hits = self.retrieve(query)
        log.info("session=%s request=%s history=%d hits=%s", session.id, request_id,
                 len(history), [(i, round(s, 3)) for i, s in hits])

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for old_question, old_answer in history:
            messages.append({"role": "user", "content": old_question})
            messages.append({"role": "assistant", "content": old_answer})
        context = "\n\n".join(self.chunks[i] for i, _ in hits)
        messages.append({"role": "user",
                         "content": f"Context:\n{context}\n\nQuestion: {question}"})

        reply = ollama.chat(model=MODEL, messages=messages, options={"num_ctx": NUM_CTX})
        text = reply["message"]["content"]

        # Saved only after success, so a failed call leaves no half turn behind.
        session.add_turn(question, text)
        log.info("session=%s request=%s latency_s=%.2f", session.id, request_id,
                 time.perf_counter() - start)
        return text


def load_chunks(path):
    parts = path.read_text(encoding="utf-8").split("\n\n")
    chunks = [p.strip() for p in parts if p.strip()]
    if not chunks:
        raise ValueError(f"No content found in {path}")
    return chunks


def main():
    logging.basicConfig(filename=BASE / "rag.log", level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)

    assistant = Assistant(load_chunks(BASE / "context.txt"),
                          SentenceTransformer("all-MiniLM-L6-v2"))
    session = Session(HISTORY_TURNS)
    log.info("session=%s started", session.id)
    print("Ask me about the college. Type 'exit' or press Ctrl+C to quit.")
    try:
        chat(assistant, session)
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        log.info("session=%s ended", session.id)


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
