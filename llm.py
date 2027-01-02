"""Text generation backends. The rest of the app depends only on `generate`."""
import logging
import os

log = logging.getLogger("rag.llm")

DEFAULT_OLLAMA_MODEL="qwen3:4b"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
OLLAMA_NUM_CTX = 8192
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
TIMEOUT_S = 60
GEMINI_ATTEMPTS = 3  # total tries, including the first


class OllamaGenerator:
    def __init__(self, model):
        import ollama  # lazy: only the selected backend must be installed

        self.name = f"ollama:{model}"
        self._model = model
        self._client = ollama.Client(timeout=TIMEOUT_S)

    def generate(self, system, history, prompt):
        """history is a list of (question, answer); prompt is the new user turn."""
        messages = [{"role": "system", "content": system}]
        for question, answer in history:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": prompt})
        reply = self._client.chat(model=self._model, messages=messages,
                                  options={"num_ctx": OLLAMA_NUM_CTX})
        return _require_text(reply["message"]["content"])
    
    def close(self):
        self._client.close()


class GeminiGenerator:
    def __init__(self, model, api_key, base_url=None):
        from google import genai
        from google.genai import types

        self.name = f"gemini:{model}"
        self._model = model
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                base_url=base_url,  # overridden only by tests
                timeout=TIMEOUT_S * 1000,  # this SDK option is in milliseconds
                retry_options=types.HttpRetryOptions(attempts=GEMINI_ATTEMPTS),
            ),
        )

    def generate(self, system, history, prompt):
        steps = []
        for question, answer in history:
            steps.append(_step("user_input", question))
            steps.append(_step("model_output", answer))
        steps.append(_step("user_input", prompt))
        interaction = self._client.interactions.create(
            model=self._model,
            system_instruction=system,
            input=steps,
            store=False,  # we own the history; don't keep a second copy server-side
        )
        if interaction.status != "completed":
            raise RuntimeError(f"Gemini returned status={interaction.status}")
        return _require_text(interaction.output_text)

    def close(self):
        print("closing gemini")
        self._client.close()


def _step(kind, text):
    return {"type": kind, "content": [{"type": "text", "text": text}]}


def _require_text(text):
    # An empty answer must fail, or it would be saved into the session history.
    if not text or not text.strip():
        raise RuntimeError("model returned an empty answer")
    return text


def create_generator(env=os.environ):
    """Pick the backend once, at startup, and fail there if it is misconfigured."""
    flag = env.get("USE_GEMINI", "false").strip().lower()
    if flag not in ("true", "false"):
        raise ValueError(f"USE_GEMINI must be TRUE or FALSE, got {flag!r}")
    if flag == "false":
        log.info("Using Ollama")
        return OllamaGenerator(OLLAMA_MODEL)
    if GEMINI_MODEL == "":
        raise ValueError("GEMINI_MODEL is empty")
    api_key = env.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("USE_GEMINI=TRUE requires GEMINI_API_KEY")
    return GeminiGenerator(env.get("GEMINI_MODEL", GEMINI_MODEL), api_key)