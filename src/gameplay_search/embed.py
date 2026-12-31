"""Turns a sentence into numbers so that "chopper" finds "helicopter"."""

from __future__ import annotations

from functools import cache

import numpy as np

from .config import settings


class SmallEmbedder:
    """WordLlama, 16 MB: downloaded once by "gsearch setup", then works offline, in well under a millisecond."""

    name = "wordllama-256"
    enough = 0.33  # below this, two sentences are not about the same thing

    def __init__(self):
        from safetensors import safe_open
        from tokenizers import Tokenizer

        from .setup import models

        folder = models("sentences")["sentences"]
        with safe_open(str(folder / "l2_supercat_256.safetensors"), "np") as file:
            self.words = file.get_tensor("embedding.weight").astype(np.float32)
        tokens = Tokenizer.from_file(str(folder / "l2_supercat_tokenizer_config.json"))
        self.tokens = tokens.compile() if hasattr(tokens, "compile") else tokens

    def embed(self, texts: list[str], *, question: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.words.shape[1]), np.float32)
        for i, text in enumerate(texts):
            ids = [t for t in self.tokens.encode(text.lower()).ids if t > 2]
            if ids:
                mean = self.words[ids].mean(0)
                out[i] = mean / max(float(np.linalg.norm(mean)), 1e-6)
        return out


class OllamaEmbedder:
    """Any embedding model Ollama can run, for example qwen3-embedding:0.6b. Slower, understands more."""

    enough = 0.45

    def __init__(self, url: str, model: str):
        import httpx

        self.name, self.http = f"ollama/{model}", httpx.Client(base_url=url, timeout=120)
        self.model = model

    def embed(self, texts: list[str], *, question: bool = False) -> np.ndarray:
        if question and "qwen3" in self.model:
            texts = [
                f"Instruct: Given a sentence, find descriptions of the same moment in a video\nQuery:{t}" for t in texts
            ]
        answer = self.http.post("/api/embed", json={"model": self.model, "input": texts})
        answer.raise_for_status()
        out = np.array(answer.json()["embeddings"], np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)


@cache
def embedder():
    s = settings()
    return OllamaEmbedder(s.ollama_url, s.embed_model) if s.embed_model else SmallEmbedder()
