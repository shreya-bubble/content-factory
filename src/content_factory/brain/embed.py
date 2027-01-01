"""Local embedding via fastembed (ONNX runtime, no API, no rate limits).

Default model: BAAI/bge-small-en-v1.5
  - 384-dim
  - ~130MB ONNX model (downloaded + cached on first use)
  - ~90ms per text on Apple Silicon CPU
  - Highly rated small retrieval model (top of MTEB for its size)

We tried Voyage AI's voyage-3-large (1024-dim) first but the free tier's 3 RPM
limit was too aggressive for a 15-atom ingestion run. Switching to local was
the cleanest unblock. If we ever want premium embeddings later, restore
Voyage behind a provider flag (embed_provider: voyage|fastembed) — the rest
of the pipeline doesn't care as long as dimensions match the schema.

MAX_CHARS_PER_INPUT: bge-small has ~512 token context, so we truncate hard.
For longer docs, chunking should come later — for now truncation is fine
because most LinkedIn/X-sized content fits.
"""

from __future__ import annotations

from functools import lru_cache

from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
MAX_CHARS_PER_INPUT = 2000  # ~500 tokens, safe under bge-small's 512 context


@lru_cache(maxsize=1)
def _get_model() -> TextEmbedding:
    """Lazy singleton so model download only happens on first call."""
    print(f"  [embed] loading {MODEL_NAME} (first time: ~130MB download)...")
    return TextEmbedding(model_name=MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returns list of 384-dim float vectors."""
    if not texts:
        return []

    model = _get_model()
    truncated = [t[:MAX_CHARS_PER_INPUT] for t in texts]

    # fastembed returns a generator — materialise into list
    vectors = list(model.embed(truncated))
    return [v.tolist() for v in vectors]


def embed_one(text: str) -> list[float]:
    return embed_texts([text])[0]
