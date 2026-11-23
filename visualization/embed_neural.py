#!/usr/bin/env python3
"""Neural embeddings of ADAS designs, computed locally and cached for the site build.

Run with an environment that has sentence-transformers (kept out of the project venv):

    ~/.cache/adas-embed/venv/bin/python visualization/embed_neural.py

Reads visualization/cache/design_texts.json (written by design_space.export_texts) and
writes visualization/cache/neural_embeddings.npz. Two open models, both run on this
machine; no design text leaves it.

* Code: Alibaba-NLP/gte-modernbert-base (ModernBERT, 8,192-token context, trained with
  code retrieval data), applied to the raw ``forward()`` source including its prompts.
* Prompts: sentence-transformers/all-MiniLM-L6-v2, the held-out model the project's own
  prompt-semantics layer uses (experiments/analysis/prompt_semantics.py), applied to each
  instruction and role string; a design's prompt vector is the normalised mean.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CODE_MODEL = "Alibaba-NLP/gte-modernbert-base"
PROMPT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    texts = json.loads((CACHE / "design_texts.json").read_text())
    hashes = sorted(texts)
    device = "mps"
    started = time.time()
    code_model = SentenceTransformer(CODE_MODEL, device=device)
    code_model.max_seq_length = 8192
    codes = [texts[h]["code"] for h in hashes]
    order = np.argsort([len(c) for c in codes])  # similar lengths per batch
    code_vectors = np.zeros((len(codes), code_model.get_sentence_embedding_dimension()), dtype=np.float32)
    encoded = code_model.encode([codes[i] for i in order], batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    code_vectors[order] = encoded
    print(f"code embeddings {code_vectors.shape} in {time.time() - started:.0f}s")

    prompt_model = SentenceTransformer(PROMPT_MODEL, device=device)
    flat, owner = [], []
    for index, h in enumerate(hashes):
        for prompt in texts[h]["prompts"]:
            flat.append(prompt)
            owner.append(index)
    prompt_vectors = np.zeros((len(hashes), prompt_model.get_sentence_embedding_dimension()), dtype=np.float32)
    if flat:
        encoded = prompt_model.encode(flat, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        np.add.at(prompt_vectors, np.asarray(owner), encoded)
    norms = np.linalg.norm(prompt_vectors, axis=1, keepdims=True)
    prompt_vectors = np.divide(prompt_vectors, norms, out=np.zeros_like(prompt_vectors), where=norms > 0)

    thoughts = [texts[h]["thought"][:4000] or texts[h]["name"] for h in hashes]
    thought_vectors = prompt_model.encode(thoughts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.savez_compressed(CACHE / "neural_embeddings.npz", hashes=np.asarray(hashes), code=code_vectors,
                        prompts=prompt_vectors, thought=thought_vectors.astype(np.float32),
                        models=np.asarray([CODE_MODEL, PROMPT_MODEL]))
    print(f"wrote {CACHE / 'neural_embeddings.npz'} ({len(hashes)} designs) in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
