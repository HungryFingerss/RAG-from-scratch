import os
import re
import sys
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import config
import chunker

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def count_tokens(model, text):
    # The model's own tokenizer (not BM25's words, not Groq's tokens).
    # +2 for the [CLS] and [SEP] markers the model adds around every text; they count toward the limit.
    return len(model.tokenizer.tokenize(text)) + 2


def embed_text(chunk):
    # Contextual retrieval: the context goes in front of the chunk. Chunks without a context are embedded as before.
    if "context" not in chunk:
        return chunk["text"]
    context = re.sub(r"^\s*(short )?context\s*:\s*", "", chunk["context"], flags=re.I)  # strip the "Context:" leak
    return context + "\n\n" + chunk["text"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    # python src/embed_index.py              -> index/ (the config folder, as before)
    # python src/embed_index.py index/c500   -> another chunk setting's folder
    index_dir = sys.argv[1] if len(sys.argv) > 1 else settings["index_dir"]

    # 1. The chunks, in their saved order. Row i of the embeddings = chunks[i].
    chunks = chunker.load_chunks(index_dir)
    texts = [embed_text(c) for c in chunks]
    with_context = sum(1 for c in chunks if "context" in c)
    embedded = "context + text" if with_context else "text"
    print(f"{len(chunks)} chunks from {index_dir}/chunks.jsonl, embedding: {embedded} ({with_context} with a context)")

    # 2. The model. The first time, this downloads it (~130 MB); after that it loads from the cache.
    print(f"loading {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    limit = model.max_seq_length
    print(f"model limit: {limit} tokens")
    print()

    # 3. Before embedding: which chunks are too long? Anything past the limit is cut off without an error.
    token_counts = [count_tokens(model, t) for t in texts]
    too_long = [(chunks[i]["chunk_id"], n) for i, n in enumerate(token_counts) if n > limit]
    print(f"tokens per chunk: min {min(token_counts)}, average {sum(token_counts) // len(token_counts)}, max {max(token_counts)}")
    print(f"over the {limit}-token limit: {len(too_long)} of {len(chunks)} chunks")
    for chunk_id, n in sorted(too_long, key=lambda pair: -pair[1])[:10]:
        print(f"   {chunk_id:<52} {n} tokens  ({n - limit} cut off)")
    if len(too_long) > 10:
        print(f"   ... and {len(too_long) - 10} more")
    print()

    # 4. Embed. Chunks get NO prefix; only questions get one (in dense.py).
    print("embedding ...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    # 5 + 6. Save the numbers, and a meta file saying exactly which chunks they belong to.
    np.save(os.path.join(index_dir, "embeddings.npy"), embeddings)
    meta = {
        "model": MODEL_NAME,
        "chunk_count": len(chunks),
        "dim": int(embeddings.shape[1]),
        "normalized": True,
        "embedded": embedded,
        "max_tokens": limit,
        "chunks_over_limit": len(too_long),
        "chunk_ids": [c["chunk_id"] for c in chunks],
    }
    with open(os.path.join(index_dir, "embeddings_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 7. Sanity checks.
    print()
    print("shape:", embeddings.shape, " (rows = chunks, columns = numbers per chunk)")
    print(f"length of row 0: {np.linalg.norm(embeddings[0]):.4f}  (1.0000 = normalised)")
    print("saved:", os.path.join(index_dir, "embeddings.npy"))
    print("saved:", os.path.join(index_dir, "embeddings_meta.json"))

    # A tiny meaning test: no shared words, but close in meaning?
    print()
    print("meaning test (cosine similarity, higher = closer):")
    words = model.encode(["doctor", "medical practitioner", "fee"], normalize_embeddings=True)
    print(f"   doctor vs medical practitioner : {words[0] @ words[1]:.3f}")
    print(f"   doctor vs fee                  : {words[0] @ words[2]:.3f}")
